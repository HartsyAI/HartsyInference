using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The latent ops FLUX.2's reference edit (Open Vision Banana) runs on a Vulkan device, each against the CPU on the same values:
/// the permuted strided layouts and the fused BatchNorm of <see cref="Flux2LatentOps"/> (the reference encoder's
/// <c>ToPackedTokens</c>, the preview and final <c>FromPackedTokens</c>), the concatenation of the target tokens with the reference
/// tokens along the sequence, and the slice that takes the target's rows back out of the velocity. Each fact is skipped, not passed, when no
/// Vulkan device opens. The first shape is tiny, the second is the FLUX.2 VAE's 32 channels on a grid with unequal sides.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Flux2EditLatentOpsVulkanTests
{
    private const int Patch = 2;
    private const float Eps = 1e-4f;
    private const float Tolerance = 1e-5f;

    [VulkanDeviceFact]
    public void TheLayoutsMatchTheCpuOnATinyLatent() => AssertLayouts(batch: 2, vaeChannels: 3, gridH: 3, gridW: 5);

    [VulkanDeviceFact]
    public void TheLayoutsMatchTheCpuOnTheFlux2VaeShape() => AssertLayouts(batch: 1, vaeChannels: 32, gridH: 8, gridW: 6);

    [VulkanDeviceFact]
    public void TheReferenceTokensConcatenateAfterTheTargetAndTheTargetRowsSliceBackOut()
    {
        using VulkanBackend vulkanBackend = GpuDevices.OpenVulkan();
        using CpuBackend cpuBackend = new();
        // SliceRows and AffineBroadcastLastDim are interface defaults a backend may override, so they are called through the interface.
        IBackend vulkan = vulkanBackend, cpu = cpuBackend;
        const int gridTokens = 8 * 6, channels = 128, references = 2;
        // The target is host noise on the first step and a device tensor after a sampler step; a reference's tokens are host-resident.
        // Both residencies reach Concat in the real path, so both are run.
        foreach (bool deviceTarget in new[] { false, true })
        {
            using Tensor target = Make(new TensorShape(1, gridTokens, channels), 31);
            using Tensor referenceA = Make(new TensorShape(1, gridTokens, channels), 32);
            using Tensor referenceB = Make(new TensorShape(1, gridTokens, channels), 33);
            using Tensor cpuTarget = Copy(target), cpuA = Copy(referenceA), cpuB = Copy(referenceB);
            using Tensor identityScale = Filled(channels, 1f), identityShift = Filled(channels, 0f);

            // An affine with scale 1 and shift 0 is a device op that returns the values unchanged and leaves them device-resident.
            using Tensor deviceTargetTokens = new(target.Shape, DType.F32);
            if (deviceTarget)
                vulkan.AffineBroadcastLastDim(deviceTargetTokens, target, identityScale, identityShift);
            Tensor vulkanTarget = deviceTarget ? deviceTargetTokens : target;

            using Tensor vulkanTokens = new(new TensorShape(1, (references + 1) * gridTokens, channels), DType.F32);
            using Tensor cpuTokens = new(vulkanTokens.Shape, DType.F32);
            vulkan.Concat(vulkanTokens, [vulkanTarget, referenceA, referenceB], 1);
            cpu.Concat(cpuTokens, [cpuTarget, cpuA, cpuB], 1);
            AssertClose(cpuTokens.AsSpan<float>().ToArray(), vulkanTokens.AsSpan<float>().ToArray(), 0f, $"concat (device target {deviceTarget})");

            // The velocity has the sequence's shape; the edit takes the first grid's rows back out.
            using Tensor vulkanTarget2 = new(new TensorShape(1, gridTokens, channels), DType.F32);
            using Tensor cpuTarget2 = new(vulkanTarget2.Shape, DType.F32);
            vulkan.SliceRows(vulkanTarget2, vulkanTokens, 0);
            cpu.SliceRows(cpuTarget2, cpuTokens, 0);
            AssertClose(cpuTarget2.AsSpan<float>().ToArray(), vulkanTarget2.AsSpan<float>().ToArray(), 0f, "slice");
            // The slice is the target itself, in order, so it round-trips what went in.
            AssertClose(target.AsSpan<float>().ToArray(), vulkanTarget2.AsSpan<float>().ToArray(), 0f, "slice equals target");
        }
    }

    private static void AssertLayouts(int batch, int vaeChannels, int gridH, int gridW)
    {
        int tokenChannels = vaeChannels * Patch * Patch;
        float[] mean = Values(tokenChannels, 12);
        float[] variance = Values(tokenChannels, 13).Select(v => MathF.Abs(v) + 0.5f).ToArray();
        using VulkanBackend vulkan = GpuDevices.OpenVulkan();
        using CpuBackend cpu = new();
        // One copy of every input per backend: a tensor the device has taken stays device-resident, so the CPU run must not share it.
        using Tensor cpuMean = Make(new TensorShape(tokenChannels), mean), cpuVar = Make(new TensorShape(tokenChannels), variance);
        using Tensor vulkanMean = Make(new TensorShape(tokenChannels), mean), vulkanVar = Make(new TensorShape(tokenChannels), variance);
        float[] latent = Values(batch * vaeChannels * gridH * Patch * gridW * Patch, 11);
        float[] patched = Values(batch * tokenChannels * gridH * gridW, 14);
        using Tensor cpuLatent = Make(new TensorShape(batch, vaeChannels, gridH * Patch, gridW * Patch), latent);
        using Tensor vulkanLatent = Make(new TensorShape(batch, vaeChannels, gridH * Patch, gridW * Patch), latent);
        using Tensor cpuPatched = Make(new TensorShape(batch, tokenChannels, gridH, gridW), patched);
        using Tensor vulkanPatched = Make(new TensorShape(batch, tokenChannels, gridH, gridW), patched);

        // The reference encoder's op: VAE latent to BatchNorm-normalized packed tokens.
        using Tensor cpuTokens = Flux2LatentOps.ToPackedTokens(cpu, cpuLatent, cpuMean, cpuVar, Eps, Patch);
        using Tensor vulkanTokens = Flux2LatentOps.ToPackedTokens(vulkan, vulkanLatent, vulkanMean, vulkanVar, Eps, Patch);
        Assert.Equal(cpuTokens.Shape, vulkanTokens.Shape);
        AssertClose(cpuTokens.AsSpan<float>().ToArray(), vulkanTokens.AsSpan<float>().ToArray(), Tolerance, "ToPackedTokens");

        // The edit's decode and preview op, fed the tokens it would hold, and the inverse of the line above.
        using Tensor cpuBack = Flux2LatentOps.FromPackedTokens(cpu, cpuTokens, gridH, gridW, cpuMean, cpuVar, Eps, vaeChannels, Patch);
        using Tensor vulkanBack = Flux2LatentOps.FromPackedTokens(vulkan, vulkanTokens, gridH, gridW, vulkanMean, vulkanVar, Eps, vaeChannels, Patch);
        Assert.Equal(cpuBack.Shape, vulkanBack.Shape);
        AssertClose(cpuBack.AsSpan<float>().ToArray(), vulkanBack.AsSpan<float>().ToArray(), Tolerance, "FromPackedTokens");
        AssertClose(latent, vulkanBack.AsSpan<float>().ToArray(), 1e-4f, "ToPackedTokens then FromPackedTokens returns the latent");

        // The remaining layout ops the family shares.
        using Tensor cpuPatchify = Flux2LatentOps.Patchify(cpu, cpuLatent, tokenChannels, Patch);
        using Tensor vulkanPatchify = Flux2LatentOps.Patchify(vulkan, vulkanLatent, tokenChannels, Patch);
        AssertClose(cpuPatchify.AsSpan<float>().ToArray(), vulkanPatchify.AsSpan<float>().ToArray(), 0f, "Patchify");
        using Tensor cpuUnpatchify = Flux2LatentOps.Unpatchify(cpu, cpuPatched, vaeChannels, Patch);
        using Tensor vulkanUnpatchify = Flux2LatentOps.Unpatchify(vulkan, vulkanPatched, vaeChannels, Patch);
        AssertClose(cpuUnpatchify.AsSpan<float>().ToArray(), vulkanUnpatchify.AsSpan<float>().ToArray(), 0f, "Unpatchify");
        // Despite its name it takes the VAE-layout latent [B, C, H·P, W·P]: it patchifies, normalizes and returns the same layout.
        using Tensor cpuNormalized = Flux2LatentOps.NormalizePatchified(cpu, cpuLatent, cpuMean, cpuVar, Eps, Patch);
        using Tensor vulkanNormalized = Flux2LatentOps.NormalizePatchified(vulkan, vulkanLatent, vulkanMean, vulkanVar, Eps, Patch);
        AssertClose(cpuNormalized.AsSpan<float>().ToArray(), vulkanNormalized.AsSpan<float>().ToArray(), Tolerance, "NormalizePatchified");
        using Tensor cpuUnnormalized = Flux2LatentOps.UnnormalizePatchified(cpu, cpuNormalized, cpuMean, cpuVar, Eps, Patch);
        using Tensor vulkanUnnormalized = Flux2LatentOps.UnnormalizePatchified(vulkan, vulkanNormalized, vulkanMean, vulkanVar, Eps, Patch);
        AssertClose(cpuUnnormalized.AsSpan<float>().ToArray(), vulkanUnnormalized.AsSpan<float>().ToArray(), Tolerance, "UnnormalizePatchified");
        AssertClose(latent, vulkanUnnormalized.AsSpan<float>().ToArray(), 1e-4f, "Normalize then Unnormalize returns the latent");

        // Pack and unpack: a plain [B, C, H, W] <-> [B, H·W, C] move.
        using Tensor cpuPacked = Flux2LatentOps.Pack(cpu, cpuPatched);
        using Tensor vulkanPacked = Flux2LatentOps.Pack(vulkan, vulkanPatched);
        AssertClose(cpuPacked.AsSpan<float>().ToArray(), vulkanPacked.AsSpan<float>().ToArray(), 0f, "Pack");
        using Tensor cpuUnpacked = Flux2LatentOps.Unpack(cpu, cpuPacked, gridH, gridW);
        using Tensor vulkanUnpacked = Flux2LatentOps.Unpack(vulkan, vulkanPacked, gridH, gridW);
        AssertClose(cpuUnpacked.AsSpan<float>().ToArray(), vulkanUnpacked.AsSpan<float>().ToArray(), 0f, "Unpack");
        AssertClose(patched, vulkanUnpacked.AsSpan<float>().ToArray(), 0f, "Pack then Unpack returns the grid");
    }

    private static float[] Values(int count, int seed)
    {
        Random generator = new(seed);
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = generator.NextSingle() * 2f - 1f;
        return values;
    }

    private static Tensor Make(TensorShape shape, int seed) => Make(shape, Values((int)shape.ElementCount, seed));

    private static Tensor Make(TensorShape shape, float[] values)
    {
        Tensor tensor = new(shape, DType.F32);
        values.AsSpan().CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static Tensor Copy(Tensor source) => Make(source.Shape, source.AsSpan<float>().ToArray());

    private static Tensor Filled(int length, float value)
    {
        Tensor tensor = new(new TensorShape(length), DType.F32);
        tensor.AsSpan<float>().Fill(value);
        return tensor;
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance, string what)
    {
        Assert.True(expected.Length == actual.Length, $"{what}: {expected.Length} expected elements, got {actual.Length}");
        for (int i = 0; i < expected.Length; i++)
        {
            float bound = tolerance * MathF.Max(1f, MathF.Abs(expected[i]));
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= bound, $"{what}, element {i}: expected {expected[i]}, got {actual[i]}");
        }
    }
}
