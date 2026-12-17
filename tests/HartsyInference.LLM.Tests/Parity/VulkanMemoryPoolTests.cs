using HartsyInference.Core.Tensors;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Where the Vulkan memory pool puts buffers that live on.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class VulkanMemoryPoolTests
{
    private const long Megabyte = 1024 * 1024, LargeBytes = 256 * Megabyte;

    /// <summary>Smaller results made after a large one was freed, and kept, must not hold the large one's block: a trim gives it back to the
    /// driver. Buffers of 16 MB and more get blocks of their own.</summary>
    [VulkanTheory]
    [InlineData(24, 1)]
    [InlineData(3, 32)]
    public void BuffersThatLiveOnDoNotHoldALargeFreedBlock(int count, int megabytes)
    {
        using VulkanBackend backend = new();
        using Tensor small = Filled(megabytes * Megabyte);
        List<Tensor> kept = [];
        try
        {
            using (Tensor large = Filled(LargeBytes)) Scaled(backend, large).Dispose();
            backend.Sync();
            for (int i = 0; i < count; i++) kept.Add(Scaled(backend, small));
            backend.TrimMemoryPool();

            (long used, long reserved, _, _) = backend.MemoryStats;
            Assert.True(used >= count * megabytes * Megabyte, $"The kept results are not on the device: {used / Megabyte} MB used.");
            Assert.True(reserved < LargeBytes, $"{reserved / Megabyte} MB still reserved for {used / Megabyte} MB in use.");
        }
        finally
        {
            foreach (Tensor tensor in kept) tensor.Dispose();
        }
    }

    private static Tensor Scaled(VulkanBackend backend, Tensor input)
    {
        Tensor output = new(input.Shape, DType.F32);
        backend.Scale(output, input, 2f);
        return output;
    }

    private static Tensor Filled(long bytes)
    {
        Tensor tensor = new(new TensorShape(bytes / sizeof(float)), DType.F32);
        tensor.AsSpan<float>().Fill(1f);
        return tensor;
    }
}
