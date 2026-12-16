using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Vit;
using HartsyInference.Vulkan;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.Vit;

/// <summary>The shared ViT parts on a GPU against the upstream tensors of <c>vit_deepencoder_tiny.safetensors</c> (the CPU tests' fixture).
/// A CPU run cannot show the faults these catch: an op whose output was a temporary <c>Reshape</c> view left the real tensor unwritten on
/// the device, and a sweep of the device activations drops a result nobody read on the host.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class VitSharedPartsGpuTests(ITestOutputHelper output)
{
    /// <summary>F32 on a device, TF32 off: the tiny fixture's values are O(1), so a wrong block shows as a difference of order one.</summary>
    private const float Bound = 2e-3f;

    private static SamVitConfig TinySam { get; } = new(16, 32, 4, 2, 4, 3, [1, 3], 16, [24, 32]);

    private static SafeTensorsLoader Fixture()
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "vit_deepencoder_tiny.safetensors"));
        return loader;
    }

    private static Dictionary<string, Tensor> Group(SafeTensorsLoader f, string prefix) =>
        f.GetAllTensors().Where(kv => kv.Key.StartsWith(prefix, StringComparison.Ordinal)).ToDictionary(kv => kv.Key[prefix.Length..], kv => kv.Value);

    private static float MaxDiff(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.ElementCount, actual.ElementCount);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        float max = 0;
        for (int i = 0; i < e.Length; i++)
        {
            Assert.True(float.IsFinite(a[i]), $"element {i} is not finite");
            max = MathF.Max(max, MathF.Abs(e[i] - a[i]));
        }

        return max;
    }

    [CudaFact]
    public void Sam_OnCuda_MatchesUpstream() => SamMatches(OpenCuda());

    [CudaFact]
    public void Clip_OnCuda_MatchesUpstream() => ClipMatches(OpenCuda());

    [CudaFact]
    public void Sam_AfterASweepOfTheDeviceActivations_GivesTheSameResultOnCuda() => SamSurvivesSweeps(OpenCuda());

    [CudaFact]
    public void Clip_AfterASweepOfTheDeviceActivations_GivesTheSameResultOnCuda() => ClipSurvivesSweeps(OpenCuda());

    [VulkanFact]
    public void Sam_OnVulkan_MatchesUpstream() => SamMatches(new VulkanBackend());

    [VulkanFact]
    public void Clip_OnVulkan_MatchesUpstream() => ClipMatches(new VulkanBackend());

    [VulkanFact]
    public void Sam_AfterASweepOfTheDeviceActivations_GivesTheSameResultOnVulkan() => SamSurvivesSweeps(new VulkanBackend());

    private void SamMatches(IBackend backend)
    {
        using (backend)
        {
            using SafeTensorsLoader f = Fixture();
            using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test");
            using Tensor result = encoder.Encode(backend, f.GetTensor("sam_input"));
            backend.Sync();
            float diff = MaxDiff(f.GetTensor("sam_output"), result);
            output.WriteLine($"SAM tower, {backend.GetType().Name}: max |difference| to upstream {diff:E3} (bound {Bound:E1})");
            Assert.True(diff < Bound, $"SAM tower differs from upstream by {diff}");
        }
    }

    private void ClipMatches(IBackend backend)
    {
        using (backend)
        {
            using SafeTensorsLoader f = Fixture();
            using VitPatchInputTrunk trunk = new(new VitPatchInputConfig(32, 2, 2, 64, 1e-5f, VitActivation.QuickGelu), Group(f, "clip."), string.Empty, "test");
            using Tensor result = trunk.Encode(backend, f.GetTensor("clip_input"));
            backend.Sync();
            float diff = MaxDiff(f.GetTensor("clip_output"), result);
            output.WriteLine($"CLIP trunk, {backend.GetType().Name}: max |difference| to upstream {diff:E3} (bound {Bound:E1})");
            Assert.True(diff < Bound, $"CLIP trunk differs from upstream by {diff}");
        }
    }

    /// <summary>Two encodes with a sweep of the device activations between them: the weights stay usable, and the second result is the first.</summary>
    private void SamSurvivesSweeps(IBackend backend)
    {
        using (backend)
        {
            using SafeTensorsLoader f = Fixture();
            using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test");
            using Tensor first = encoder.Encode(backend, f.GetTensor("sam_input"));
            backend.Sync();
            float[] firstValues = first.AsReadOnlySpan<float>().ToArray();

            backend.FreeActivations();
            using Tensor second = encoder.Encode(backend, f.GetTensor("sam_input"));
            backend.Sync();

            float diff = MaxDiff(f.GetTensor("sam_output"), second);
            float change = 0;
            ReadOnlySpan<float> b = second.AsReadOnlySpan<float>();
            for (int i = 0; i < firstValues.Length; i++) change = MathF.Max(change, MathF.Abs(firstValues[i] - b[i]));
            output.WriteLine($"SAM tower after a sweep, {backend.GetType().Name}: to upstream {diff:E3}; second against first {change:E3}");
            Assert.True(diff < Bound, $"the second encode differs from upstream by {diff}");
            Assert.True(change < 1e-5f, $"the second encode differs from the first by {change}");
        }
    }

    private void ClipSurvivesSweeps(IBackend backend)
    {
        using (backend)
        {
            using SafeTensorsLoader f = Fixture();
            using VitPatchInputTrunk trunk = new(new VitPatchInputConfig(32, 2, 2, 64, 1e-5f, VitActivation.QuickGelu), Group(f, "clip."), string.Empty, "test");
            using Tensor first = trunk.Encode(backend, f.GetTensor("clip_input"));
            backend.Sync();
            float[] firstValues = first.AsReadOnlySpan<float>().ToArray();

            backend.FreeActivations();
            using Tensor second = trunk.Encode(backend, f.GetTensor("clip_input"));
            backend.Sync();

            float diff = MaxDiff(f.GetTensor("clip_output"), second);
            float change = 0;
            ReadOnlySpan<float> b = second.AsReadOnlySpan<float>();
            for (int i = 0; i < firstValues.Length; i++) change = MathF.Max(change, MathF.Abs(firstValues[i] - b[i]));
            output.WriteLine($"CLIP trunk after a sweep, {backend.GetType().Name}: to upstream {diff:E3}; second against first {change:E3}");
            Assert.True(diff < Bound, $"the second encode differs from upstream by {diff}");
            Assert.True(change < 1e-5f, $"the second encode differs from the first by {change}");
        }
    }

    private static CudaBackend OpenCuda()
    {
        string beside = Path.Combine(AppContext.BaseDirectory, "Ptx");
        if (Directory.Exists(beside)) return new CudaBackend(0, beside);
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate)) return new CudaBackend(0, candidate);
        }

        throw new DirectoryNotFoundException("No CUDA PTX directory beside the test assembly or in the repository.");
    }

    private sealed class CudaFactAttribute : FactAttribute
    {
        public CudaFactAttribute()
        {
            if (!CudaContext.IsAvailable()) Skip = "SKIPPED: CUDA unavailable.";
        }
    }

    private sealed class VulkanFactAttribute : FactAttribute
    {
        public VulkanFactAttribute()
        {
            try { using VulkanBackend probe = new(); }
            catch (Exception ex) { Skip = $"SKIPPED: Vulkan unavailable ({ex.Message})"; }
        }
    }
}
