using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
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
    /// <summary>The CUDA backend runs these with <c>HighPrecisionGemm</c> (no TF32) at head width 16, so what is left is F32 summation order. The
    /// fixture's values reach about 21 and a wrong block differs by order one. Measured on the 3060,
    /// 2026-12-16 (the output lines): CUDA CLIP 2.6e-6 and SAM 1.3e-5, Vulkan CLIP 2.9e-6 and SAM 1.6e-5; the bound is six times the worst.</summary>
    private const float Bound = 1e-4f;

    private static SamVitKeys TinySamKeys { get; } = new("net_{0}", 2);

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
    public void Sam_OnCuda_MatchesUpstream_WithoutReadingAnythingBackToTheHost()
    {
        using CudaBackend cuda = OpenCuda();
        using SafeTensorsLoader f = Fixture();
        using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test", TinySamKeys);
        using (Tensor warm = encoder.Encode(cuda, f.GetTensor("sam_input"))) cuda.Sync();

        cuda.ResetD2hSyncCount();
        using Tensor result = encoder.Encode(cuda, f.GetTensor("sam_input"));
        long readBacks = cuda.GetD2hSyncCount();
        cuda.Sync();

        output.WriteLine($"SAM tower on CUDA: {readBacks} device-to-host syncs during one encode (before the result is read)");
        Assert.Equal(0, readBacks);
        Assert.True(MaxDiff(f.GetTensor("sam_output"), result) < Bound);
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

    [VulkanFact]
    public void Clip_AfterASweepOfTheDeviceActivations_GivesTheSameResultOnVulkan() => ClipSurvivesSweeps(new VulkanBackend());

    private void SamMatches(IBackend backend)
    {
        using (backend)
        {
            using SafeTensorsLoader f = Fixture();
            using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test", TinySamKeys);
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
            using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test", TinySamKeys);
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

    /// <summary>A random block at head width 64, the width of SAM ViT-B and CLIP-L, whose attention takes the cuDNN route that casts F32 to BF16: the
    /// CUDA result against the CPU one, windowed with a relative-position bias and plain. The tiny fixture's heads are 16 wide and never take it.</summary>
    [CudaTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void Block_AtHeadWidth64_OnCuda_AgreesWithTheCpu(bool windowed)
    {
        const int Dim = 128, Heads = 2;   // head width 64
        VitBlockConfig config = windowed
            ? new VitBlockConfig(Dim, Heads, 4 * Dim, 1e-6f, VitActivation.GeluErf, Window: 4, RelPosGrid: 4)
            : new VitBlockConfig(Dim, Heads, 4 * Dim, 1e-5f, VitActivation.QuickGelu);
        VitBlockKeys keys = windowed ? VitBlockKeys.Sam : VitBlockKeys.ClipFused;
        int gridH = windowed ? 8 : 1, gridW = windowed ? 8 : 20;
        Random rng = new(3);
        Dictionary<string, Tensor> weights = RandomBlockWeights(rng, config, keys);
        using Tensor input = RandomTensor(rng, 1.0f, 1, gridH * gridW, Dim);

        using IBackend cpu = new HartsyInference.Core.Backends.Cpu.CpuBackend();
        using VitBlock onCpu = new(config, weights, string.Empty, keys, "test");
        using Tensor expected = onCpu.Forward(cpu, input, gridH, gridW);

        try
        {
            using CudaBackend cuda = OpenCuda();
            using VitBlock onCuda = new(config, weights, string.Empty, keys, "test");
            string[] rows;
            float diff, scale;
            using (AttentionEvidenceSession evidence = AttentionEvidence.Begin(256))
            {
                using Tensor actual = onCuda.Forward(cuda, input, gridH, gridW);
                cuda.Sync();
                rows = evidence.Snapshot().Where(e => e.Kind == AttentionEvidenceKind.Execution).Select(e => e.Implementation ?? "?").Distinct().ToArray();
                diff = MaxDiff(expected, actual);
                scale = expected.AsReadOnlySpan<float>().ToArray().Max(MathF.Abs);
            }

            string label = windowed ? "windowed, relative positions" : "plain";
            output.WriteLine($"Block at head width 64 ({label}): attention rows that ran [{string.Join(", ", rows)}]; CUDA against CPU max |difference| {diff:E3}, output scale {scale:F2}");
            Assert.True(diff < 1e-2f * scale, $"CUDA differs from the CPU by {diff} on outputs up to {scale}");
            // The test exists for the BF16-cast cuDNN row; a machine whose attention took another row proves nothing about it, so it says so
            // instead of passing quietly (the plain block must reach cuDNN where the library is present).
            if (!rows.Contains("cudnn.f32.bf16"))
                output.WriteLine($"NOT PROVEN: the cuDNN F32-to-BF16 row did not run for the {label} block; the number above says nothing about that route.");
        }
        finally
        {
            foreach (Tensor t in weights.Values) t.Dispose();
        }
    }

    private static Dictionary<string, Tensor> RandomBlockWeights(Random rng, VitBlockConfig c, VitBlockKeys keys)
    {
        int d = c.Dim;
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal);
        void Norm(string name) { w[name + ".weight"] = RandomTensor(rng, 0.1f, d, bias: 1f); w[name + ".bias"] = RandomTensor(rng, 0.05f, d); }
        void Linear(string name, int rows, int cols) { w[name + ".weight"] = RandomTensor(rng, 0.06f, rows, cols); w[name + ".bias"] = RandomTensor(rng, 0.02f, rows); }
        Norm(keys.Norm1);
        Linear(keys.Qkv, 3 * d, d);
        Linear(keys.Proj, d, d);
        Norm(keys.Norm2);
        Linear(keys.Fc1, c.MlpHidden, d);
        Linear(keys.Fc2, d, c.MlpHidden);
        if (c.UsesRelPos)
        {
            w[keys.RelPosH!] = RandomTensor(rng, 0.2f, 2 * c.RelPosGrid - 1, c.HeadDim);
            w[keys.RelPosW!] = RandomTensor(rng, 0.2f, 2 * c.RelPosGrid - 1, c.HeadDim);
        }

        return w;
    }

    private static Tensor RandomTensor(Random rng, float scale, params long[] shape) => RandomTensor(rng, scale, shape, 0f);

    private static Tensor RandomTensor(Random rng, float scale, long dim, float bias) => RandomTensor(rng, scale, [dim], bias);

    private static Tensor RandomTensor(Random rng, float scale, long[] shape, float bias)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        Span<float> span = t.AsSpan<float>();
        for (int i = 0; i < span.Length; i++) span[i] = bias + scale * (float)(rng.NextDouble() * 2 - 1);
        return t;
    }

    private static CudaBackend OpenCuda()
    {
        string beside = Path.Combine(AppContext.BaseDirectory, "Ptx");
        if (Directory.Exists(beside)) return new CudaBackend(0, beside) { HighPrecisionGemm = true };
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate)) return new CudaBackend(0, candidate) { HighPrecisionGemm = true };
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

    private sealed class CudaTheoryAttribute : TheoryAttribute
    {
        public CudaTheoryAttribute()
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
