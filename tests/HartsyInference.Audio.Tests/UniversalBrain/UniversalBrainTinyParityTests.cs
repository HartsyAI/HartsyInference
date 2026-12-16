using HartsyInference.Audio.Models.UniversalBrain;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.UniversalBrain;

/// <summary>The encoder stage by stage against the upstream modules at a small width, with no release checkpoint: dim 48, 3 heads, 2 blocks and random weights built by
/// the upstream modules themselves (<c>universal_brain_encoder_reference.py &lt;upstream&gt; tiny</c>: CPU float32, 3 channels of 250 samples, one channel with an
/// unknown position and a zero patch, one padding channel). It needs no weights, so a test run that includes the Unit lane catches any later change to the shared encoder stack, the embeddings or the patch CNN that moves
/// a number; the real-weights test in <see cref="UniversalBrainParityTests"/> checks the released checkpoint on top of it.</summary>
[Trait("Category", "Unit")]
public sealed class UniversalBrainTinyParityTests(ITestOutputHelper output)
{
    private const string WeightPrefix = "w.";
    private static readonly string Reference = Path.Combine(AppContext.BaseDirectory, "Fixtures", "UniversalBrain", "encoder_tiny_reference.safetensors");

    private static float[] Read(IReadOnlyDictionary<string, Tensor> tensors, string name) => tensors[name].AsReadOnlySpan<float>().ToArray();

    private static double MaxAbsDiff(ReadOnlySpan<float> got, ReadOnlySpan<float> want, int count)
    {
        Assert.True(got.Length >= count && want.Length >= count, $"{got.Length} and {want.Length} values for {count}");
        double worst = 0;
        for (int i = 0; i < count; i++)
        {
            worst = Math.Max(worst, Math.Abs(got[i] - want[i]));
        }
        return worst;
    }

    [Fact]
    public void EveryStage_MatchesTheUpstreamModules()
    {
        using IBackend backend = new CpuBackend();
        CompareWithUpstream(backend, 2e-5, encodeTwice: false);
    }

    /// <summary>The same stages on the CUDA backend (a device result is read back for the stage probes), and a second <c>Encode</c> after a collection of the first one's temporaries
    /// must give the same tokens: the encoder reads device results and shares weights between calls. Skipped without a device; measured values are in the pull request.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void EveryStage_OnCuda_MatchTheUpstreamModules_AndASecondCallAfterACollectionAgrees()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        CompareWithUpstream(backend, 2e-3, encodeTwice: true);
    }

    /// <summary>The CUDA stages again with plain F32 arithmetic: inside <see cref="ExactGemmScope"/> (matrix multiplies and attention without TF32) and with the audio 1-D convolution off
    /// cuDNN (<see cref="EngineKnobs.AudioConvCudnn"/>), whose TF32 route <see cref="ExactGemmScope"/> does not reach: the patch CNN is a 1-D convolution. Shows whether the CUDA numbers of
    /// the test above come from TF32.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void EveryStage_OnCudaWithPlainF32_MatchTheUpstreamModules()
    {
        // The backend reads numerics.audioConvCudnn once, when it is built, and the knob is process-wide: set it first and restore it after. A CUDA backend another test
        // opens while it is off just takes the direct convolution kernel, which is the more exact one.
        KnobStore.Set(EngineKnobs.AudioConvCudnn, false);
        try
        {
            using CudaBackend backend = GpuDevices.OpenCuda();
            using ExactGemmScope exact = new(backend);
            CompareWithUpstream(backend, 1e-5, encodeTwice: false);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.AudioConvCudnn);
        }
    }

    private void CompareWithUpstream(IBackend backend, double bound, bool encodeTwice)
    {
        using CheckpointSource source = CheckpointSource.Open(Reference, new CheckpointOpenOptions());
        Dictionary<string, Tensor> weights = source.Weights.Where(e => e.Key.StartsWith(WeightPrefix, StringComparison.Ordinal))
            .ToDictionary(e => e.Key[WeightPrefix.Length..], e => e.Value);
        UniversalBrainConfig config = new() { Dim = 48, Heads = 3, Depth = 2 };
        float[] x = Read(source.Weights, "x"), positions = Read(source.Weights, "positions");
        int channels = (int)source.Weights["positions"].Shape[1], samples = (int)source.Weights["x"].Shape[2];

        using UniversalBrainEncoder encoder = new(config, weights);
        Dictionary<string, float[]> stages = [];
        UniversalBrainOutput result = encoder.Encode(backend, x, channels, samples, positions, (name, values) => stages[name] = values.ToArray());

        int live = 2, patches = 3, dim = 48, liveTokens = live * patches * dim;
        Assert.Equal(patches, result.Patches);
        Dictionary<string, (float[] Got, string Want, int Count)> checks = new()
        {
            ["patches"] = (stages["patches"], "patches", live * patches * 100),
            ["cnn"] = (stages["cnn"], "cnn_out", liveTokens),
            ["space"] = (stages["space"], "after_space_embed", liveTokens),
            ["time"] = (stages["time"], "after_time_embed", liveTokens),
            ["sequence"] = (stages["sequence"], "sequence", liveTokens),
            ["block0"] = (stages["block0"], "block0", liveTokens + (4 * dim)),
            ["tokens"] = (result.Tokens, "tokens", channels * patches * dim),
            ["registers"] = (result.Registers, "registers", 4 * dim),
        };
        foreach ((string name, (float[] got, string want, int count)) in checks)
        {
            double diff = MaxAbsDiff(got, Read(source.Weights, want), count);
            output.WriteLine($"{backend.GetType().Name} {name}: max abs diff {diff:E2}");
            Assert.True(diff <= (name == "patches" ? 0 : bound), $"{name} differs by {diff:E2}");
        }
        for (int p = 0; p < patches; p++)
        {
            Assert.All(result.Token(2, p).ToArray(), v => Assert.Equal(0f, v));
        }
        if (!encodeTwice)
        {
            return;
        }
        GC.Collect();
        GC.WaitForPendingFinalizers();
        backend.Sync();
        UniversalBrainOutput again = encoder.Encode(backend, x, channels, samples, positions);
        double repeat = MaxAbsDiff(again.Tokens, result.Tokens, result.Tokens.Length);
        output.WriteLine($"second call after a collection: max abs diff to the first {repeat:E2}");
        Assert.True(repeat <= bound, $"the second call differs by {repeat:E2}");
    }

    [Fact]
    public void AWindowWithMoreTokensThanTheLimit_IsRefusedBeforeAnyWork()
    {
        using CheckpointSource source = CheckpointSource.Open(Reference, new CheckpointOpenOptions());
        Dictionary<string, Tensor> weights = source.Weights.Where(e => e.Key.StartsWith(WeightPrefix, StringComparison.Ordinal))
            .ToDictionary(e => e.Key[WeightPrefix.Length..], e => e.Value);
        using UniversalBrainEncoder encoder = new(new UniversalBrainConfig { Dim = 48, Heads = 3, Depth = 2 }, weights);
        // 64 channels × 129 patches = 8,256 tokens: over the limit, and the arrays are never read.
        int channels = 64, samples = 12_900;
        ArgumentException refused = Assert.Throws<ArgumentException>(
            () => encoder.Encode(new CpuBackend(), new float[channels * samples], channels, samples, new float[channels * 3]));
        Assert.Contains("8256", refused.Message);
        Assert.Contains("windows", refused.Message);
    }
}
