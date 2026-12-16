using HartsyInference.Audio.Models.UniversalBrain;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.UniversalBrain;

/// <summary>The released Universal Brain base weights on EEG, stage by stage against the upstream modules
/// (<c>tools/parity/universal_brain_encoder_reference.py</c>: CPU float32, 6 channels of which one has no known position and one is
/// padding, 1650 samples). <c>UNIVERSAL_BRAIN_BASE</c> names <c>model.safetensors</c> of <c>facebook/universal-brain-base</c>
/// at <c>dacd78fe</c>.</summary>
[Trait("Category", "Integration")]
public sealed unsafe class UniversalBrainParityTests(ITestOutputHelper output)
{
    private static readonly string Reference = Path.Combine(AppContext.BaseDirectory, "Fixtures", "UniversalBrain", "encoder_reference.safetensors");

    private static float[] Read(IReadOnlyDictionary<string, Tensor> tensors, string name)
    {
        Tensor t = tensors[name];
        return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private static double MaxAbsDiff(ReadOnlySpan<float> got, ReadOnlySpan<float> want, int count)
    {
        Assert.True(got.Length >= count && want.Length >= count);
        double worst = 0;
        for (int i = 0; i < count; i++)
        {
            worst = Math.Max(worst, Math.Abs(got[i] - want[i]));
        }
        return worst;
    }

    /// <summary>Measured on CPU (net10.0, float32, 2026-12-15, checkpoint <c>dacd78fe</c>): patches 0, cnn, space, time and sequence 7.6e-6, block 0 8.6e-6,
    /// tokens 5.7e-6, registers 4.4e-6 (token values are order 1). Both sides are CPU float32; upstream's CUDA path runs attention in bfloat16 and was not compared.</summary>
    [RealWeightsFact("UNIVERSAL_BRAIN_BASE")]
    public void ReleasedWeights_GiveUpstreamsActivations_StageByStage()
    {
        using CheckpointSource weights = CheckpointSource.Open(Environment.GetEnvironmentVariable("UNIVERSAL_BRAIN_BASE")!, new CheckpointOpenOptions());
        using CheckpointSource expected = CheckpointSource.Open(Reference, new CheckpointOpenOptions());
        float[] x = Read(expected.Weights, "x"), positions = Read(expected.Weights, "positions");
        int channels = (int)expected.Weights["positions"].Shape[1], samples = (int)expected.Weights["x"].Shape[2];
        IBackend backend = new CpuBackend();
        using UniversalBrainEncoder encoder = new(UniversalBrainConfig.Base, weights.Weights);

        Dictionary<string, float[]> stages = [];
        UniversalBrainOutput result = encoder.Encode(backend, x, channels, samples, positions, (name, values) => stages[name] = values.ToArray());

        int live = 5, patches = 17, dim = 768, liveTokens = live * patches * dim;
        Assert.Equal(patches, result.Patches);
        float[] want = Read(expected.Weights, "patches");
        Dictionary<string, (float[] Got, float[] Want, int Count, double Bound)> checks = new()
        {
            ["patches"] = (stages["patches"], want, live * patches * 100, 0),
            ["cnn"] = (stages["cnn"], Read(expected.Weights, "cnn_out"), liveTokens, 2e-5),
            ["space"] = (stages["space"], Read(expected.Weights, "after_space_embed"), liveTokens, 2e-5),
            ["time"] = (stages["time"], Read(expected.Weights, "after_time_embed"), liveTokens, 2e-5),
            ["sequence"] = (stages["sequence"], Read(expected.Weights, "sequence"), liveTokens, 2e-5),
            ["block0"] = (stages["block0"], Read(expected.Weights, "block0"), liveTokens + (4 * dim), 3e-5),
            ["tokens"] = (result.Tokens, Read(expected.Weights, "tokens"), channels * patches * dim, 2e-5),
            ["registers"] = (result.Registers, Read(expected.Weights, "registers"), 4 * dim, 2e-5),
        };
        foreach ((string name, (float[] got, float[] wanted, int count, double bound)) in checks)
        {
            double diff = MaxAbsDiff(got, wanted, count);
            output.WriteLine($"{name}: max abs diff {diff:E2} (bound {bound:E1})");
            Assert.True(diff <= bound, $"{name} differs by {diff} (bound {bound})");
        }
        for (int p = 0; p < patches; p++)
        {
            Assert.All(result.Token(5, p).ToArray(), v => Assert.Equal(0f, v));
        }
    }
}
