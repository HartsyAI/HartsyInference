using HartsyInference.Audio.Dsp.Filtering;
using HartsyInference.Audio.Models.UniversalBrain;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.UniversalBrain;

/// <summary>A real recording through the whole pipeline against upstream's own preprocessing (neuralset 0.5.0's <c>EegExtractor</c> on MNE 1.13.2, run in the
/// <c>hartsy-ref:universal-brain</c> image by <c>tools/parity/universal_brain_neuralset_prep.py</c>) and the upstream encoder modules
/// (<c>universal_brain_recording_reference.py</c>), on PhysioNet motor-imagery <c>S001R01</c>: 64 channels, 160 Hz, 61 s. <c>UNIVERSAL_BRAIN_BASE</c> names
/// <c>model.safetensors</c>; <c>UNIVERSAL_BRAIN_RECORDING_REFERENCE</c> names the reference file, with <c>eeg.npy</c> (<c>universal_brain_edf_to_npy.py</c>) and
/// the folder <c>neuralset</c> (<c>positions.npy</c>, <c>x_scaled.npy</c>) beside it. Too large to keep in the repository.</summary>
[Trait("Category", "Integration")]
public sealed unsafe class UniversalBrainRecordingParityTests(ITestOutputHelper output)
{
    /// <summary>Measured on CPU (net10.0, float32, 2026-12-16): see the output lines; every window is compared. Tokens (magnitude up to about 10) within 1e-4, registers within 2e-5; window 7, the tail window, is the loosest (7.3e-5), all in its last patch: the upstream encoder itself moves by 1.2e-5 there when its input is perturbed by 1e-7 relative, against about 4.5e-6 in the other patches, so it is float32 sensitivity of that patch, not a preprocessing difference (the C# preprocessed signal matches MNE to 4.8e-7 over all 12200 samples).</summary>
    [RealWeightsFact("UNIVERSAL_BRAIN_BASE", "UNIVERSAL_BRAIN_RECORDING_REFERENCE")]
    public void ARealRecording_GivesTheTokensOfMnePlusTheUpstreamModules()
    {
        string referencePath = Environment.GetEnvironmentVariable("UNIVERSAL_BRAIN_RECORDING_REFERENCE")!;
        string folder = Path.GetDirectoryName(referencePath)!;
        double[] flat = NpyFile.ReadFloat64(File.ReadAllBytes(Path.Combine(folder, "eeg.npy")), out int[] shape);
        double[] where = NpyFile.ReadFloat64(File.ReadAllBytes(Path.Combine(folder, "neuralset", "positions.npy")), out int[] positionShape);
        Assert.Equal(64, shape[0]);
        Assert.Equal([shape[0], 3], positionShape);
        double[][] channels = [.. Enumerable.Range(0, shape[0]).Select(c => flat.AsSpan(c * shape[1], shape[1]).ToArray())];

        using CheckpointSource weights = CheckpointSource.Open(Environment.GetEnvironmentVariable("UNIVERSAL_BRAIN_BASE")!, new CheckpointOpenOptions());
        using CheckpointSource expected = CheckpointSource.Open(referencePath, new CheckpointOpenOptions());
        using UniversalBrainEncoder encoder = new(UniversalBrainConfig.Base, weights.Weights);
        UniversalBrainPipeline pipeline = new(encoder, UniversalBrainConfig.Base);

        // upstream's prepared signal (notch, band-pass, resample, robust scale) against ours, before windowing
        UniversalBrainOptions options = new();
        double[][] prepared = RecordingFilter.Process(channels, 160, new RecordingFilterConfig
        {
            TargetRate = UniversalBrainConfig.Base.SampleRateHz,
            NotchBase = options.NotchBase,
            HighPassHz = options.HighPassHz,
            LowPassHz = options.LowPassHz,
        });
        float[] upstreamPrepared = Read(expected.Weights, "x_scaled");
        Assert.Equal(upstreamPrepared.Length, prepared.Length * prepared[0].Length);
        double preparedWorst = 0;
        for (int c = 0; c < prepared.Length; c++)
        {
            for (int i = 0; i < prepared[c].Length; i++)
            {
                preparedWorst = Math.Max(preparedWorst, Math.Abs(prepared[c][i] - upstreamPrepared[(c * prepared[0].Length) + i]));
            }
        }
        output.WriteLine($"prepared signal ({prepared.Length} x {prepared[0].Length}): max abs diff {preparedWorst:E2}");
        Assert.True(preparedWorst < 1e-5, $"the prepared signal differs from upstream's by {preparedWorst}");

        System.Diagnostics.Stopwatch timer = System.Diagnostics.Stopwatch.StartNew();
        UniversalBrainEmbedding embedding = pipeline.Embed(new CpuBackend(), channels, 160, [.. where.Select(v => (float)v)]);
        output.WriteLine($"Embed (filters and {embedding.Windows} windows, {Environment.ProcessorCount} logical cores): {timer.Elapsed.TotalSeconds:0.0} s");

        Assert.Equal(8, embedding.Windows);
        Assert.Equal(16, embedding.Patches);
        int windowTokens = embedding.Channels * embedding.Patches * embedding.Width;
        for (int w = 0; w < embedding.Windows; w++)
        {
            double tokens = MaxAbsDiff(embedding.Tokens.AsSpan(w * windowTokens, windowTokens), Read(expected.Weights, $"tokens{w}"));
            double registers = MaxAbsDiff(embedding.RegisterTokens.AsSpan(w * embedding.Registers * embedding.Width, embedding.Registers * embedding.Width), Read(expected.Weights, $"registers{w}"));
            output.WriteLine($"window {w}: tokens {tokens:E2}, registers {registers:E2}");
            Assert.True(tokens < 1e-4, $"window {w} tokens differ by {tokens}");
            Assert.True(registers < 2e-5, $"window {w} registers differ by {registers}");
        }
        Assert.All(embedding.Tokens, v => Assert.True(float.IsFinite(v)));
    }

    private static float[] Read(IReadOnlyDictionary<string, Tensor> tensors, string name)
    {
        Tensor t = tensors[name];
        return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private static double MaxAbsDiff(ReadOnlySpan<float> got, ReadOnlySpan<float> want)
    {
        Assert.Equal(want.Length, got.Length);
        double worst = 0;
        for (int i = 0; i < got.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(got[i] - want[i]));
        }
        return worst;
    }
}
