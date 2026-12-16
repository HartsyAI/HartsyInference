using HartsyInference.Audio.Models.UniversalBrain;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.UniversalBrain;

/// <summary>Windowing, preprocessing switches and refusals of <see cref="UniversalBrainPipeline"/> on a tiny random checkpoint (no model files).</summary>
[Trait("Category", "Unit")]
public sealed class UniversalBrainPipelineTests : IDisposable
{
    private static readonly UniversalBrainConfig Tiny = TinyUniversalBrainCheckpoint.Config;
    private readonly Dictionary<string, Tensor> _weights = TinyUniversalBrainCheckpoint.Tensors(Tiny);
    private readonly IBackend _backend = new CpuBackend();
    private readonly UniversalBrainEncoder _encoder;
    private readonly UniversalBrainPipeline _pipeline;

    public UniversalBrainPipelineTests()
    {
        _encoder = new UniversalBrainEncoder(Tiny, _weights);
        _pipeline = new UniversalBrainPipeline(_encoder, Tiny);
    }

    public void Dispose()
    {
        _encoder.Dispose();
        foreach (Tensor t in _weights.Values)
        {
            t.Dispose();
        }
    }

    [Theory]
    [InlineData(1000, 400, null, 3, 4)]   // 0, 2 s, then a last window that ends with the recording (3 s)
    [InlineData(1200, 400, null, 3, 4)]   // exact fit: no extra window
    [InlineData(1000, 400, 1.0, 4, 4)]    // overlapping windows, 1 s apart
    [InlineData(300, 400, null, 1, 3)]    // shorter than a window: one window of the whole recording
    public void Windows_FollowTheHop_AndTheTailEndsWithTheRecording(int samples, int windowSamples, double? hop, int windows, int patches)
    {
        UniversalBrainEmbedding e = _pipeline.Embed(_backend, Channels(2, samples, 1), 200, null,
            new UniversalBrainOptions { Preprocess = false, WindowSeconds = windowSamples / 200.0, HopSeconds = hop });

        Assert.Equal(windows, e.Windows);
        Assert.Equal(patches, e.Patches);
        Assert.Equal(windows * 2 * patches * e.Width, e.Tokens.Length);
        Assert.Equal(windows * Tiny.Registers * e.Width, e.RegisterTokens.Length);
        Assert.Equal(0.0, e.WindowStartSeconds[0]);
        Assert.Equal((samples - Math.Min(samples, windowSamples)) / 200.0, e.WindowStartSeconds[^1], 9);
    }

    [Fact]
    public void WithoutPreprocessing_AWindowIsTheEncoderOnThatCut()
    {
        double[][] channels = Channels(3, 600, 2);
        float[] positions = [0.01f, 0.02f, 0.03f, -0.02f, 0.04f, 0.01f, 0.03f, -0.01f, 0.02f];
        UniversalBrainEmbedding e = _pipeline.Embed(_backend, channels, 200, positions, new UniversalBrainOptions { Preprocess = false, WindowSeconds = 3.0 });

        float[] flat = new float[3 * 600];
        for (int c = 0; c < 3; c++)
        {
            for (int s = 0; s < 600; s++)
            {
                flat[(c * 600) + s] = (float)channels[c][s];
            }
        }
        UniversalBrainOutput direct = _encoder.Encode(_backend, flat, 3, 600, positions);
        Assert.Equal(1, e.Windows);
        Assert.Equal(0.0, MaxAbsDiff(direct.Tokens, e.Tokens));
        Assert.Equal(0.0, MaxAbsDiff(direct.Registers, e.RegisterTokens));
    }

    [Fact]
    public void Preprocessing_ResamplesToTheEncoderRate_AndRefusesARecordingTooShortForTheHighPass()
    {
        // 100 s at 100 Hz resamples to 200 Hz.
        UniversalBrainEmbedding e = _pipeline.Embed(_backend, Channels(2, 10000, 3), 100, null, new UniversalBrainOptions { WindowSeconds = 8 });
        Assert.Equal(200, e.SampleRateHz);
        Assert.Equal(13, e.Windows);   // 100 s: twelve whole windows and one that ends with the recording
        Assert.All(e.Tokens, v => Assert.True(float.IsFinite(v)));

        Assert.Throws<ArgumentException>(() => _pipeline.Embed(_backend, Channels(2, 1000, 3), 200, null));
    }

    [Fact]
    public void Refusals_NameTheInput()
    {
        double[][] ok = Channels(2, 400, 4);
        Assert.Throws<ArgumentException>(() => _pipeline.Embed(_backend, [], 200, null));
        Assert.Throws<ArgumentException>(() => _pipeline.Embed(_backend, [new double[400], new double[300]], 200, null));
        Assert.Throws<ArgumentException>(() => _pipeline.Embed(_backend, ok, 200, new float[5], new UniversalBrainOptions { Preprocess = false }));
        Assert.Throws<ArgumentOutOfRangeException>(() => _pipeline.Embed(_backend, ok, 0, null));
        ArgumentException rate = Assert.Throws<ArgumentException>(() => _pipeline.Embed(_backend, ok, 256, null, new UniversalBrainOptions { Preprocess = false }));
        Assert.Contains("200", rate.Message);
    }

    private static double[][] Channels(int channels, int samples, int seed)
    {
        Random random = new(seed);
        double[][] data = new double[channels][];
        for (int c = 0; c < channels; c++)
        {
            data[c] = new double[samples];
            for (int s = 0; s < samples; s++)
            {
                data[c][s] = Math.Sin(s * 0.05 * (c + 1)) + ((random.NextDouble() - 0.5) * 0.5);
            }
        }
        return data;
    }

    private static double MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        }
        return worst;
    }
}
