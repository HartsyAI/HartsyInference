using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>The tiny depthformer against upstream's own JAX run (float32 compute, BF16-valued weights), teacher-forced over nine
/// frames, which wraps every window: temporal input and output, and every codebook's logits.</summary>
public sealed class MagentaDepthformerParityTests : IDisposable
{
    // The reference is float32, so the F32 path differs only by summation order; 1e-3 is the brief's bound.
    private const float F32Tolerance = 1e-3f;
    // The BF16 weights hold the same values, widened inside the GEMM; the measured gap is recorded beside the F32 one.
    private const float Bf16Tolerance = 1e-3f;

    private readonly MagentaTinyDepthformer _tiny = new();
    private readonly CpuBackend _backend = new();
    private readonly ITestOutputHelper _output;

    public MagentaDepthformerParityTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        _backend.Dispose();
        _tiny.Dispose();
    }

    [Theory]
    [InlineData(true, F32Tolerance)]
    [InlineData(false, Bf16Tolerance)]
    public void TeacherForcedFramesMatchUpstream(bool widen, float tolerance)
    {
        MagentaDepthformerRun.Differences d = MagentaDepthformerRun.Run(_backend, _tiny, widen);
        _output.WriteLine($"{(widen ? "F32" : "BF16")} weights: temporal input {d.TemporalInput:E2}, output {d.TemporalOutput:E2}, " +
            $"logits {d.Logits:E2}, window against full {d.Window:E2}");
        Assert.True(d.TemporalInput < tolerance, $"temporal input {d.TemporalInput}");
        Assert.True(d.TemporalOutput < tolerance, $"temporal output {d.TemporalOutput}");
        Assert.True(d.Logits < tolerance, $"logits {d.Logits}");
    }

    [Fact]
    public void TheModelOpenedFromItsFileMatchesUpstream()
    {
        MagentaDepthformerRun.Differences d =
            MagentaDepthformerRun.Run(_backend, _tiny, MagentaDepthformer.Open(_tiny.WeightsPath, _tiny.Config));
        Assert.True(d.TemporalOutput < Bf16Tolerance && d.Logits < Bf16Tolerance, $"output {d.TemporalOutput}, logits {d.Logits}");
    }

    [Fact]
    public void WindowedLogitsEqualTheSliceOfTheFullLogits()
    {
        MagentaDepthformerRun.Differences d = MagentaDepthformerRun.Run(_backend, _tiny, widen: true);
        Assert.True(d.Window < 1e-6f, $"window against full {d.Window}");
    }

    [Fact]
    public void StepReturnsThePickedCodesAndHandsTheWindowToThePicker()
    {
        MagentaDepthformerConfig c = _tiny.Config;
        using MagentaDepthformer model = _tiny.Model(widen: true);
        using MagentaDepthformerSession session = model.CreateSession();
        float worst = 0;
        for (int t = 0; t < _tiny.Steps; t++)
        {
            int[] forced = _tiny.Forced.AsSpan(t * c.Codebooks, c.Codebooks).ToArray();
            int[] frame = model.Step(_backend, session, _tiny.Frames.AsSpan(t * c.InputChannels, c.InputChannels), (q, logits) =>
            {
                Assert.Equal(new TensorShape(1, c.CodebookSize), logits.Shape);
                ReadOnlySpan<float> got = logits.AsReadOnlySpan<float>();
                int at = (((t * c.Codebooks) + q) * c.OutputVocab) + c.CodebookStart(q);
                for (int i = 0; i < c.CodebookSize; i++)
                {
                    float expected = MathF.Tanh(_tiny.DepthLogits[at + i] / c.LogitCap) * c.LogitCap;
                    worst = MathF.Max(worst, MathF.Abs(got[i] - expected));
                }
                return forced[q] - c.CodebookStart(q);
            });
            Assert.Equal(forced, frame);
            Assert.Equal(forced, session.PreviousFrame);
        }
        Assert.Equal(_tiny.Steps, session.Frames);
        Assert.True(worst < F32Tolerance, $"windowed logits {worst}");
    }

    [Fact]
    public void WithoutTheDistanceWeightingTheTemporalOutputMissesUpstream()
    {
        // Negative control: an alpha this close to 1 keeps every weight at 1, which is plain attention; the comparison above
        // must see the difference, or it does not test the weighting.
        MagentaDepthformerConfig c = _tiny.Config;
        using MagentaDepthformer model = _tiny.Model(widen: true);
        using MagentaDepthformerSession session = model.CreateSession();
        session.SetDistanceAlpha(0.9999999f);
        float worst = 0;
        int[] previous = Enumerable.Repeat(c.StartId, c.Codebooks).ToArray();
        for (int t = 0; t < _tiny.Steps; t++)
        {
            using Tensor encoded = model.Encode(_backend, session, _tiny.Frames.AsSpan(t * c.InputChannels, c.InputChannels));
            using Tensor input = model.EmbedFrame(previous);
            using Tensor temporal = model.TemporalStep(_backend, session, input, encoded);
            ReadOnlySpan<float> got = temporal.AsReadOnlySpan<float>();
            for (int i = 0; i < got.Length; i++)
                worst = MathF.Max(worst, MathF.Abs(got[i] - _tiny.TemporalOutputs[(t * c.Temporal.Width) + i]));
            previous = _tiny.Forced.AsSpan(t * c.Codebooks, c.Codebooks).ToArray();
        }
        Assert.True(worst > 1e-2f, $"unweighted temporal output differs by only {worst}");
    }

    [Fact]
    public void ADistanceAlphaThatDiffersChangesTheTemporalOutput()
    {
        MagentaDepthformerConfig c = _tiny.Config;
        using MagentaDepthformer model = _tiny.Model(widen: true);
        float[] Run(float? alpha)
        {
            using MagentaDepthformerSession session = model.CreateSession();
            if (alpha is float a) session.SetDistanceAlpha(a);
            float[] last = [];
            int[] previous = Enumerable.Repeat(c.StartId, c.Codebooks).ToArray();
            for (int t = 0; t < 3; t++)
            {
                using Tensor encoded = model.Encode(_backend, session, _tiny.Frames.AsSpan(t * c.InputChannels, c.InputChannels));
                using Tensor input = model.EmbedFrame(previous);
                using Tensor temporal = model.TemporalStep(_backend, session, input, encoded);
                last = temporal.AsReadOnlySpan<float>().ToArray();
                previous = _tiny.Forced.AsSpan(t * c.Codebooks, c.Codebooks).ToArray();
            }
            return last;
        }

        float[] standard = Run(null), same = Run(c.DistanceDropAlpha), faded = Run(0.3f);
        Assert.Equal(standard, same);
        Assert.True(standard.Zip(faded).Max(p => MathF.Abs(p.First - p.Second)) > 1e-3f);
    }
}
