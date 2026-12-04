using System.Text.Json;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The phase 1 Qwen4 CPU reference must match transformers (c7dbc44, F32) on a tiny randomized checkpoint: every
/// residual stream and the logits. Fixture: <c>tests/python-reference/qwen4/dump_tiny.py</c>, run in the Docker reference image.</summary>
public sealed class Qwen4ReferenceParityTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny");

    // Stated before the run: F32 on both sides; a full-model tolerance of 1e-3 absolute on logits and streams.
    private const float Tolerance = 1e-3f;

    [Fact]
    public void Logits_MatchTransformers()
    {
        (int[] ids, Qwen4ReferenceModel model, float[] wantLogits, int vocab) = Load();
        float[] got = model.Logits(ids);
        Assert.Equal(ids.Length * vocab, got.Length);
        AssertClose("logits", wantLogits, got);
    }

    [Fact]
    public void ResidualStreams_MatchTransformers_EveryLayer()
    {
        (int[] ids, Qwen4ReferenceModel model, _, _) = Load();
        int layers = ReadMeta().GetProperty("num_layers").GetInt32();
        float[][] streams = model.Streams(ids);
        Assert.Equal(layers, streams.Length);
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(Dir, "expected.safetensors"));
        for (int i = 0; i < layers; i++)
        {
            float[] want = expected.ReadF32($"layer_{i}", out _);
            AssertClose($"layer_{i}", want, streams[i]);
        }
    }

    /// <summary>Formula control: flipping the Gated DeltaNet output gate from sigmoid to SiLU must move the logits past the
    /// tolerance. A parity check that does not see this formula would pass here, so this shows the gate is exercised.</summary>
    [Fact]
    public void NegativeControl_OutputGateFormulaIsExercised()
    {
        (int[] ids, _, float[] wantLogits, _) = Load();
        Qwen4ReferenceModel flipped = Qwen4ReferenceModel.Load(Path.Combine(Dir, "model"), c => c with { OutputGateSilu = true });
        float[] got = flipped.Logits(ids);
        Exception? failure = Record.Exception(() => AssertClose("flipped gate", wantLogits, got));
        Assert.NotNull(failure);
    }

    /// <summary>Negative control: the comparison must have power. A different prompt must move the logits far more than the
    /// tolerance, and the metric must flag a corrupted reference.</summary>
    [Fact]
    public void NegativeControl_ComparisonDetectsDifferentInput()
    {
        (int[] ids, Qwen4ReferenceModel model, float[] wantLogits, _) = Load();
        int[] other = (int[])ids.Clone();
        other[^1] = (other[^1] + 17) % 250;
        float[] a = model.Logits(ids), b = model.Logits(other);
        float moved = 0;
        for (int i = 0; i < a.Length; i++) moved = MathF.Max(moved, MathF.Abs(a[i] - b[i]));
        Assert.True(moved > 10 * Tolerance, $"a changed prompt moved the logits only {moved}; the tolerance cannot detect real differences");

        float[] corrupted = (float[])wantLogits.Clone();
        corrupted[corrupted.Length / 2] += 0.05f;
        float[] got = model.Logits(ids);
        Exception? failure = Record.Exception(() => AssertClose("corrupted", corrupted, got));
        Assert.IsType<Xunit.Sdk.TrueException>(failure);
    }

    private static JsonElement ReadMeta()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "meta.json")));
        return doc.RootElement.Clone();
    }

    private static (int[] ids, Qwen4ReferenceModel model, float[] logits, int vocab) Load()
    {
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "meta.json")));
        int[] ids = meta.RootElement.GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int vocab = meta.RootElement.GetProperty("vocab_size").GetInt32();
        Qwen4ReferenceModel model = Qwen4ReferenceModel.Load(Path.Combine(Dir, "model"));
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(Dir, "expected.safetensors"));
        float[] logits = expected.ReadF32("logits", out _);
        return (ids, model, logits, vocab);
    }

    private static void AssertClose(string what, float[] want, float[] got)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        int at = -1;
        for (int i = 0; i < got.Length; i++)
        {
            float diff = MathF.Abs(want[i] - got[i]);
            if (diff > worst) { worst = diff; at = i; }
        }
        Assert.True(worst <= Tolerance, $"{what}: max |Δ| = {worst} at {at} (want {(at >= 0 ? want[at] : 0)}, got {(at >= 0 ? got[at] : 0)})");
    }
}
