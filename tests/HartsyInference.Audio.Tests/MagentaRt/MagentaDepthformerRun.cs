using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>Runs the tiny depthformer teacher-forced on a backend, stage by stage, against upstream's run; shared by the CPU and
/// GPU tests.</summary>
internal static class MagentaDepthformerRun
{
    /// <summary>The largest absolute differences of one run.</summary>
    /// <param name="TemporalInput">Temporal decoder input against upstream.</param>
    /// <param name="TemporalOutput">Temporal decoder output against upstream.</param>
    /// <param name="Logits">Capped full logits of every depth step against upstream's, capped.</param>
    /// <param name="Window">Each codebook's windowed logits against the same codebook's slice of the full logits.</param>
    /// <param name="Values">Every value compared, per stage, for the run's own record: output, full logits, and each
    /// codebook's windowed logits (the ones the sampler reads), <c>CodebookSize</c> per depth step.</param>
    internal readonly record struct Differences(float TemporalInput, float TemporalOutput, float Logits, float Window,
        (float[] TemporalOutput, float[] Logits, float[] WindowLogits) Values);

    public static Differences Run(IBackend backend, MagentaTinyDepthformer tiny, bool widen) =>
        Run(backend, tiny, tiny.Model(widen));

    /// <summary>Runs <paramref name="model"/>, which this disposes, over the tiny run's frames.</summary>
    public static Differences Run(IBackend backend, MagentaTinyDepthformer tiny, MagentaDepthformer model)
    {
        MagentaDepthformerConfig c = tiny.Config;
        using MagentaDepthformer owned = model;
        backend.PreloadWeights(model.EnumerateWeights().ToList());
        using MagentaDepthformerSession session = model.CreateSession();
        float inputDiff = 0, outputDiff = 0, logitDiff = 0, windowDiff = 0;
        int width = c.Temporal.Width, vocab = c.OutputVocab;
        float[] outputs = new float[tiny.Steps * width];
        float[] logits = new float[tiny.Steps * c.Codebooks * vocab];
        float[] windows = new float[tiny.Steps * c.Codebooks * c.CodebookSize];
        int[] previous = Enumerable.Repeat(c.StartId, c.Codebooks).ToArray();
        for (int t = 0; t < tiny.Steps; t++)
        {
            using Tensor encoded = model.Encode(backend, session, tiny.Frames.AsSpan(t * c.InputChannels, c.InputChannels));
            using Tensor input = model.EmbedFrame(previous);
            inputDiff = MathF.Max(inputDiff, MaxDiff(input, tiny.TemporalInputs.AsSpan(t * width, width), null));
            using Tensor temporal = model.TemporalStep(backend, session, input, encoded);
            outputDiff = MathF.Max(outputDiff, MaxDiff(temporal, tiny.TemporalOutputs.AsSpan(t * width, width), null));
            temporal.AsReadOnlySpan<float>().CopyTo(outputs.AsSpan(t * width));
            model.BeginDepth(session);
            Tensor depthInput = temporal;
            for (int q = 0; q < c.Codebooks; q++)
            {
                using (Tensor hidden = model.DepthStep(backend, session, depthInput))
                using (Tensor full = model.Logits(backend, hidden, null))
                using (Tensor window = model.Logits(backend, hidden, q))
                {
                    int at = ((t * c.Codebooks) + q) * vocab;
                    logitDiff = MathF.Max(logitDiff, MaxDiff(full, tiny.DepthLogits.AsSpan(at, vocab), c.LogitCap));
                    windowDiff = MathF.Max(windowDiff, MaxDiff(window,
                        full.AsReadOnlySpan<float>().Slice(c.CodebookStart(q), c.CodebookSize), null));
                    full.AsReadOnlySpan<float>().CopyTo(logits.AsSpan(at));
                    window.AsReadOnlySpan<float>().CopyTo(windows.AsSpan(((t * c.Codebooks) + q) * c.CodebookSize));
                }
                if (!ReferenceEquals(depthInput, temporal)) depthInput.Dispose();
                if (q + 1 < c.Codebooks) depthInput = model.EmbedId(tiny.Forced[(t * c.Codebooks) + q]);
            }
            previous = tiny.Forced.AsSpan(t * c.Codebooks, c.Codebooks).ToArray();
        }
        return new Differences(inputDiff, outputDiff, logitDiff, windowDiff, (outputs, logits, windows));
    }

    /// <summary>Largest |a − b|, with <paramref name="cap"/> applied to <paramref name="expected"/> first when given.</summary>
    private static float MaxDiff(Tensor actual, ReadOnlySpan<float> expected, float? cap)
    {
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>();
        if (a.Length != expected.Length) throw new InvalidOperationException($"{a.Length} values against {expected.Length}.");
        float worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float e = cap is float k ? MathF.Tanh(expected[i] / k) * k : expected[i];
            worst = MathF.Max(worst, MathF.Abs(a[i] - e));
        }
        return worst;
    }
}
