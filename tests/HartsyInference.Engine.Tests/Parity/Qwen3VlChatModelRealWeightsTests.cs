using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Parity;

/// <summary>A real Qwen3-VL dense checkpoint, greedy, CPU F32, against transformers' <c>generate</c> on the same weights, image and video
/// (<c>tests/python-reference/dump_qwen3_vl_real_greedy.py</c>). Set <c>HARTSY_QWEN3VL_META</c> (config, tokenizer and processor files),
/// <c>HARTSY_QWEN3VL_WEIGHTS</c> (shards or one safetensors file) and <c>HARTSY_QWEN3VL_REFERENCE</c> (the dump).</summary>
public sealed unsafe class Qwen3VlChatModelRealWeightsTests
{
    private const string Question = "Describe the picture in one sentence, then say what moves in the video.";
    private const int Capture = 24;

    [RealWeightsFact]
    [Trait("Category", "Integration")]
    public void GreedyTokens_MatchTransformers()
    {
        using SafeTensorsLoader expected = new();
        expected.Load(Environment.GetEnvironmentVariable("HARTSY_QWEN3VL_REFERENCE")!);
        using CpuBackend backend = new();
        using Qwen3VlChatModel model = Qwen3VlChatModel.Open(Environment.GetEnvironmentVariable("HARTSY_QWEN3VL_META")!, backend,
            Environment.GetEnvironmentVariable("HARTSY_QWEN3VL_WEIGHTS"));

        using Qwen3VlEncodedVision image = model.EncodeImage(expected.GetTensor("image_rgb"));
        Tensor video = expected.GetTensor("video_rgb");
        int frames = (int)video.Shape[0], h = (int)video.Shape[2], w = (int)video.Shape[3];
        Tensor[] frameViews = [.. Enumerable.Range(0, frames).Select(i =>
            new Tensor((float*)video.DataPointer + (long)i * 3 * h * w, new TensorShape(3, h, w), DType.F32, video.Device))];
        using Qwen3VlEncodedVision clip = model.EncodeVideo(frameViews);

        // The engine's own prompt text and tokenizer must give transformers' processor ids.
        double[] timestamps = Qwen3VlPrompt.Timestamps([.. Enumerable.Range(0, frames)], 2.0, model.VisionConfig.TemporalPatchSize);
        string prompt = Qwen3VlPrompt.UserTurn(Qwen3VlPrompt.Image(image.TokensPerBlock) + Qwen3VlPrompt.Video(clip.TokensPerBlock, timestamps) + Question);
        int[] ids = model.Tokenizer!.Encode(prompt, addSpecial: true);
        Assert.Equal(Ints(expected, "input_ids"), ids);

        int[] want = Ints(expected, "generated");
        float[] stepLogits = Floats(expected, "step_logits");
        int vocab = model.Decoder.Config.Text.VocabSize;
        using Qwen3VlDecodeSession session = model.OpenSession(new Qwen3VlSessionOptions(InitialCapacity: ids.Length + want.Length + 1,
            CaptureHiddenState: Capture));
        float[] logits = session.ForwardLogits(ids, [.. image.Blocks, .. clip.Blocks]);
        Report($"hidden_states[{Capture}] (prompt rows)", Floats(expected, $"hidden_{Capture}"), session.CapturedHiddenStates(0, ids.Length), 1e-3);
        List<int> got = [];
        double worst = 0;
        for (int step = 0; step < want.Length; step++)
        {
            worst = Math.Max(worst, Report($"step {step} logits", stepLogits.AsSpan(step * vocab, vocab).ToArray(), logits, 1e-3));
            int token = ArgMax(logits);
            got.Add(token);
            if (step < want.Length - 1) logits = session.ForwardLogits([token], []);
        }
        Console.WriteLine($"[Qwen3VlRealWeights] reply: {model.Tokenizer.Decode(got)} | worst step relRMS {worst:E3}");
        Assert.Equal(want, got);
    }

    private static double Report(string what, float[] expected, float[] actual, double bound)
    {
        Assert.Equal(expected.Length, actual.Length);
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = expected[i] - (double)actual[i];
            num += d * d;
            den += (double)expected[i] * expected[i];
        }
        double rel = Math.Sqrt(num / Math.Max(den, 1e-30));
        Console.WriteLine($"[Qwen3VlRealWeights] {what}: relRMS {rel:E3} (bound {bound:E0})");
        Assert.True(rel < bound, $"{what}: relRMS {rel:E3} over {bound:E0}");
        return rel;
    }

    private static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    private static int[] Ints(SafeTensorsLoader loader, string name)
    {
        Tensor t = loader.GetTensor(name);
        return new ReadOnlySpan<int>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private static float[] Floats(SafeTensorsLoader loader, string name)
    {
        Tensor t = loader.GetTensor(name);
        return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    /// <summary>Skipped (never passed) unless the three variables name an existing folder, weights and reference dump.</summary>
    private sealed class RealWeightsFactAttribute : FactAttribute
    {
        public RealWeightsFactAttribute()
        {
            string? meta = Environment.GetEnvironmentVariable("HARTSY_QWEN3VL_META");
            string? weights = Environment.GetEnvironmentVariable("HARTSY_QWEN3VL_WEIGHTS");
            string? reference = Environment.GetEnvironmentVariable("HARTSY_QWEN3VL_REFERENCE");
            if (string.IsNullOrWhiteSpace(meta) || !Directory.Exists(meta) || string.IsNullOrWhiteSpace(weights)
                || !(File.Exists(weights) || Directory.Exists(weights)) || string.IsNullOrWhiteSpace(reference) || !File.Exists(reference))
                Skip = "SKIPPED: HARTSY_QWEN3VL_META, HARTSY_QWEN3VL_WEIGHTS or HARTSY_QWEN3VL_REFERENCE is unset or missing; the real-weight check did not run.";
        }
    }
}
