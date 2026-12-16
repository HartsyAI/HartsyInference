using System.Globalization;
using System.Text;
using System.Text.Json;
using HartsyInference.Audio.Models.Haru;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Haru;

/// <summary>One free-sampling conversation of upstream Haru-4B (<c>tools/haru/free_reference.py</c>: its own sampler and generator, a real
/// question, a voice, a character card) replayed through the engine's language model with exactly upstream's input rows, frame by frame.
/// Compared per frame: the hidden row (the head's condition), the text logits, the F32 PAD/EOP logits and the probabilities of PAD and EOP the
/// sampler sees. Opt-in: <c>HARU_REAL_DIR</c> (the released checkpoint) and <c>HARU_FREE_REF_DIR</c> (a folder of one run:
/// <c>rows.safetensors</c>, <c>frames.json</c>, plus <c>card.txt</c> and <c>tokenizer.json</c> for the card ids).</summary>
[Trait("Category", "Integration")]
public sealed class HaruFreeRunTeacherForcedTests(ITestOutputHelper output)
{
    [Fact]
    public void LanguageModel_FollowsUpstreamFrameByFrame_OnItsOwnFreeRun()
    {
        string? weights = Environment.GetEnvironmentVariable("HARU_REAL_DIR");
        string? run = Environment.GetEnvironmentVariable("HARU_FREE_REF_DIR");
        if (string.IsNullOrEmpty(weights) || string.IsNullOrEmpty(run) || !File.Exists(Path.Combine(run, "rows.safetensors")))
        {
            Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", "HARU_REAL_DIR or HARU_FREE_REF_DIR is not set.");
            return;
        }
        using HaruReferenceModel model = new(Path.Combine(weights, "model.safetensors"), Path.Combine(weights, "config.json"), capacity: 512);
        using SafeTensorsLoader rows = new();
        rows.Load(Path.Combine(run, "rows.safetensors"));
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(run, "frames.json")));
        JsonElement frames = meta.RootElement.GetProperty("frames");
        int count = frames.GetArrayLength();
        int d = model.Config.LatentDim;
        int h = model.Config.Lm.HiddenSize;
        int vocab = model.Config.Lm.VocabSize;
        int pad = model.Config.PadTokenId;
        int eop = model.Config.EopTokenId;

        int[] promptTokens = HaruReferenceModel.ReadInts(rows.GetTensor("prompt.tokens"));
        float[] promptModel = HaruReferenceModel.Read(rows.GetTensor("prompt.model_latents"));
        float[] promptUser = HaruReferenceModel.Read(rows.GetTensor("prompt.user_latents"));
        int[] stepTokens = HaruReferenceModel.ReadInts(rows.GetTensor("steps.tokens"));
        float[] stepModel = HaruReferenceModel.Read(rows.GetTensor("steps.model_latents"));
        float[] stepUser = HaruReferenceModel.Read(rows.GetTensor("steps.user_latents"));
        float[] wantHidden = HaruReferenceModel.Read(rows.GetTensor("frames.hidden"));
        float[] wantLogits = HaruReferenceModel.Read(rows.GetTensor("frames.text_logits"));
        float[] wantStream = HaruReferenceModel.Read(rows.GetTensor("frames.stream_logits"));
        int[] sampled = HaruReferenceModel.ReadInts(rows.GetTensor("frames.tokens"));
        Assert.Equal(count, sampled.Length);
        Assert.Equal(count - 1, stepTokens.Length);

        // The card's ids, from this engine's tokenizer, against the ids upstream fed (exact).
        string cardFile = Path.Combine(run, "card.txt");
        if (File.Exists(cardFile))
        {
            using FileStream tokenizerJson = File.OpenRead(Path.Combine(weights, "tokenizer.json"));
            HaruTextCodec text = HaruTextCodec.From(HaruTokenizer.Load(tokenizerJson, model.Config));
            int[] cardIds = text.Encode($"<|im_start|>system\n{File.ReadAllText(cardFile).Trim()}<|im_end|>\n");
            Assert.True(promptTokens.AsSpan(0, cardIds.Length).SequenceEqual(cardIds), "the card's token ids differ from upstream's");
            Assert.True(promptTokens.AsSpan(cardIds.Length).ToArray().All(t => t == pad || t == eop), "after the card only PAD and EOP positions follow");
            output.WriteLine($"card ids: {cardIds.Length} equal; reference positions: {promptTokens.Length - cardIds.Length}, last is EOP: {promptTokens[^1] == eop}");
        }

        int cardLength = 0;
        while (cardLength < promptTokens.Length && IsZero(promptModel.AsSpan(cardLength * d, d)))
        {
            cardLength++;
        }
        bool[] modelMask = [.. Enumerable.Range(0, promptTokens.Length).Select(i => i >= cardLength)];
        bool[] userMask = new bool[promptTokens.Length];

        float[] gotHidden = new float[count * h];
        float[] gotLogits = new float[count * vocab];
        float[] gotStream = new float[count * 2];
        int[] streamTokens = [pad, eop];
        model.Lm.Reset();
        using (Tensor embeds = model.Lm.Embed(model.Backend, promptTokens, promptModel, modelMask, promptUser, userMask))
        using (Tensor states = model.Lm.Forward(model.Backend, embeds, promptTokens.Length))
        {
            Capture(model, states, promptTokens.Length, 0, h, vocab, gotHidden, gotLogits, gotStream, streamTokens);
        }
        for (int k = 1; k < count; k++)
        {
            using Tensor embeds = model.Lm.Embed(model.Backend, stepTokens.AsSpan(k - 1, 1), stepModel.AsSpan((k - 1) * d, d), [], stepUser.AsSpan((k - 1) * d, d), []);
            using Tensor states = model.Lm.Forward(model.Backend, embeds, 1);
            Capture(model, states, 1, k, h, vocab, gotHidden, gotLogits, gotStream, streamTokens);
        }

        StringBuilder table = new("frame token   pPad up/ours    pEop up/ours   hidden  logits  stream  dBFS  speaks\n");
        float worstHidden = 0;
        float worstLogits = 0;
        float worstStream = 0;
        float worstP = 0;
        for (int k = 0; k < count; k++)
        {
            float hidden = HaruReferenceModel.RelativeError(gotHidden.AsSpan(k * h, h), wantHidden.AsSpan(k * h, h));
            float logits = HaruReferenceModel.RelativeError(gotLogits.AsSpan(k * vocab, vocab), wantLogits.AsSpan(k * vocab, vocab));
            float stream = HaruReferenceModel.RelativeError(gotStream.AsSpan(k * 2, 2), wantStream.AsSpan(k * 2, 2));
            (float ourPad, float ourEop) = Probabilities(gotLogits.AsSpan(k * vocab, vocab), gotStream.AsSpan(k * 2, 2), pad, eop);
            JsonElement f = frames[k];
            float upPad = f.GetProperty("pPad").GetSingle();
            float upEop = f.GetProperty("pEop").GetSingle();
            worstHidden = MathF.Max(worstHidden, hidden);
            worstLogits = MathF.Max(worstLogits, logits);
            worstStream = MathF.Max(worstStream, stream);
            worstP = MathF.Max(worstP, MathF.Max(MathF.Abs(ourPad - upPad), MathF.Abs(ourEop - upEop)));
            int token = f.GetProperty("token").GetInt32();
            table.Append(CultureInfo.InvariantCulture,
                $"{k,5} {token,6} {upPad,7:F4}/{ourPad,7:F4} {upEop,7:F4}/{ourEop,7:F4} {hidden,7:E1} {logits,7:E1} {stream,7:E1} {f.GetProperty("audioDbfs").GetSingle(),5:F1}  {(token == pad || token == eop ? "" : "TEXT")}\n");
        }
        output.WriteLine(table.ToString());
        output.WriteLine($"worst over {count} frames: hidden {worstHidden:E2}, text logits {worstLogits:E2}, PAD/EOP logits {worstStream:E2}, |dp(PAD or EOP)| {worstP:E2}");
        Assert.True(worstHidden < 2e-3f, $"hidden rows differ from upstream: {worstHidden:E2}");
        Assert.True(worstLogits < 2e-3f, $"text logits differ from upstream: {worstLogits:E2}");
        Assert.True(worstP < 5e-3f, $"p(PAD)/p(EOP) differ from upstream by {worstP:E2}");
    }

    private static bool IsZero(ReadOnlySpan<float> row)
    {
        foreach (float v in row)
        {
            if (v != 0f)
            {
                return false;
            }
        }
        return true;
    }

    private static void Capture(HaruReferenceModel model, Tensor states, int rows, int frame, int h, int vocab, float[] hidden, float[] logits, float[] stream, int[] streamTokens)
    {
        HaruReferenceModel.Read(states).AsSpan((rows - 1) * h, h).CopyTo(hidden.AsSpan(frame * h, h));
        using Tensor row = model.Lm.Logits(model.Backend, states, rows);
        HaruReferenceModel.Read(row).AsSpan(0, vocab).CopyTo(logits.AsSpan(frame * vocab, vocab));
        model.Lm.StreamLogits(states, rows - 1, streamTokens, stream.AsSpan(frame * 2, 2));
    }

    /// <summary>The probabilities PAD and EOP get at temperature 1 from the text logits with the F32 stream logits put in, as upstream's
    /// sampler sees them before DRY and top-k.</summary>
    private static (float Pad, float Eop) Probabilities(ReadOnlySpan<float> text, ReadOnlySpan<float> stream, int pad, int eop)
    {
        float max = float.NegativeInfinity;
        for (int i = 0; i < text.Length; i++)
        {
            float v = i == pad ? stream[0] : i == eop ? stream[1] : text[i];
            max = MathF.Max(max, v);
        }
        double sum = 0;
        for (int i = 0; i < text.Length; i++)
        {
            float v = i == pad ? stream[0] : i == eop ? stream[1] : text[i];
            sum += Math.Exp(v - max);
        }
        return ((float)(Math.Exp(stream[0] - max) / sum), (float)(Math.Exp(stream[1] - max) / sum));
    }
}
