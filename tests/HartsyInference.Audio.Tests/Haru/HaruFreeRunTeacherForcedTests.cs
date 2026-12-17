using System.Globalization;
using System.Text;
using System.Text.Json;
using HartsyInference.Audio.Models.Haru;
using HartsyInference.Core.Backends;
using HartsyInference.Engine;
using HartsyInference.ModelAssets.Checkpoints;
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
        Replay(model.Lm, model.Backend, model.Config, run, weights, output);
    }

    /// <summary>The same replay through the quantized route a product run takes: <c>HARU_PRECISION</c> (q8, q6, q5, q4) on <c>HARU_BACKEND</c>
    /// (cuda), the weights made resident as the pipeline does. p(PAD) is what decides speaking or waiting, so it is printed per frame next to
    /// upstream's.</summary>
    [Fact]
    public void QuantizedLanguageModel_FollowsUpstreamFrameByFrame_OnItsOwnFreeRun()
    {
        string? weights = Environment.GetEnvironmentVariable("HARU_REAL_DIR");
        string? run = Environment.GetEnvironmentVariable("HARU_FREE_REF_DIR");
        string? precisionName = Environment.GetEnvironmentVariable("HARU_PRECISION");
        if (string.IsNullOrEmpty(weights) || string.IsNullOrEmpty(run) || string.IsNullOrEmpty(precisionName) || !File.Exists(Path.Combine(run, "rows.safetensors")))
        {
            Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", "HARU_REAL_DIR, HARU_FREE_REF_DIR or HARU_PRECISION is not set.");
            return;
        }
        Assert.True(HaruWeights.TryParsePrecision(precisionName, out HaruPrecision precision), $"unknown precision {precisionName}");
        string cacheDir = Environment.GetEnvironmentVariable("HARU_CACHE_DIR") ?? Path.GetTempPath();
        using IBackend backend = BackendFactory.Create(Environment.GetEnvironmentVariable("HARU_BACKEND") ?? "cuda");
        HaruConfig config = HaruConfig.FromJson(File.ReadAllText(Path.Combine(weights, "config.json")));
        HaruTextCodec text;
        using (FileStream json = File.OpenRead(Path.Combine(weights, "tokenizer.json")))
        {
            text = HaruTextCodec.From(HaruTokenizer.Load(json, config));
        }
        HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles([Path.Combine(weights, "model.safetensors")]);
        (IReadOnlyDictionary<string, Tensor> loaded, IDisposable owner) = HaruWeights.Load(checkpoint, precision, Path.Combine(cacheDir, $"haru-test-{precision}.gguf"));
        using HaruPipeline pipeline = HaruPipeline.Build(backend, config, text, loaded, owner, capacity: 512);
        // Q8 rounds the weights: hidden rows and logits move by a few percent, and the first row (after the whole prompt) most. What must hold
        // is that p(PAD) and p(EOP) stay close, since they decide speaking or waiting.
        Replay(pipeline.LanguageModel, backend, config, run, weights, output, hiddenTolerance: 0.5f, probabilityTolerance: 0.15f);
    }

    /// <summary>The replay of one upstream run through <paramref name="lm"/> on <paramref name="backend"/>: per frame the hidden row, the text
    /// logits, the F32 PAD/EOP logits and p(PAD), p(EOP) of both sides. <c>HARU_FREE_FRAMES</c> limits the frames.</summary>
    internal static void Replay(HaruLm lm, IBackend backend, HaruConfig config, string run, string weights, ITestOutputHelper output, float hiddenTolerance = 2e-3f, float probabilityTolerance = 5e-3f)
    {
        using SafeTensorsLoader rows = new();
        rows.Load(Path.Combine(run, "rows.safetensors"));
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(run, "frames.json")));
        JsonElement frames = meta.RootElement.GetProperty("frames");
        int count = Math.Min(frames.GetArrayLength(), int.TryParse(Environment.GetEnvironmentVariable("HARU_FREE_FRAMES"), out int limit) ? limit : int.MaxValue);
        int d = config.LatentDim;
        int h = config.Lm.HiddenSize;
        int vocab = config.Lm.VocabSize;
        int pad = config.PadTokenId;
        int eop = config.EopTokenId;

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
        Assert.True(sampled.Length >= count && stepTokens.Length >= count - 1);

        // The card's ids, from this engine's tokenizer, against the ids upstream fed (exact).
        string cardFile = Path.Combine(run, "card.txt");
        if (File.Exists(cardFile))
        {
            using FileStream tokenizerJson = File.OpenRead(Path.Combine(weights, "tokenizer.json"));
            HaruTextCodec text = HaruTextCodec.From(HaruTokenizer.Load(tokenizerJson, config));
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
        (float Token, float Model, float User)[] inputRms = new (float, float, float)[count];
        lm.Reset();
        using (Tensor embeds = lm.Embed(backend, promptTokens, promptModel, modelMask, promptUser, userMask))
        using (Tensor states = lm.Forward(backend, embeds, promptTokens.Length))
        {
            Capture(lm, backend, states, promptTokens.Length, 0, h, vocab, gotHidden, gotLogits, gotStream, streamTokens);
        }
        for (int k = 1; k < count; k++)
        {
            using Tensor embeds = lm.Embed(backend, stepTokens.AsSpan(k - 1, 1), stepModel.AsSpan((k - 1) * d, d), [], stepUser.AsSpan((k - 1) * d, d), []);
            inputRms[k] = (lm.LastInputRms.Token, lm.LastInputRms.ModelStream, lm.LastInputRms.UserStream);
            using Tensor states = lm.Forward(backend, embeds, 1);
            Capture(lm, backend, states, 1, k, h, vocab, gotHidden, gotLogits, gotStream, streamTokens);
        }

        StringBuilder table = new("frame token   pPad up/ours    pEop up/ours   hidden  logits  stream  dBFS  input RMS token/model/user (upstream rows)\n");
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
            // Both sides from the raw dumped logits and the F32 stream logits: upstream's recorded pPad/pEop were taken after DRY, the EOP bias
            // and the ban, which move with the history and say nothing about the model.
            (float upPad, float upEop) = Probabilities(wantLogits.AsSpan(k * vocab, vocab), wantStream.AsSpan(k * 2, 2), pad, eop);
            worstHidden = MathF.Max(worstHidden, hidden);
            worstLogits = MathF.Max(worstLogits, logits);
            worstStream = MathF.Max(worstStream, stream);
            worstP = MathF.Max(worstP, MathF.Max(MathF.Abs(ourPad - upPad), MathF.Abs(ourEop - upEop)));
            int token = f.GetProperty("token").GetInt32();
            table.Append(CultureInfo.InvariantCulture,
                $"{k,5} {token,6} {upPad,7:F4}/{ourPad,7:F4} {upEop,7:F4}/{ourEop,7:F4} {hidden,7:E1} {logits,7:E1} {stream,7:E1} {f.GetProperty("audioDbfs").GetSingle(),5:F1}  {inputRms[k].Token,6:F3} {inputRms[k].Model,6:F3} {inputRms[k].User,6:F3}{(token == pad || token == eop ? "" : "  TEXT")}\n");
        }
        output.WriteLine(table.ToString());
        output.WriteLine($"worst over {count} frames: hidden {worstHidden:E2}, text logits {worstLogits:E2}, PAD/EOP logits {worstStream:E2}, |dp(PAD or EOP)| {worstP:E2}");
        Assert.True(worstHidden < hiddenTolerance, $"hidden rows differ from upstream: {worstHidden:E2}");
        Assert.True(worstLogits < hiddenTolerance, $"text logits differ from upstream: {worstLogits:E2}");
        Assert.True(worstP < probabilityTolerance, $"p(PAD)/p(EOP) differ from upstream by {worstP:E2}");
    }

    /// <summary>What the session builds, against what upstream built for the same card, voice and user audio: the prompt's ids and masks (exact),
    /// the reference span's latent means, the encoded-silence latent and the room tone of an opening turn, and the user latent means of every
    /// frame from the same wav. Upstream draws codec noise from a generator that cannot be reproduced, so the comparison is on the means before
    /// the noise: this side builds with zero noise. A shifted frame or a wrong order shows as a large error at the right index and a small one
    /// at a neighbour.</summary>
    [Fact]
    public void SessionInputRows_MatchUpstream_OnItsOwnFreeRun()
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
        Assert.True(rows.Descriptors.ContainsKey("prompt.reference_means"), "rows.safetensors has no means: the extra dumps of the reference run failed.");
        using FileStream tokenizerJson = File.OpenRead(Path.Combine(weights, "tokenizer.json"));
        HaruTextCodec text = HaruTextCodec.From(HaruTokenizer.Load(tokenizerJson, model.Config));
        string card = File.ReadAllText(Path.Combine(run, "card.txt")).Trim();
        int d = model.Config.LatentDim;
        float[] user = HaruReferenceModel.Read(rows.GetTensor("in.user"));
        float[] voice = HaruReferenceModel.Read(rows.GetTensor("in.voice"));
        ZeroNoise zero = new();

        // The main prompt: card, then the reference span, no opening turn.
        model.Codec.Reset();
        HaruPrompt prompt = HaruPrompt.Build(model.Config, text, model.Codec, zero, card, voice, speakFirst: false);
        int[] wantTokens = HaruReferenceModel.ReadInts(rows.GetTensor("prompt.tokens"));
        Assert.Equal(wantTokens, prompt.Tokens);
        Assert.Equal(HaruReferenceModel.ReadInts(rows.GetTensor("prompt.model_mask")).Select(static m => m != 0), prompt.ModelMask);
        Assert.Equal(HaruReferenceModel.ReadInts(rows.GetTensor("prompt.user_mask")).Select(static m => m != 0), prompt.UserMask);
        float[] referenceMeans = HaruReferenceModel.Read(rows.GetTensor("prompt.reference_means"));
        int cardLength = prompt.ModelMask.TakeWhile(static m => !m).Count();
        float referenceError = HaruReferenceModel.RelativeError(prompt.ModelLatents.AsSpan(cardLength * d), referenceMeans);
        Assert.True(prompt.ModelLatents.AsSpan(0, cardLength * d).ToArray().All(static v => v == 0f), "the card positions carry model audio");
        Assert.True(prompt.UserLatents.All(static v => v == 0f), "the prompt carries user audio");
        output.WriteLine($"prompt: {wantTokens.Length} positions ({cardLength} card, {wantTokens.Length - cardLength} reference), ids and masks equal; reference latent means rel {referenceError:E2}");
        Assert.True(referenceError < 1e-3f, $"reference latent means differ: {referenceError:E2}");

        // The user frames, streamed in order as the session does after Start.
        float[] upstreamMeans = HaruReferenceModel.Read(rows.GetTensor("steps.user_means"));
        int steps = upstreamMeans.Length / d;
        float[][] ours = new float[steps][];
        for (int i = 0; i < steps; i++)
        {
            ours[i] = model.Codec.EncodeFrame(user.AsSpan(i * model.Config.FrameSamples, model.Config.FrameSamples));
        }
        float worst = 0;
        float smallestAtNeighbour = float.MaxValue;
        StringBuilder table = new("user frame: rel error of the latent mean at the same index / one frame earlier / one frame later\n");
        for (int i = 0; i < steps; i++)
        {
            float same = HaruReferenceModel.RelativeError(ours[i], upstreamMeans.AsSpan(i * d, d));
            float earlier = i > 0 ? HaruReferenceModel.RelativeError(ours[i], upstreamMeans.AsSpan((i - 1) * d, d)) : float.NaN;
            float later = i + 1 < steps ? HaruReferenceModel.RelativeError(ours[i], upstreamMeans.AsSpan((i + 1) * d, d)) : float.NaN;
            worst = MathF.Max(worst, same);
            if (!float.IsNaN(earlier) && !float.IsNaN(later))
            {
                smallestAtNeighbour = MathF.Min(smallestAtNeighbour, MathF.Min(earlier, later));
            }
            table.Append(CultureInfo.InvariantCulture, $"{i,3}: {same,8:E1} {earlier,8:E1} {later,8:E1}\n");
        }
        output.WriteLine(table.ToString());
        output.WriteLine($"user latent means over {steps} frames: worst at the same index {worst:E2}; smallest error at a neighbouring index {smallestAtNeighbour:E2}");
        Assert.True(worst < 1e-3f, $"user latent means differ from upstream: {worst:E2}");

        // The opening turn of a model that speaks first: ids and masks, the silence latent, and the room tone is the reference frame upstream's is.
        model.Codec.Reset();
        HaruPrompt opening = HaruPrompt.Build(model.Config, text, model.Codec, zero, card, voice, speakFirst: true);
        Assert.Equal(HaruReferenceModel.ReadInts(rows.GetTensor("speakfirst.tokens")), opening.Tokens);
        Assert.Equal(HaruReferenceModel.ReadInts(rows.GetTensor("speakfirst.model_mask")).Select(static m => m != 0), opening.ModelMask);
        Assert.Equal(HaruReferenceModel.ReadInts(rows.GetTensor("speakfirst.user_mask")).Select(static m => m != 0), opening.UserMask);
        float[] silence = HaruReferenceModel.Read(rows.GetTensor("silence_latent"));
        float silenceError = HaruReferenceModel.RelativeError(model.Codec.SilenceLatent(), silence);
        float[] upstreamOpeningModel = HaruReferenceModel.Read(rows.GetTensor("speakfirst.model_latents"));
        float[] upstreamOpeningUser = HaruReferenceModel.Read(rows.GetTensor("speakfirst.user_latents"));
        int n = opening.Tokens.Length;
        float gridSilence = HaruReferenceModel.RelativeError(opening.UserLatents.AsSpan((n - 1) * d, d), upstreamOpeningUser.AsSpan((n - 1) * d, d));
        // Upstream's room tone is a noisy draw around one reference mean; the nearest mean is the frame it took, and must be this side's.
        int ourFrame = Nearest(referenceMeans, opening.ModelLatents.AsSpan((n - 1) * d, d).ToArray(), d);
        int theirFrame = Nearest(referenceMeans, upstreamOpeningModel.AsSpan((n - 1) * d, d).ToArray(), d);
        output.WriteLine($"opening turn: ids and masks equal; silence latent rel {silenceError:E2}, user grid rows rel {gridSilence:E2}; room tone from reference frame {ourFrame} here, {theirFrame} upstream");
        Assert.True(silenceError < 1e-3f, $"silence latent differs: {silenceError:E2}");
        Assert.True(gridSilence < 1e-3f, $"the grid's user latent differs: {gridSilence:E2}");
        Assert.Equal(theirFrame, ourFrame);
    }

    private static int Nearest(float[] means, float[] row, int d)
    {
        int best = 0;
        double lowest = double.MaxValue;
        for (int i = 0; i < means.Length / d; i++)
        {
            double sum = 0;
            for (int j = 0; j < d; j++)
            {
                double diff = means[i * d + j] - row[j];
                sum += diff * diff;
            }
            if (sum < lowest)
            {
                lowest = sum;
                best = i;
            }
        }
        return best;
    }

    private sealed class ZeroNoise : IHaruNoise
    {
        public void FillGaussian(Span<float> destination) => destination.Clear();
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

    private static void Capture(HaruLm lm, IBackend backend, Tensor states, int rows, int frame, int h, int vocab, float[] hidden, float[] logits, float[] stream, int[] streamTokens)
    {
        HaruReferenceModel.Read(states).AsSpan((rows - 1) * h, h).CopyTo(hidden.AsSpan(frame * h, h));
        using Tensor row = lm.Logits(backend, states, rows);
        HaruReferenceModel.Read(row).AsSpan(0, vocab).CopyTo(logits.AsSpan(frame * vocab, vocab));
        lm.StreamLogits(states, rows - 1, streamTokens, stream.AsSpan(frame * 2, 2));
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
