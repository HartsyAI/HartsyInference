using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Models.DeepseekOcr;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Vision.DeepseekOcr;

namespace HartsyInference.Engine.Services;

/// <summary>A DeepSeek-OCR-family checkpoint (Unlimited-SVG) loaded for the text service: the DeepEncoder tower and the decoder on the slot's backend, the
/// tokenizer, and the one prompt the model answers.</summary>
internal sealed class DeepseekOcrRuntime : IDisposable
{
    /// <summary>The prompt the model is trained on: the image, then the task word.</summary>
    internal const string Prompt = DeepseekOcrPrompt.ImageLiteral + " SVG:";

    /// <summary>The square side the page is padded to. The model card reads every image at this size, with no tiling.</summary>
    internal const int ImageSize = 2048;

    private readonly IBackend _backend;
    private readonly CheckpointSource _towerSource;
    private int _disposed;
    private bool _decoderResident;

    private DeepseekOcrRuntime(DeepseekOcrDecoder decoder, DeepEncoder tower, CheckpointSource towerSource, ILlmTokenizer tokenizer, int imageTokenId, IBackend backend)
    {
        Decoder = decoder;
        Tower = tower;
        _towerSource = towerSource;
        Tokenizer = tokenizer;
        ImageTokenId = imageTokenId;
        _backend = backend;
    }

    public DeepseekOcrDecoder Decoder { get; }

    public DeepEncoder Tower { get; }

    public ILlmTokenizer Tokenizer { get; }

    /// <summary>The id of the <c>&lt;image&gt;</c> placeholder.</summary>
    public int ImageTokenId { get; }

    /// <summary>True when <paramref name="folder"/> holds a DeepSeek-OCR-family <c>config.json</c>, whatever head it lists.</summary>
    internal static bool Recognizes(string folder) => ConfigIs(folder, DeepseekOcrConfig.Matches);

    /// <summary>True when <paramref name="folder"/> holds the Unlimited-SVG head (<c>UnlimitedSVGForCausalLM</c>). The runtime serves only that one: a
    /// plain DeepSeek-OCR checkpoint is another task, and the SVG prompt would give it a wrong answer without a word.</summary>
    internal static bool IsUnlimitedSvg(string folder) => ConfigIs(folder, DeepseekOcrConfig.IsUnlimitedSvg);

    private static bool ConfigIs(string folder, Func<JsonElement, bool> test)
    {
        try
        {
            string config = Path.Combine(folder, "config.json");
            if (!File.Exists(config)) return false;
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(config));
            return test(doc.RootElement);
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>Loads the checkpoint folder for <paramref name="backend"/>. The decoder's weights become resident on the device when the first image has been encoded.</summary>
    public static DeepseekOcrRuntime Load(string folder, IBackend backend)
    {
        DeepseekOcrConfig config;
        using (JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "config.json"))))
        {
            RequireUnlimitedSvg(doc.RootElement, folder);
            config = DeepseekOcrConfig.FromHuggingFace(doc.RootElement);
        }
        string tokenizerPath = Path.Combine(folder, "tokenizer.json");
        if (!File.Exists(tokenizerPath))
            throw new HartsyInferenceException($"'{folder}' has no tokenizer.json.");
        ILlmTokenizer tokenizer;
        using (FileStream json = File.OpenRead(tokenizerPath))
        {
            tokenizer = HfTokenizerJson.LoadByteLevelBpe(json, bosToken: DeepseekOcrPrompt.BosLiteral, eosToken: DeepseekOcrPrompt.EosLiteral,
                plainAddedTokensAreText: true);
        }
        int imageTokenId = tokenizer.SpecialId(DeepseekOcrPrompt.ImageLiteral)
            ?? throw new HartsyInferenceException($"'{folder}' has no '{DeepseekOcrPrompt.ImageLiteral}' token.");

        DeepseekOcrDecoder? decoder = null;
        CheckpointSource? source = null;
        DeepEncoder? tower = null;
        try
        {
            decoder = DeepseekOcrDecoder.Open(folder, config, backend);
            source = CheckpointSource.OpenShards(HfCheckpointDirectory.WeightFiles(folder));
            tower = new DeepEncoder(source.Weights);
            if (tower.OutputDim != config.Text.HiddenSize)
                throw new HartsyInferenceException($"The vision projector writes {tower.OutputDim} values per token but the decoder is {config.Text.HiddenSize} wide.");
            return new DeepseekOcrRuntime(decoder, tower, source, tokenizer, imageTokenId, backend);
        }
        catch
        {
            tower?.Dispose();
            source?.Dispose();
            decoder?.Dispose();
            throw;
        }
    }

    /// <summary>Refuses a DeepSeek-OCR folder that is not Unlimited-SVG.</summary>
    /// <exception cref="HartsyInferenceException">The config does not list <see cref="DeepseekOcrConfig.UnlimitedSvgArchitectureName"/>.</exception>
    internal static void RequireUnlimitedSvg(JsonElement config, string folder)
    {
        if (!DeepseekOcrConfig.IsUnlimitedSvg(config))
            throw new HartsyInferenceException($"'{folder}' is a DeepSeek-OCR checkpoint but not Unlimited-SVG: its config lists no "
                + $"{DeepseekOcrConfig.UnlimitedSvgArchitectureName} architecture. Only Unlimited-SVG is served here, because every request is answered with its image-to-SVG prompt.");
    }

    /// <summary>Reads <paramref name="image"/> and writes its SVG text. The reply is the model's raw text; <see cref="LLM.OutputParsing.SvgOutput"/> finds the document in it.</summary>
    /// <param name="maxTokens">Reply token limit (the model card allows up to 30,000).</param>
    /// <param name="sampling">Greedy unless the caller asked for a temperature.</param>
    /// <param name="onDelta">Receives each new piece of text.</param>
    /// <param name="progress">Receives the reply's token count periodically.</param>
    public DeepseekOcrGeneration Generate(ImageData image, int maxTokens, SamplingOptions sampling, Action<string>? onDelta,
        Action<int>? progress, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        cancel.ThrowIfCancellationRequested();
        long started = Stopwatch.GetTimestamp();
        byte[] rgb = FlattenOnWhite(image);
        using Tensor pixels = DeepseekOcrImagePreprocessor.Preprocess(rgb, image.Width, image.Height, ImageSize);
        Tensor features = EncodeThenFree(_backend, () => Tower.Encode(_backend, pixels, cancel), Tower.EnumerateWeights);

        using Tensor featureRows = features;
        if (!_decoderResident)
        {
            // Resident up front: without it a device backend uploads each weight on the op that first reads it.
            _backend.PreloadWeightGroups(Decoder.Model.EnumerateWeightGroups(includeRedundantSplits: false));
            _decoderResident = true;
        }

        double towerSeconds = Stopwatch.GetElapsedTime(started).TotalSeconds;
        cancel.ThrowIfCancellationRequested();
        int[] promptIds = DeepseekOcrPrompt.Build(Tokenizer, Prompt, ImageTokenId, (int)featureRows.Shape[0]);
        SplicedPromptGenerator generator = new(Decoder.Model, Tokenizer, _backend);
        VisionGeneration reply = generator.Generate(promptIds, ImageTokenId, [featureRows], SamplerChain.FromOptions(sampling),
            new SplicedPromptOptions(maxTokens, ProgressEvery: 1000), onDelta, progress, cancel);
        return new DeepseekOcrGeneration(reply, towerSeconds, Stopwatch.GetElapsedTime(started).TotalSeconds);
    }

    /// <summary>Runs <paramref name="encode"/>, then frees the device copies of the tower's weights and the activations, on every exit: a cancelled or failed
    /// encode included. On a card another program shares, the tower and the decoder never have to fit together. (The first request meets the tower with the
    /// decoder not yet resident; a later one uploads the tower beside it, which is why a second request is measured on a 12 GB card.)</summary>
    internal static Tensor EncodeThenFree(IBackend backend, Func<Tensor> encode, Func<IEnumerable<Tensor>> towerWeights)
    {
        try
        {
            return encode();
        }
        finally
        {
            backend.FreeWeights(towerWeights());
            backend.FreeActivations();
        }
    }

    /// <summary>The image with any coverage plane composited onto white, as the model's own loader does (a transparent page reads as a white one).</summary>
    internal static byte[] FlattenOnWhite(ImageData image)
    {
        if (!image.HasAlpha) return image.Rgb;
        byte[] flat = new byte[image.Rgb.Length];
        byte[] alpha = image.Alpha!;
        for (int p = 0; p < alpha.Length; p++)
        {
            int a = alpha[p];
            for (int c = 0; c < 3; c++)
                flat[p * 3 + c] = (byte)((image.Rgb[p * 3 + c] * a + 255 * (255 - a) + 127) / 255);
        }

        return flat;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        Tower.Dispose();
        _towerSource.Dispose();
        Decoder.Dispose();
    }
}

/// <summary>What <see cref="DeepseekOcrRuntime.Generate"/> returns.</summary>
/// <param name="Reply">The decoded reply and token counts.</param>
/// <param name="TowerSeconds">Time to preprocess the image and run the vision tower.</param>
/// <param name="TotalSeconds">Time for the whole request, tower and decode.</param>
internal readonly record struct DeepseekOcrGeneration(VisionGeneration Reply, double TowerSeconds, double TotalSeconds);
