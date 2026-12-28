using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Hy4Flash;

/// <summary>Everything the Text path needs to run a Hy4 Flash directory: the generation model, the tokenizer from the checkpoint's <c>tokenizer.json</c>, and the
/// chat template from <c>chat_template.jinja</c> or <c>tokenizer_config.json</c>. Without either template the model runs completions.</summary>
/// <remarks>The default resident model enforces <see cref="MaxHostWeightBytes"/>. <see cref="LoadStreamed"/> is the opt-in
/// text-only route with per-layer streaming. Owns the generation model and the checkpoint it reads.</remarks>
public sealed class Hy4FlashTextModel : IHostReferenceTextModel
{
    /// <summary>Largest checkpoint the host reference loads (its safetensors bytes). The tiny test checkpoints are well under it.</summary>
    public const long MaxHostWeightBytes = 1L << 30;

    private readonly Hy4FlashCheckpoint _checkpoint;

    private Hy4FlashTextModel(Hy4FlashGenerationModel generation, Hy4FlashModel model, Hy4FlashVisionTower? vision, ILlmTokenizer tokenizer,
        IChatTemplate template, Hy4FlashCheckpoint checkpoint)
    {
        Generation = generation;
        Model = model;
        _vision = vision;
        Tokenizer = tokenizer;
        Template = template;
        _checkpoint = checkpoint;
    }

    /// <summary>The engine-facing model.</summary>
    public Hy4FlashGenerationModel Generation { get; }

    /// <summary>The loaded model, owned by <see cref="Generation"/>; the image route runs it directly, so it is not disposed here.</summary>
    public Hy4FlashModel Model { get; }

    /// <summary>The vision tower the checkpoint's image weights built; the image route encodes each image through it.</summary>
    public Hy4FlashVisionTower Vision => _vision ?? throw new NotSupportedException("Hy4 Flash layer streaming supports text input only.");

    private readonly Hy4FlashVisionTower? _vision;

    /// <summary>True for the opt-in text-only route that discards each decoder layer after use.</summary>
    public bool Streaming => _checkpoint.Streaming;

    internal Hy4FlashStreamingProfile? StreamingProfile => _checkpoint.StreamingProfile;

    /// <inheritdoc />
    public ILlmTokenizer Tokenizer { get; }

    /// <inheritdoc />
    public IChatTemplate Template { get; }

    IGenerationModel IHostReferenceTextModel.Generation => Generation;

    /// <summary>Refuses a directory that could not load, before a caller unloads what it replaces: the config must parse, the weights must fit <paramref name="maxWeightBytes"/>, and the
    /// <c>tokenizer.json</c> must exist.</summary>
    /// <exception cref="HartsyInferenceException">The config is not runnable, the weights are larger than <paramref name="maxWeightBytes"/>, or <c>tokenizer.json</c> is missing.</exception>
    public static void RequireLoadable(string directory, long maxWeightBytes = MaxHostWeightBytes)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        using Hy4FlashCheckpoint checkpoint = Hy4FlashCheckpoint.Open(directory);
        RequireResident(directory, checkpoint, maxWeightBytes);
    }

    private static void RequireResident(string directory, Hy4FlashCheckpoint checkpoint, long maxWeightBytes)
    {
        // Use the exact files selected by the loader, including their headers and the targets of links.
        long bytes = checkpoint.Set.Shards.Sum(static shard => shard.Header.FileLength);
        if (bytes > maxWeightBytes)
            throw new HartsyInferenceException($"'{directory}' holds {bytes / (1 << 20)} MiB of weights. The Hy4 Flash host reference "
                + $"runs only checkpoints up to {maxWeightBytes / (1 << 20)} MiB by default. Use the streaming option for text.");
        if (!File.Exists(Path.Combine(directory, "tokenizer.json")))
            throw new HartsyInferenceException($"'{directory}' has no tokenizer.json, which the Hy4 Flash Text path needs to build its prompt.");
    }

    // A literal the tokenizer does not know is not checked (a tokenizer without image tokens is a text-only one); one it knows must have the config's id.
    private static void CheckImageId(ILlmTokenizer tokenizer, string literal, int configId)
    {
        if (tokenizer.SpecialId(literal) is not int id || id == configId) return;
        throw new HartsyInferenceException($"tokenizer.json puts {literal} at {id}, but config.json says {configId}.");
    }

    /// <summary>Loads <paramref name="directory"/>; the result owns everything it opened.</summary>
    /// <exception cref="HartsyInferenceException">The checkpoint is larger than <see cref="MaxHostWeightBytes"/>, the config is not runnable, the tokenizer is missing or
    /// unusable, or its special ids disagree with <c>config.json</c>.</exception>
    public static Hy4FlashTextModel Load(IBackend backend, string directory, int maxSequenceTokens) =>
        Load(backend, directory, maxSequenceTokens, MaxHostWeightBytes);

    /// <summary>As <see cref="Load(IBackend, string, int)"/> with an explicit limit on the weight bytes the host reference accepts.</summary>
    internal static Hy4FlashTextModel Load(IBackend backend, string directory, int maxSequenceTokens, long maxWeightBytes) =>
        LoadCore(backend, directory, maxSequenceTokens, maxWeightBytes, null);

    /// <summary>Loads text-only weights with a bounded layer working set. The budget excludes the engine's RAM reserve.</summary>
    public static Hy4FlashTextModel LoadStreamed(IBackend backend, string directory, int maxSequenceTokens, long workingSetBytes) =>
        LoadCore(backend, directory, maxSequenceTokens, MaxHostWeightBytes, workingSetBytes);

    /// <summary>Read the same tokenizer and template for pre-eviction context checks without opening a weight shard.</summary>
    internal static (ILlmTokenizer Tokenizer, IChatTemplate Template) ReadPromptAssets(string directory) =>
        ReadPromptAssets(directory, Hy4FlashConfig.Load(Path.Combine(directory, "config.json")));

    private static (ILlmTokenizer Tokenizer, IChatTemplate Template) ReadPromptAssets(string directory, Hy4FlashConfig config)
    {
        string tokenizerPath = Path.Combine(directory, "tokenizer.json"), chatPath = Path.Combine(directory, "chat_template.jinja");
        bool standalone = File.Exists(chatPath);
        (string? bosLiteral, string? eosLiteral, string? embedded) = HfChatAssets.ReadTokenizerConfig(directory, readTemplate: !standalone);
        List<int> stopIds = HfStopIds.Read(directory, config.EosTokenId);
        ILlmTokenizer tokenizer;
        IChatTemplate template;
        try
        {
            tokenizer = HfChatAssets.LoadTokenizer(directory, stopIds, bosLiteral, eosLiteral);
            string? source = standalone ? File.ReadAllText(chatPath) : embedded;
            template = source is null ? HfChatAssets.LoadCompletionTemplate(directory) : new Hy4FlashChatTemplate(source);
        }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or JsonException or FormatException or IOException)
        {
            throw new HartsyInferenceException($"'{tokenizerPath}' or '{chatPath}' could not be loaded: {ex.Message}", ex);
        }
        // a mismatch would make the model read the wrong embeddings, so refuse rather than guess
        if (config.BosTokenId is { } bos && tokenizer.BosId != bos)
            throw new HartsyInferenceException($"tokenizer.json puts begin-of-sentence at {tokenizer.BosId?.ToString() ?? "no id"}, but config.json says {bos}.");
        if (config.EosTokenId is { } eos && tokenizer.EosId != eos)
            throw new HartsyInferenceException($"tokenizer.json puts end-of-sentence at {tokenizer.EosId?.ToString() ?? "no id"}, but config.json says {eos}.");
        // The model reads image runs by these ids, so a tokenizer that disagrees would place the features on the wrong tokens.
        CheckImageId(tokenizer, Hy4FlashChatTemplate.ImagePadLiteral, config.ImageTokenId);
        CheckImageId(tokenizer, Hy4FlashChatTemplate.ImageStartLiteral, config.ImageStartTokenId);
        CheckImageId(tokenizer, Hy4FlashChatTemplate.ImageEndLiteral, config.ImageEndTokenId);
        return (tokenizer, template);
    }

    private static Hy4FlashTextModel LoadCore(IBackend backend, string directory, int maxSequenceTokens, long maxWeightBytes, long? streamingBudget)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentException.ThrowIfNullOrEmpty(directory);
        if (streamingBudget.HasValue && backend.Device.IsGpu)
            throw new NotSupportedException("Hy4 Flash layer streaming requires a CPU backend.");
        Hy4FlashCheckpoint checkpoint = Hy4FlashCheckpoint.Open(directory);
        Hy4FlashModel? model = null;
        Hy4FlashVisionTower? vision = null;
        try
        {
            if (streamingBudget is long budget) checkpoint.EnableStreaming(maxSequenceTokens, budget);
            else RequireResident(directory, checkpoint, maxWeightBytes);
            (ILlmTokenizer tokenizer, IChatTemplate template) = ReadPromptAssets(directory, checkpoint.Config);
            model = new Hy4FlashModel(backend, checkpoint.Config, checkpoint, maxSequenceTokens);
            if (!checkpoint.Streaming) vision = new Hy4FlashVisionTower(backend, checkpoint.Config.Vision, checkpoint);
            Hy4FlashGenerationModel generation = new(model, backend, maxSequenceTokens);
            // the generation model owns the model from its constructor on, so it is not released here
            Hy4FlashModel owned = model;
            model = null;
            return new Hy4FlashTextModel(generation, owned, vision, tokenizer, template, checkpoint);
        }
        catch
        {
            // whatever was built and not handed over is released here
            model?.Dispose();
            vision?.Dispose();
            checkpoint.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _vision?.Dispose();
        Generation.Dispose();
        _checkpoint.Dispose();
    }
}
