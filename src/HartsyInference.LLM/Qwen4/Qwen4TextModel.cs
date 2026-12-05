using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Runtime;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Everything the Text path needs to run a Qwen4 directory: the generation model, the tokenizer from the checkpoint's <c>tiktoken.model</c>, and
/// the built-in chat encoder.</summary>
/// <remarks>The host reference loads every weight as F32 in host memory, so only checkpoints up to <see cref="MaxHostWeightBytes"/> load; the released
/// 35B-A3B checkpoint (113.7 GB BF16) is refused by name before anything loads. Owns the generation model and the checkpoint it reads.</remarks>
public sealed class Qwen4TextModel : IHostReferenceTextModel
{
    /// <summary>The <c>model_type</c> of a Qwen4 checkpoint.</summary>
    public const string ModelType = "qwen4_moe";

    /// <summary>Largest checkpoint the host reference loads (its safetensors bytes). The tiny test checkpoints are well under it.</summary>
    public const long MaxHostWeightBytes = 1L << 30;

    private const string TokenizerFile = "tiktoken.model";
    private const int EndOfTurnId = 248046;
    private const int EndOfTextId = 248044;

    private Qwen4TextModel(Qwen4GenerationModel generation, ILlmTokenizer tokenizer, IChatTemplate template)
    {
        Generation = generation;
        Tokenizer = tokenizer;
        Template = template;
    }

    /// <summary>The model the generation pipeline drives.</summary>
    public Qwen4GenerationModel Generation { get; }

    /// <inheritdoc />
    public ILlmTokenizer Tokenizer { get; }

    /// <inheritdoc />
    public IChatTemplate Template { get; }

    IGenerationModel IHostReferenceTextModel.Generation => Generation;

    /// <summary>Refuses a directory that could not load, before a caller unloads what it replaces: the config must parse, the weights must fit
    /// <paramref name="maxWeightBytes"/>, and the <c>tiktoken.model</c> tokenizer must exist.</summary>
    /// <exception cref="HartsyInferenceException">The config is not runnable, the weights are larger than <paramref name="maxWeightBytes"/>, or <c>tiktoken.model</c> is missing.</exception>
    public static void RequireLoadable(string directory, long maxWeightBytes = MaxHostWeightBytes)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        Qwen4Config.FromJson(File.ReadAllText(Path.Combine(directory, "config.json")));
        long bytes = Directory.EnumerateFiles(directory, "*.safetensors").Sum(LinkedFileLength.Of);
        if (bytes > maxWeightBytes)
            throw new HartsyInferenceException($"'{directory}' holds {bytes / (1 << 20)} MiB of weights. The Qwen4 host reference loads every weight as F32 in host "
                + $"memory and runs only checkpoints up to {maxWeightBytes / (1 << 20)} MiB; the released 35B-A3B checkpoint needs the device path, which is not built.");
        if (!File.Exists(Path.Combine(directory, TokenizerFile)))
            throw new HartsyInferenceException($"'{directory}' has no {TokenizerFile}, which the Qwen4 Text path needs to build its prompt.");
    }

    /// <summary>Loads <paramref name="directory"/> onto the CPU backend; the result owns everything it opened.</summary>
    /// <exception cref="HartsyInferenceException">The checkpoint is larger than <see cref="MaxHostWeightBytes"/>, the config is not runnable, or the tokenizer is missing.</exception>
    public static Qwen4TextModel Load(IBackend backend, string directory, int maxSequenceTokens) =>
        Load(backend, directory, maxSequenceTokens, MaxHostWeightBytes, null);

    /// <summary>As <see cref="Load(IBackend, string, int)"/> with an explicit limit on the weight bytes the host reference accepts. LoRA adapters are
    /// refused by name before anything loads.</summary>
    internal static Qwen4TextModel Load(IBackend backend, string directory, int maxSequenceTokens, long maxWeightBytes, IReadOnlyCollection<string>? loraAdapters)
    {
        ArgumentNullException.ThrowIfNull(backend);
        Qwen4ReferenceModel.RefuseLora(loraAdapters);
        RequireLoadable(directory, maxWeightBytes);
        ILlmTokenizer tokenizer = TiktokenFileTokenizer.Load(Path.Combine(directory, TokenizerFile), Qwen4ChatEncoder.PreTokenPattern,
            Qwen4ChatEncoder.Specials, null, EndOfTurnId, [EndOfTextId, EndOfTurnId]);
        Qwen4Model model = Qwen4Model.Load(directory, backend, null, loraAdapters);
        try
        {
            Qwen4GenerationModel generation = new(model, backend, maxSequenceTokens);
            return new Qwen4TextModel(generation, tokenizer, new ChatTemplateEncoderAdapter(new Qwen4ConversationEncoder()));
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public void Dispose() => Generation.Dispose();
}
