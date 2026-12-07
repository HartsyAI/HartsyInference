using HartsyInference.Core.Backends;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>A <c>qwen4exp</c> GGUF's Qwen4 trunk behind <see cref="ISsmModel"/>, so the shared SSM pipeline drives it like the other GGUF text models.</summary>
/// <remarks>Cached decode: the sequence's per-layer state is carried between calls, so <see cref="ForwardLastLogits"/> runs only the new
/// ids. <see cref="ResetState"/> clears the state. The trunk runs on the CPU and CUDA backends; any other backend is refused before the weights are read.</remarks>
public sealed class Qwen4SsmModel : ISsmModel
{
    private readonly Qwen4Model _model;
    private Qwen4DecodeState _state;
    private bool _disposed;

    private Qwen4SsmModel(Qwen4Model model, GgufMetadata metadata)
    {
        _model = model;
        _state = model.NewState();
        Metadata = metadata;
    }

    /// <inheritdoc />
    public int VocabSize => _model.Config.VocabSize;

    /// <inheritdoc />
    public GgufMetadata Metadata { get; }

    /// <summary>Loads the trunk from the <c>qwen4exp</c> GGUF at <paramref name="path"/> onto <paramref name="backend"/>. The config comes from the file's metadata;
    /// <paramref name="vocabSize"/> defaults to the embedded tokenizer's token count. <paramref name="expertBudgetBytes"/> bounds the routed experts kept resident
    /// on the device when the load is not resident; null takes <see cref="Qwen4Model.DefaultExpertBudget"/>.</summary>
    /// <exception cref="InvalidDataException">The file has no embedded tokenizer and no <paramref name="vocabSize"/> is given, or a key the reader needs is missing.</exception>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (CPU and CUDA have one), or a packed matrix reaches the CPU backend.</exception>
    internal static Qwen4SsmModel Load(string path, IBackend backend, int? vocabSize = null, long? expertBudgetBytes = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return Open(path, layers => LlmPlacement.Single(backend, layers), new Qwen4LoadOptions(), vocabSize, expertBudgetBytes);
    }

    /// <summary>Loads the GGUF across the stages of <paramref name="placement"/>: each stage's layers run on its backend, and the last stage runs
    /// lm_head. A split needs <see cref="Qwen4LoadOptions.ResidentWeights"/>.</summary>
    internal static Qwen4SsmModel Load(string path, LlmPlacement placement, Qwen4LoadOptions options, int? vocabSize = null, long? expertBudgetBytes = null)
    {
        ArgumentNullException.ThrowIfNull(placement);
        return Open(path, _ => placement, options, vocabSize, expertBudgetBytes);
    }

    /// <summary>Reads the config from the GGUF header and refuses an unrunnable placement before the weights are read.</summary>
    private static Qwen4SsmModel Open(string path, Func<int, LlmPlacement> placementFor, Qwen4LoadOptions options, int? vocabSize, long? expertBudgetBytes)
    {
        ArgumentNullException.ThrowIfNull(options);
        Qwen4Config cfg = ReadConfig(path, vocabSize, out GgufMetadata metadata);
        LlmPlacement placement = placementFor(cfg.NumLayers);
        Qwen4Model.RequirePlacement(placement, options, cfg.NumLayers);
        Qwen4Weights loaded = Qwen4GgufWeights.Load(path, cfg);
        try
        {
            return new Qwen4SsmModel(Qwen4Model.FromWeights(placement, loaded, options, expertBudgetBytes), metadata);
        }
        catch
        {
            foreach (IDisposable d in loaded.Owned) d.Dispose();
            throw;
        }
    }

    private static Qwen4Config ReadConfig(string path, int? vocabSize, out GgufMetadata metadata)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        using GgufModelLoader.LoadedGgufModel probe = GgufModelLoader.Load(path);
        metadata = probe.Metadata;
        int vocab = vocabSize ?? metadata.GetStringArray("tokenizer.ggml.tokens")?.Length
            ?? throw new InvalidDataException("The qwen4exp GGUF has no embedded tokenizer (tokenizer.ggml.tokens) and no vocabulary size was given.");
        return Qwen4GgufConfig.Read(metadata, vocab, Qwen4GgufWeights.PleTableWidth(probe.Weights));
    }

    /// <summary>The routed-expert residency counters of the trunk.</summary>
    internal Qwen4ExpertResidency.Counters ExpertCounters => _model.ExpertCounters;

    /// <inheritdoc />
    public void ResetState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _state.Dispose();
        _state = _model.NewState();
    }

    /// <summary>Appends <paramref name="ids"/> (the new tokens) to the sequence, runs the trunk over those rows only, and returns the next-token logits.</summary>
    public float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Count == 0) throw new ArgumentException("At least one token is needed to produce logits.", nameof(ids));
        float[] hidden;
        try
        {
            hidden = _model.Advance(_state, ids.ToArray(), null);
        }
        catch
        {
            // A failed forward leaves the carried state half-advanced; the next call starts clean instead of failing on the fault.
            // The new state is made before the old one is disposed, so a failure here cannot leave _state disposed.
            Qwen4DecodeState fresh = _model.NewState();
            _state.Dispose();
            _state = fresh;
            throw;
        }
        int d = _model.Config.HiddenSize;
        return _model.Project(hidden.AsSpan((ids.Count - 1) * d, d).ToArray(), 1);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _state.Dispose();
        _model.Dispose();
    }
}
