using HartsyInference.Core.Backends;
using HartsyInference.LLM.Ssm;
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
    /// on the device; null takes <see cref="Qwen4Model.DefaultExpertBudget"/>.</summary>
    /// <exception cref="InvalidDataException">The file has no embedded tokenizer and no <paramref name="vocabSize"/> is given, or a key the reader needs is missing.</exception>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (CPU and CUDA have one), or a packed matrix reaches the CPU backend.</exception>
    internal static Qwen4SsmModel Load(string path, IBackend backend, int? vocabSize = null, long? expertBudgetBytes = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(backend);
        // Refuse a backend with no Qwen4 path before the weights are read.
        Qwen4Model.RequireQwen4Backend(backend);
        GgufMetadata metadata;
        Qwen4Config cfg;
        using (GgufModelLoader.LoadedGgufModel probe = GgufModelLoader.Load(path))
        {
            metadata = probe.Metadata;
            int vocab = vocabSize ?? metadata.GetStringArray("tokenizer.ggml.tokens")?.Length
                ?? throw new InvalidDataException("The qwen4exp GGUF has no embedded tokenizer (tokenizer.ggml.tokens) and no vocabulary size was given.");
            cfg = Qwen4GgufConfig.Read(metadata, vocab, Qwen4GgufWeights.PleTableWidth(probe.Weights));
        }
        Qwen4Model model = Qwen4Model.FromWeights(backend, Qwen4GgufWeights.Load(path, cfg), expertBudgetBytes);
        return new Qwen4SsmModel(model, metadata);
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
        float[] hidden = _model.Advance(_state, ids.ToArray(), null);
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
