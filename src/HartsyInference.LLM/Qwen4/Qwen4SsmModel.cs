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

    /// <summary>The trunk, for the engine's expert-offload attach (<see cref="Qwen4Model.AttachExpertOffload"/>).</summary>
    public Qwen4Model Trunk => _model;

    /// <summary>Loads the trunk from the <c>qwen4exp</c> GGUF at <paramref name="path"/> onto <paramref name="backend"/>. The config comes from the file's metadata;
    /// <paramref name="vocabSize"/> defaults to the embedded tokenizer's token count.</summary>
    /// <exception cref="InvalidDataException">The file has no embedded tokenizer and no <paramref name="vocabSize"/> is given, or a key the reader needs is missing.</exception>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (CPU and CUDA have one), or a packed matrix reaches the CPU backend.</exception>
    internal static Qwen4SsmModel Load(string path, IBackend backend, int? vocabSize = null) => Load(path, backend, new Qwen4LoadOptions(), vocabSize);

    /// <summary>As <see cref="Load(string, IBackend, int?)"/> with <paramref name="options"/>: a single stage whose weights can stay resident
    /// (and preloaded, with routed experts grouped per projection) on <paramref name="backend"/>, refused before any upload when they do not fit.</summary>
    /// <exception cref="NotSupportedException">The stage's weights exceed its device budget (see <see cref="Qwen4LoadOptions.ResidentWeights"/>).</exception>
    internal static Qwen4SsmModel Load(string path, IBackend backend, Qwen4LoadOptions options, int? vocabSize = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return Open(path, layers => LlmPlacement.Single(backend, layers), options, vocabSize);
    }

    /// <summary>Loads the GGUF across the stages of <paramref name="placement"/>: each stage's layers run on its backend, and the last stage runs
    /// lm_head. A split needs <see cref="Qwen4LoadOptions.ResidentWeights"/>; a stage flagged in
    /// <see cref="Qwen4LoadOptions.OffloadedStages"/> keeps only its non-expert weights resident.</summary>
    internal static Qwen4SsmModel Load(string path, LlmPlacement placement, Qwen4LoadOptions options, int? vocabSize = null)
    {
        ArgumentNullException.ThrowIfNull(placement);
        return Open(path, _ => placement, options, vocabSize);
    }

    /// <summary>Reads the config from the GGUF header and refuses an unrunnable placement before the weights are read.</summary>
    private static Qwen4SsmModel Open(string path, Func<int, LlmPlacement> placementFor, Qwen4LoadOptions options, int? vocabSize)
    {
        ArgumentNullException.ThrowIfNull(options);
        Qwen4Config cfg = ReadConfig(path, vocabSize, out GgufMetadata metadata);
        LlmPlacement placement = placementFor(cfg.NumLayers);
        Qwen4Model.RequirePlacement(placement, options, cfg.NumLayers);
        Qwen4Weights loaded = Qwen4GgufWeights.Load(path, cfg);
        try
        {
            Qwen4Model model = Qwen4Model.FromWeights(placement, loaded, options);
            model.ContextLimit = Qwen4GgufConfig.ContextLength(metadata);
            return new Qwen4SsmModel(model, metadata);
        }
        catch
        {
            // LIFO: borrowed tensor views must die before the checkpoint mapping they view.
            for (int i = loaded.Owned.Count - 1; i >= 0; i--) loaded.Owned[i].Dispose();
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

    /// <inheritdoc />
    public void ResetState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _state.Dispose();
        _state = _model.NewState();
    }

    /// <summary>Sizes the new sequence's attention caches for the prompt and the reply (<see cref="Qwen4Model.PlanSequenceContext"/>): a
    /// context past the load's reserve is allocated once at its own size, or refused by name when a device cannot hold it.</summary>
    /// <exception cref="InvalidOperationException">A device stage cannot hold the attention caches of the context.</exception>
    public void ReserveContext(int promptTokens, int replyTokens, IBackend backend) => SizeState(promptTokens, replyTokens);

    /// <summary><see cref="ReserveContext"/>: the trunk sizes each stage's caches on that stage's own backend.</summary>
    private void SizeState(int promptTokens, int replyTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_state.Length != 0) throw new InvalidOperationException("The context is reserved on an empty state: call ResetState first.");
        int tokens = _model.PlanSequenceContext(promptTokens, replyTokens);
        if (tokens == _model.ReservedContextTokens) return;
        Qwen4DecodeState sized = _model.NewState(tokens);
        _state.Dispose();
        _state = sized;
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

    /// <summary>Starts a new sequence with an image prompt and returns the next-token logits. The placeholder rows take
    /// <paramref name="imageRows"/> and the prompt rotates by <paramref name="positions"/>; later <see cref="ForwardLastLogits"/> calls
    /// continue at the text position the image run left.</summary>
    /// <param name="ids">The prompt ids, one <paramref name="imageTokenId"/> per image row.</param>
    /// <param name="imageTokenId">The placeholder id.</param>
    /// <param name="imageRows">The feature rows, <c>[placeholders, hidden]</c> host F32.</param>
    /// <param name="positions">Axis-major M-RoPE positions, <c>[3 · ids.Count]</c>.</param>
    /// <param name="replyTokens">The reply limit the attention caches are sized for beside the prompt (<see cref="ReserveContext"/>).</param>
    public float[] PrefillWithImages(IReadOnlyList<int> ids, int imageTokenId, float[] imageRows, int[] positions, int replyTokens = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Count == 0) throw new ArgumentException("At least one token is needed to produce logits.", nameof(ids));
        ResetState();
        SizeState(ids.Count, replyTokens);
        float[] hidden;
        try
        {
            hidden = _model.AdvanceWithImages(_state, ids.ToArray(), imageTokenId, imageRows, positions);
        }
        catch
        {
            ResetState();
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
