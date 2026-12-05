using HartsyInference.Core.Backends;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>A <c>qwen4exp</c> GGUF's Qwen4 trunk behind <see cref="ISsmModel"/>, so the shared SSM pipeline drives it like the other GGUF text models.</summary>
/// <remarks>Full recompute, as <see cref="Qwen4GenerationModel"/>: the trunk keeps no key/value cache, so each call reruns it over the ids held so far.
/// The state is the id list; <see cref="ResetState"/> clears it. The trunk runs on the CPU and CUDA backends; any other backend is refused before the weights are read.</remarks>
public sealed class Qwen4SsmModel : ISsmModel
{
    private readonly Qwen4Model _model;
    private readonly List<int> _ids = [];
    private bool _disposed;

    private Qwen4SsmModel(Qwen4Model model, GgufMetadata metadata)
    {
        _model = model;
        Metadata = metadata;
    }

    /// <inheritdoc />
    public int VocabSize => _model.Config.VocabSize;

    /// <inheritdoc />
    public GgufMetadata Metadata { get; }

    /// <summary>Loads the trunk from the <c>qwen4exp</c> GGUF at <paramref name="path"/> onto <paramref name="backend"/>. The config comes from the file's metadata;
    /// <paramref name="vocabSize"/> defaults to the embedded tokenizer's token count.</summary>
    /// <exception cref="InvalidDataException">The file has no embedded tokenizer and no <paramref name="vocabSize"/> is given, or a key the reader needs is missing.</exception>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (CPU and CUDA have one), or a packed matrix reaches the CPU backend.</exception>
    internal static Qwen4SsmModel Load(string path, IBackend backend, int? vocabSize = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        // Refuse a backend with no Qwen4 path before the weights are read.
        Qwen4Model.RequireQwen4Backend(backend);
        Qwen4Config cfg = ReadConfig(path, vocabSize, out GgufMetadata metadata);
        Qwen4Model model = Qwen4Model.FromWeights(backend, Qwen4GgufWeights.Load(path, cfg));
        return new Qwen4SsmModel(model, metadata);
    }

    /// <summary>Loads the trunk from the <c>qwen4exp</c> GGUF at <paramref name="path"/> across the stages of <paramref name="placement"/>: each
    /// stage's decoder layers run on its backend, and the last stage runs the final norm and lm_head.</summary>
    /// <exception cref="ArgumentException">The placement does not cover exactly the checkpoint's layers.</exception>
    /// <exception cref="NotSupportedException">A stage's backend has no Qwen4 path, or a CPU stage would multiply a packed quantized weight.</exception>
    internal static Qwen4SsmModel Load(string path, LlmPlacement placement, int? vocabSize = null)
    {
        ArgumentNullException.ThrowIfNull(placement);
        foreach (LlmStage stage in placement.Stages) Qwen4Model.RequireQwen4Backend(stage.Backend);
        Qwen4Config cfg = ReadConfig(path, vocabSize, out GgufMetadata metadata);
        Qwen4Weights loaded = Qwen4GgufWeights.Load(path, cfg);
        try
        {
            return new Qwen4SsmModel(Qwen4Model.FromWeights(placement, loaded), metadata);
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
        return Qwen4GgufConfig.Read(metadata, vocab);
    }

    /// <inheritdoc />
    public void ResetState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _ids.Clear();
    }

    /// <summary>Appends <paramref name="ids"/> (the new tokens) to the sequence, reruns the trunk over all of it, and returns the next-token logits.</summary>
    public float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Count == 0) throw new ArgumentException("At least one token is needed to produce logits.", nameof(ids));
        _ids.AddRange(ids);
        int rows = _ids.Count;
        float[] hidden = _model.Hidden(_ids.ToArray());
        int width = _model.Config.HiddenSize;
        return _model.Project(hidden.AsSpan((rows - 1) * width, width).ToArray(), 1);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _model.Dispose();
    }
}
