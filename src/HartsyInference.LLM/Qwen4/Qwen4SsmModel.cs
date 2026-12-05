using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>A <c>qwen4exp</c> GGUF's Qwen4 trunk behind <see cref="ISsmModel"/>, so the shared SSM pipeline drives it like the other GGUF text models.</summary>
/// <remarks>Full recompute, as <see cref="Qwen4GenerationModel"/>: the trunk keeps no key/value cache, so each call reruns it over the ids held so far.
/// The state is the id list; <see cref="ResetState"/> clears it. The trunk runs on the CPU backend only; a device backend is refused when the model is built.</remarks>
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
    /// <exception cref="NotSupportedException">The backend is not the CPU, or the weights exceed what the host reference loads.</exception>
    internal static Qwen4SsmModel Load(string path, IBackend backend, int? vocabSize = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(backend);
        // Refuse a device backend before the weights are read: the host expansion is the expensive step, and FromWeights would only refuse after it.
        if (backend is not CpuBackend)
            throw new NotSupportedException($"The qwen4exp trunk runs on the CPU backend only; {backend.GetType().Name} has no Qwen4 path yet.");
        GgufMetadata metadata;
        Qwen4Config cfg;
        using (GgufModelLoader.LoadedGgufModel probe = GgufModelLoader.Load(path))
        {
            metadata = probe.Metadata;
            int vocab = vocabSize ?? metadata.GetStringArray("tokenizer.ggml.tokens")?.Length
                ?? throw new InvalidDataException("The qwen4exp GGUF has no embedded tokenizer (tokenizer.ggml.tokens) and no vocabulary size was given.");
            cfg = Qwen4GgufConfig.Read(metadata, vocab);
        }
        Qwen4Model model = Qwen4Model.FromWeights(backend, Qwen4GgufWeights.Load(path, cfg));
        return new Qwen4SsmModel(model, metadata);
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
        float[] logits = _model.Project(hidden, rows);
        return logits.AsSpan((rows - 1) * VocabSize, VocabSize).ToArray();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _model.Dispose();
    }
}
