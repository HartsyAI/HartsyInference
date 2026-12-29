using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Native single-layer MTP forward with a separate cache and borrowed target vocabulary matrices.</summary>
internal sealed class Mistral5DraftDecoder : IDisposable
{
    private const string Layer = "mtp_layers.0.";
    private readonly IBackend _backend;
    private readonly Mistral5Config _config;
    private readonly Tensor _embedding, _head;
    private readonly List<IDisposable> _owned = [];
    private readonly Mistral5Projection _input;
    private readonly Mistral5SparseMixer _attention;
    private readonly Mistral5ShortcutMoe _moe;
    private readonly Tensor _embedNorm, _hiddenNorm, _attentionNorm, _ffnNorm, _shortcutNorm, _outputNorm;
    private readonly int _capacity;
    private bool _disposed;

    /// <summary>Loads draft weights. The checkpoint and target embedding and head must outlive this decoder.</summary>
    internal Mistral5DraftDecoder(IBackend backend, Mistral5Checkpoint checkpoint, Tensor embedding, Tensor head, int capacity)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(checkpoint);
        ArgumentNullException.ThrowIfNull(embedding);
        ArgumentNullException.ThrowIfNull(head);
        if (backend.Device != DeviceKind.Cpu)
            throw new NotSupportedException("The Mistral 5 MTP reference requires a CPU backend.");
        _config = checkpoint.ReadDraftConfig();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(capacity, _config.ContextLength);
        TensorShape vocabulary = new(_config.VocabularySize, _config.HiddenSize);
        if (!IsVocabularyMatrix(embedding, vocabulary) || !IsVocabularyMatrix(head, vocabulary))
            throw new ArgumentException("Mistral 5 MTP requires the target's F32 or BF16 host vocabulary matrices.");

        _backend = backend;
        _embedding = embedding;
        _head = head;
        _capacity = capacity;
        int width = _config.HiddenSize;
        try
        {
            _embedNorm = LoadNorm(checkpoint, "mtp_norm_e.weight");
            _hiddenNorm = LoadNorm(checkpoint, "mtp_norm_h.weight");
            _input = Own(Mistral5Projection.Load(checkpoint, "mtp_linear", width, checked(2 * width)));
            _attention = Own(new Mistral5SparseMixer(backend, checkpoint, Layer, _config, capacity, useBf16Cache: true));
            _attentionNorm = LoadNorm(checkpoint, Layer + "attention_norm.weight");
            _ffnNorm = LoadNorm(checkpoint, Layer + "ffn_norm.weight");
            _shortcutNorm = LoadNorm(checkpoint, Layer + "shortcut_moe_pre_norm.weight");
            _moe = Own(new Mistral5ShortcutMoe(backend, checkpoint, Layer, _config));
            _outputNorm = LoadNorm(checkpoint, "mtp_norm.weight");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Number of positions currently visible to the draft's attention.</summary>
    internal int Length { get; private set; }

    /// <summary>Appends draft positions, pairing each hidden row with its next token ID. Returns caller-owned hidden rows.</summary>
    internal Tensor Append(ReadOnlySpan<int> nextTokens, Tensor previousHidden, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancel.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(previousHidden);
        if (nextTokens.IsEmpty || nextTokens.Length > _capacity - Length)
            throw new ArgumentException("Draft chunk exceeds the remaining Mistral 5 MTP context.", nameof(nextTokens));
        foreach (int token in nextTokens)
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)token, (uint)_config.VocabularySize, nameof(nextTokens));

        int count = nextTokens.Length, width = _config.HiddenSize;
        TensorShape rows = new(count, width);
        if (previousHidden.Shape != rows || previousHidden.DType != DType.F32 || previousHidden.Device != DeviceKind.Cpu)
            throw new ArgumentException("Mistral 5 MTP expects F32 CPU [tokens, hidden] rows.", nameof(previousHidden));
        using Tensor embed = new(rows, DType.F32);
        using Tensor normed = new(rows, DType.F32);
        using Tensor indices = IndexTensor.Rows(nextTokens);
        using Tensor joined = new(new TensorShape(count, 2L * width), DType.F32);
        using Tensor residual = new(rows, DType.F32);
        using Tensor shortcut = new(rows, DType.F32);
        using Tensor update = new(rows, DType.F32);

        float epsilon = _config.NormEpsilon;
        RowIndexReference.Gather(embed, _embedding, indices);
        _backend.RmsNorm(embed, embed, _embedNorm, epsilon);
        _backend.RmsNorm(normed, previousHidden, _hiddenNorm, epsilon);
        _backend.Concat(joined, [embed, normed], 1);
        _input.Forward(_backend, residual, joined);
        _backend.RmsNorm(shortcut, residual, _shortcutNorm, epsilon);
        _backend.RmsNorm(normed, residual, _attentionNorm, epsilon);
        Tensor result = new(rows, DType.F32);
        try
        {
            cancel.ThrowIfCancellationRequested();
            _attention.Forward(update, normed);
            cancel.ThrowIfCancellationRequested();
            _backend.Add(residual, residual, update);
            _backend.RmsNorm(normed, residual, _ffnNorm, epsilon);
            _moe.Forward(update, shortcut, normed);
            _backend.Add(residual, residual, update);
            _backend.RmsNorm(result, residual, _outputNorm, epsilon);
            cancel.ThrowIfCancellationRequested();
            Length += count;
            return result;
        }
        catch
        {
            result.Dispose();
            _attention.Rewind(Length);
            throw;
        }
    }

    /// <summary>Projects draft hidden rows through the shared target LM head.</summary>
    internal void Project(Tensor logits, Tensor hidden, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ProjectionOps.ProjectHostHead(_backend, logits, hidden, _head, windowRows: 4096, cancel);
    }

    /// <summary>Rewinds draft-only cache rows so a different proposal can overwrite the tail.</summary>
    internal void Rewind(int length)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _attention.Rewind(length);
        Length = length;
    }

    private static bool IsVocabularyMatrix(Tensor tensor, TensorShape shape)
        => tensor.Device == DeviceKind.Cpu && tensor.Shape == shape && (tensor.DType == DType.F32 || tensor.DType == DType.BF16);

    private Tensor LoadNorm(Mistral5Checkpoint checkpoint, string key)
    {
        using Tensor weight = checkpoint.GetTensor(key);
        if (weight.Shape != new TensorShape(_config.HiddenSize) || (weight.DType != DType.BF16 && weight.DType != DType.F32))
            throw new InvalidDataException($"Invalid Mistral 5 MTP RMS norm '{key}' shape or dtype.");
        return Own(weight.CastTo(DType.F32));
    }

    private T Own<T>(T value) where T : IDisposable
    {
        _owned.Add(value);
        return value;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (IDisposable value in _owned)
            value.Dispose();
    }
}
