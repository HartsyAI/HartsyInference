using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Local CPU text decoder for one Mistral 5 sequence, from token IDs to logits.</summary>
public sealed class Mistral5TextDecoder : IDisposable
{
    private const int MaxProvisionalTokens = 4;
    private readonly IBackend _backend;
    private readonly Mistral5Config _config;
    private readonly List<IDisposable> _owned = [];
    private readonly Mistral5DecoderBlock[] _blocks;
    private readonly Mistral5ExpertWindow? _expertWindow;
    private readonly Mistral5WideResidual _readout;
    private readonly Tensor _embedding, _head, _norm;
    private readonly int _capacity, _maxChunk;
    private bool _disposed, _needsReset, _provisional;

    /// <summary>Number of tokens successfully appended since the last reset.</summary>
    public int Length { get; private set; }

    /// <summary>Loads the decoder on its caller-owned CPU backend and borrows the open local checkpoint.</summary>
    public Mistral5TextDecoder(IBackend backend, Mistral5Checkpoint checkpoint, int capacity, int maxChunk, long hostBudgetBytes,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(checkpoint);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hostBudgetBytes);
        if (backend.Device != DeviceKind.Cpu)
            throw new NotSupportedException("The Mistral 5 reference decoder currently requires a CPU backend.");
        long estimated = checkpoint.EstimateHostBytes(capacity, maxChunk);
        if (estimated > hostBudgetBytes)
            throw new InvalidOperationException($"The Mistral 5 CPU decoder needs an estimated {estimated} bytes for this context and chunk.");

        _backend = backend;
        _config = checkpoint.Config;
        _capacity = capacity;
        _maxChunk = maxChunk;
        _blocks = new Mistral5DecoderBlock[_config.Blocks.Count];
        cancel.ThrowIfCancellationRequested();
        try
        {
            TensorShape matrix = new(_config.VocabularySize, _config.HiddenSize);
            _embedding = Read(checkpoint, checkpoint.EmbeddingKey, matrix);
            _head = Read(checkpoint, "output.weight", matrix);
            Tensor gamma = Read(checkpoint, "norm.weight", new TensorShape(_config.HiddenSize));
            _norm = Own(gamma.CastTo(DType.F32));
            _readout = Mistral5WideResidual.LoadReadout(checkpoint, "wide_residual_readout.read_logit");
            if (checkpoint.UseExpertWindow)
                _expertWindow = Own(new Mistral5ExpertWindow(_config));
            for (int i = 0; i < _blocks.Length; i++)
            {
                cancel.ThrowIfCancellationRequested();
                _blocks[i] = Own(new Mistral5DecoderBlock(backend, checkpoint, i, capacity));
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Appends a chunk and returns caller-owned logits [tokens, vocabulary]. Reset after an interrupted append.</summary>
    public Tensor Forward(ReadOnlySpan<int> tokens, CancellationToken cancel = default) => Append(tokens, project: true, cancel);

    internal Tensor Append(ReadOnlySpan<int> tokens, bool project, CancellationToken cancel, Mistral5ImageRows? image = null)
    {
        EnsureIdle();
        ValidateAppend(tokens, cancel);
        return AppendCore(tokens, project, null, cancel, image);
    }

    /// <summary>Maximum number of inputs the next provisional append can consume, including the current token.</summary>
    internal int ProvisionalCapacity => Math.Min(MaxProvisionalTokens, Math.Min(_maxChunk, _capacity - Length));

    /// <summary>Projects a bounded batch and commits a prefix chosen from borrowed logits and normalized hidden rows.</summary>
    internal int AppendProvisional(ReadOnlySpan<int> tokens, Func<Tensor, Tensor, int> selectPrefix, long snapshotBudgetBytes,
        CancellationToken cancel = default)
    {
        EnsureIdle();
        ArgumentNullException.ThrowIfNull(selectPrefix);
        ArgumentOutOfRangeException.ThrowIfNegative(snapshotBudgetBytes);
        ValidateAppend(tokens, cancel);
        if (tokens.Length > MaxProvisionalTokens)
            throw new ArgumentException("A provisional Mistral 5 append accepts at most four tokens.", nameof(tokens));

        long required = 0;
        foreach (Mistral5DecoderBlock block in _blocks)
            required = checked(required + tokens.Length * block.SnapshotBytes);
        if (required > snapshotBudgetBytes)
            throw new InvalidOperationException($"Mistral 5 provisional append requires {required} snapshot bytes.");

        int baseLength = Length;
        Mistral5DeltaMixer.Rollback?[] snapshots = new Mistral5DeltaMixer.Rollback?[_blocks.Length];
        _provisional = true;
        try
        {
            for (int i = 0; i < _blocks.Length; i++)
            {
                cancel.ThrowIfCancellationRequested();
                snapshots[i] = _blocks[i].Capture(tokens.Length);
            }

            try
            {
                using Tensor hidden = AppendCore(tokens, project: false, snapshots, cancel, image: null);
                using Tensor logits = new(new TensorShape(tokens.Length, _config.VocabularySize), DType.F32);
                Project(logits, hidden, cancel);
                int accepted = selectPrefix(logits, hidden);
                cancel.ThrowIfCancellationRequested();
                ArgumentOutOfRangeException.ThrowIfNegative(accepted);
                ArgumentOutOfRangeException.ThrowIfGreaterThan(accepted, tokens.Length);
                if (accepted < tokens.Length)
                    RestorePrefix(snapshots, baseLength, accepted);
                else
                    Length = baseLength + accepted;
                return accepted;
            }
            catch
            {
                RestorePrefix(snapshots, baseLength, 0);
                throw;
            }
        }
        finally
        {
            foreach (Mistral5DeltaMixer.Rollback? snapshot in snapshots)
                snapshot?.Dispose();
            _provisional = false;
        }
    }

    private Tensor AppendCore(ReadOnlySpan<int> tokens, bool project, Mistral5DeltaMixer.Rollback?[]? snapshots,
        CancellationToken cancel, Mistral5ImageRows? image)
    {
        int dim = _config.HiddenSize;
        TensorShape rows = new(tokens.Length, dim);
        using Tensor embed = new(rows, DType.F32);
        using Tensor indices = IndexTensor.Rows(tokens);
        RowIndexReference.Gather(embed, _embedding, indices);
        image?.Apply(embed, Length);
        using Tensor streams = new(new TensorShape(_config.ResidualStreams, tokens.Length, dim), DType.F32);
        using Tensor flat = streams.Reshape(new TensorShape((long)_config.ResidualStreams * tokens.Length, dim));
        for (int i = 0; i < _config.ResidualStreams; i++)
        {
            using Tensor stream = flat.SliceRows((long)i * tokens.Length, tokens.Length);
            _backend.CopyTo(stream, embed);
        }

        Tensor result = new(project ? new TensorShape(tokens.Length, _config.VocabularySize) : rows, DType.F32);
        try
        {
            _needsReset = true;
            for (int i = 0; i < _blocks.Length; i++)
            {
                cancel.ThrowIfCancellationRequested();
                _blocks[i].Forward(streams, _expertWindow, snapshots?[i]);
            }

            using Tensor scratch = new(rows, DType.F32);
            _readout.Read(_backend, embed, streams, scratch);
            _backend.RmsNorm(embed, embed, _norm, _config.NormEpsilon);
            if (project) Project(result, embed, cancel);
            else _backend.CopyTo(result, embed);
            cancel.ThrowIfCancellationRequested();
            if (snapshots is null)
                Length += tokens.Length;
            _needsReset = false;
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    internal void Project(Tensor output, Tensor hidden, CancellationToken cancel) =>
        ProjectionOps.ProjectHostHead(_backend, output, hidden, _head, windowRows: 4096, cancel);

    /// <summary>Clears the sequence state for a new request.</summary>
    public void Reset()
    {
        EnsureIdle();
        foreach (Mistral5DecoderBlock block in _blocks)
            block.Reset();
        Length = 0;
        _needsReset = false;
    }

    private void ValidateAppend(ReadOnlySpan<int> tokens, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (_needsReset)
            throw new InvalidOperationException("Reset the Mistral 5 sequence after a failed append.");
        if (tokens.IsEmpty || tokens.Length > _maxChunk || tokens.Length > _capacity - Length)
            throw new ArgumentException("Token chunk exceeds the planned chunk size or remaining context.", nameof(tokens));
        foreach (int token in tokens)
            if ((uint)token >= (uint)_config.VocabularySize)
                throw new ArgumentOutOfRangeException(nameof(tokens), "The token is outside the Mistral 5 vocabulary.");
    }

    private void RestorePrefix(Mistral5DeltaMixer.Rollback?[] snapshots, int baseLength, int accepted)
    {
        _needsReset = true;
        int length = baseLength + accepted;
        for (int i = 0; i < _blocks.Length; i++)
            _blocks[i].Restore(snapshots[i], accepted, length);
        Length = length;
        _needsReset = false;
    }

    private void EnsureIdle()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_provisional)
            throw new InvalidOperationException("The Mistral 5 decoder already has a provisional append.");
    }

    private Tensor Read(Mistral5Checkpoint checkpoint, string name, TensorShape shape)
    {
        Tensor mapped = checkpoint.GetTensor(name);
        if (mapped.Shape == shape && (mapped.DType == DType.BF16 || mapped.DType == DType.F32))
            return Own(mapped);
        mapped.Dispose();
        throw new InvalidDataException($"Mistral 5 tensor '{name}' must be BF16 or F32 {shape}.");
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
        EnsureIdle();
        _disposed = true;
        foreach (IDisposable value in _owned)
            value.Dispose();
    }
}
