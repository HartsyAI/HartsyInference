using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Native-checkpoint Mistral 5 text generation on a caller-owned CPU backend.</summary>
public sealed class Mistral5TextModel : HostReplayGenerationModel, IHostReferenceTextModel
{
    private readonly Mistral5Checkpoint _checkpoint;
    private readonly Mistral5TextDecoder _decoder;
    private Mistral5ImageRows? _image;
    private int _active;
    private bool _disposed;

    /// <inheritdoc />
    public ILlmTokenizer Tokenizer { get; }

    /// <inheritdoc />
    public IChatTemplate Template { get; }

    IGenerationModel IHostReferenceTextModel.Generation => this;

    internal Mistral5TextModel(IBackend backend, Mistral5Checkpoint checkpoint, ILlmTokenizer tokenizer, int capacity,
        int maxChunk, long hostBudgetBytes, CancellationToken cancel)
        : base("Mistral 5 NemoChonk", checkpoint.Config.VocabularySize, checkpoint.Config.HiddenSize, checkpoint.Config.Blocks.Count, backend,
            capacity, "Mistral 5", "Mistral 5 CPU generation accepts text token IDs only.", batchDecode: false)
    {
        _checkpoint = checkpoint;
        _decoder = new Mistral5TextDecoder(backend, checkpoint, capacity, maxChunk, hostBudgetBytes, cancel);
        Tokenizer = tokenizer;
        Template = new Mistral5ChatTemplate();
        ScratchBytes = checkpoint.EstimateScratchBytes(capacity, maxChunk);
        WorkingBytes = checkpoint.EstimateHostBytes(capacity, maxChunk);
        Capabilities = Capabilities with { MaxPrefillChunk = maxChunk, CanSkipFinalForward = true };
    }

    internal long ScratchBytes { get; }
    internal long WorkingBytes { get; }
    internal bool MapsDenseProjections => _checkpoint.MapDenseProjections;

    internal Mistral5VisionTower VisionTower() => _checkpoint.VisionTower();

    internal long EstimateVisionBytes(int width, int height) => _checkpoint.EstimateVisionBytes(width, height);

    internal T WithImage<T>(Mistral5ImageRows image, Func<T> run)
    {
        if (_image is not null || _active != 0)
            throw new InvalidOperationException("Mistral 5 already has an active image or sequence.");
        _image = image;
        try { return run(); }
        finally { _image = null; }
    }

    internal static ILlmTokenizer LoadTokenizer(string path, int vocabulary)
    {
        string fullPath = Path.GetFullPath(path);
        string root = Directory.Exists(fullPath) ? fullPath : Path.GetDirectoryName(fullPath)!;
        return TekkenTokenizer.Load(Path.Combine(root, "tekken.json"), vocabulary);
    }

    /// <summary>Opens caller-provided indexed or consolidated weights and their adjacent native tokenizer.</summary>
    public static Mistral5TextModel Load(IBackend backend, string path, int capacity, int maxChunk, long hostBudgetBytes,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (backend.Device != DeviceKind.Cpu)
            throw new NotSupportedException("Mistral 5 reference generation currently requires a CPU backend.");
        cancel.ThrowIfCancellationRequested();
        Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(path);
        try
        {
            ILlmTokenizer tokenizer = LoadTokenizer(path, checkpoint.Config.VocabularySize);
            cancel.ThrowIfCancellationRequested();
            return new Mistral5TextModel(backend, checkpoint, tokenizer, capacity, maxChunk, hostBudgetBytes, cancel);
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public override long EstimateSequenceBytes(int contextTokens) => _checkpoint.EstimateSequenceBytes(contextTokens);

    /// <inheritdoc />
    protected override HostReplaySequenceState CreateReplayState(int capacity)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (Interlocked.CompareExchange(ref _active, 1, 0) != 0)
            throw new InvalidOperationException("Mistral 5 CPU generation supports one active sequence per model.");

        try
        {
            _decoder.Reset();
            return new HostReplaySequenceState(capacity, Info.HiddenSize, Forward, _decoder.Reset, Release);
        }
        catch
        {
            Release();
            throw;
        }

        void Forward(ReadOnlySpan<int> ids, Span<float> hidden, CancellationToken cancel)
        {
            int chunk = Capabilities.MaxPrefillChunk;
            for (int start = 0; start < ids.Length; start += chunk)
            {
                ReadOnlySpan<int> part = ids.Slice(start, Math.Min(chunk, ids.Length - start));
                using Tensor result = _decoder.Append(part, project: false, cancel, _image);
                result.AsReadOnlySpan<float>().CopyTo(hidden[(start * Info.HiddenSize)..]);
            }
        }

        void Release() => Interlocked.Exchange(ref _active, 0);
    }

    internal override bool InterruptibleDecode => true;

    /// <inheritdoc />
    protected override void ProjectRows(ReadOnlySpan<float> hidden, int rows, Span<float> logits) =>
        ProjectRows(hidden, rows, logits, CancellationToken.None);

    private protected override void ProjectRows(ReadOnlySpan<float> hidden, int rows, Span<float> logits, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using Tensor input = HostMath.Tensor(hidden, rows, Info.HiddenSize);
        using Tensor output = new(new TensorShape(rows, Info.VocabSize), DType.F32);
        _decoder.Project(output, input, cancel);
        output.AsReadOnlySpan<float>().CopyTo(logits);
    }

    /// <inheritdoc />
    protected override void DisposeModel()
    {
        if (_disposed) return;
        _disposed = true;
        _decoder.Dispose();
        _checkpoint.Dispose();
    }
}
