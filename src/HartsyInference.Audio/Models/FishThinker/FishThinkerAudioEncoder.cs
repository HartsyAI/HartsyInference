using HartsyInference.Audio.Layers;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.FishThinker;

/// <summary>One Realtime1-Mini Thinker audio stream. Encode successive complete one-second blocks serially.</summary>
public sealed class FishThinkerAudioEncoder : IDisposable
{
    /// <summary>One second of 16 kHz mono PCM.</summary>
    public const int StepSamples = 16000;

    /// <summary>Borrow this many samples from the next block to finish the last analysis frame.</summary>
    public const int Lookahead = 240;

    private const int Frames = 100;
    private const int Rows = 13;
    private const int History = 255;
    private readonly IBackend _backend;
    private readonly Qwen3AsrAudioEncoder _tower;
    private readonly StreamingEncoderAttention _stream;
    private readonly RopeFrequencyPlan _frequencies;
    private int _position;
    private int _disposed;

    /// <summary>Build the 32-layer tower. The caller owns the backend and must keep it alive until disposal.</summary>
    public FishThinkerAudioEncoder(IBackend backend) : this(backend, new Qwen3AsrAudioConfig
    {
        NumMelBins = 128, DownsampleHiddenSize = 480, DModel = 1280, Heads = 20, FfnDim = 5120,
        Layers = 32, NWindow = 50, NWindowInfer = 800, OutputDim = 2048, MaxSourcePositions = 32000
    })
    {
    }

    internal FishThinkerAudioEncoder(IBackend backend, Qwen3AsrAudioConfig config)
    {
        ArgumentNullException.ThrowIfNull(backend);
        config.Validate();
        if (config.ChunkFrames != Frames || config.NumMelBins != 128)
        {
            throw new ArgumentException("Thinker expects 128 mel bins and 100 frames per block.", nameof(config));
        }
        int width = config.DModel / config.Heads;
        _frequencies = RopeFrequencyPlan.Create(new RopeSpec { AxisDims = [width], Theta = 10000 });
        _backend = backend;
        _tower = new Qwen3AsrAudioEncoder(config);
        _stream = new StreamingEncoderAttention(config.Layers, config.Heads, width, Rows, History);
    }

    /// <summary>Checkpoint shapes relative to the audio_encoder prefix.</summary>
    public IEnumerable<(string Key, long[] Shape)> ExpectedWeights() => _tower.ExpectedWeights();

    /// <summary>Borrow the checkpoint tensors until disposal and start a fresh stream. Matrices default to F32.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, DType? matrixDType = null)
    {
        Reset();
        _tower.LoadWeights(weights, "audio_encoder", matrixDType);
    }

    /// <summary>Discard the previous call's audio history and restart rotary positions at zero.</summary>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _stream.Reset();
        _position = 0;
    }

    /// <summary>Consume a channel-major [128, 100] mel block. The caller owns the F32 [1, 13, 2048] embeddings.</summary>
    /// <remarks>Cancellation before processing preserves the stream. Failure or cancellation during inference
    /// invalidates the partially written history, so the next block starts a new stream.</remarks>
    public Tensor Encode(ReadOnlySpan<float> mel, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (mel.Length != _tower.Config.NumMelBins * Frames)
        {
            throw new ArgumentException("Expected one complete 128 by 100 mel block.", nameof(mel));
        }
        cancellationToken.ThrowIfCancellationRequested();
        using Tensor input = new(new TensorShape(_tower.Config.NumMelBins, Frames), DType.F32);
        mel.CopyTo(input.AsSpan<float>());
        // Evicting old keys does not rewind the rotary clock.
        Span<float> positions = stackalloc float[Rows];
        for (int i = 0; i < Rows; i++) positions[i] = _position + i;
        (Tensor cos, Tensor sin) = MultiAxisRopeTables.BuildTensors(_frequencies, positions, Rows,
            RopeAngleOrder.MultiplyByInverse, RopeTableLayout.InterleavedPair, 0, RopeTablePadding.Identity);
        using (cos)
        using (sin)
        {
            QkRotation rotation = new(QkRotationKind.InterleavedPairs, cos, sin, Rows);
            AttentionCallContext context = new() { QueryRotation = rotation, KeyRotation = rotation };
            Tensor? result = null;
            try
            {
                result = _tower.ForwardBlock(_backend, input, context, _stream, cancellationToken);
                cancellationToken.ThrowIfCancellationRequested();
                _position = checked(_position + Rows);
                _stream.Advance();
                return result;
            }
            catch
            {
                result?.Dispose();
                Reset();
                throw;
            }
        }
    }

    /// <summary>Release the layer caches, position table and any converted weights.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _stream.Dispose();
        _tower.Dispose();
    }
}
