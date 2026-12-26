using HartsyInference.Audio.Models.Moonshine;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.FishAtd;

/// <summary>Realtime1-Mini ATD audio tower. Each history produces four embeddings for the language model.</summary>
public sealed class FishAtdAudioEncoder : IDisposable
{
    private const int Rows = 39;
    private readonly Qwen3AsrAudioEncoder _tower;
    private readonly Tensor _cos;
    private readonly Tensor _sin;
    private readonly Tensor _mask;
    private readonly AttentionCallContext _attention;
    private int _disposed;

    /// <summary>Construct the 32-layer ATD tower. Load the audio_encoder weights before encoding.</summary>
    public FishAtdAudioEncoder() : this(new Qwen3AsrAudioConfig
    {
        NumMelBins = FishAtdMelStream.Channels, DownsampleHiddenSize = 480, DModel = 1280, Heads = 20,
        FfnDim = 5120, Layers = 32, NWindow = 50, NWindowInfer = 800, OutputDim = 2560, MaxSourcePositions = 32000
    })
    {
    }

    /// <summary>Allows reduced widths and layer counts for numerical tests with the same window geometry.</summary>
    internal FishAtdAudioEncoder(Qwen3AsrAudioConfig config)
    {
        config.Validate();
        int width = config.DModel / config.Heads;
        if (config.NWindow != 50 || (width & 1) != 0 || config.MaxSourcePositions < Rows)
        {
            throw new ArgumentException("ATD requires 100-frame blocks, paired rotary channels and 39 positions.", nameof(config));
        }
        _tower = new Qwen3AsrAudioEncoder(config);
        // The 255-token left context covers all three 13-row blocks. Positions continue across block edges.
        _mask = WhisperOps.BuildCausalMask(Rows);
        (float[] cos, float[] sin) = RotaryEmbedding.GetTables(width, 10000f, Rows);
        _cos = new Tensor(new TensorShape(Rows, width), DType.F32);
        _sin = new Tensor(new TensorShape(Rows, width), DType.F32);
        RopeTableExpander.Expand(cos, sin, Rows, width, RopeTableLayout.InterleavedPair, 0, RopeTablePadding.Identity,
            _cos.AsSpan<float>(), _sin.AsSpan<float>());
        QkRotation rotation = new(QkRotationKind.InterleavedPairs, _cos, _sin, Rows);
        _attention = new AttentionCallContext { QueryRotation = rotation, KeyRotation = rotation, Bias = _mask };
    }

    /// <summary>Required tensor names relative to audio_encoder and their checkpoint shapes.</summary>
    public IEnumerable<(string Key, long[] Shape)> ExpectedWeights() => _tower.ExpectedWeights();

    /// <summary>Borrow the checkpoint tensors for the lifetime of the tower. Matrix precision defaults to F32.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, DType? matrixDType = null)
        => _tower.LoadWeights(weights, "audio_encoder", matrixDType);

    /// <summary>Encode the channel-major history returned by <see cref="FishAtdMelStream.Append"/>.
    /// The caller owns the returned F32 tensor of shape [1, 4, 2560].</summary>
    public Tensor Encode(IBackend backend, ReadOnlySpan<float> history)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        int bins = _tower.Config.NumMelBins;
        if (history.Length != bins * FishAtdMelStream.HistoryFrames)
        {
            throw new ArgumentException("Expected a full 300-frame mel history.", nameof(history));
        }
        using Tensor mel = new(new TensorShape(bins, FishAtdMelStream.HistoryFrames), DType.F32);
        history.CopyTo(mel.AsSpan<float>());
        return _tower.ForwardRotary(backend, mel, FishAtdMelStream.HistoryFrames, _attention, [35, 36, 37, 38]);
    }

    /// <summary>Release the attention tables and converted weights.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _tower.Dispose();
        _mask.Dispose();
        _cos.Dispose();
        _sin.Dispose();
    }
}
