using HartsyInference.Audio.Models.ControlFoley;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>GroovaMusic MSVAE synthesis from 25 Hz latent frames to stereo at 48 kHz.</summary>
public sealed class GroovaMusicDecoder : IDisposable
{
    private const int Channels = 64, Window = 750, Halo = 50;
    private readonly ControlFoleyBigVgan _vocoder;
    private bool _disposed;

    /// <summary>Loads the decoder.* tensors from msvae/model.safetensors. Keep the F32 checkpoint alive until disposal.</summary>
    public GroovaMusicDecoder(IReadOnlyDictionary<string, Tensor> weights) : this(weights, new ControlFoleyBigVganConfig
    {
        NumMels = Channels, OutputChannels = 2, UpsampleInitialChannel = 1536,
        UpsampleRates = [5, 4, 4, 3, 2, 2, 2], UpsampleKernelSizes = [9, 8, 8, 5, 4, 4, 4],
        ResblockKernelSizes = [3, 7, 11], ResblockDilations = [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    })
    {
    }

    /// <summary>Uses the same assembly with a smaller vocoder for synthetic tests.</summary>
    internal GroovaMusicDecoder(IReadOnlyDictionary<string, Tensor> weights, ControlFoleyBigVganConfig config)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _vocoder = new ControlFoleyBigVgan(config);
        try
        {
            _vocoder.LoadWeights(weights, "decoder.");
        }
        catch
        {
            _vocoder.Dispose();
            throw;
        }
    }

    /// <summary>Weights that can leave the device while producing latent patches.</summary>
    internal IEnumerable<Tensor> Weights => _vocoder.Weights;

    /// <summary>Decodes F32 [frames, 64] to two channels in [-1, 1], retaining 1920 samples per frame.</summary>
    public (float[] Left, float[] Right) Decode(IBackend backend, Tensor latents, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(latents);
        if (latents.DType != DType.F32 || latents.Shape.Rank != 2 || latents.Shape[1] != Channels || latents.Shape[0] < 1)
            throw new ArgumentException("Expected nonempty F32 [frames, 64] latents.", nameof(latents));
        cancel.ThrowIfCancellationRequested();
        int frames = checked((int)latents.Shape[0]);
        int hop = _vocoder.HopLength;
        int samples = checked(frames * hop);
        float[] left = new float[samples], right = new float[samples];
        // A whole short clip has no seams. Longer clips drop both context margins at interior joins.
        int stride = frames <= Window ? frames : Window - 2 * Halo;
        for (int start = 0; start < frames; start += stride)
        {
            cancel.ThrowIfCancellationRequested();
            int end = Math.Min(start + stride, frames);
            int first = Math.Max(0, start - Halo);
            int count = Math.Min(frames, end + Halo) - first;
            using Tensor rows = latents.SliceRows(first, count);
            using Tensor input = new(new TensorShape(1, Channels, count), DType.F32);
            backend.Transpose2D(input, rows, count, Channels);
            using Tensor stereo = _vocoder.Forward(backend, input, null, cancel);
            ReadOnlySpan<float> pcm = stereo.AsReadOnlySpan<float>();
            int offset = (start - first) * hop, length = (end - start) * hop;
            pcm.Slice(offset, length).CopyTo(left.AsSpan(start * hop));
            pcm.Slice(count * hop + offset, length).CopyTo(right.AsSpan(start * hop));
        }
        return (left, right);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _disposed = true;
        _vocoder.Dispose();
    }
}
