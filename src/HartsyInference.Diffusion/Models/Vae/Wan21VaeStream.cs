using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Vae;

/// <summary>One ordered Wan 2.1 encode or decode sequence. Keep the model weights and backend alive and unchanged
/// until disposal. Each stream owns its causal history. Open a fresh stream for each new clip.</summary>
public sealed class Wan21VaeStream : IDisposable
{
    private readonly IBackend _backend;
    private readonly bool _encode;
    private readonly Func<IBackend, Tensor, Wan22StreamCache, Tensor> _forward;
    private readonly Wan22StreamCache _cache = new();
    private readonly object _gate = new();
    private long _height;
    private long _width;
    private bool _disposed;

    internal Wan21VaeStream(IBackend backend, bool encode, Func<IBackend, Tensor, Wan22StreamCache, Tensor> forward)
    {
        ArgumentNullException.ThrowIfNull(backend);
        _backend = backend;
        _encode = encode;
        _forward = forward;
    }

    /// <summary>Borrow one F32 input and return a caller-owned F32 result. Encode one RGB frame first, then four
    /// at a time, each yielding one latent frame. Decode one latent frame at a time to recover one RGB frame first,
    /// then four. Rejected inputs and pre-cancellation leave history unchanged. Cancellation is checked at chunk
    /// boundaries. An interrupted or failed forward closes the stream.</summary>
    public Tensor Push(Tensor input, CancellationToken cancellationToken = default)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ArgumentNullException.ThrowIfNull(input);
            cancellationToken.ThrowIfCancellationRequested();
            TensorShape shape = input.Shape;
            int channels = _encode ? 3 : 16;
            int frames = _encode && _height != 0 ? 4 : 1;
            if (input.DType != DType.F32 || shape.Rank != 5 || shape[0] != 1 || shape[1] != channels ||
                shape[2] != frames || shape[3] <= 0 || shape[4] <= 0)
                throw new ArgumentException($"Expected F32 [1,{channels},{frames},H,W], got {input.DType} {shape}.", nameof(input));
            if (_encode && (shape[3] % 8 != 0 || shape[4] % 8 != 0))
                throw new ArgumentException("RGB height and width must be divisible by eight.", nameof(input));
            if (_height != 0 && (shape[3] != _height || shape[4] != _width))
                throw new ArgumentException("Spatial dimensions changed within the clip.", nameof(input));

            _cache.NewFrame();
            try
            {
                Tensor result = _forward(_backend, input, _cache);
                if (cancellationToken.IsCancellationRequested)
                {
                    result.Dispose();
                    cancellationToken.ThrowIfCancellationRequested();
                }
                _height = shape[3];
                _width = shape[4];
                return result;
            }
            catch
            {
                Dispose();
                throw;
            }
        }
    }

    /// <summary>Releases the cached temporal context without disposing the model, backend or returned tensors.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            _cache.Dispose();
        }
    }
}
