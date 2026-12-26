using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.Vision.Dinov2;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Engine.Services;

/// <summary>Dense features from a local 360-JEPA-C or 360-JEPA-P ViT-L/16 student checkpoint.</summary>
/// <remarks>Uses an exclusive, caller-owned backend until disposal. The original DINOv3 licence applies.
/// Supply the released PyTorch state dictionary directly. No base encoder or executable model code is needed.</remarks>
public sealed class PanoramaFeatureService : IDisposable
{
    /// <summary>Number of longitude patches in one full turn.</summary>
    public const int Columns = 32;

    /// <summary>Number of latitude patches from top to bottom.</summary>
    public const int Rows = 16;

    /// <summary>Width of one patch descriptor after the final layer norm.</summary>
    public const int Channels = 1024;

    private const int PatchSize = 16;
    private readonly IBackend _backend;
    private readonly PytorchPickleLoader _loader = new();
    private readonly Dinov3VisionEncoder _encoder = new(Dinov2Preset.V3Large16);
    private readonly object _gate = new();
    private bool _disposed;

    /// <summary>Read the original local student checkpoint and stage its weights once for repeated panoramas.</summary>
    public PanoramaFeatureService(IBackend backend, string checkpoint)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpoint);
        _backend = backend;
        try
        {
            _loader.Load(checkpoint);
            _encoder.LoadWeights(_loader.GetAllTensors(), "body");
            _backend.PreloadWeights(_encoder.EnumerateWeights());
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Encode a 512 × 256 equirectangular RGB24 panorama into row-major [16, 32, 1024] descriptors.
    /// The alpha plane is ignored. Set <paramref name="firstColumn"/> to the original patch now at the left edge
    /// to align a rotated view to the original grid. A left shift of 128 pixels corresponds to 8. Offsets wrap.</summary>
    public void Encode(ImageData panorama, Span<float> destination, int firstColumn = 0)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Validate(panorama, destination.Length);
            using Tensor pixels = Dinov2ImagePreprocessor.Normalize(panorama.Rgb, panorama.Width, panorama.Height);
            using Tensor tokens = _encoder.Encode(_backend, pixels);
            _backend.Sync();
            int prefix = 1 + _encoder.Preset.NumRegisterTokens;
            Align(tokens.AsReadOnlySpan<float>()[(prefix * Channels)..], destination, firstColumn);
        }
    }

    internal static void Validate(ImageData panorama, int length)
    {
        ArgumentNullException.ThrowIfNull(panorama);
        if (panorama.Width != Columns * PatchSize || panorama.Height != Rows * PatchSize ||
            panorama.Rgb?.Length != panorama.Width * panorama.Height * 3)
            throw new ArgumentException("Expected a 512 × 256 RGB24 panorama.", nameof(panorama));
        if (length != Rows * Columns * Channels)
            throw new ArgumentException($"Expected {Rows * Columns * Channels} patch values.", nameof(length));
    }

    internal static void Align(ReadOnlySpan<float> patches, Span<float> destination, int firstColumn)
    {
        int shift = ((firstColumn % Columns + Columns) % Columns) * Channels;
        if (shift == 0)
        {
            patches.CopyTo(destination);
            return;
        }

        const int stride = Columns * Channels;
        for (int row = 0; row < Rows; row++)
        {
            ReadOnlySpan<float> source = patches.Slice(row * stride, stride);
            Span<float> target = destination.Slice(row * stride, stride);
            source[^shift..].CopyTo(target);
            source[..^shift].CopyTo(target[shift..]);
        }
    }

    /// <summary>Release only this encoder's weights. The caller still owns the backend.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            try
            {
                _backend.FreeWeights(_encoder.EnumerateWeights());
            }
            finally
            {
                _encoder.Dispose();
                _loader.Dispose();
            }
        }
    }
}
