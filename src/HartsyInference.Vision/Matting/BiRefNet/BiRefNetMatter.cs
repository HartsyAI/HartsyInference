using HartsyInference.Core.Imaging;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.Vision.Codec;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Trimap-free person/foreground matting with BiRefNet, v1 (Swin) or v2 (DINOv3), told apart by the checkpoint:
/// an image in, a soft alpha matte out at the source resolution. Pre- and post-processing follow the upstream
/// BiRefNet usage: bilinear resize to the checkpoint's input size (antialiased, as torchvision does on PIL images), 8-bit quantization,
/// ImageNet normalization; sigmoid of the logits, truncated to 8 bits, then a bicubic resize back to the source size.
/// Pure C#: the weight dictionary comes from <c>BiRefNetCheckpointConverter</c> and is loaded once per model.</summary>
/// <param name="inputSize">The size the checkpoint was trained at; 1024 × 1024 when omitted.</param>
public sealed class BiRefNetMatter(BiRefNetInputSize? inputSize = null) : IDisposable
{
    private static readonly float[] ImageNetMean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] ImageNetStd = [0.229f, 0.224f, 0.225f];

    private readonly BiRefNetInputSize _inputSize = inputSize ?? BiRefNetInputSize.Default;
    private IBiRefNetNetwork? _network;
    private int _disposed;

    /// <summary>Loads the converted weight dictionary. Call once before <see cref="Matte"/>. A load that throws leaves the matter as it was: without a
    /// network, or with the one loaded before.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> converted)
    {
        ArgumentNullException.ThrowIfNull(converted);
        IBiRefNetNetwork network = BiRefNetCheckpointConverter.IsV2(converted) ? new BiRefNetV2Model() : new BiRefNetModel();
        try
        {
            network.LoadWeights(converted);
        }
        catch
        {
            network.Dispose();
            throw;
        }
        _network?.Dispose();
        _network = network;
    }

    /// <summary>Foreground alpha for interleaved RGB24 pixels, row-major <c>height × width</c>, in [0, 1].</summary>
    public float[] Matte(IBackend backend, ReadOnlySpan<byte> rgb, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (width <= 0 || height <= 0)
            throw new ArgumentException($"Image dimensions must be positive; got {width}x{height}.");
        if (rgb.Length < (long)width * height * 3)
            throw new ArgumentException($"RGB buffer holds {rgb.Length} bytes; a {width}x{height} image needs {(long)width * height * 3}.", nameof(rgb));

        (int inputWidth, int inputHeight) = _inputSize.For(width, height);
        using Tensor pixels = Preprocess(rgb, width, height, inputWidth, inputHeight);
        using Tensor logits = Network.Forward(backend, pixels);
        return Postprocess(logits, width, height);
    }

    /// <summary>Foreground alpha in [0, 1] at the source size, for the HairDeck preprocessing: RGB / 255 resized bilinearly to
    /// <paramref name="inputSize"/>² without antialiasing, ImageNet normalisation, float sigmoid, bilinear back to the source size.</summary>
    public unsafe float[] MatteFloat(IBackend backend, ReadOnlySpan<byte> rgb, int width, int height, int inputSize)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (width <= 0 || height <= 0 || inputSize <= 0)
            throw new ArgumentException($"Image and input sizes must be positive; got {width}x{height} at {inputSize}.");
        if (rgb.Length < (long)width * height * 3)
            throw new ArgumentException($"RGB buffer holds {rgb.Length} bytes; a {width}x{height} image needs {(long)width * height * 3}.", nameof(rgb));

        int plane = inputSize * inputSize;
        float[] source = new float[(long)width * height];
        float[] resized = new float[plane];
        using Tensor pixels = new(new TensorShape(1, 3, inputSize, inputSize), DType.F32);
        float* op = (float*)pixels.DataPointer;
        for (int c = 0; c < 3; c++)
        {
            for (int i = 0; i < source.Length; i++)
                source[i] = rgb[i * 3 + c] / 255f;
            Resample.BilinearPlaneF32(source, width, height, resized, inputSize, inputSize);
            for (int i = 0; i < plane; i++)
                op[c * plane + i] = (resized[i] - ImageNetMean[c]) / ImageNetStd[c];
        }

        using Tensor logits = Network.Forward(backend, pixels);
        float* lp = (float*)logits.DataPointer;
        for (int i = 0; i < plane; i++)
            resized[i] = 1f / (1f + MathF.Exp(-lp[i]));

        float[] matte = new float[(long)width * height];
        Resample.BilinearPlaneF32(resized, inputSize, inputSize, matte, width, height);
        return matte;
    }

    /// <summary>Resize to the network input, quantize to 8 bits, scale to [0,1] and normalize per channel: <c>[1,3,inputHeight,inputWidth]</c>.</summary>
    internal static unsafe Tensor Preprocess(ReadOnlySpan<byte> rgb, int width, int height, int inputWidth, int inputHeight)
    {
        int plane = inputWidth * inputHeight;
        byte[] hwc = new byte[plane * 3];
        Resample.BilinearPil8(rgb[..(width * height * 3)], width, height, 3, hwc, inputWidth, inputHeight);

        Tensor pixels = new(new TensorShape(1, 3, inputHeight, inputWidth), DType.F32);
        float* op = (float*)pixels.DataPointer;
        for (int i = 0; i < plane; i++)
            for (int c = 0; c < 3; c++)
                op[c * plane + i] = (hwc[i * 3 + c] / 255f - ImageNetMean[c]) / ImageNetStd[c];
        return pixels;
    }

    /// <summary>Sigmoid, truncation to 8 bits (torchvision's <c>ToPILImage</c>), then a bicubic antialiased resize to the
    /// source size, rounded back to 8 bits and returned as <c>byte/255</c>.</summary>
    internal static unsafe float[] Postprocess(Tensor logits, int width, int height)
    {
        int inputHeight = (int)logits.Shape[2], inputWidth = (int)logits.Shape[3];
        float* lp = (float*)logits.DataPointer;
        byte[] quantized = new byte[inputWidth * inputHeight];
        for (int i = 0; i < quantized.Length; i++)
        {
            float prob = 1f / (1f + MathF.Exp(-lp[i]));
            quantized[i] = (byte)MathF.Floor(prob * 255f);
        }

        byte[] resized = new byte[(long)width * height];
        Resample.BicubicPil8(quantized, inputWidth, inputHeight, 1, resized, width, height);
        float[] matte = new float[resized.Length];
        for (int i = 0; i < matte.Length; i++)
            matte[i] = resized[i] / 255f;
        return matte;
    }

    /// <summary>Raw logits <c>[1,1,H,W]</c> for a preprocessed input. Exposed for parity checks against the reference.</summary>
    /// <param name="tap">Receives each stage's output (see <see cref="BiRefNetModel.Forward"/>).</param>
    internal Tensor Logits(IBackend backend, Tensor pixels, Action<string, Tensor>? tap = null) => Network.Forward(backend, pixels, tap);

    private IBiRefNetNetwork Network => _network ?? throw new InvalidOperationException("Call LoadWeights first.");

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _network?.Dispose();
        GC.SuppressFinalize(this);
    }
}
