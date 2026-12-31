using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Multimodal;

/// <summary>Inkling 2's variable-resolution ViT and two-layer adapter. Only the active block is decoded to F32.</summary>
public sealed partial class Inkling2VisionEncoder : IVlmImageEncoder
{
    private const string ProjectorType = "inkling2v";
    private readonly GgufLoader? _weights;
    private readonly IReadOnlyDictionary<string, Tensor>? _hf;
    private readonly int _hidden, _heads, _intermediate, _layers, _patch, _merge, _grid, _adapter;
    private readonly float _epsilon;
    private readonly RopeFrequencyPlan _rope;
    private int _disposed;

    private Inkling2VisionEncoder(GgufLoader weights)
    {
        _weights = weights;
        GgufMetadata metadata = weights.Metadata;
        if (!Matches(metadata))
            throw new InvalidDataException("Inkling 2 requires a clip.vision.projector_type=inkling2v sidecar.");
        _hidden = Dimension("embedding_length");
        _heads = Dimension("attention.head_count");
        _intermediate = Dimension("feed_forward_length");
        _layers = Dimension("block_count");
        _patch = Dimension("patch_size");
        _merge = Dimension("spatial_merge_size");
        Projection = Dimension("projection_dim");
        ImageSize = Dimension("image_size");
        _epsilon = metadata.GetFloat32("clip.vision.attention.layer_norm_epsilon");
        ImageMean = metadata.GetFloatArray("clip.vision.image_mean") ?? [];
        ImageStd = metadata.GetFloatArray("clip.vision.image_std") ?? [];
        _grid = Qwen3VlEncoder.PositionGrid(weights.Descriptors["v.position_embd.weight"].Shape.ElementCount, _hidden);
        _adapter = checked((int)weights.Descriptors["mm.1.weight"].Shape[1]);
        if (_adapter <= 0 || weights.Descriptors["mm.1.weight"].Shape != new TensorShape(checked(_hidden * _merge * _merge), _adapter)
            || weights.Descriptors["mm.2.weight"].Shape != new TensorShape(_adapter, Projection))
            throw new InvalidDataException("Invalid Inkling 2 vision projector dimensions.");
        _rope = ValidateAndPlan();
        TokensPerImage = TokenCount(ImageSize, ImageSize);

        int Dimension(string key)
        {
            int value = metadata.GetInteger("clip.vision." + key);
            return value > 0 ? value : throw new InvalidDataException("Missing Inkling 2 vision dimension: " + key);
        }
    }

    /// <inheritdoc/>
    public string Family => ProjectorType;

    /// <inheritdoc/>
    public int ImageSize { get; }

    /// <inheritdoc/>
    public float[] ImageMean { get; }

    /// <inheritdoc/>
    public float[] ImageStd { get; }

    /// <inheritdoc/>
    public int TokensPerImage { get; private set; }

    /// <summary>Width of a projected image token in the decoder.</summary>
    public int Projection { get; }

    /// <summary>Identifies the projector by header even when other sidecars share its directory.</summary>
    private static bool Matches(GgufMetadata metadata) =>
        (metadata.GetString("clip.vision.projector_type") ?? metadata.GetString("clip.projector_type")) == ProjectorType;

    /// <summary>Maps the GGUF companion. Returned embeddings are independent of its lifetime.</summary>
    public static Inkling2VisionEncoder Load(string path)
    {
        GgufLoader weights = new();
        try
        {
            weights.Load(path, reuseHeaders: true);
            return new Inkling2VisionEncoder(weights);
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    /// <summary>One decoder row per merged patch, including the right and lower partial patches.</summary>
    public int TokenCount(int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        int unit = checked(_patch * _merge);
        return checked(((width - 1) / unit + 1) * ((height - 1) / unit + 1));
    }

    /// <summary>Pads right and bottom with -1 in byte space before RGB normalization, as in Inkling2ImageProcessor.</summary>
    public Tensor PreprocessImage(ReadOnlySpan<byte> rgb, int width, int height, ReadOnlySpan<byte> alpha = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        if (rgb.Length != checked(width * height * 3))
            throw new ArgumentException("The RGB buffer does not match the image dimensions.", nameof(rgb));
        if (!alpha.IsEmpty && alpha.Length != width * height)
            throw new ArgumentException("The alpha plane does not match the image dimensions.", nameof(alpha));
        int unit = checked(_patch * _merge);
        int w = checked(((width - 1) / unit + 1) * unit), h = checked(((height - 1) / unit + 1) * unit);
        int plane = checked(w * h);
        Tensor result = new(new TensorShape(1, 3, h, w), DType.F32);
        Span<float> values = result.AsSpan<float>();
        for (int c = 0; c < 3; c++)
        {
            Span<float> channel = values.Slice(c * plane, plane);
            float mean = ImageMean[c] * 255f, std = ImageStd[c] * 255f;
            channel.Fill((-1f - mean) / std);
            for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int i = y * width + x, value = rgb[i * 3 + c];
                if (!alpha.IsEmpty)
                {
                    int background = ((y / 8 + x / 8) & 1) == 0 ? 204 : 153;
                    value = (value * alpha[i] + background * (255 - alpha[i]) + 127) / 255;
                }
                channel[y * w + x] = (value - mean) / std;
            }
        }
        return result;
    }

    /// <inheritdoc/>
    public Tensor Encode(IBackend backend, Tensor pixelValues) => Encode(backend, pixelValues, CancellationToken.None);

    /// <summary>Runs full attention independently per image and observes cancellation between blocks.</summary>
    public Tensor Encode(IBackend backend, Tensor pixelValues, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        cancel.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(pixelValues);
        TensorShape shape = pixelValues.Shape;
        int unit = checked(_patch * _merge);
        if (pixelValues.DType != DType.F32 || shape.Rank != 4 || shape[0] != 1 || shape[1] != 3
            || shape[2] <= 0 || shape[3] <= 0 || shape[2] % unit != 0 || shape[3] % unit != 0)
            throw new ArgumentException("Expected a normalized F32 RGB image on the merged patch grid.", nameof(pixelValues));
        int rows = checked((int)shape[2]) / _patch, cols = checked((int)shape[3]) / _patch;
        int length = checked(1 + rows * cols);
        using Tensor x0 = new(new TensorShape(1, length, _hidden), DType.F32);
        using Tensor x1 = new(x0.Shape, DType.F32);
        Embed(backend, x0, pixelValues, rows, cols);
        // The CLS row uses (0, 0). Both patch axes start at one, with width in the first half of the head.
        float[] positions = new float[checked(2 * length)];
        for (int i = 1; i < length; i++)
        {
            positions[2 * i] = (i - 1) % cols + 1;
            positions[2 * i + 1] = (i - 1) / cols + 1;
        }
        (Tensor cos, Tensor sin) = MultiAxisRopeTables.BuildTensors(_rope, positions, length,
            RopeAngleOrder.MultiplyByInverse, RopeTableLayout.InterleavedPrefix, 0, RopeTablePadding.Identity);
        using (cos)
        using (sin)
        {
            Tensor input = x0, output = x1;
            for (int block = 0; block < _layers; block++)
            {
                cancel.ThrowIfCancellationRequested();
                VisionTransformerOps.RunMappedBlock(backend, output, input, block, cos, sin, null, _heads, _intermediate,
                    _epsilon, ReadWeight, layerScale: true);
                (input, output) = (output, input);
            }
            cancel.ThrowIfCancellationRequested();
            using Tensor rowsWithCls = input.Reshape(new TensorShape(length, _hidden));
            using Tensor patches = rowsWithCls.SliceRows(1, length - 1);
            Tensor result = Project(backend, patches, rows, cols);
            TokensPerImage = (int)result.Shape[1];
            return result;
        }
    }

    private void Embed(IBackend backend, Tensor output, Tensor pixels, int rows, int cols)
    {
        using Tensor conv = ReadWeight("v.patch_embd.weight", new TensorShape(_hidden, 3, _patch, _patch));
        using Tensor patches = new(new TensorShape(1, _hidden, rows, cols), DType.F32);
        backend.Conv2D(patches, pixels, conv, null, _patch, _patch, 0, 0);
        using Tensor pos = ReadWeight("v.position_embd.weight", new TensorShape(_grid * _grid, _hidden));
        using Tensor posGrid = new(new TensorShape(1, _hidden, _grid, _grid), DType.F32);
        using Tensor resized = new(patches.Shape, DType.F32);
        backend.Transpose2D(posGrid, pos, _grid * _grid, _hidden);
        backend.InterpolateBilinear2D(resized, posGrid, alignCorners: false);
        backend.Add(patches, patches, resized);
        using Tensor flat = new(new TensorShape(1, rows * cols, _hidden), DType.F32);
        backend.Transpose2D(flat, patches, _hidden, rows * cols);
        using Tensor cls = ReadWeight("v.class_embd", new TensorShape(_hidden));
        using Tensor clsPos = ReadWeight("v.class_position_embd.weight", cls.Shape);
        using Tensor first = new(new TensorShape(1, 1, _hidden), DType.F32);
        backend.Add(first, cls, clsPos);
        using Tensor combined = new(output.Shape, DType.F32);
        backend.Concat(combined, [first, flat], dim: 1);
        using Tensor scale = ReadWeight("v.pre_ln.weight", cls.Shape);
        using Tensor bias = ReadWeight("v.pre_ln.bias", cls.Shape);
        backend.LayerNorm(output, combined, scale, bias, _epsilon);
        backend.Sync();
    }

    private Tensor Project(IBackend backend, Tensor input, int rows, int cols)
    {
        int width = checked(_hidden * _merge * _merge), tokens = rows / _merge * (cols / _merge);
        using Tensor nchw = new(new TensorShape(1, _hidden, rows, cols), DType.F32);
        backend.Transpose2D(nchw, input, rows * cols, _hidden);
        using Tensor merged = new(new TensorShape(1, tokens, width), DType.F32);
        PixelShuffles.PatchifyTokens(backend, merged, nchw, _merge, innerChannelFastest: true);
        using Tensor hidden = new(new TensorShape(1, tokens, _adapter), DType.F32);
        using Tensor activated = new(hidden.Shape, DType.F32);
        Linear("mm.1", hidden, merged, _adapter, width);
        backend.GeluErf(activated, hidden);
        Tensor output = new(new TensorShape(1, tokens, Projection), DType.F32);
        try
        {
            Linear("mm.2", output, activated, Projection, _adapter);
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }

        void Linear(string key, Tensor destination, Tensor source, int outputWidth, int inputWidth)
        {
            using Tensor weight = ReadWeight(key + ".weight", new TensorShape(outputWidth, inputWidth));
            bool hasBias = _weights?.Descriptors.ContainsKey(key + ".bias") ?? _hf!.ContainsKey(HfKey(key + ".bias"));
            using Tensor? bias = hasBias ? ReadWeight(key + ".bias", new TensorShape(outputWidth)) : null;
            backend.Linear(destination, source, weight, bias);
            backend.Sync();
        }
    }

    private Tensor ReadWeight(string name, TensorShape shape) => _weights is not null
        ? VisionTransformerOps.ReadGgufWeight(_weights, name, shape)
        : ReadHfWeight(name, shape);

    private RopeFrequencyPlan ValidateAndPlan()
    {
        if (_hidden <= 0 || _heads <= 0 || _hidden % _heads != 0 || _hidden / _heads % 4 != 0 || _intermediate <= 0
            || _layers <= 0 || _patch <= 0 || _merge <= 0 || _grid <= 0 || _adapter <= 0 || Projection <= 0
            || !(_epsilon > 0 && float.IsFinite(_epsilon)) || ImageMean.Length != 3 || ImageStd.Length != 3
            || ImageMean.Any(value => !float.IsFinite(value)) || ImageStd.Any(value => !float.IsFinite(value) || value <= 0))
            throw new InvalidDataException("Invalid Inkling 2 vision dimensions or normalization.");
        int halfHead = _hidden / _heads / 2;
        return RopeFrequencyPlan.Create(new RopeSpec { AxisDims = [halfHead, halfHead], Theta = 10000 });
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0) _weights?.Dispose();
    }
}
