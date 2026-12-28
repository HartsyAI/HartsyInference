using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Multimodal;

/// <summary>Native GGUF vision tower and image adapter for Muse Glimmer 1.5.</summary>
public sealed class MuseGlimmerVisionEncoder : IVlmImageEncoder
{
    private const int GlobalInterval = 4;
    private const int DefaultImageTokenLimit = 1024;
    private readonly GgufLoader _weights;
    private readonly int _hidden, _heads, _intermediate, _layers, _patch, _merge, _posGrid, _projection;
    private readonly float _epsilon;
    private readonly RopeFrequencyPlan _rope;

    private MuseGlimmerVisionEncoder(GgufLoader weights)
    {
        _weights = weights;
        GgufMetadata metadata = weights.Metadata;
        if (metadata.GetString("clip.vision.projector_type") != "muse-glimmer-1.5")
            throw new InvalidDataException("The vision sidecar is not a Muse Glimmer 1.5 projector.");
        _hidden = ReadDimension("embedding_length");
        _heads = ReadDimension("attention.head_count");
        _intermediate = ReadDimension("feed_forward_length");
        _layers = ReadDimension("block_count");
        _patch = ReadDimension("patch_size");
        _merge = ReadDimension("spatial_merge_size");
        _projection = ReadDimension("projection_dim");
        ImageSize = ReadDimension("image_size");
        ImageMean = metadata.GetFloatArray("clip.vision.image_mean") ?? throw new InvalidDataException("Image mean is missing.");
        ImageStd = metadata.GetFloatArray("clip.vision.image_std") ?? throw new InvalidDataException("Image std is missing.");
        _epsilon = metadata.GetFloat32("clip.vision.attention.layer_norm_epsilon");
        if (_hidden % _heads != 0 || (_hidden / _heads) % 4 != 0 || !float.IsFinite(_epsilon) || _epsilon <= 0
            || ImageMean.Length != 3 || ImageStd.Length != 3 || ImageMean.Any(value => !float.IsFinite(value))
            || ImageStd.Any(value => !float.IsFinite(value) || value <= 0))
            throw new InvalidDataException("Invalid Muse Glimmer vision dimensions or normalization.");
        if (!weights.Descriptors.TryGetValue("v.position_embd.weight", out GgufTensorDescriptor? positions))
            throw new InvalidDataException("Muse Glimmer vision position weights are missing.");
        _posGrid = Qwen3VlEncoder.PositionGrid(positions.Shape.ElementCount, _hidden);
        int halfHead = _hidden / _heads / 2;
        _rope = RopeFrequencyPlan.Create(new RopeSpec { AxisDims = [halfHead, halfHead], Theta = 10000 });
        int side = ImageSize / checked(_patch * _merge);
        TokensPerImage = checked(side * side);
    }

    /// <inheritdoc/>
    public string Family => "muse-glimmer-1.5";

    /// <inheritdoc/>
    public int ImageSize { get; }

    /// <inheritdoc/>
    public float[] ImageMean { get; }

    /// <inheritdoc/>
    public float[] ImageStd { get; }

    /// <inheritdoc/>
    public int TokensPerImage { get; private set; }

    /// <summary>Opens the sidecar with weights mapped and converts only the active block during encoding.</summary>
    public static MuseGlimmerVisionEncoder Load(string path)
    {
        GgufLoader weights = new();
        try
        {
            weights.Load(path, reuseHeaders: true);
            return new MuseGlimmerVisionEncoder(weights);
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    /// <summary>Applies the publisher's ratio-based Lanczos resize and channel normalization to a decoded RGB image.</summary>
    public Tensor PreprocessImage(ReadOnlySpan<byte> rgb, int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        if (rgb.Length != checked(width * height * 3))
            throw new ArgumentException("The RGB buffer size must match the input image dimensions.", nameof(rgb));
        (int outWidth, int outHeight) = ResizeTarget(width, height, checked(_patch * _merge), DefaultImageTokenLimit);
        byte[] resized = new byte[checked(outWidth * outHeight * 3)];
        Resample.LanczosPil8(rgb, width, height, 3, resized, outWidth, outHeight);
        Tensor result = new(new TensorShape(1, 3, outHeight, outWidth), DType.F32);
        Span<float> pixels = result.AsSpan<float>();
        int plane = outHeight * outWidth;
        for (int channel = 0; channel < 3; channel++)
        {
            Span<float> dest = pixels.Slice(channel * plane, plane);
            float mean = ImageMean[channel], std = ImageStd[channel];
            for (int i = 0; i < plane; i++)
                dest[i] = (resized[3 * i + channel] / 255f - mean) / std;
        }
        return result;
    }

    /// <summary>Selects a merged patch grid under the token limit with minimum aspect-ratio error.</summary>
    internal static (int Width, int Height) ResizeTarget(int width, int height, int unit, int maxTokens)
    {
        double cols = width / (double)unit, rows = height / (double)unit;
        if (cols * rows > maxTokens)
        {
            double ratio = cols / rows;
            rows = Math.Sqrt(maxTokens / ratio);
            cols = rows * ratio;
        }
        int bestWidth = 0, bestHeight = 0;
        double bestDistance = double.PositiveInfinity;
        double aspect = height / (double)width;
        for (int y = (int)Math.Floor(rows); y <= Math.Ceiling(rows); y++)
        for (int x = (int)Math.Floor(cols); x <= Math.Ceiling(cols); x++)
        {
            if (x < 1 || y < 1 || (long)x * y > maxTokens) continue;
            double distance = Math.Abs(y / (double)x - aspect);
            if (distance > bestDistance || distance == bestDistance && x * y <= bestWidth * bestHeight) continue;
            bestWidth = x;
            bestHeight = y;
            bestDistance = distance;
        }
        if (bestWidth == 0)
        {
            bestWidth = Math.Clamp((int)Math.Round(cols, MidpointRounding.AwayFromZero), 1, maxTokens);
            bestHeight = Math.Clamp((int)Math.Round(rows, MidpointRounding.AwayFromZero), 1, maxTokens / bestWidth);
        }
        return (checked(bestWidth * unit), checked(bestHeight * unit));
    }

    /// <inheritdoc/>
    public Tensor Encode(IBackend backend, Tensor pixelValues) => Encode(backend, pixelValues, CancellationToken.None);

    /// <summary>Encodes an image while observing cancellation between transformer blocks.</summary>
    public Tensor Encode(IBackend backend, Tensor pixelValues, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(pixelValues);
        TensorShape shape = pixelValues.Shape;
        int unit = _patch * _merge;
        if (pixelValues.DType != DType.F32 || shape.Rank != 4 || shape[0] != 1 || shape[1] != 3
            || shape[2] <= 0 || shape[3] <= 0 || shape[2] % unit != 0 || shape[3] % unit != 0
            || shape[2] / unit * (shape[3] / unit) > DefaultImageTokenLimit)
            throw new ArgumentException("Expected a normalized F32 RGB image on the merged patch grid.", nameof(pixelValues));
        int rows = (int)shape[2] / _patch, cols = (int)shape[3] / _patch, patches = rows * cols;
        int tokens = patches / (_merge * _merge);
        TensorShape flatShape = new(1, patches, _hidden);
        using Tensor x0 = new(flatShape, DType.F32);
        using Tensor x1 = new(flatShape, DType.F32);
        Embed(backend, x0, pixelValues, rows, cols);
        float[] positions = new float[2 * patches];
        for (int i = 0; i < patches; i++)
        {
            positions[2 * i] = i % cols + 1;
            positions[2 * i + 1] = i / cols + 1;
        }
        (Tensor cos, Tensor sin) = MultiAxisRopeTables.BuildTensors(_rope, positions, patches,
            RopeAngleOrder.MultiplyByInverse, RopeTableLayout.InterleavedPrefix, 0, RopeTablePadding.Identity);
        using (cos)
        using (sin)
        using (Tensor? mask = BuildWindowMask(rows, cols, _posGrid))
        {
            Tensor input = x0, output = x1;
            for (int block = 0; block < _layers; block++)
            {
                cancel.ThrowIfCancellationRequested();
                Tensor? blockMask = (block + 1) % GlobalInterval == 0 || block + 1 == _layers ? null : mask;
                RunBlock(backend, output, input, block, cos, sin, blockMask);
                (input, output) = (output, input);
            }
            cancel.ThrowIfCancellationRequested();
            Normalize(backend, output, input, "v.post_ln");
            Tensor result = Project(backend, output, rows, cols, tokens);
            TokensPerImage = tokens;
            return result;
        }
    }

    /// <summary>Bounds live CPU projector storage for the same resized grid used by the encoder.</summary>
    internal (int Tokens, long ScratchBytes) CpuImageWorkspace(int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        int unit = checked(_patch * _merge);
        (int outWidth, int outHeight) = ResizeTarget(width, height, unit, DefaultImageTokenLimit);
        checked
        {
            int rows = outHeight / _patch, columns = outWidth / _patch;
            long patches = (long)rows * columns;
            int tokens = (int)(patches / (_merge * _merge));
            long hiddenPixels = patches * _hidden;
            long pixels = (long)outWidth * outHeight * 3;
            // PIL may use either pass order. Only the resized RGB data survives into F32 normalization.
            long resize = 2 * pixels + 3L * Math.Max((long)outWidth * height, (long)width * outHeight)
                + ResizeTaps(width, outWidth) + ResizeTaps(height, outHeight);
            long preprocess = Math.Max(resize, 5 * pixels);
            long embed = (6 * hiddenPixels + (long)_posGrid * _posGrid * _hidden + pixels
                + 3L * (rows + columns)) * sizeof(float)
                + Converted("v.patch_embd.") + Converted("v.position_embd.") + Converted("v.pre_ln.");
            long mask = rows > _posGrid || columns > _posGrid ? patches * patches : 0;
            long ropeAndMask = (mask + patches * (2 + 2L * (_hidden / _heads))) * sizeof(float);
            long blockWeights = 0;
            for (int block = 0; block < _layers; block++)
                blockWeights = Math.Max(blockWeights, Converted($"v.blk.{block}."));
            long blockWork = Math.Max(9 * hiddenPixels + patches * Math.Max(1, CpuParallel.MaxThreads),
                5 * hiddenPixels + 2 * patches * _intermediate);
            long tower = ropeAndMask + Math.Max(blockWeights + blockWork * sizeof(float),
                Converted("v.post_ln.") + 2 * hiddenPixels * sizeof(float));
            int adapter = ProjectionRows("mm.0.weight"), second = ProjectionRows("mm.1.weight");
            long projectWeights = Math.Max(Converted("mm.0."), Math.Max(Converted("mm.1."), Converted("mm.2.")));
            long project = ropeAndMask + projectWeights
                + (4 * hiddenPixels + tokens * (2L * adapter + 2L * second + _projection)) * sizeof(float);
            return (tokens, Math.Max(preprocess, pixels * sizeof(float) + Math.Max(embed, Math.Max(tower, project))));
        }

        long Converted(string prefix) => _weights.Descriptors.Values
            .Where(weight => weight.DType != DType.F32 && weight.Name.StartsWith(prefix, StringComparison.Ordinal))
            .Sum(weight => checked(weight.Shape.ElementCount * sizeof(float)));

        static long ResizeTaps(int source, int target)
        {
            // Radius three, widened on downscale, with two int index arrays and a double tap buffer.
            long taps = checked(2 * (3L * Math.Max(source, target) + target - 1) / target + 3);
            return checked((target * (2 + taps)) * sizeof(int) + taps * sizeof(double));
        }
    }

    private void Embed(IBackend backend, Tensor output, Tensor pixelValues, int rows, int cols)
    {
        using Tensor tap0 = ReadWeight("v.patch_embd.weight", new TensorShape(_hidden, 3, _patch, _patch));
        using Tensor tap1 = ReadWeight("v.patch_embd.weight.1", tap0.Shape);
        TensorShape shape = new(1, _hidden, rows, cols);
        using Tensor lhs = new(shape, DType.F32);
        using Tensor rhs = new(shape, DType.F32);
        backend.Conv2D(lhs, pixelValues, tap0, null, _patch, _patch, 0, 0);
        backend.Conv2D(rhs, pixelValues, tap1, null, _patch, _patch, 0, 0);
        backend.Add(lhs, lhs, rhs);

        using Tensor pos = ReadWeight("v.position_embd.weight", new TensorShape(_posGrid * _posGrid, _hidden));
        using Tensor posNchw = new(new TensorShape(1, _hidden, _posGrid, _posGrid), DType.F32);
        using Tensor posInterpolated = new(shape, DType.F32);
        backend.Transpose2D(posNchw, pos, _posGrid * _posGrid, _hidden);
        backend.InterpolateBilinear2D(posInterpolated, posNchw, alignCorners: false);
        backend.Add(lhs, lhs, posInterpolated);
        using Tensor flat = new(output.Shape, DType.F32);
        backend.Transpose2D(flat, lhs, _hidden, rows * cols);
        Normalize(backend, output, flat, "v.pre_ln");
    }

    private static Tensor? BuildWindowMask(int rows, int cols, int window)
    {
        if (rows <= window && cols <= window) return null;
        int patches = rows * cols;
        Tensor mask = new(new TensorShape(1, 1, patches, patches), DType.F32);
        Span<float> values = mask.AsSpan<float>();
        for (int q = 0; q < patches; q++)
        {
            int y = q / cols / window, x = q % cols / window;
            Span<float> row = values.Slice(q * patches, patches);
            row.Fill(float.NegativeInfinity);
            int width = Math.Min(window, cols - x * window);
            for (int ky = y * window; ky < Math.Min((y + 1) * window, rows); ky++)
                row.Slice(ky * cols + x * window, width).Clear();
        }
        return mask;
    }

    private void RunBlock(IBackend backend, Tensor output, Tensor input, int index, Tensor cos, Tensor sin, Tensor? mask)
    {
        string prefix = $"v.blk.{index}";
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        try
        {
            foreach (string norm in new[] { ".ln1", ".ln2" })
            {
                weights.Add(prefix + norm + ".weight", ReadWeight(prefix + norm + ".weight", new TensorShape(_hidden)));
                weights.Add(prefix + norm + ".bias", ReadWeight(prefix + norm + ".bias", new TensorShape(_hidden)));
            }
            foreach (string projection in new[] { ".attn_q", ".attn_k", ".attn_v", ".attn_out" })
                AddProjection(projection, _hidden, _hidden);
            AddProjection(".ffn_up", _intermediate, _hidden);
            AddProjection(".ffn_down", _hidden, _intermediate);
            VisionTransformerOps.RunBlock(backend, output, input, weights, prefix, cos, sin, mask, _heads, _intermediate,
                _epsilon, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix, exactGelu: true);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }

        void AddProjection(string name, int rows, int cols)
        {
            string key = prefix + name;
            weights.Add(key + ".weight", ReadWeight(key + ".weight", new TensorShape(rows, cols)));
            weights.Add(key + ".bias", ReadWeight(key + ".bias", new TensorShape(rows)));
        }
    }

    private void Normalize(IBackend backend, Tensor output, Tensor input, string prefix)
    {
        using Tensor weight = ReadWeight(prefix + ".weight", new TensorShape(_hidden));
        using Tensor bias = ReadWeight(prefix + ".bias", new TensorShape(_hidden));
        backend.LayerNorm(output, input, weight, bias, _epsilon);
        backend.Sync();
    }

    private Tensor Project(IBackend backend, Tensor input, int rows, int cols, int tokens)
    {
        int inputChannels = checked(_hidden * _merge * _merge);
        using Tensor nchw = new(new TensorShape(1, _hidden, rows, cols), DType.F32);
        using Tensor patches = new(new TensorShape(1, tokens, inputChannels), DType.F32);
        backend.Transpose2D(nchw, input, rows * cols, _hidden);
        PixelShuffles.PatchifyTokens(backend, patches, nchw, _merge, innerChannelFastest: false);
        int adapter = ProjectionRows("mm.0.weight");
        int second = ProjectionRows("mm.1.weight");
        using Tensor a = new(new TensorShape(1, tokens, adapter), DType.F32);
        using Tensor aAct = new(a.Shape, DType.F32);
        using Tensor b = new(new TensorShape(1, tokens, second), DType.F32);
        using Tensor bAct = new(b.Shape, DType.F32);
        Linear("mm.0.weight", a, patches, adapter, inputChannels);
        backend.GeluErf(aAct, a);
        Linear("mm.1.weight", b, aAct, second, adapter);
        backend.GeluErf(bAct, b);
        Tensor output = new(new TensorShape(1, tokens, _projection), DType.F32);
        try
        {
            Linear("mm.2.weight", output, bAct, _projection, second);
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }

        void Linear(string name, Tensor to, Tensor from, int outputWidth, int inputWidth)
        {
            using Tensor weight = ReadWeight(name, new TensorShape(outputWidth, inputWidth));
            backend.Linear(to, from, weight, null);
            backend.Sync();
        }
    }

    private int ProjectionRows(string key) => checked((int)_weights.Descriptors[key].Shape[1]);

    private int ReadDimension(string key)
    {
        int value = checked((int)_weights.Metadata.GetUInt32("clip.vision." + key));
        return value > 0 ? value : throw new InvalidDataException("Missing Muse Glimmer vision dimension: " + key);
    }

    private Tensor ReadWeight(string name, TensorShape shape)
    {
        using Tensor source = _weights.GetTensor(name);
        if (source.Shape.Rank != shape.Rank)
            throw new InvalidDataException($"Muse Glimmer vision tensor {name} has an incompatible shape {source.Shape}.");
        for (int axis = 0; axis < shape.Rank; axis++)
        {
            if (source.Shape[shape.Rank - axis - 1] != shape[axis])
                throw new InvalidDataException($"Muse Glimmer vision tensor {name} has an incompatible shape {source.Shape}.");
        }
        if (source.DType == DType.F32)
            return source.Reshape(shape);
        if (source.DType.IsQuantized)
        {
            using Tensor decoded = GgufDequantizer.Dequantize(source, DType.F32);
            return decoded.IntoShape(shape);
        }
        if (source.DType == DType.BF16 || source.DType == DType.F16)
        {
            using Tensor decoded = TensorCasts.EnsureF32(source);
            return decoded.IntoShape(shape);
        }
        throw new InvalidDataException($"Muse Glimmer vision tensor {name} has unsupported dtype {source.DType}.");
    }

    /// <inheritdoc/>
    public void Dispose() => _weights.Dispose();
}
