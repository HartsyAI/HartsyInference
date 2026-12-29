using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>The native Mistral 5 Pixtral tower and language adapter for a single normalized image.</summary>
internal sealed class Mistral5VisionTower
{
    private const float Epsilon = 1e-5f;
    private readonly int _width, _heads, _inner, _layers, _patch, _merge, _limit, _resizeLimit, _textWidth;
    private readonly float _theta;
    private readonly bool _tanhGelu;
    private readonly Func<string, Tensor> _read;

    internal Mistral5VisionTower(JsonElement config, int textWidth, Func<string, Tensor> read)
    {
        _width = config.GetProperty("hidden_size").GetInt32();
        _heads = config.GetProperty("num_attention_heads").GetInt32();
        _inner = config.GetProperty("intermediate_size").GetInt32();
        _layers = config.GetProperty("num_hidden_layers").GetInt32();
        _patch = config.GetProperty("patch_size").GetInt32();
        _merge = config.GetProperty("spatial_merge_size").GetInt32();
        _limit = config.GetProperty("image_size").GetInt32();
        _resizeLimit = config.TryGetProperty("max_image_size", out JsonElement resize) ? resize.GetInt32() : _limit;
        _theta = config.GetProperty("rope_theta").GetSingle();
        _tanhGelu = config.TryGetProperty("projector_gelu_tanh_approximate", out JsonElement gelu) && gelu.GetBoolean();
        if (_width <= 0 || _heads <= 0 || _width % _heads != 0 || _width / _heads % 4 != 0
            || _inner <= 0 || _layers <= 0 || _patch <= 0 || _merge <= 0 || _limit < checked(_patch * _merge)
            || _resizeLimit <= 0 || _resizeLimit > _limit || _limit % checked(_patch * _merge) != 0
            || textWidth <= 0 || !float.IsFinite(_theta) || _theta <= 0)
            throw new InvalidDataException("Invalid Mistral 5 vision dimensions.");
        if (config.GetProperty("num_channels").GetInt32() != 3 || config.GetProperty("adapter_bias").GetBoolean()
            || !config.GetProperty("add_pre_mm_projector_layer_norm").GetBoolean()
            || config.GetProperty("mm_projector_id").GetString() != "patch_merge")
            throw new NotSupportedException("Expected the native Mistral 5 RGB patch-merge projector.");
        _textWidth = textWidth;
        _read = read;
    }

    internal (int Rows, int Columns) ImageGrid(int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        int unit = checked(_patch * _merge);
        double ratio = (double)Math.Max(width, height) / _resizeLimit;
        if (ratio > 1)
        {
            width = Math.Max(1, (int)Math.Round(width / ratio, MidpointRounding.ToEven));
            height = Math.Max(1, (int)Math.Round(height / ratio, MidpointRounding.ToEven));
        }
        return ((height - 1) / unit + 1, (width - 1) / unit + 1);
    }

    internal long WorkspaceBytes(int width, int height)
    {
        (int rows, int columns) = ImageGrid(width, height);
        long tokens = (long)rows * columns * _merge * _merge;
        long weights = Math.Max(Math.Max((long)_width * _width, (long)_width * _inner),
            Math.Max((long)_width * _width * _merge * _merge, (long)_textWidth * _textWidth));
        return checked(weights * 6 + sizeof(float) * (tokens * _patch * _patch * 6
            + tokens * (12L * _width + 2L * _inner + 2L * _textWidth + Environment.ProcessorCount)));
    }

    internal bool HasWeights(Func<string, TensorShape, bool> has)
    {
        if (!has("vision_encoder.patch_conv.weight", new TensorShape(_width, 3, _patch, _patch))
            || !has("vision_encoder.ln_pre.weight", new TensorShape(_width))
            || !has("pre_mm_projector_norm.weight", new TensorShape(_width))
            || !has("patch_merger.merging_layer.weight", new TensorShape(_width, checked(_width * _merge * _merge)))
            || !has("vision_language_adapter.w_in.weight", new TensorShape(_textWidth, _width))
            || !has("vision_language_adapter.w_out.weight", new TensorShape(_textWidth, _textWidth)))
            return false;
        for (int layer = 0; layer < _layers; layer++)
        {
            string prefix = $"vision_encoder.transformer.layers.{layer}.";
            foreach (string projection in new[] { "wq", "wk", "wv", "wo" })
                if (!has(prefix + "attention." + projection + ".weight", new TensorShape(_width, _width)))
                    return false;
            if (!has(prefix + "attention_norm.weight", new TensorShape(_width))
                || !has(prefix + "ffn_norm.weight", new TensorShape(_width))
                || !has(prefix + "feed_forward.w1.weight", new TensorShape(_inner, _width))
                || !has(prefix + "feed_forward.w2.weight", new TensorShape(_width, _inner))
                || !has(prefix + "feed_forward.w3.weight", new TensorShape(_inner, _width)))
                return false;
        }
        return true;
    }

    internal Tensor PreprocessRgb(ReadOnlySpan<byte> rgb, int width, int height)
    {
        (int rows, int columns) = ImageGrid(width, height);
        if (rgb.Length != checked(width * height * 3))
            throw new ArgumentException("Invalid Mistral 5 RGB input.", nameof(rgb));
        int targetWidth = checked(columns * _patch * _merge), targetHeight = checked(rows * _patch * _merge);
        int plane = checked(targetWidth * targetHeight);
        using Tensor resized = F32(targetHeight, targetWidth, 3);
        Span<float> resizedPixels = resized.AsSpan<float>();
        Resample.AreaHwc8OpenCv(rgb, width, height, 3, resizedPixels, targetWidth, targetHeight);
        Tensor pixels = F32(1, 3, targetHeight, targetWidth);
        Span<float> data = pixels.AsSpan<float>();
        ReadOnlySpan<float> mean = [0.48145466f, 0.4578275f, 0.40821073f];
        ReadOnlySpan<float> dev = [0.26862954f, 0.26130258f, 0.27577711f];
        for (int channel = 0; channel < 3; channel++)
        for (int i = 0; i < plane; i++)
            data[channel * plane + i] = (resizedPixels[i * 3 + channel] / 255f - mean[channel]) / dev[channel];
        return pixels;
    }

    /// <summary>Returns one text-width row for each merged patch, in raster order.</summary>
    internal Tensor Encode(IBackend backend, Tensor pixels, CancellationToken cancel = default)
    {
        if (!backend.Device.IsCpu)
            throw new NotSupportedException("This Mistral 5 vision tower uses a CPU weight window.");
        TensorShape image = pixels.Shape;
        int unit = checked(_patch * _merge);
        if (pixels.DType != DType.F32 || image.Rank != 4 || image[0] != 1 || image[1] != 3
            || image[2] < unit || image[3] < unit || image[2] > _limit || image[3] > _limit
            || image[2] % unit != 0 || image[3] % unit != 0)
            throw new ArgumentException("Expected normalized RGB aligned to the Mistral 5 merged patch grid.", nameof(pixels));
        cancel.ThrowIfCancellationRequested();
        int height = (int)image[2] / _patch, width = (int)image[3] / _patch;
        int patchWidth = checked(3 * _patch * _patch);
        int count = checked(height * width);
        using Tensor x = F32(1, count, _width);
        using (Tensor rows = F32(1, count, patchWidth))
        using (Tensor patchWeight = Read("vision_encoder.patch_conv.weight", new TensorShape(_width, 3, _patch, _patch)))
        using (Tensor projection = patchWeight.Reshape(new TensorShape(_width, patchWidth)))
        {
            PixelShuffles.PatchifyTokens(backend, rows, pixels, _patch, innerChannelFastest: false);
            backend.Linear(x, rows, projection, null);
        }
        Normalize(backend, x, x, "vision_encoder.ln_pre.weight");
        int headWidth = _width / _heads;
        using Tensor cos = F32(count, headWidth / 2);
        using Tensor sin = F32(count, headWidth / 2);
        BuildRope(cos, sin, width, headWidth);
        for (int layer = 0; layer < _layers; layer++)
        {
            cancel.ThrowIfCancellationRequested();
            RunBlock(backend, x, cos, sin, count, headWidth, $"vision_encoder.transformer.layers.{layer}");
        }
        cancel.ThrowIfCancellationRequested();
        return Project(backend, x, height, width);
    }

    private void RunBlock(IBackend backend, Tensor x, Tensor cos, Tensor sin, int count, int headWidth, string layer)
    {
        using Tensor norm = F32(1, count, _width);
        using Tensor projected = F32(1, count, _width);
        Normalize(backend, norm, x, layer + ".attention_norm.weight");
        using (Tensor q = F32(1, _heads, count, headWidth))
        using (Tensor k = F32(1, _heads, count, headWidth))
        using (Tensor v = F32(1, _heads, count, headWidth))
        using (Tensor buffer = F32(1, count, _heads, headWidth))
        {
            Heads(q, "wq", rotate: true);
            Heads(k, "wk", rotate: true);
            Heads(v, "wv", rotate: false);
            using Tensor attended = F32(1, _heads, count, headWidth);
            backend.ScaledDotProductAttention(attended, q, k, v, null, 1f / MathF.Sqrt(headWidth));
            backend.Permute0213(buffer, attended, _heads, count, headWidth);
            Linear(projected, buffer, layer + ".attention.wo.weight", _width, _width);

            void Heads(Tensor result, string name, bool rotate)
            {
                Linear(buffer, norm, layer + ".attention." + name + ".weight", _width, _width);
                if (rotate) backend.Rotary(RotaryCall.TokenMajor(buffer, cos, sin, RotaryPairing.Interleaved,
                    RopeTableLayout.InterleavedPrefix));
                backend.Permute0213(result, buffer, count, _heads, headWidth);
            }
        }
        backend.Add(x, x, projected);
        Normalize(backend, norm, x, layer + ".ffn_norm.weight");
        using Tensor gate = F32(1, count, _inner);
        using Tensor up = F32(1, count, _inner);
        Linear(gate, norm, layer + ".feed_forward.w1.weight", _inner, _width);
        Linear(up, norm, layer + ".feed_forward.w3.weight", _inner, _width);
        backend.Silu(gate, gate);
        backend.Mul(gate, gate, up);
        Linear(projected, gate, layer + ".feed_forward.w2.weight", _width, _inner);
        backend.Add(x, x, projected);

        void Linear(Tensor output, Tensor input, string name, int rows, int columns) =>
            ProjectLinear(backend, output, input, name, rows, columns);
    }

    private Tensor Project(IBackend backend, Tensor patches, int height, int width)
    {
        Normalize(backend, patches, patches, "pre_mm_projector_norm.weight");
        int count = checked(height / _merge * (width / _merge));
        int mergedWidth = checked(_width * _merge * _merge);
        using Tensor planar = F32(1, _width, height, width);
        backend.Transpose2D(planar, patches, height * width, _width);
        using Tensor grouped = F32(1, count, mergedWidth);
        PixelShuffles.PatchifyTokens(backend, grouped, planar, _merge, innerChannelFastest: false);
        using Tensor merged = F32(1, count, _width);
        ProjectLinear(backend, merged, grouped, "patch_merger.merging_layer.weight", _width, mergedWidth);
        using Tensor activated = F32(1, count, _textWidth);
        ProjectLinear(backend, activated, merged, "vision_language_adapter.w_in.weight", _textWidth, _width);
        if (_tanhGelu) backend.Gelu(activated, activated);
        else backend.GeluErf(activated, activated);
        Tensor result = F32(1, count, _textWidth);
        try
        {
            ProjectLinear(backend, result, activated, "vision_language_adapter.w_out.weight", _textWidth, _textWidth);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    private void Normalize(IBackend backend, Tensor output, Tensor input, string name)
    {
        using Tensor weight = Read(name, new TensorShape(_width));
        backend.RmsNorm(output, input, weight, Epsilon);
    }

    private void ProjectLinear(IBackend backend, Tensor output, Tensor input, string name, int rows, int columns)
    {
        using Tensor weight = Read(name, new TensorShape(rows, columns));
        backend.Linear(output, input, weight, null);
    }

    private Tensor Read(string name, TensorShape shape)
    {
        Tensor source = _read(name);
        if (source.Shape != shape || (source.DType != DType.BF16 && source.DType != DType.F32))
        {
            source.Dispose();
            throw new InvalidDataException($"Incompatible Mistral 5 vision tensor '{name}'.");
        }
        if (source.DType == DType.F32) return source;
        using (source) return source.CastTo(DType.F32);
    }

    private void BuildRope(Tensor cos, Tensor sin, int width, int headWidth)
    {
        Span<float> c = cos.AsSpan<float>(), s = sin.AsSpan<float>();
        int pairs = headWidth / 2, axisPairs = pairs / 2;
        float[] rates = new float[pairs];
        // Row pairs use even exponents from the full-head schedule; column pairs use odd ones.
        for (int k = 0; k < pairs; k++) rates[k] = 1f / MathF.Pow(_theta, 2f * k / headWidth);
        for (int token = 0; token < c.Length / pairs; token++)
        for (int k = 0; k < axisPairs; k++)
        {
            int offset = token * pairs + k;
            (s[offset], c[offset]) = MathF.SinCos(token / width * rates[2 * k]);
            (s[offset + axisPairs], c[offset + axisPairs]) = MathF.SinCos(token % width * rates[2 * k + 1]);
        }
    }

    private static Tensor F32(params long[] dims) => new(new TensorShape(dims), DType.F32);
}
