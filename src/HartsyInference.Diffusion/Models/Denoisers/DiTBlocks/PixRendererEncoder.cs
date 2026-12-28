using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>PixRenderer's causal pixel encoder. Each structure stream owns one encoder and its convolution history.
/// Appearance calls are independent. Caller-owned weights must remain valid until the encoder is disposed.</summary>
internal sealed class PixRendererEncoder : IDisposable
{
    private const string Family = "PixRenderer encoder";
    private readonly IBackend _backend;
    private readonly bool _appearance;
    private readonly Dictionary<string, Tensor> _weights = new(StringComparer.Ordinal);
    private readonly List<Tensor> _owned = [];
    private List<Tensor> _history = [];
    private bool _disposed;

    /// <summary>Binds the raw keys of one structure or appearance checkpoint, widening 16-bit weights once.</summary>
    internal PixRendererEncoder(IBackend backend, IReadOnlyDictionary<string, Tensor> weights, bool appearance)
    {
        ArgumentNullException.ThrowIfNull(backend);
        _backend = backend;
        _appearance = appearance;
        TensorShape stem = CheckpointTensors.Require(weights, Family, "stem_in.weight").Shape;
        if (stem.Rank != 5 || stem[0] <= 0 || stem[0] > int.MaxValue / 8)
            throw new InvalidDataException($"Invalid {Family} stem shape {stem}.");
        int width = (int)stem[0];
        try
        {
            Bind("mode_emb", 1, 64);
            Spatial("stem_in", 48, width);
            for (int i = 0; i < 2; i++)
            {
                string key = $"stage0.{i}";
                Norm(key + ".norm1", width);
                Norm(key + ".norm2", width);
                Spatial(key + ".conv1", width, width);
                Spatial(key + ".conv2", width, width);
            }
            for (int stage = 1; stage <= 2; stage++)
            {
                string down = $"down{stage}";
                Bind(down + ".spatial_conv.weight", 2 * width, width, 3, 3);
                Bind(down + ".spatial_conv.bias", 2 * width);
                if (!appearance) Kernel(down + ".short_time", width, 1, 2, 1, bias: false);
                width *= 2;
                Kernel(down + ".time_conv", width, width, 3, 1);
                for (int i = 0; i <= stage; i++)
                {
                    string key = $"stage{stage}.{i}";
                    Norm(key + ".norm1", width);
                    Norm(key + ".norm2", width);
                    Spatial(key + ".spatial1", width, width);
                    Spatial(key + ".spatial2", width, width);
                    Mix(key + ".time_mix", width);
                    Bind(key + ".film.weight", 2 * width, 64);
                    Bind(key + ".film.bias", 2 * width);
                    FoldModulation(key, width);
                }
            }
            Norm("out_norm", width);
            if (!appearance) Mix("head_time", width);
            Spatial(appearance ? "head_ref" : "head_ctrl", width, 48);
        }
        catch
        {
            Dispose();
            throw;
        }

        void Bind(string key, params long[] dims) => _weights.Add(key, CheckpointTensors.RequireF32(weights, Family, key, _owned, dims));
        void Norm(string key, int c) => Bind(key + ".weight", 1, c, 1, 1, 1);
        void Spatial(string key, int input, int output) => Kernel(key, output, input, 1, 3);
        void Mix(string key, int c)
        {
            Kernel(key + ".dw_time", c, 1, 3, 1);
            Kernel(key + ".pw", c, c, 1, 1);
        }

        // All convolutions are either spatial or temporal. Only the weights need a view, made once at load.
        void Kernel(string key, int output, int input, int frames, int size, bool bias = true)
        {
            string name = key + ".weight";
            Bind(name, output, input, frames, size, size);
            Tensor view = _weights[name].Reshape(new TensorShape(output, input, frames * size, size));
            _owned.Add(view);
            _weights[name] = view;
            if (bias) Bind(key + ".bias", output);
        }
    }

    // The mode embedding is constant for a stream. Fold (1 + scale) into the RMS weights and keep shift as the bias.
    private void FoldModulation(string key, int width)
    {
        using Tensor pair = new(new TensorShape(1, 2 * width), DType.F32);
        _backend.Linear(pair, _weights["mode_emb"], _weights[key + ".film.weight"], _weights[key + ".film.bias"]);
        Tensor scale = new(new TensorShape(1, width), DType.F32);
        _owned.Add(scale);
        Tensor shift = new(scale.Shape, DType.F32);
        _owned.Add(shift);
        _backend.Split([scale, shift], pair, 1);
        _backend.AddScalar(scale, scale, 1f);
        _backend.Mul(scale, scale, _weights[key + ".norm1.weight"]);
        _weights[key + ".norm1.weight"] = scale;
        _weights.Add(key + ".norm1.bias", shift);
    }

    /// <summary>Borrows normalized F32 [1,3,T,H,W] pixels. Returns owned [1,48,ceil(T/4),H/16,W/16] F32 latents.
    /// A failed or canceled call leaves the previous history intact.</summary>
    internal Tensor Encode(Tensor pixels, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(pixels);
        cancel.ThrowIfCancellationRequested();
        TensorShape shape = pixels.Shape;
        if (pixels.DType != DType.F32 || shape.Rank != 5 || shape[0] != 1 || shape[1] != 3
            || shape[3] < 16 || shape[4] < 16 || shape[3] % 16 != 0 || shape[4] % 16 != 0)
            throw new ArgumentException($"Expected F32 [1,3,T,H,W] with H and W multiples of 16, got {pixels.DType} {shape}.", nameof(pixels));
        bool first = _history.Count == 0;
        if (_appearance ? shape[2] != 1 : first ? shape[2] is not (1 or 5 or 9) : shape[2] is not (4 or 8 or 12))
        {
            string phase = _appearance ? "appearance" : first ? "start" : "continuation";
            throw new ArgumentException($"Invalid PixRenderer chunk length {shape[2]} for {phase}.", nameof(pixels));
        }
        int frames = (int)shape[2], h = checked((int)shape[3]) / 4, w = checked((int)shape[4]) / 4;
        if (!first && (_history[0].Shape[2] != h / 2 || _history[0].Shape[3] != w / 2))
            throw new ArgumentException("The frame size changed during the structure stream.", nameof(pixels));
        List<Tensor> next = [];
        Tensor? x = null;
        try
        {
            using (Tensor packed = new(new TensorShape([1, 48, frames, h, w]), DType.F32))
            {
                PixelShuffles.SpaceToDepth(_backend, packed, pixels, ShuffleSpec.ChannelsFirst(1, frames, h, w, 3, 1, 4, 4, ChannelOrder.CTHW));
                using Tensor images = FrameMajor(packed, frames, 48, h, w);
                x = SpatialConv(images, "stem_in");
            }
            for (int stage = 0; stage <= 2; stage++)
            {
                cancel.ThrowIfCancellationRequested();
                if (stage != 0) Replace(Downsample(x, $"down{stage}", next));
                for (int i = 0; i < (stage == 2 ? 3 : 2); i++)
                {
                    cancel.ThrowIfCancellationRequested();
                    Block(x, $"stage{stage}.{i}", stage != 0, next);
                }
            }
            Replace(Activate(x, "out_norm"));
            if (!_appearance) Replace(TemporalMix(x, "head_time", next));
            Replace(SpatialConv(x, _appearance ? "head_ref" : "head_ctrl"));
            if (!_appearance) _backend.Clamp(x, x, -8f, 8f);
            cancel.ThrowIfCancellationRequested();
            Tensor result = Gather(new TensorShape([1, 48, (frames + 3) / 4, h / 4, w / 4]), x, StridedView.Of(x.Shape).Permute([1, 0, 2, 3]));
            if (!_appearance) (_history, next) = (next, _history);
            return result;
        }
        finally
        {
            x?.Dispose();
            foreach (Tensor entry in next) entry.Dispose();
        }

        void Replace(Tensor replacement)
        {
            x!.Dispose();
            x = replacement;
        }
    }

    // The spatial path uses T as the batch. The temporal path treats H*W as independent columns of a [T, H*W] image.
    private Tensor FrameMajor(Tensor input, long frames, long channels, long h, long w) =>
        Gather(new TensorShape(frames, channels, h, w), input, StridedView.Of([channels, frames, h, w]).Permute([1, 0, 2, 3]));

    private Tensor Gather(TensorShape shape, Tensor input, StridedView view) =>
        Make(shape, output => _backend.CopyStrided(output, input, StridedCopySpec.Gather(view)));

    private static Tensor Make(TensorShape shape, Action<Tensor> write)
    {
        Tensor output = new(shape, DType.F32);
        try
        {
            write(output);
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }

    private Tensor Activate(Tensor x, string key) => Make(x.Shape, output =>
    {
        _weights.TryGetValue(key + ".bias", out Tensor? bias);
        _backend.NormModulate(NormModulateCall.Channel(output, x, NormKind.RmsNorm, 1e-6f).WithAffine(_weights[key + ".weight"], bias));
        _backend.Silu(output, output);
    });

    private Tensor SpatialConv(Tensor x, string key)
    {
        Tensor kernel = _weights[key + ".weight"];
        TensorShape s = x.Shape;
        return Make(new TensorShape(s[0], kernel.Shape[0], s[2], s[3]),
            output => _backend.Conv2D(output, x, kernel, _weights[key + ".bias"], 1, 1, 1, 1));
    }

    private Tensor ActivatedConv(Tensor x, string norm, string conv)
    {
        using Tensor activated = Activate(x, norm);
        return SpatialConv(activated, conv);
    }

    private void Block(Tensor x, string key, bool causal, List<Tensor> next)
    {
        string prefix = key + (causal ? ".spatial" : ".conv");
        using Tensor first = ActivatedConv(x, key + ".norm1", prefix + "1");
        using Tensor second = ActivatedConv(first, key + ".norm2", prefix + "2");
        using Tensor? mix = causal ? TemporalMix(second, key + ".time_mix", next) : null;
        _backend.Add(x, x, mix ?? second);
    }

    private Tensor TemporalMix(Tensor x, string key, List<Tensor> next)
    {
        using Tensor mixed = TemporalConv(x, key + ".dw_time", 1, next);
        _backend.Silu(mixed, mixed);
        return Make(x.Shape, output => _backend.Conv2D(output, mixed, _weights[key + ".pw.weight"], _weights[key + ".pw.bias"], 1, 1, 0, 0));
    }

    private Tensor TemporalConv(Tensor x, string key, int stride, List<Tensor> next)
    {
        TensorShape s = x.Shape;
        long c = s[1], h = s[2], w = s[3];
        int keep = stride == 1 ? 2 : 1;
        using Tensor? first = _history.Count == 0
            ? Gather(new TensorShape(1, c, h, w), x, StridedView.Of(s).Slice(0, 0, 1)) : null;
        long length = s[0] + (first is null ? keep : 2);
        long frames = (length - 3) / stride + 1;
        using Tensor extended = new(new TensorShape(length, c, h, w), DType.F32);
        if (first is null) _backend.Concat(extended, [_history[next.Count], x], 0);
        else _backend.Concat(extended, [first, first, x], 0);
        if (!_appearance)
            next.Add(Gather(new TensorShape(keep, c, h, w), extended, StridedView.Of(extended.Shape).Slice(0, length - keep, keep)));
        using Tensor rows = Gather(new TensorShape(1, c, length, h * w), extended, StridedView.Of(extended.Shape).Permute([1, 0, 2, 3]));
        using Tensor output = new(new TensorShape(1, c, frames, h * w), DType.F32);
        if (stride == 1) _backend.Conv2dDepthwise(output, rows, _weights[key + ".weight"], _weights[key + ".bias"], 1, 1, 0, 0);
        else _backend.Conv2D(output, rows, _weights[key + ".weight"], _weights[key + ".bias"], 2, 1, 0, 0);
        return FrameMajor(output, frames, c, h, w);
    }

    private Tensor Downsample(Tensor x, string key, List<Tensor> next)
    {
        TensorShape s = x.Shape;
        long t = s[0], c = s[1], h = s[2], w = s[3];
        using Tensor spatial = new(new TensorShape(t, 2 * c, h / 2, w / 2), DType.F32);
        using (Tensor padded = new(new TensorShape(t, c, h + 1, w + 1), DType.F32))
        {
            _backend.Fill(padded, 0f);
            _backend.CopyStrided(padded, x, StridedCopySpec.Scatter(StridedView.Of(padded.Shape).Slice(2, 0, h).Slice(3, 0, w)));
            _backend.Conv2D(spatial, padded, _weights[key + ".spatial_conv.weight"], _weights[key + ".spatial_conv.bias"], 2, 2, 0, 0);
        }
        using Tensor? shortcut = _appearance ? null : Shortcut(x, key + ".short_time.weight");
        Tensor result = TemporalConv(spatial, key + ".time_conv", 2, next);
        try
        {
            if (shortcut is not null) _backend.Add(result, result, shortcut);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    private Tensor Shortcut(Tensor x, string key)
    {
        TensorShape s = x.Shape;
        long t = s[0], c = s[1], h = s[2], w = s[3], frames = (t + 1) / 2;
        using Tensor pairs = new(new TensorShape(1, c, frames * 2, h * w), DType.F32);
        StridedView source = StridedView.Of(s).Permute([1, 0, 2, 3]);
        StridedView target = StridedView.Of([c, frames * 2, h, w]);
        if (_history.Count == 0)
            _backend.CopyStrided(pairs, x, new StridedCopySpec(target.Slice(1, 0, 1), source.Slice(1, 0, 1)));
        _backend.CopyStrided(pairs, x, new StridedCopySpec(target.Slice(1, frames * 2 - t, t), source));
        using Tensor mean = new(new TensorShape(1, c, frames, h * w), DType.F32);
        _backend.Conv2dDepthwise(mean, pairs, _weights[key], null, 2, 1, 0, 0);

        // Packing C, dy, dx into channels then averaging adjacent pairs reduces the two dx positions.
        StridedView packed = StridedView.Of([c, frames, h / 2, 2, w / 2, 2]).Permute([1, 0, 3, 2, 4, 5]);
        return Make(new TensorShape(frames, c * 2, h / 2, w / 2), output =>
        {
            _backend.CopyStrided(output, mean, StridedCopySpec.Gather(packed.Select(5, 0)));
            _backend.AccumulateStrided(output, mean, StridedCopySpec.Gather(packed.Select(5, 1)));
            _backend.Scale(output, output, 0.5f);
        });
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Tensor entry in _history) entry.Dispose();
        for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
        _history.Clear();
        _owned.Clear();
        _weights.Clear();
    }
}
