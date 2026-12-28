using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>Streaming PixRenderer pixel decoder. One instance per video. Borrows the F32 checkpoint and owns the
/// last uncorrected feature map, the coordinate grid and the two expanded dilation kernels.</summary>
internal sealed class PixRendererReadout : IDisposable
{
    private const int Dim = 3072, Patch = 8, PatchChannels = 32, GridChannels = 96, Subframes = 4;
    private const int Projection = Subframes * PatchChannels * Patch * Patch;
    private readonly IBackend _backend;
    private readonly IReadOnlyDictionary<string, Tensor> _weights;
    private readonly Dictionary<string, Tensor> _dilated = new(StringComparer.Ordinal);
    private Tensor? _previous;
    private Tensor? _grid;
    private bool _disposed;

    internal PixRendererReadout(IBackend backend, IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(weights);
        _backend = backend;
        _weights = weights;
        Require("norm.weight", Dim);
        Require("norm.bias", Dim);
        Require("project.weight", Projection, Dim);
        Require("project.bias", Projection);
        CheckConv("encode.0", PatchChannels, GridChannels);
        CheckConv("motion.0", 2 * GridChannels, 48);
        CheckConv("motion.2", 48, 48);
        CheckConv("motion.4", 48, 3);
        CheckConv("align", GridChannels, GridChannels);
        CheckConv("half_grid.0", GridChannels, 64);
        CheckConv("native.0", 64, PatchChannels);
        CheckConv("rgb", PatchChannels, 3);
        foreach ((string name, int start, int channels) in new[] { ("encode", 1, GridChannels), ("mix", 0, GridChannels),
            ("half_grid", 1, 64), ("native", 1, PatchChannels) })
        {
            for (int i = start; i < start + 3; i++)
            {
                CheckConv($"{name}.{i}.layers.0", channels, channels);
                CheckConv($"{name}.{i}.layers.2", channels, channels);
            }
        }
    }

    private void CheckConv(string name, int input, int output)
    {
        Require($"{name}.weight", output, input, 3, 3);
        Require($"{name}.bias", output);
    }

    private void Require(string name, params long[] shape)
    {
        if (!_weights.TryGetValue(name, out Tensor? tensor) || tensor.Shape != new TensorShape(shape) || tensor.DType != DType.F32)
            throw new InvalidDataException($"PixRenderer readout requires {name} in F32 with shape [{string.Join(", ", shape)}].");
    }

    /// <summary>Turns borrowed [frames*height*width,3072] final hidden rows into owned [N,3,height*32,width*32] F32 pixels.
    /// The first latent contributes only its last subframe. Cancellation leaves the prior stream state intact.</summary>
    internal Tensor Decode(Tensor hidden, int frames, int height, int width, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(hidden);
        if (frames is < 1 or > 3 || height < 1 || width < 1 || height > int.MaxValue / 32 || width > int.MaxValue / 32
            || hidden.DType != DType.F32 || hidden.Shape != new TensorShape((long)frames * height * width, Dim))
            throw new ArgumentException("PixRenderer needs one to three frames of [frames*height*width,3072] F32 hidden states.");
        int h = height * Patch, w = width * Patch;
        if (_previous is not null && (_previous.Shape[2] != h || _previous.Shape[3] != w))
            throw new ArgumentException("The PixRenderer token grid cannot change during a stream.");
        cancel.ThrowIfCancellationRequested();

        int skip = _previous is null ? 3 : 0;
        int count = frames * Subframes - skip;
        using Tensor patches = Project(hidden, frames, height, width);
        Tensor? last = null;
        Tensor result = new(new TensorShape(count, 3, 4 * h, 4 * w), DType.F32);
        try
        {
            for (int i = 0; i < count; i++)
            {
                cancel.ThrowIfCancellationRequested();
                using Tensor patch = new(new TensorShape(1, PatchChannels, h, w), DType.F32);
                _backend.CopyStrided(patch, patches, StridedCopySpec.Gather(StridedView.Of(patches.Shape).Slice(0, i + skip, 1)));
                using Tensor features = Conv(patch, "encode.0");
                Tensor current = Residuals(features, "encode", 1, cancel);
                try
                {
                    using Tensor frame = Render(current, last ?? _previous, cancel);
                    _backend.CopyStrided(result, frame, StridedCopySpec.Scatter(StridedView.Of(result.Shape).Slice(0, i, 1)));
                }
                catch
                {
                    current.Dispose();
                    throw;
                }
                last?.Dispose();
                last = current;
            }
            cancel.ThrowIfCancellationRequested();
            _previous?.Dispose();
            _previous = last;
            last = null;
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
        finally
        {
            last?.Dispose();
        }
    }

    private Tensor Project(Tensor hidden, int frames, int height, int width)
    {
        using Tensor norm = new(hidden.Shape, DType.F32);
        using Tensor packed = new(new TensorShape(hidden.Shape[0], Projection), DType.F32);
        _backend.LayerNorm(norm, hidden, _weights["norm.weight"], _weights["norm.bias"], 1e-5f);
        _backend.Linear(packed, norm, _weights["project.weight"], _weights["project.bias"]);
        // Packed channel order is [subframe, channel, patch row, patch column].
        using Tensor grid = new(new TensorShape(frames, Subframes * PatchChannels, height * Patch, width * Patch), DType.F32);
        PixelShuffles.UnpatchifyTokens(_backend, grid, packed, Subframes * PatchChannels, height, width, Patch, innerChannelFastest: false);
        return grid.IntoShape(new TensorShape(frames * Subframes, PatchChannels, height * Patch, width * Patch));
    }

    private Tensor Render(Tensor current, Tensor? previous, CancellationToken cancel)
    {
        // A stream's first frame has zero motion gate. Skip the motion network altogether.
        using Tensor? corrected = previous is null ? null : Correct(current, previous);
        using Tensor mixed = Residuals(corrected ?? current, "mix", 0, cancel);
        using Tensor half = Upsample(mixed, "half_grid", cancel);
        using Tensor full = Upsample(half, "native", cancel);
        Tensor rgb = Conv(full, "rgb");
        try
        {
            _backend.Clamp(rgb, rgb, -1f, 1f);
            return rgb;
        }
        catch
        {
            rgb.Dispose();
            throw;
        }
    }

    private Tensor Correct(Tensor current, Tensor previous)
    {
        long h = current.Shape[2], w = current.Shape[3];
        using Tensor pair = new(new TensorShape(1, 2 * GridChannels, h, w), DType.F32);
        _backend.Concat(pair, [current, previous], 1);
        using Tensor first = Conv(pair, "motion.0");
        _backend.Silu(first, first);
        using Tensor second = Conv(first, "motion.2");
        _backend.Silu(second, second);
        using Tensor motion = Conv(second, "motion.4");
        using Tensor warped = new(current.Shape, DType.F32);
        Warp(warped, previous, motion);
        using Tensor residual = new(current.Shape, DType.F32);
        _backend.AffineMix(residual, warped, current, 1f, -1f);
        using Tensor update = Conv(residual, "align");
        using Tensor gate = new(new TensorShape(1, h * w), DType.F32);
        _backend.CopyStrided(gate, motion, StridedCopySpec.Gather(StridedView.Of(motion.Shape).Select(1, 2)));
        _backend.Sigmoid(gate, gate);
        // Reuse the warp and residual buffers for the spatial gate. Keeping the original feature tensor
        // in NCHW avoids a host copy when the next frame samples it on the device.
        _backend.CopyStrided(warped, gate, StridedCopySpec.Gather(StridedView.VectorAlong([GridChannels, h * w], 1)));
        _backend.Mul(residual, update, warped);
        Tensor output = new(current.Shape, DType.F32);
        try
        {
            _backend.Add(output, current, residual);
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }

    private void Warp(Tensor output, Tensor previous, Tensor motion)
    {
        int h = (int)motion.Shape[2], w = (int)motion.Shape[3];
        TensorShape shape = new(1, h, w, 2);
        if (_grid is null || _grid.Shape != shape)
        {
            _grid?.Dispose();
            _grid = new Tensor(shape, DType.F32);
            Span<float> xy = _grid.AsSpan<float>();
            for (int y = 0, i = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    xy[i++] = x;
                    xy[i++] = y;
                }
        }
        using Tensor flow = new(shape, DType.F32);
        StridedView xyFlow = StridedView.Of(motion.Shape).Slice(1, 0, 2).Permute([0, 2, 3, 1]);
        _backend.CopyStrided(flow, motion, StridedCopySpec.Gather(xyFlow));
        _backend.Scale(flow, flow, 1f / 24f);
        _backend.Tanh(flow, flow);
        using Tensor positions = new(shape, DType.F32);
        _backend.AffineMix(positions, _grid, flow, 1f, 24f);
        _backend.GridSample2D(output, previous, positions, new GridSampleSpec(GridSampleCoordinates.Pixels, GridSamplePadding.Border));
    }

    private Tensor Upsample(Tensor input, string stage, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        using Tensor scaled = new(new TensorShape(1, input.Shape[1], input.Shape[2] * 2, input.Shape[3] * 2), DType.F32);
        _backend.InterpolateBilinear2D(scaled, input, alignCorners: false);
        using Tensor projected = Conv(scaled, $"{stage}.0");
        return Residuals(projected, stage, 1, cancel);
    }

    private Tensor Residuals(Tensor input, string stage, int start, CancellationToken cancel)
    {
        Tensor result = new(input.Shape, DType.F32);
        try
        {
            using Tensor middle = new(input.Shape, DType.F32);
            Tensor x = input;
            for (int i = start; i < start + 3; i++)
            {
                cancel.ThrowIfCancellationRequested();
                using Tensor hidden = Conv(x, $"{stage}.{i}.layers.0");
                _backend.Silu(hidden, hidden);
                using Tensor update = Conv(hidden, $"{stage}.{i}.layers.2");
                Tensor next = i == start + 1 ? middle : result;
                _backend.AffineMix(next, x, update, 1f, 0.25f);
                x = next;
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    private Tensor Conv(Tensor input, string name)
    {
        Tensor weight = _weights[$"{name}.weight"];
        int pad = name is "encode.3.layers.0" or "motion.2" ? 2 : 1;
        if (pad == 2) weight = ExpandedKernel(name, weight);
        long h = input.Shape[2], w = input.Shape[3];
        using Tensor padded = new(new TensorShape(1, input.Shape[1], h + 2 * pad, w + 2 * pad), DType.F32);
        _backend.Pad(padded, input, new PadSpec(PadMode.Replicate, [0, 0, pad, pad], [0, 0, pad, pad]));
        Tensor result = new(new TensorShape(1, weight.Shape[0], h, w), DType.F32);
        try
        {
            _backend.Conv2D(result, padded, weight, _weights[$"{name}.bias"], 1, 1, 0, 0);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    // Dilation two is a 5x5 kernel with the original 3x3 taps at every second position. Expand just once.
    private Tensor ExpandedKernel(string name, Tensor kernel)
    {
        if (_dilated.TryGetValue(name, out Tensor? cached)) return cached;
        Tensor expanded = new(new TensorShape(kernel.Shape[0], kernel.Shape[1], 5, 5), DType.F32);
        try
        {
            _backend.Fill(expanded, 0);
            StridedView taps = StridedView.Of(expanded.Shape).Slice(2, 0, 3, 2).Slice(3, 0, 3, 2);
            _backend.CopyStrided(expanded, kernel, StridedCopySpec.Scatter(taps));
            _dilated.Add(name, expanded);
            return expanded;
        }
        catch
        {
            expanded.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _previous?.Dispose();
        _grid?.Dispose();
        foreach (Tensor kernel in _dilated.Values) kernel.Dispose();
        _dilated.Clear();
    }
}
