using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Schedulers;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>Precontracts the learned velocity maps once per interval for reuse across streaming blocks.</summary>
internal sealed class PixRendererIntervalHead : IDisposable
{
    private const int Bases = PixRendererSchedule.BasisCount;
    private readonly int _dim;
    private readonly int _channels;
    private readonly Tensor _modulation;
    private readonly Tensor[] _weight;
    private readonly Tensor[] _bias;
    private bool _disposed;

    /// <summary>Reads the original basis-major checkpoint tensors. Only the collapsed projections are retained.</summary>
    internal PixRendererIntervalHead(IBackend backend, Tensor basis, Tensor bias, Tensor modulation, bool fastContinuation)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(basis);
        ArgumentNullException.ThrowIfNull(bias);
        ArgumentNullException.ThrowIfNull(modulation);
        if (basis.Shape.Rank != 2 || basis.Shape[0] <= 0 || basis.Shape[0] % (Bases * 4) != 0 || basis.Shape[1] <= 0 ||
            basis.ElementCount > int.MaxValue || bias.Shape != new TensorShape(basis.Shape[0]) ||
            modulation.Shape != new TensorShape(1, 2, basis.Shape[1]) ||
            (modulation.DType != DType.F32 && modulation.DType != DType.BF16))
            throw new ArgumentException("Expected [128*4*C,D] basis, [128*4*C] bias and [1,2,D] modulation.");
        _dim = (int)basis.Shape[1];
        _channels = (int)basis.Shape[0] / (Bases * 4);
        int width = 4 * _channels;
        float[] grid = PixRendererSchedule.Times(fastContinuation);
        _weight = new Tensor[grid.Length - 1];
        _bias = new Tensor[_weight.Length];
        using Tensor maps = Flatten(basis, width * _dim);
        using Tensor offsets = Flatten(bias, width);
        using Tensor coefficients = new(new TensorShape(1, Bases), DType.F32);
        _modulation = WanDitOps.Reshape2d(modulation, 2, _dim);
        try
        {
            for (int step = 0; step < _weight.Length; step++)
            {
                PixRendererSchedule.Coefficients((float)(grid[step] * 1000.0), (float)(grid[step + 1] * 1000.0),
                    coefficients.AsSpan<float>());
                _weight[step] = Contract(backend, coefficients, maps, new TensorShape(width, _dim));
                _bias[step] = Contract(backend, coefficients, offsets, new TensorShape(width));
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Returns owned F32 velocity [1,C,T,2H,2W] for one interval shared by all unpinned frames.</summary>
    internal Tensor Velocity(IBackend backend, Tensor hidden, Tensor embedding, int step, int height, int width)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(hidden);
        ArgumentNullException.ThrowIfNull(embedding);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        if ((uint)step >= (uint)_weight.Length)
            throw new ArgumentOutOfRangeException(nameof(step));
        int area = checked(height * width);
        if (embedding.DType != DType.F32 || embedding.Shape.Rank != 2 || embedding.Shape[0] is < 1 or > 3 ||
            embedding.Shape[1] != _dim)
            throw new ArgumentException("Expected one F32 time embedding per latent frame.", nameof(embedding));
        int frames = (int)embedding.Shape[0];
        int rows = checked(area * frames);
        if (hidden.DType != DType.F32 || hidden.Shape != new TensorShape(rows, _dim) ||
            hidden.ElementCount > int.MaxValue || rows > int.MaxValue / (4 * _channels))
            throw new ArgumentException("Expected F32 hidden states for the supplied frame grid.", nameof(hidden));

        using Tensor projected = WanDitOps.FinalLayer(backend, hidden, embedding, _modulation, _weight[step], _bias[step],
            rows, _dim, 1e-6f, area);
        Tensor result = new(new TensorShape([1L, _channels, frames, 2 * height, 2 * width]), DType.F32);
        try
        {
            PixelShuffles.DepthToSpace(backend, result, projected, new ShuffleSpec(ShuffleLayout.Tokens,
                ShuffleLayout.ChannelsFirst, 1, frames, height, width, _channels, 1, 2, 2, ChannelOrder.HWCT));
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    private static Tensor Flatten(Tensor source, int columns)
    {
        if (source.DType == DType.F32)
            return source.Reshape(new TensorShape(Bases, columns));
        if (source.DType != DType.BF16)
            throw new ArgumentException("Expected F32 or BF16 projection weights.", nameof(source));
        using Tensor view = source.Reshape(new TensorShape(Bases, columns));
        return view.CastTo(DType.F32);
    }

    private static Tensor Contract(IBackend backend, Tensor coefficients, Tensor basis, TensorShape shape)
    {
        Tensor result = new(new TensorShape(1, shape.ElementCount), DType.F32);
        try
        {
            backend.MatMul(result, coefficients, basis);
            return result.IntoShape(shape);
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _modulation.Dispose();
        for (int i = 0; i < _weight.Length; i++)
        {
            _weight[i]?.Dispose();
            _bias[i]?.Dispose();
        }
    }
}
