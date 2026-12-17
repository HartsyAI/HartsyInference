using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Codecs.Oobleck;

/// <summary>Oobleck residual unit (diffusers <c>OobleckResidualUnit</c>) — SnakeBeta → dilated WNConv1d(k7) → SnakeBeta → WNConv1d(k1) → residual add.</summary>
/// <remarks>
/// <code>
///   y = SnakeBeta(x)                                  # logscale alpha/beta snake
///   y = WNConv1d(dim, dim, k=7, dilation=d, padding=(7-1)*d/2)(y)
///   y = SnakeBeta(y)
///   y = WNConv1d(dim, dim, k=1)(y)
///   return x + y                                      # symmetric pad keeps T equal
/// </code>
///
/// <para>Differs from <c>DacResidualUnit</c> in the activation: Oobleck's Snake1d stores LOG-scale
/// <c>alpha</c>/<c>beta</c> parameters of shape <c>[1, dim, 1]</c> — both are exponentiated once at
/// load time, then fed to <see cref="IBackend.Snake"/>'s snake-beta path (divisor = beta + ε).</para>
///
/// <para>State-dict keys (real ACE-Step 1.5 / descript <c>nn.Sequential</c> layout — the residual
/// unit is itself a <c>Sequential</c> of [Snake, WNConv1d k=7, Snake, WNConv1d k=1]):
/// <c>{prefix}.layers.0.{alpha,beta}</c>, <c>{prefix}.layers.1.{weight_g,weight_v,bias}</c>,
/// <c>{prefix}.layers.2.{alpha,beta}</c>, <c>{prefix}.layers.3.{weight_g,weight_v,bias}</c>.</para></remarks>
internal sealed class OobleckResidualUnit(string prefix, int dim, int dilation)
{
    /// <summary>Taps of the dilated convolution.</summary>
    internal const int Kernel = 7;

    /// <summary>The dilations of the units in a block, in order.</summary>
    internal static readonly int[] Dilations = [1, 3, 9];

    private readonly string _prefix = prefix;
    private readonly int _dim = dim;
    private readonly int _dilation = dilation;

    private Tensor? _snake1Alpha, _snake1Beta;
    private Tensor? _snake2Alpha, _snake2Beta;
    private Tensor? _conv1W, _conv1B;
    private Tensor? _conv2W, _conv2B;

    /// <summary>Loads the unit's weights. Every tensor this unit creates goes to <paramref name="owned"/>; a borrowed F32 bias does not.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, ICollection<IDisposable> owned)
    {
        (_snake1Alpha, _snake1Beta) = OobleckOps.LoadSnake(w, $"{_prefix}.layers.0", _dim, owned);
        _conv1W = OobleckOps.LoadFused(w, $"{_prefix}.layers.1", owned);
        _conv1B = TensorCasts.EnsureF32(w[$"{_prefix}.layers.1.bias"], owned);
        (_snake2Alpha, _snake2Beta) = OobleckOps.LoadSnake(w, $"{_prefix}.layers.2", _dim, owned);
        _conv2W = OobleckOps.LoadFused(w, $"{_prefix}.layers.3", owned);
        _conv2B = TensorCasts.EnsureF32(w[$"{_prefix}.layers.3.bias"], owned);
    }

    /// <summary>Forward — channels-first <c>[B, dim, T]</c>. Returns a fresh tensor; input is NOT disposed.</summary>
    public Tensor Forward(IBackend backend, Tensor x, int batch, int t)
    {
        if (_conv1W is null) throw new InvalidOperationException($"OobleckResidualUnit '{_prefix}' weights not loaded.");

        // A refused op leaves nothing behind: the tensors in flight are freed before the failure goes up.
        Tensor? first = null, second = null;
        try
        {
            first = new(x.Shape, DType.F32);
            backend.Snake(first, x, _snake1Alpha!, _snake1Beta);

            // Symmetric padding (k-1)*d/2 keeps T unchanged (k=7 → (k-1)*d even for any d).
            int pad = (Kernel - 1) * _dilation / 2;
            second = new(new TensorShape(batch, _dim, t), DType.F32);
            backend.Conv1d(second, first, _conv1W!, _conv1B,
                stride: 1, padLeft: pad, padRight: pad, dilation: _dilation, groups: 1);
            first.Dispose();

            first = new(second.Shape, DType.F32);
            backend.Snake(first, second, _snake2Alpha!, _snake2Beta);
            second.Dispose();

            second = new(new TensorShape(batch, _dim, t), DType.F32);
            backend.Conv1d(second, first, _conv2W!, _conv2B, stride: 1, padLeft: 0, padRight: 0, dilation: 1, groups: 1);
            first.Dispose();

            first = new(second.Shape, DType.F32);
            backend.Add(first, x, second);
            second.Dispose();
            return first;
        }
        catch
        {
            first?.Dispose();
            second?.Dispose();
            throw;
        }
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] all = [_snake1Alpha, _snake1Beta, _snake2Alpha, _snake2Beta, _conv1W, _conv1B, _conv2W, _conv2B];
        foreach (Tensor? t in all) if (t is not null) yield return t;
    }
}
