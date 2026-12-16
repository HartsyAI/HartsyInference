using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Vision.VggtOmega;

/// <summary>VGGT-Omega's camera head: the last tap's camera and register tokens of every view (LayerNorm, then four attention blocks over all views' tokens together, no RoPE,
/// no Q/K norm) and a two-layer MLP on each view's camera token, <c>2 * dim → dim → 9</c>. The nine values are translation (3), a scalar-last quaternion (4) and the vertical
/// and horizontal field of view (2, <c>relu + 0.01</c>); the extrinsics are camera-from-world as they stand.
/// <para>Non-commercial: VGGT-Omega is released under a research-only licence (see docs/Research/GROG3D_ARCHITECTURE.md); this code is for research use, not for a hosted service.</para></summary>
public sealed class VggtOmegaCameraHead : IDisposable
{
    private const float FovFloor = 0.01f;

    private readonly VggtOmegaConfig _config;
    private readonly Dinov3Layer[] _trunk;
    private readonly List<Tensor> _owned = [];
    private Tensor? _normW, _normB, _trunkNormW, _trunkNormB, _w0, _b0, _w1, _b1;
    private bool _loaded;
    private bool _disposed;

    /// <summary>Builds the head without weights.</summary>
    public VggtOmegaCameraHead(VggtOmegaConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        _config = config;
        int width = 2 * config.Dim;
        if (width % config.CameraHeads != 0)
        {
            throw new ArgumentException($"The camera head's {config.CameraHeads} heads do not divide its width {width}.", nameof(config));
        }

        _trunk = [.. Enumerable.Range(0, config.CameraDepth).Select(_ => new Dinov3Layer(width, config.CameraHeads, 4 * width, config.Eps, gated: false))];
    }

    /// <summary>Loads the <c>camera_head.*</c> tensors; shapes are checked.</summary>
    /// <exception cref="InvalidOperationException">A tensor is missing or has another shape.</exception>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "camera_head.")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(weights);
        VggtOmegaKeys.RequireNoOthers(weights.Keys, prefix, VggtOmegaKeys.CameraHead(_config));
        Release();
        int width = 2 * _config.Dim, half = width / 2;
        Tensor Get(string key, params long[] shape)
        {
            if (!weights.TryGetValue(prefix + key, out Tensor? t) || t.DType != DType.F32 || !t.Shape.Equals(new TensorShape(shape)))
            {
                throw new InvalidOperationException($"VGGT-Omega weight '{prefix + key}' is missing or is not F32 {new TensorShape(shape)}.");
            }

            return t;
        }

        _normW = Get("token_norm.weight", width);
        _normB = Get("token_norm.bias", width);
        for (int i = 0; i < _trunk.Length; i++)
        {
            Dictionary<string, Tensor> block = new(StringComparer.Ordinal);
            Dinov3TimmKeys.AddBlock(block, weights, $"{prefix}trunk.{i}.", "b.", width, 4 * width, false, true, false, VggtOmegaKeys.TimmNames, _owned);
            _trunk[i].LoadWeights(block, "b", _owned);
        }

        _trunkNormW = Get("trunk_norm.weight", width);
        _trunkNormB = Get("trunk_norm.bias", width);
        _w0 = Get("camera_branch.0.weight", half, width);
        _b0 = Get("camera_branch.0.bias", half);
        _w1 = Get("camera_branch.2.weight", 9, half);
        _b1 = Get("camera_branch.2.bias", 9);
        _loaded = true;
    }

    /// <summary>Every tensor the head reads, for preloading on a device.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] own = [_normW, _normB, _trunkNormW, _trunkNormB, _w0, _b0, _w1, _b1];
        foreach (Tensor? t in own)
        {
            if (t is not null)
            {
                yield return t;
            }
        }

        foreach (Dinov3Layer layer in _trunk)
        {
            foreach (Tensor t in layer.EnumerateWeights())
            {
                yield return t;
            }
        }
    }

    /// <summary>The pose encodings <c>[views * 9]</c>, view-major, from the aggregator's tokens. <paramref name="tap"/> receives <c>camera_trunk{i}</c>, the trunk blocks' outputs.</summary>
    public float[] Forward(IBackend backend, VggtOmegaTokens tokens, Action<string, Tensor>? tap = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(tokens);
        if (!_loaded)
        {
            throw new InvalidOperationException("Call LoadWeights first.");
        }

        Tensor last = tokens.Taps[^1];
        int views = tokens.Views, start = tokens.PatchStart, width = 2 * _config.Dim;
        using Tensor special = new(new TensorShape(views, start, width), DType.F32);
        HartsyInference.Core.Backends.Layout.StridedCopies.SliceAxis(backend, special, last, 1, 0, start);
        Tensor x;
        using (Tensor normed = new(special.Shape, DType.F32))
        {
            backend.LayerNorm(normed, special, _normW!, _normB!, _config.Eps);
            x = normed.IntoShape(new TensorShape(1, (long)views * start, width));
        }

        try
        {
            for (int i = 0; i < _trunk.Length; i++)
            {
                Tensor next = _trunk[i].Forward(backend, x, null, null);
                x.Dispose();
                x = next;
                tap?.Invoke($"camera_trunk{i}", x);
            }

            // The camera token of each view: row 0 of its camera-and-register rows.
            using Tensor cameraRows = new(new TensorShape(views, 1, width), DType.F32);
            using Tensor grouped = x.IntoShape(new TensorShape(views, start, width));
            HartsyInference.Core.Backends.Layout.StridedCopies.SliceAxis(backend, cameraRows, grouped, 1, 0, 1);
            using Tensor flat = cameraRows.IntoShape(new TensorShape(views, width));
            using Tensor cameraNormed = new(flat.Shape, DType.F32);
            backend.LayerNorm(cameraNormed, flat, _trunkNormW!, _trunkNormB!, _config.Eps);
            using Tensor hidden = new(new TensorShape(views, width / 2), DType.F32);
            backend.Linear(hidden, cameraNormed, _w0!, _b0!);
            using Tensor activated = new(hidden.Shape, DType.F32);
            backend.GeluErf(activated, hidden);
            using Tensor raw = new(new TensorShape(views, 9), DType.F32);
            backend.Linear(raw, activated, _w1!, _b1!);
            float[] encoding = raw.AsReadOnlySpan<float>().ToArray();
            for (int v = 0; v < views; v++)
            {
                encoding[v * 9 + 7] = MathF.Max(encoding[v * 9 + 7], 0f) + FovFloor;
                encoding[v * 9 + 8] = MathF.Max(encoding[v * 9 + 8], 0f) + FovFloor;
            }

            return encoding;
        }
        finally
        {
            x.Dispose();
        }
    }

    private void Release()
    {
        _loaded = false;
        _normW = _normB = _trunkNormW = _trunkNormB = _w0 = _b0 = _w1 = _b1 = null;
        foreach (Dinov3Layer layer in _trunk)
        {
            layer.ReleaseWeights();
        }

        foreach (Tensor copy in _owned)
        {
            copy.Dispose();
        }

        _owned.Clear();
    }

    /// <summary>Frees the copies made at load; the loader's tensors stay with their owner.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        Release();
    }
}
