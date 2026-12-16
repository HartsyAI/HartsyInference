using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Vit;

/// <summary>One pre-norm ViT block over an <c>H×W</c> token grid: <c>x + attn(norm1(x))</c>, then <c>x + mlp(norm2(x))</c>, with a fused
/// qkv projection, optional window attention and optional decomposed relative positions.</summary>
/// <remarks>Runs in F32 through backend ops. SAM's ViT-B (windowed, relative positions) and a CLIP tower fed external patch embeddings
/// (global, no relative positions) are both configurations of this class. The block owns the widened copies of 16-bit weights it made.</remarks>
public sealed class VitBlock : IDisposable
{
    private readonly VitBlockConfig _config;
    private readonly List<Tensor> _owned = [];
    private readonly Tensor _norm1Weight, _norm1Bias, _qkvWeight, _qkvBias, _projWeight, _projBias;
    private readonly Tensor _norm2Weight, _norm2Bias, _fc1Weight, _fc1Bias, _fc2Weight, _fc2Bias;
    private readonly Tensor? _relPosH, _relPosW;
    private readonly Dictionary<(int H, int W), VitRelPosAttention> _relPosByGrid = [];

    /// <summary>Reads the block's tensors, checking every shape.</summary>
    /// <param name="config">Block shape and behaviour.</param>
    /// <param name="weights">Checkpoint tensors.</param>
    /// <param name="prefix">Key prefix of this block, for example <c>blocks.3.</c>.</param>
    /// <param name="keys">Names of the block's tensors under the prefix.</param>
    /// <param name="family">Name used in error messages.</param>
    public VitBlock(VitBlockConfig config, IReadOnlyDictionary<string, Tensor> weights, string prefix, VitBlockKeys keys, string family)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(keys);
        if (config.Dim % config.Heads != 0)
            throw new ArgumentException($"Width {config.Dim} is not divisible by {config.Heads} heads.", nameof(config));
        if (config.UsesRelPos && (keys.RelPosH is null || keys.RelPosW is null))
            throw new ArgumentException("A block with relative positions needs the table key names.", nameof(keys));
        _config = config;
        int d = config.Dim, m = config.MlpHidden;
        Tensor F(string name, params long[] shape) =>
            CheckpointTensors.RequireF32(weights, family, prefix + name, _owned, shape);
        _norm1Weight = F(keys.Norm1 + ".weight", d);
        _norm1Bias = F(keys.Norm1 + ".bias", d);
        _qkvWeight = F(keys.Qkv + ".weight", 3 * d, d);
        _qkvBias = F(keys.Qkv + ".bias", 3 * d);
        _projWeight = F(keys.Proj + ".weight", d, d);
        _projBias = F(keys.Proj + ".bias", d);
        _norm2Weight = F(keys.Norm2 + ".weight", d);
        _norm2Bias = F(keys.Norm2 + ".bias", d);
        _fc1Weight = F(keys.Fc1 + ".weight", m, d);
        _fc1Bias = F(keys.Fc1 + ".bias", m);
        _fc2Weight = F(keys.Fc2 + ".weight", d, m);
        _fc2Bias = F(keys.Fc2 + ".bias", d);
        if (config.UsesRelPos)
        {
            _relPosH = F(keys.RelPosH!);
            _relPosW = F(keys.RelPosW!);
        }
    }

    /// <summary>Runs the block on token-major tokens.</summary>
    /// <param name="backend">Backend that runs the ops.</param>
    /// <param name="tokens">F32 <c>[1, gridH·gridW, dim]</c>, row-major over the grid; not modified.</param>
    /// <param name="gridH">Grid rows.</param>
    /// <param name="gridW">Grid columns.</param>
    /// <returns>A new owned <c>[1, gridH·gridW, dim]</c> tensor.</returns>
    public Tensor Forward(IBackend backend, Tensor tokens, int gridH, int gridW)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(tokens);
        int n = gridH * gridW, d = _config.Dim;
        if (tokens.DType != DType.F32 || tokens.Shape.Rank != 3 || tokens.Shape[0] != 1 || tokens.Shape[1] != n || tokens.Shape[2] != d)
            throw new ArgumentException($"ViT block expects F32 tokens [1,{n},{d}]; got {tokens.DType} {tokens.Shape}.", nameof(tokens));

        using Tensor normed = new(tokens.Shape, DType.F32);
        backend.LayerNorm(normed, tokens, _norm1Weight, _norm1Bias, _config.NormEps);
        using Tensor attended = Attention(backend, normed, gridH, gridW);
        using Tensor afterAttention = new(tokens.Shape, DType.F32);
        backend.Add(afterAttention, tokens, attended);

        using Tensor normedMlp = new(tokens.Shape, DType.F32);
        backend.LayerNorm(normedMlp, afterAttention, _norm2Weight, _norm2Bias, _config.NormEps);
        using Tensor hidden = new(new TensorShape(1, n, _config.MlpHidden), DType.F32);
        backend.Linear(hidden, normedMlp, _fc1Weight, _fc1Bias);
        Activate(backend, hidden);
        using Tensor mlp = new(tokens.Shape, DType.F32);
        backend.Linear(mlp, hidden, _fc2Weight, _fc2Bias);
        Tensor output = new(tokens.Shape, DType.F32);
        backend.Add(output, afterAttention, mlp);
        return output;
    }

    private void Activate(IBackend backend, Tensor hidden)
    {
        if (_config.Activation == VitActivation.GeluErf)
        {
            backend.GeluErf(hidden, hidden);
            return;
        }

        using Tensor gate = new(hidden.Shape, DType.F32);
        backend.Scale(gate, hidden, 1.702f);
        backend.Sigmoid(gate, gate);
        backend.Mul(hidden, hidden, gate);
    }

    private Tensor Attention(IBackend backend, Tensor normed, int gridH, int gridW)
    {
        int d = _config.Dim;
        int window = _config.Window;
        bool windowed = window > 0;
        int h = gridH, w = gridW, windows = 1;
        Tensor rows = normed.Reshape(new TensorShape(gridH * gridW, d));
        Tensor? padded = null, gathered = null;
        int[]? restore = null;
        if (windowed)
        {
            int padH = (window - gridH % window) % window, padW = (window - gridW % window) % window;
            int paddedH = gridH + padH, paddedW = gridW + padW;
            Tensor source = rows;
            if (padH > 0 || padW > 0)
            {
                padded = new Tensor(new TensorShape(1, paddedH, paddedW, d), DType.F32);
                backend.Pad(padded, normed.Reshape(new TensorShape(1, gridH, gridW, d)),
                    new PadSpec(PadMode.Zero, [0, 0, 0, 0], [0, padH, padW, 0]));
                source = padded.Reshape(new TensorShape(paddedH * paddedW, d));
            }

            (int[] gather, int[] back) = WindowIndices(gridH, gridW, paddedW, window);
            restore = back;
            windows = (paddedH / window) * (paddedW / window);
            gathered = new Tensor(new TensorShape(windows * window * window, d), DType.F32);
            backend.GatherRows(gathered, source, gather);
            rows = gathered;
            h = w = window;
        }

        try
        {
            int tokens = windows * h * w;
            using Tensor qkv = new(new TensorShape(1, tokens, 3 * d), DType.F32);
            backend.Linear(qkv, rows.Reshape(new TensorShape(1, tokens, d)), _qkvWeight, _qkvBias);
            using Tensor packed = qkv.Reshape(new TensorShape(1, tokens, 3, d));
            using Tensor q = new(new TensorShape(1, tokens, 1, d), DType.F32);
            using Tensor k = new(new TensorShape(1, tokens, 1, d), DType.F32);
            using Tensor v = new(new TensorShape(1, tokens, 1, d), DType.F32);
            backend.Split([q, k, v], packed, 2);

            using Tensor attended = new(new TensorShape(tokens, d), DType.F32);
            if (_config.UsesRelPos)
            {
                VitRelPosAttention attention = RelPosFor(h, w);
                attention.Run(backend, q.Reshape(new TensorShape(tokens, d)), k.Reshape(new TensorShape(tokens, d)),
                    v.Reshape(new TensorShape(tokens, d)), windows, attended);
            }
            else
            {
                PlainAttention(backend, q, k, v, windows, h * w, attended);
            }

            Tensor projected = new(new TensorShape(1, gridH * gridW, d), DType.F32);
            if (windowed)
            {
                using Tensor restored = new(new TensorShape(gridH * gridW, d), DType.F32);
                backend.GatherRows(restored, attended, restore!);
                backend.Linear(projected, restored.Reshape(new TensorShape(1, gridH * gridW, d)), _projWeight, _projBias);
            }
            else
            {
                backend.Linear(projected, attended.Reshape(new TensorShape(1, gridH * gridW, d)), _projWeight, _projBias);
            }

            return projected;
        }
        finally
        {
            padded?.Dispose();
            gathered?.Dispose();
        }
    }

    private void PlainAttention(IBackend backend, Tensor q, Tensor k, Tensor v, int batch, int seq, Tensor attended)
    {
        int heads = _config.Heads, headDim = _config.HeadDim;
        using Tensor qh = new(new TensorShape(batch, heads, seq, headDim), DType.F32);
        using Tensor kh = new(new TensorShape(batch, heads, seq, headDim), DType.F32);
        using Tensor vh = new(new TensorShape(batch, heads, seq, headDim), DType.F32);
        backend.Permute0213(qh, q.Reshape(new TensorShape(batch, seq, heads, headDim)), seq, heads, headDim);
        backend.Permute0213(kh, k.Reshape(new TensorShape(batch, seq, heads, headDim)), seq, heads, headDim);
        backend.Permute0213(vh, v.Reshape(new TensorShape(batch, seq, heads, headDim)), seq, heads, headDim);
        using Tensor outHeads = new(new TensorShape(batch, heads, seq, headDim), DType.F32);
        backend.ScaledDotProductAttention(outHeads, qh, kh, vh, null, 1f / MathF.Sqrt(headDim));
        backend.Permute0213(attended.Reshape(new TensorShape(batch, seq, heads, headDim)), outHeads, heads, seq, headDim);
    }

    private VitRelPosAttention RelPosFor(int h, int w)
    {
        if (!_relPosByGrid.TryGetValue((h, w), out VitRelPosAttention? attention))
        {
            attention = new VitRelPosAttention(h, w, _config.Heads, _config.HeadDim, _relPosH!, _relPosW!);
            _relPosByGrid[(h, w)] = attention;
        }

        return attention;
    }

    /// <summary>Window-major row order of a grid padded to whole windows: <c>gather[i]</c> is the padded-grid row of window token
    /// <c>i</c>, and <c>back[r]</c> the window-major row of real token <c>r</c> (pad tokens have none).</summary>
    internal static (int[] Gather, int[] Back) WindowIndices(int gridH, int gridW, int paddedW, int window)
    {
        int paddedH = (gridH + window - 1) / window * window;
        int windowsAcross = paddedW / window;
        int windowsDown = paddedH / window;
        int[] gather = new int[paddedH * paddedW];
        int[] back = new int[gridH * gridW];
        int i = 0;
        for (int wy = 0; wy < windowsDown; wy++)
        {
            for (int wx = 0; wx < windowsAcross; wx++)
            {
                for (int iy = 0; iy < window; iy++)
                {
                    for (int ix = 0; ix < window; ix++, i++)
                    {
                        int y = wy * window + iy, x = wx * window + ix;
                        gather[i] = y * paddedW + x;
                        if (y < gridH && x < gridW) back[y * gridW + x] = i;
                    }
                }
            }
        }

        return (gather, back);
    }

    /// <summary>Every tensor a forward reads (the block's own weights and its relative-position tables), for a caller that frees a phase's device copies.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => [.. _owned, .. _relPosByGrid.Values.SelectMany(static a => a.EnumerateWeights())];

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (VitRelPosAttention a in _relPosByGrid.Values) a.Dispose();
        _relPosByGrid.Clear();
        foreach (Tensor t in _owned) t.Dispose();
        _owned.Clear();
    }
}
