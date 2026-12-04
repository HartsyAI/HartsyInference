using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Ming;

/// <summary>The loaded parts of the Ming-Image text conditioning: the BailingMoeV2 text decoder with its query tokens, the bidirectional
/// connector, the connector's <c>proj_in</c> and <c>proj_out</c>, and the directvlm projection (<c>proj_directvlm</c>: RMSNorm 6144, then Linear
/// 6144 to 3840 with bias). The encoder owns every member and disposes them.</summary>
/// <param name="QueryTokens">The learned query tokens, <c>[256, 2048]</c> F32 on the host.</param>
public sealed record MingConditioningWeights(
    GenericTransformer Text, TransformerConfig TextConfig,
    GenericTransformer Connector, TransformerConfig ConnectorConfig,
    float[] QueryTokens,
    Tensor ProjIn, Tensor ProjInBias, Tensor ProjOut, Tensor ProjOutBias,
    Tensor DirectNorm, Tensor DirectWeight, Tensor DirectBias);

/// <summary>The two conditioning streams of a batch: the connector stream <c>[B, 256, 2560]</c>, and the directvlm stream <c>[B, L, 3840]</c>, where
/// <c>L</c> is the longest prompt's cut length and shorter prompts are padded with zero-input rows (their projected value is the bias).
/// <see cref="DirectVlmLengths"/> is each prompt's own cut length (its last kept row plus one); the rows past it are batch padding. The caller owns both tensors.</summary>
public sealed record MingConditioningStreams(Tensor Connector, Tensor DirectVlm, int[] DirectVlmLengths);

/// <summary>Encodes Ming-Image prompts into their two conditioning streams (upstream <c>modeling_bailingmm2.py:661-740</c>, commit
/// <c>041945f5c36d20cbf0fc6debc0a810a747e19644</c>). Each prompt runs alone through the causal text decoder, so no padding reaches the
/// decoder and the streams do not depend on the batch. Ids come from <see cref="MingPrompt.Build"/>.</summary>
public sealed class MingConditioningEncoder : IDisposable
{
    /// <summary>Text decoder width: the query tokens, the taps and the connector's input.</summary>
    public const int Hidden = 2048;

    /// <summary>Connector width (Qwen2.5-1.5B): <c>proj_in</c> maps <see cref="Hidden"/> to this.</summary>
    public const int ConnectorWidth = 1536;

    /// <summary>Connector stream width: <c>proj_out</c> maps the connector to this, the DiT's caption width.</summary>
    public const int ConditioningWidth = 2560;

    /// <summary>Directvlm stream width.</summary>
    public const int DirectVlmWidth = 3840;

    /// <summary>The tapped layers (0-based, the raw output of the layer): tap <c>i</c> is HF <c>hidden_states[i + 1]</c>, so taps 4 and 11 are
    /// HF's <c>hidden_states[5]</c> and <c>[12]</c>. HF's <c>hidden_states[20]</c>, the third directvlm tap, is the final normed state.</summary>
    public static readonly int[] TapLayers = [4, 11];

    private readonly MingConditioningWeights _w;
    private int _disposed;

    /// <summary>Checks the shapes of <paramref name="weights"/> against the Ming-Image text encoder and takes ownership of them.</summary>
    /// <exception cref="ArgumentException">A config or tensor shape does not match the Ming-Image text encoder.</exception>
    public MingConditioningEncoder(MingConditioningWeights weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _w = weights;
        if (weights.TextConfig.Bidirectional) throw new ArgumentException("The text decoder is causal; Bidirectional belongs to the connector.", nameof(weights));
        if (!weights.ConnectorConfig.Bidirectional) throw new ArgumentException("The connector must be bidirectional.", nameof(weights));
        if (weights.TextConfig.HiddenSize != Hidden || weights.TextConfig.NumLayers <= TapLayers[^1] || weights.TextConfig.Moe is null)
            throw new ArgumentException($"The text decoder must be a {Hidden}-wide BailingMoeV2 with at least {TapLayers[^1] + 1} layers.", nameof(weights));
        if (weights.ConnectorConfig.HiddenSize != ConnectorWidth)
            throw new ArgumentException($"The connector must be {ConnectorWidth} wide.", nameof(weights));
        if (weights.QueryTokens.Length != MingPrompt.QueryRows * Hidden)
            throw new ArgumentException($"The query tokens must hold {MingPrompt.QueryRows} rows of {Hidden}.", nameof(weights));
        Check(weights.ProjIn, nameof(weights.ProjIn), ConnectorWidth, Hidden);
        Check(weights.ProjInBias, nameof(weights.ProjInBias), ConnectorWidth);
        Check(weights.ProjOut, nameof(weights.ProjOut), ConditioningWidth, ConnectorWidth);
        Check(weights.ProjOutBias, nameof(weights.ProjOutBias), ConditioningWidth);
        Check(weights.DirectNorm, nameof(weights.DirectNorm), 3 * Hidden);
        Check(weights.DirectWeight, nameof(weights.DirectWeight), DirectVlmWidth, 3 * Hidden);
        Check(weights.DirectBias, nameof(weights.DirectBias), DirectVlmWidth);
    }

    /// <summary>Encodes each prompt's full id sequence (from <see cref="MingPrompt.Build"/>) and returns both streams.</summary>
    /// <exception cref="ObjectDisposedException">The encoder was disposed.</exception>
    public MingConditioningStreams Encode(IBackend backend, IReadOnlyList<int[]> prompts)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(prompts);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (prompts.Count == 0) throw new ArgumentException("Encode needs at least one prompt.", nameof(prompts));

        int batch = prompts.Count;
        float[][] connector = new float[batch][];
        float[][] final = new float[batch][];
        float[][] tap4 = new float[batch][];
        float[][] tap11 = new float[batch][];
        int[] real = new int[batch];
        for (int b = 0; b < batch; b++)
        {
            (connector[b], final[b], tap4[b], tap11[b], real[b]) = RunPrompt(backend, prompts[b]);
        }

        // Connector stream: [B, 256, 2560].
        Tensor connectorStream = FromHost(Concat(connector), batch, MingPrompt.QueryRows, ConditioningWidth);

        // Directvlm stream: kept rows are the real prompt rows (labels < 0 and attended). Rows of a shorter prompt inside L are zeroed.
        bool[][] kept = new bool[batch][];
        for (int b = 0; b < batch; b++)
        {
            int total = prompts[b].Length;
            int[] labels = MingDirectVlm.Labels(real[b], total);
            int[] attention = new int[total];
            Array.Fill(attention, 1);
            kept[b] = MingDirectVlm.KeptRows(labels, attention);
        }
        Tensor directvlm = MingDirectVlm.Stream(backend, final, tap4, tap11, kept, _w.DirectNorm, _w.TextConfig.RmsNormEps, _w.DirectWeight, _w.DirectBias);
        int[] lengths = kept.Select(static k => MingDirectVlm.CutLength([k])).ToArray();
        return new MingConditioningStreams(connectorStream, directvlm, lengths);
    }

    /// <summary>Every tensor the encoder holds: the text decoder's and the connector's weights and the projections, for the pipeline to free.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _w.Text.EnumerateWeights()) yield return t;
        foreach (Tensor t in _w.Connector.EnumerateWeights()) yield return t;
        yield return _w.ProjIn;
        yield return _w.ProjInBias;
        yield return _w.ProjOut;
        yield return _w.ProjOutBias;
        yield return _w.DirectNorm;
        yield return _w.DirectWeight;
        yield return _w.DirectBias;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _w.Text.Dispose();
        _w.Connector.Dispose();
        foreach (Tensor t in new[] { _w.ProjIn, _w.ProjInBias, _w.ProjOut, _w.ProjOutBias, _w.DirectNorm, _w.DirectWeight, _w.DirectBias })
            t.Dispose();
    }

    /// <summary>One prompt: the text decoder run with the query block, then the connector over the 256 query rows. Returns the connector output
    /// <c>[256 · 2560]</c>, the final normed state and the two tapped states (<c>[rows · 2048]</c> each), and the real length.</summary>
    private (float[] Connector, float[] Final, float[] Tap4, float[] Tap11, int Real) RunPrompt(IBackend backend, int[] ids)
    {
        int real = MingPrompt.RealLength(ids);
        int rows = ids.Length;
        float[] positions = BailingVideoRope.Positions(real, rows);
        int[] routers = new int[rows];
        for (int r = 0; r < rows; r++) routers[r] = ids[r] == MingPrompt.ImagePatchToken ? 1 : 0;

        float[] tap4 = [], tap11 = [], final;
        using (Tensor embeds = new(new TensorShape(1, rows, Hidden), DType.F32))
        {
            _w.Text.EmbedLookup(embeds, ids);
            Span<float> rowsSpan = embeds.AsSpan<float>();
            int query = 0;
            for (int r = 0; r < rows; r++)
            {
                if (ids[r] != MingPrompt.ImagePatchToken) continue;
                _w.QueryTokens.AsSpan(query * Hidden, Hidden).CopyTo(rowsSpan.Slice(r * Hidden, Hidden));
                query++;
            }
            MultimodalRope rope = BailingVideoRope.Tables(positions, _w.TextConfig.HeadDim, _w.TextConfig.RotaryDim, _w.TextConfig.RopeTheta);
            using Tensor cos = rope.TextCos;
            using Tensor sin = rope.TextSin;
            using KvCache cache = new(_w.TextConfig.NumLayers, 1, _w.TextConfig.NumKvHeads, _w.TextConfig.HeadDim);
            _w.Text.MoeRowRouters = routers;
            try
            {
                using Tensor hidden = _w.Text.ForwardEmbeds(backend, embeds, rows, 0, cache, applyFinalNorm: true,
                    layerTap: (i, h) =>
                    {
                        if (i == TapLayers[0]) tap4 = h.AsReadOnlySpan<float>().ToArray();
                        else if (i == TapLayers[1]) tap11 = h.AsReadOnlySpan<float>().ToArray();
                    }, rope: rope);
                final = hidden.AsReadOnlySpan<float>().ToArray();
            }
            finally
            {
                _w.Text.MoeRowRouters = null;
            }
        }

        // Connector: the 256 query rows only, bidirectional over positions 0..255, then proj_out. No L2 normalisation.
        float[] query256 = new float[MingPrompt.QueryRows * Hidden];
        final.AsSpan((real + 1) * Hidden, MingPrompt.QueryRows * Hidden).CopyTo(query256);
        using Tensor queryIn = FromHost(query256, 1, MingPrompt.QueryRows, Hidden);
        using Tensor projected = new(new TensorShape(1, MingPrompt.QueryRows, ConnectorWidth), DType.F32);
        ProjectionOps.Project(backend, projected, queryIn, _w.ProjIn, _w.ProjInBias, lowVram: false);
        using KvCache connectorCache = new(_w.ConnectorConfig.NumLayers, 1, _w.ConnectorConfig.NumKvHeads, _w.ConnectorConfig.HeadDim);
        using Tensor connected = _w.Connector.ForwardEmbeds(backend, projected, MingPrompt.QueryRows, 0, connectorCache, applyFinalNorm: true);
        using Tensor outStream = new(new TensorShape(1, MingPrompt.QueryRows, ConditioningWidth), DType.F32);
        ProjectionOps.Project(backend, outStream, connected, _w.ProjOut, _w.ProjOutBias, lowVram: false);
        return (outStream.AsReadOnlySpan<float>().ToArray(), final, tap4, tap11, real);
    }

    private static void Check(Tensor t, string name, params int[] dims)
    {
        bool ok = t.Shape.Rank == dims.Length;
        for (int i = 0; ok && i < dims.Length; i++) ok = (int)t.Shape[i] == dims[i];
        if (!ok) throw new ArgumentException($"{name} must have shape [{string.Join(", ", dims)}].", name);
    }

    private static float[] Concat(float[][] parts)
    {
        int n = parts.Sum(static p => p.Length);
        float[] all = new float[n];
        int at = 0;
        foreach (float[] p in parts)
        {
            p.CopyTo(all, at);
            at += p.Length;
        }
        return all;
    }

    private static Tensor FromHost(float[] data, params int[] shape)
    {
        Tensor t = new(new TensorShape(shape.Select(static d => (long)d).ToArray()), DType.F32);
        data.AsSpan().CopyTo(t.AsSpan<float>());
        return t;
    }
}

/// <summary>The directvlm row rule (upstream <c>modeling_bailingmm2.py:716-734</c>): a row is kept when its label is negative and it is attended.
/// Labels: real prompt rows <c>-100</c>, the query block <c>+1</c>, padding <c>-100</c> (and attention 0).</summary>
public static class MingDirectVlm
{
    /// <summary>The label of an ignored row (a real prompt row or padding).</summary>
    public const int LabelIgnored = -100;

    /// <summary>The label of a query-block row.</summary>
    public const int LabelBlock = 1;

    /// <summary>The labels of one prompt: real rows <c>-100</c>, the block <c>+1</c>, the rest <c>-100</c>.</summary>
    public static int[] Labels(int realLength, int totalLength)
    {
        int[] labels = new int[totalLength];
        for (int r = 0; r < totalLength; r++)
            labels[r] = r >= realLength && r < realLength + MingPrompt.BlockRows ? LabelBlock : LabelIgnored;
        return labels;
    }

    /// <summary>Upstream's kept-row mask <c>(labels &lt; 0) · attention</c>.</summary>
    public static bool[] KeptRows(ReadOnlySpan<int> labels, ReadOnlySpan<int> attention)
    {
        if (labels.Length != attention.Length) throw new ArgumentException("Labels and attention must have one entry per row.", nameof(attention));
        bool[] kept = new bool[labels.Length];
        for (int r = 0; r < labels.Length; r++) kept[r] = labels[r] < 0 && attention[r] != 0;
        return kept;
    }

    /// <summary>The directvlm stream <c>[B, L, 3840]</c>: per prompt, hidden states 5, 12 and 20 (taps 4 and 11, and the final normed state) are
    /// concatenated to 6144 wide, and rows that are not kept are zero. RMSNorm, then the projection, run over all <c>L</c> rows, so a zeroed row
    /// projects to the bias.</summary>
    /// <param name="final">Final normed states per prompt, <c>[rows · 2048]</c> F32 on the host.</param>
    /// <param name="tap4">Raw output of layer 4 (HF <c>hidden_states[5]</c>) per prompt, <c>[rows · 2048]</c>.</param>
    /// <param name="tap11">Raw output of layer 11 (HF <c>hidden_states[12]</c>) per prompt, <c>[rows · 2048]</c>.</param>
    /// <param name="kept">The kept-row mask per prompt from <see cref="KeptRows"/>.</param>
    public static Tensor Stream(IBackend backend, IReadOnlyList<float[]> final, IReadOnlyList<float[]> tap4, IReadOnlyList<float[]> tap11,
        IReadOnlyList<bool[]> kept, Tensor norm, float eps, Tensor weight, Tensor bias)
    {
        ArgumentNullException.ThrowIfNull(backend);
        int batch = kept.Count;
        int width = (int)norm.Shape[0];
        int hidden = width / 3;
        if (width % 3 != 0 || hidden * 3 != width)
            throw new ArgumentException("The directvlm norm must span the three taps.", nameof(norm));
        if (batch == 0 || final.Count != batch || tap4.Count != batch || tap11.Count != batch)
            throw new ArgumentException("Every prompt needs its final state and both taps.", nameof(kept));
        int cut = CutLength(kept);
        float[] input = new float[(long)batch * cut * width];
        for (int b = 0; b < batch; b++)
        {
            for (int r = 0; r < cut && r < kept[b].Length; r++)
            {
                if (!kept[b][r]) continue;
                int at = (b * cut + r) * width;
                // Upstream's order: hidden_states 5, 12, 20.
                tap4[b].AsSpan(r * hidden, hidden).CopyTo(input.AsSpan(at, hidden));
                tap11[b].AsSpan(r * hidden, hidden).CopyTo(input.AsSpan(at + hidden, hidden));
                final[b].AsSpan(r * hidden, hidden).CopyTo(input.AsSpan(at + 2 * hidden, hidden));
            }
        }
        using Tensor x = new(new TensorShape(batch, cut, width), DType.F32);
        input.AsSpan().CopyTo(x.AsSpan<float>());
        using Tensor normed = new(new TensorShape(batch, cut, width), DType.F32);
        backend.RmsNorm(normed, x, norm, eps);
        Tensor output = new(new TensorShape(batch, cut, (long)weight.Shape[0]), DType.F32);
        ProjectionOps.Project(backend, output, normed, weight, bias, lowVram: false);
        return output;
    }

    /// <summary>The cut length <c>L</c>: the longest prompt's last kept row plus one. With nothing kept upstream's argmax gives 1.</summary>
    public static int CutLength(IReadOnlyList<bool[]> kept)
    {
        int cut = 1;
        foreach (bool[] row in kept)
        {
            for (int r = row.Length - 1; r >= 0; r--)
            {
                if (!row[r]) continue;
                cut = Math.Max(cut, r + 1);
                break;
            }
        }
        return cut;
    }
}
