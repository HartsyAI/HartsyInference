using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ThreeD.Models.Hunyuan3D;

/// <summary>ShapeVAE transformer self-attention block (CLIP-style <c>ResidualAttentionBlock</c>), <b>GPU-resident</b> end to end via <see cref="IBackend"/> ops.</summary>
internal sealed unsafe class Hunyuan3DVaeResBlock
{
    private readonly int _width, _heads, _headDim, _mlpDim;
    private Tensor? _ln1W, _ln1B, _qW, _kW, _vW, _projW, _projB, _qnW, _qnB, _knW, _knB;
    private Tensor? _ln2W, _ln2B, _fcW, _fcB, _fcpW, _fcpB;
    private AttentionLayer? _attn;

    public Hunyuan3DVaeResBlock(int width, int heads)
    {
        _width = width; _heads = heads; _headDim = width / heads; _mlpDim = 4 * width;
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string p)
    {
        _ln1W = F(w, $"{p}.ln_1.weight"); _ln1B = F(w, $"{p}.ln_1.bias");
        (_qW, _kW, _vW) = Hunyuan3DVaeOps.SplitInterleavedWeight(w[$"{p}.attn.c_qkv.weight"], 3, _heads, _headDim);
        _projW = F(w, $"{p}.attn.c_proj.weight"); _projB = F(w, $"{p}.attn.c_proj.bias");
        _qnW = F(w, $"{p}.attn.attention.q_norm.weight"); _qnB = F(w, $"{p}.attn.attention.q_norm.bias");
        _knW = F(w, $"{p}.attn.attention.k_norm.weight"); _knB = F(w, $"{p}.attn.attention.k_norm.bias");
        _ln2W = F(w, $"{p}.ln_2.weight"); _ln2B = F(w, $"{p}.ln_2.bias");
        _fcW = F(w, $"{p}.mlp.c_fc.weight"); _fcB = F(w, $"{p}.mlp.c_fc.bias");
        _fcpW = F(w, $"{p}.mlp.c_proj.weight"); _fcpB = F(w, $"{p}.mlp.c_proj.bias");
        _attn = new AttentionLayer(
            new AttentionLayerConfig { Heads = _heads, KvHeads = _heads, HeadDim = _headDim, ComputeDType = DType.F32, AllowF16 = true },
            new AttentionLayerWeights { Query = _qW, Key = _kW, Value = _vW, Output = _projW, OutputBias = _projB });
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] all = [_ln1W, _ln1B, _qW, _kW, _vW, _projW, _projB, _qnW, _qnB, _knW, _knB, _ln2W, _ln2B, _fcW, _fcB, _fcpW, _fcpB];
        foreach (Tensor? t in all) if (t is not null) yield return t;
    }

    public Tensor Forward(IBackend backend, Tensor x)
    {
        int n = (int)x.Shape[1];
        TensorShape flat = new(1, n, _width), heads = new(1, n, _heads, _headDim);

        Tensor n1 = new(flat, DType.F32); backend.LayerNorm(n1, x, _ln1W!, _ln1B!, 1e-6f);
        (Tensor q, Tensor k, Tensor v) = _attn!.ProjectSelf(backend, n1, releaseInput: true);
        Tensor qn = new(heads, DType.F32); backend.LayerNorm(qn, q, _qnW!, _qnB!, 1e-6f); q.Dispose();
        Tensor kn = new(heads, DType.F32); backend.LayerNorm(kn, k, _knW!, _knB!, 1e-6f); k.Dispose();
        Tensor attnFlat = _attn.Attend(backend, qn, kn, v, flat, default);
        Tensor proj = _attn.ProjectOutput(backend, attnFlat);
        Tensor x1 = new(flat, DType.F32); backend.Add(x1, x, proj); proj.Dispose();

        Tensor n2 = new(flat, DType.F32); backend.LayerNorm(n2, x1, _ln2W!, _ln2B!, 1e-6f);
        Tensor f1 = new(new TensorShape(1, n, _mlpDim), DType.F32); backend.Linear(f1, n2, _fcW!, _fcB!); n2.Dispose();
        Tensor act = new(f1.Shape, DType.F32); backend.Gelu(act, f1); f1.Dispose();
        Tensor f2 = new(flat, DType.F32); backend.Linear(f2, act, _fcpW!, _fcpB!); act.Dispose();
        Tensor x2 = new(flat, DType.F32); backend.Add(x2, x1, f2); x1.Dispose(); f2.Dispose();
        return x2;
    }

    private static Tensor F(IReadOnlyDictionary<string, Tensor> w, string k) => Hunyuan3DShapeVae.F32(w[k]);
}

/// <summary>ShapeVAE <c>geo_decoder</c> (GPU-resident): Fourier-embeds query points, cross-attends them to the latents via precomputed K/V, and projects to a scalar occupancy.</summary>
internal sealed unsafe class Hunyuan3DGeoDecoder
{
    private readonly int _width, _heads, _headDim, _mlpDim, _latentWidth;
    private readonly bool _lnPost;
    private readonly FourierEmbedSpec _fourier;
    private Tensor? _latentsProjW, _latentsProjB;
    private Tensor? _qProjW, _qProjB;
    private Tensor? _ln1W, _ln1B, _ln2W, _ln2B, _ln3W, _ln3B;
    private Tensor? _cqW, _ckW, _cvW, _cprojW, _cprojB, _qnW, _qnB, _knW, _knB;
    private Tensor? _fcW, _fcB, _fcpW, _fcpB;
    private Tensor? _lnPostW, _lnPostB, _outW, _outB;
    private AttentionLayer? _attn;

    /// <param name="latentWidth">Width of the processed latents; the decoder is narrower (<paramref name="width"/>) when it projects them down first.</param>
    /// <param name="lnPost">Whether <c>ln_post</c> and the QK norms exist; the turbo VAE has neither.</param>
    public Hunyuan3DGeoDecoder(int width, int heads, int bands, int latentWidth, int mlpRatio, bool lnPost)
    {
        _width = width; _heads = heads; _headDim = width / heads; _mlpDim = mlpRatio * width;
        _latentWidth = latentWidth; _lnPost = lnPost;
        _fourier = new FourierEmbedSpec(InputDims: 3, bands, IncludeInput: true);
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string p)
    {
        if (_latentWidth != _width)
        {
            _latentsProjW = F(w, $"{p}.latents_proj.weight"); _latentsProjB = F(w, $"{p}.latents_proj.bias");
        }
        _qProjW = F(w, $"{p}.query_proj.weight"); _qProjB = F(w, $"{p}.query_proj.bias");
        string c = $"{p}.cross_attn_decoder";
        _ln1W = F(w, $"{c}.ln_1.weight"); _ln1B = F(w, $"{c}.ln_1.bias");
        _ln2W = F(w, $"{c}.ln_2.weight"); _ln2B = F(w, $"{c}.ln_2.bias");
        _ln3W = F(w, $"{c}.ln_3.weight"); _ln3B = F(w, $"{c}.ln_3.bias");
        _cqW = F(w, $"{c}.attn.c_q.weight");
        (_ckW, _cvW, _) = Hunyuan3DVaeOps.SplitInterleavedWeight(w[$"{c}.attn.c_kv.weight"], 2, _heads, _headDim);
        _cprojW = F(w, $"{c}.attn.c_proj.weight"); _cprojB = F(w, $"{c}.attn.c_proj.bias");
        if (_lnPost)
        {
            _qnW = F(w, $"{c}.attn.attention.q_norm.weight"); _qnB = F(w, $"{c}.attn.attention.q_norm.bias");
            _knW = F(w, $"{c}.attn.attention.k_norm.weight"); _knB = F(w, $"{c}.attn.attention.k_norm.bias");
            _lnPostW = F(w, $"{p}.ln_post.weight"); _lnPostB = F(w, $"{p}.ln_post.bias");
        }
        _fcW = F(w, $"{c}.mlp.c_fc.weight"); _fcB = F(w, $"{c}.mlp.c_fc.bias");
        _fcpW = F(w, $"{c}.mlp.c_proj.weight"); _fcpB = F(w, $"{c}.mlp.c_proj.bias");
        _outW = F(w, $"{p}.output_proj.weight"); _outB = F(w, $"{p}.output_proj.bias");
        _attn = new AttentionLayer(new AttentionLayerConfig { Heads = _heads, KvHeads = _heads, HeadDim = _headDim, ComputeDType = DType.F32, AllowF16 = true });
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] all = [_latentsProjW, _latentsProjB, _qProjW, _qProjB, _ln1W, _ln1B, _ln2W, _ln2B, _ln3W, _ln3B, _cqW, _ckW, _cvW, _cprojW, _cprojB,
            _qnW, _qnB, _knW, _knB, _fcW, _fcB, _fcpW, _fcpB, _lnPostW, _lnPostB, _outW, _outB];
        foreach (Tensor? t in all) if (t is not null) yield return t;
    }

    /// <summary>Precomputes the query-independent cross-attn K/V (head-major, permuted to <c>[1,H,Nl,D]</c>) from the processed latents.</summary>
    public (Tensor kP, Tensor vP) PrepareKv(IBackend backend, Tensor latents)
    {
        int nl = (int)latents.Shape[1];
        TensorShape flat = new(1, nl, _width), heads = new(1, nl, _heads, _headDim), mh = new(1, _heads, nl, _headDim);
        Tensor projected = latents;
        if (_latentsProjW is not null)
        {
            projected = new(flat, DType.F32); backend.Linear(projected, latents, _latentsProjW, _latentsProjB!);
        }
        Tensor n2 = new(flat, DType.F32); backend.LayerNorm(n2, projected, _ln2W!, _ln2B!, 1e-6f);
        if (!ReferenceEquals(projected, latents)) projected.Dispose();
        Tensor k = new(heads, DType.F32); backend.Linear(k, n2, _ckW!, null);
        Tensor v = new(heads, DType.F32); backend.Linear(v, n2, _cvW!, null); n2.Dispose();
        Tensor kn = k;
        if (_lnPost)
        {
            kn = new(heads, DType.F32); backend.LayerNorm(kn, k, _knW!, _knB!, 1e-6f); k.Dispose();
        }
        Tensor kP = new(mh, DType.F32); backend.Permute0213(kP, kn, nl, _heads, _headDim); kn.Dispose();
        Tensor vP = new(mh, DType.F32); backend.Permute0213(vP, v, nl, _heads, _headDim); v.Dispose();
        return (kP, vP);
    }

    /// <summary>Occupancy for query points <c>[count,3]</c> given precomputed (kP, vP). Returns <c>[count]</c>.</summary>
    public Tensor Query(IBackend backend, (Tensor kP, Tensor vP) kv, Tensor coords, int count) =>
        Query(backend, kv, coords, count, null);

    /// <summary>As <see cref="Query(IBackend, ValueTuple{Tensor, Tensor}, Tensor, int)"/>, but every query attends only to the <paramref name="topK"/> latents per head whose key best matches the mean of every <paramref name="stride"/>-th query (FlashVDM's adaptive KV selection).</summary>
    public Tensor QueryTopK(IBackend backend, (Tensor kP, Tensor vP) kv, Hunyuan3DKvHost host, Tensor coords, int count, int stride, int topK) =>
        Query(backend, kv, coords, count, (q, rows) => host.SelectTopK(q, rows, stride, topK));

    private Tensor Query(IBackend backend, (Tensor kP, Tensor vP) kv, Tensor coords, int count, Func<Tensor, int, (Tensor K, Tensor V)>? select)
    {
        int nl = (int)kv.kP.Shape[2];
        TensorShape flat = new(1, count, _width), heads = new(1, count, _heads, _headDim), qmh = new(1, _heads, count, _headDim);

        // Fourier embed on-device (coords [count,3] → feat stays GPU-resident) → query_proj → query_embeddings.
        Tensor feat = new(new TensorShape(1, count, _fourier.Width), DType.F32);
        backend.FourierEmbed(feat, coords, _fourier);
        Tensor qEmb = new(flat, DType.F32); backend.Linear(qEmb, feat, _qProjW!, _qProjB!); feat.Dispose();

        // cross-attn: q = q_norm(c_q(ln_1(qEmb))); attn(q, kP, vP); x = qEmb + c_proj(attn).
        Tensor n1 = new(flat, DType.F32); backend.LayerNorm(n1, qEmb, _ln1W!, _ln1B!, 1e-6f);
        Tensor q = new(heads, DType.F32); backend.Linear(q, n1, _cqW!, null); n1.Dispose();
        Tensor qn = q;
        if (_lnPost)
        {
            qn = new(heads, DType.F32); backend.LayerNorm(qn, q, _qnW!, _qnB!, 1e-6f); q.Dispose();
        }
        Tensor qP = new(qmh, DType.F32); backend.Permute0213(qP, qn, count, _heads, _headDim); qn.Dispose();
        Tensor attn;
        if (select is null)
        {
            attn = _attn!.AttendHeadMajorOperands(backend, qP, kv.kP, kv.vP, default, OperandOwnership.Query);
        }
        else
        {
            (Tensor kSel, Tensor vSel) = select(qP, count);
            attn = _attn!.AttendHeadMajorOperands(backend, qP, kSel, vSel, default, OperandOwnership.All);
        }
        Tensor attnFlat = _attn.MergeHeads(backend, attn, flat);
        Tensor proj = new(flat, DType.F32); backend.Linear(proj, attnFlat, _cprojW!, _cprojB!); attnFlat.Dispose();
        Tensor x1 = new(flat, DType.F32); backend.Add(x1, qEmb, proj); qEmb.Dispose(); proj.Dispose();

        // x = x + mlp(ln_3(x)).
        Tensor n3 = new(flat, DType.F32); backend.LayerNorm(n3, x1, _ln3W!, _ln3B!, 1e-6f);
        Tensor f1 = new(new TensorShape(1, count, _mlpDim), DType.F32); backend.Linear(f1, n3, _fcW!, _fcB!); n3.Dispose();
        Tensor act = new(f1.Shape, DType.F32); backend.Gelu(act, f1); f1.Dispose();
        Tensor f2 = new(flat, DType.F32); backend.Linear(f2, act, _fcpW!, _fcpB!); act.Dispose();
        Tensor x2 = new(flat, DType.F32); backend.Add(x2, x1, f2); x1.Dispose(); f2.Dispose();

        // ln_post (eps 1e-5) when present → output_proj (Width → 1).
        Tensor post = x2;
        if (_lnPost)
        {
            post = new(flat, DType.F32); backend.LayerNorm(post, x2, _lnPostW!, _lnPostB!, 1e-5f); x2.Dispose();
        }
        Tensor occ = new(new TensorShape(1, count, 1), DType.F32); backend.Linear(occ, post, _outW!, _outB!); post.Dispose();
        Tensor flatOut = new(new TensorShape(count), DType.F32);
        new ReadOnlySpan<float>((float*)occ.DataPointer, count).CopyTo(new Span<float>((float*)flatOut.DataPointer, count));
        occ.Dispose();
        return flatOut;
    }

    private static Tensor F(IReadOnlyDictionary<string, Tensor> w, string k) => Hunyuan3DShapeVae.F32(w[k]);
}

/// <summary>Host helpers for the ShapeVAE: one-time head-interleaved weight split so fused <c>c_qkv</c>/<c>c_kv</c> become plain head-major Linears.</summary>
internal static class Hunyuan3DVaeOps
{
    /// <summary>Split contiguous head slices directly into F32 destinations. The source belongs to the checkpoint.
    /// KV callers discard the third return value, which aliases the second.</summary>
    public static (Tensor, Tensor, Tensor) SplitInterleavedWeight(Tensor fused, int k, int heads, int headDim)
    {
        if (k is not (2 or 3) || heads <= 0 || headDim <= 0 || fused.Shape.Rank != 2
            || fused.Shape[0] != checked((long)k * heads * headDim) || fused.Shape[1] <= 0)
            throw new InvalidDataException($"Invalid interleaved projection {fused.Shape} for {k} streams of {heads} heads × {headDim}.");
        int width = checked(heads * headDim), columns = checked((int)fused.Shape[1]);
        int slice = checked(headDim * columns);
        // Preserve the shared cast path for less common formats outside the shape memory profile.
        using Tensor? converted = fused.DType == DType.F32 || fused.DType == DType.F16 || fused.DType == DType.BF16
            ? null : TensorCasts.EnsureF32(fused);
        Tensor source = converted ?? fused;
        Tensor[] outputs = new Tensor[k];
        try
        {
            for (int t = 0; t < k; t++)
            {
                outputs[t] = new Tensor(new TensorShape(width, columns), DType.F32);
                Span<float> destination = outputs[t].AsSpan<float>();
                for (int h = 0; h < heads; h++)
                {
                    int start = checked((h * k + t) * slice);
                    Span<float> target = destination.Slice(h * slice, slice);
                    if (source.DType == DType.F16)
                    {
                        ReadOnlySpan<Half> values = source.AsReadOnlySpan<Half>().Slice(start, slice);
                        for (int i = 0; i < slice; i++) target[i] = (float)values[i];
                    }
                    else if (source.DType == DType.BF16)
                    {
                        ReadOnlySpan<ushort> values = source.AsReadOnlySpan<ushort>().Slice(start, slice);
                        for (int i = 0; i < slice; i++) target[i] = BFloat16Bits.ToFloat(values[i]);
                    }
                    else source.AsReadOnlySpan<float>().Slice(start, slice).CopyTo(target);
                }
            }
            return (outputs[0], outputs[1], k == 3 ? outputs[2] : outputs[1]);
        }
        catch
        {
            foreach (Tensor? tensor in outputs) tensor?.Dispose();
            throw;
        }
    }
}
