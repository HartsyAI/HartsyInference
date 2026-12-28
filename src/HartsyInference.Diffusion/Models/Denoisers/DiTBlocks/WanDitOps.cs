using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>Shared Wan-family DiT operations — Conv3d-as-linear patchify/unpatchify, the condition embedder
/// (per-frame-group timestep MLP + 6·dim projection), the PixArt text projection, and the final AdaLN layer. Hoisted
/// from <see cref="WanVideoTransformer"/> so Matrix-Game 3.0 (a Wan2.2 finetune with a memory-augmented sequence)
/// reuses them verbatim instead of duplicating.</summary>
public static unsafe class WanDitOps
{
    /// <summary>Non-overlapping Conv3d patchify as a linear: an F32 latent <c>[1, inC, T, H, W]</c>, whose sizes are multiples of the patch, →
    /// tokens <c>[S, dim]</c> with patch-vector order <c>(ic, kt, kh, kw)</c> matching the Conv3d weight layout. The pixels move on the
    /// backend, so a latent that lives on the device is not read back.</summary>
    public static Tensor Patchify(IBackend backend, Tensor latent, int inC, int innerDim,
        (int T, int H, int W) patch, Tensor patchW2d, Tensor? patchB)
        => Patchify(backend, latent, inC, innerDim, patch, patchW2d, patchB, preserveF32Input: false);

    internal static Tensor Patchify(IBackend backend, Tensor latent, int inC, int innerDim,
        (int T, int H, int W) patch, Tensor patchW2d, Tensor? patchB, bool preserveF32Input)
    {
        (int pt, int ph, int pw) = patch;
        int gt = (int)latent.Shape[2] / pt, gh = (int)latent.Shape[3] / ph, gw = (int)latent.Shape[4] / pw;
        int s = gt * gh * gw;
        using Tensor patches = new Tensor(new TensorShape(s, inC * pt * ph * pw), DType.F32);
        PixelShuffles.SpaceToDepth(backend, patches, latent,
            new ShuffleSpec(ShuffleLayout.Tokens, ShuffleLayout.ChannelsFirst, 1, gt, gh, gw, inC, pt, ph, pw, ChannelOrder.CTHW));
        Tensor outT = new Tensor(new TensorShape(s, innerDim), DType.F32);
        try
        {
            if (preserveF32Input)
                backend.LinearF32Input(outT, patches, patchW2d, patchB);
            else
                backend.Linear(outT, patches, patchW2d, patchB);
            return outT;
        }
        catch
        {
            outT.Dispose();
            throw;
        }
    }

    /// <summary>Inverse of the patchify projection layout: rows <c>[S, oc·pt·ph·pw]</c> → latent <c>[1, oc, T, H, W]</c>.</summary>
    public static Tensor Unpatchify(Tensor proj, int outC, int gt, int gh, int gw, (int T, int H, int W) patch)
    {
        (int pt, int ph, int pw) = patch;
        int patchVec = outC * pt * ph * pw;
        int t = gt * pt, h = gh * ph, w = gw * pw;
        Tensor outT = new Tensor(new TensorShape([1L, outC, t, h, w]), DType.F32);
        float* sp = (float*)proj.DataPointer;
        float* op = (float*)outT.DataPointer;
        for (int ti = 0; ti < gt; ti++)
            for (int ho = 0; ho < gh; ho++)
                for (int wo = 0; wo < gw; wo++)
                {
                    long token = ((long)ti * gh + ho) * gw + wo;
                    long pBase = token * patchVec;
                    for (int kt = 0; kt < pt; kt++)
                        for (int kh = 0; kh < ph; kh++)
                            for (int kw = 0; kw < pw; kw++)
                            {
                                int blk = ((kt * ph + kh) * pw + kw) * outC;
                                int f = ti * pt + kt, hy = ho * ph + kh, wx = wo * pw + kw;
                                for (int c = 0; c < outC; c++)
                                {
                                    long dst = (((long)c * t + f) * h + hy) * w + wx;
                                    op[dst] = sp[pBase + blk + c];
                                }
                            }
                }
        return outT;
    }

    /// <summary>Condition embedder over timestep groups: returns (temb <c>[G, dim]</c> for the final AdaLN,
    /// timestep_proj <c>[G, 6, dim]</c> for block modulation) — G=1 scalar path, G=frames for per-frame timesteps
    /// (Wan TI2V I2V, Matrix-Game memory/past/current).</summary>
    public static (Tensor Temb, Tensor TimestepProj) ConditionTimeGroups(IBackend backend, float[] timesteps,
        int freqDim, int dim, Tensor emb1W, Tensor? emb1B, Tensor emb2W, Tensor? emb2B, Tensor projW, Tensor? projB)
        => ConditionTimeGroups(backend, timesteps, freqDim, dim, emb1W, emb1B, emb2W, emb2B, projW, projB, doublePrecision: false);

    /// <summary>Allows a checkpoint to request double precision sinusoidal phases.</summary>
    internal static (Tensor Temb, Tensor TimestepProj) ConditionTimeGroups(IBackend backend, float[] timesteps,
        int freqDim, int dim, Tensor emb1W, Tensor? emb1B, Tensor emb2W, Tensor? emb2B, Tensor projW, Tensor? projB,
        bool doublePrecision)
    {
        int g = timesteps.Length;
        if (g == 1)
        {
            Tensor temb = new Tensor(new TensorShape(1, dim), DType.F32);
            Tensor proj = new Tensor(new TensorShape([1L, 6, dim]), DType.F32);
            Tensor sinEmb = new Tensor(new TensorShape(1, freqDim), DType.F32);
            DiTUtils.SinusoidalTimestepEmbedding(sinEmb, timesteps[0], 1, freqDim, 10000f, doublePrecision);
            Tensor e1 = new Tensor(new TensorShape(1, dim), DType.F32); backend.Linear(e1, sinEmb, emb1W, emb1B); sinEmb.Dispose();
            Tensor e1a = new Tensor(e1.Shape, DType.F32); backend.Silu(e1a, e1); e1.Dispose();
            Tensor temb2d = new Tensor(new TensorShape(1, dim), DType.F32); backend.Linear(temb2d, e1a, emb2W, emb2B); e1a.Dispose();
            Tensor sil = new Tensor(new TensorShape(1, dim), DType.F32); backend.Silu(sil, temb2d);
            Tensor projFlat = new Tensor(new TensorShape(1, 6 * dim), DType.F32); backend.Linear(projFlat, sil, projW, projB); sil.Dispose();
            // Device copies keep temb/proj GPU-resident. The old host Buffer.MemoryCopy drained both Linear
            // outputs D2H per forward AND left the results host-side, so every per-block consumer re-uploaded
            // them — one such 2 KB pageable H2D can stall the whole queued stream (the Kandinsky temb bug).
            backend.CopyInto(temb, temb2d);
            backend.CopyInto(proj, projFlat);
            temb2d.Dispose();
            projFlat.Dispose();
            return (temb, proj);
        }

        // Multi-group (per-frame timesteps: S2V reference tokens, TI2V, Matrix-Game): the per-group M=1 MLP loop
        // is kept EXACTLY (batching the GEMM to M=G changes the fp8-native per-tensor activation-quant scales →
        // not bit-identical), but the per-group results are gathered with ONE device Concat each instead of the
        // old host Buffer.MemoryCopy — a DataPointer read of a GPU op result was a full stream drain (×2G per
        // forward) AND left temb/proj host-side, so every downstream consumer paid a fresh upload (the Kandinsky
        // temb bug, G-fold).
        Tensor tembG = new Tensor(new TensorShape(g, dim), DType.F32);
        Tensor projG = new Tensor(new TensorShape([(long)g, 6, dim]), DType.F32);
        Tensor[] tembParts = new Tensor[g];
        Tensor[] projParts = new Tensor[g];
        for (int gi = 0; gi < g; gi++)
        {
            Tensor sinEmb = new Tensor(new TensorShape(1, freqDim), DType.F32);
            DiTUtils.SinusoidalTimestepEmbedding(sinEmb, timesteps[gi], 1, freqDim, 10000f, doublePrecision);
            Tensor e1 = new Tensor(new TensorShape(1, dim), DType.F32); backend.Linear(e1, sinEmb, emb1W, emb1B); sinEmb.Dispose();
            Tensor e1a = new Tensor(e1.Shape, DType.F32); backend.Silu(e1a, e1); e1.Dispose();
            tembParts[gi] = new Tensor(new TensorShape(1, dim), DType.F32);
            backend.Linear(tembParts[gi], e1a, emb2W, emb2B); e1a.Dispose();
            Tensor sil = new Tensor(new TensorShape(1, dim), DType.F32); backend.Silu(sil, tembParts[gi]);
            projParts[gi] = new Tensor(new TensorShape(1, 6 * dim), DType.F32);
            backend.Linear(projParts[gi], sil, projW, projB); sil.Dispose();
        }
        backend.Concat(tembG, tembParts, 0);
        backend.Concat(projG, projParts, 0);
        for (int gi = 0; gi < g; gi++) { tembParts[gi].Dispose(); projParts[gi].Dispose(); }
        return (tembG, projG);
    }

    /// <summary>Rows projected and cached for all leading dimensions, including <c>[1, L, hidden]</c> from a sliced CFG batch.</summary>
    internal static int TextRows(Tensor encoder)
    {
        TensorShape shape = encoder.Shape;
        if (shape.Rank == 0 || shape[shape.Rank - 1] <= 0)
            throw new ArgumentException("A text projection requires a positive feature width.", nameof(encoder));
        int rows = 1;
        for (int axis = 0; axis < shape.Rank - 1; axis++)
            rows = checked(rows * (int)shape[axis]);
        return rows;
    }

    /// <summary>PixArtAlphaTextProjection: <c>linear_2(gelu_tanh(linear_1(x)))</c>, text features <c>[L, textDim] → [L, dim]</c>.</summary>
    public static Tensor TextEmbed(IBackend backend, Tensor encoder, int dim, Tensor w1, Tensor? b1, Tensor w2, Tensor? b2)
    {
        int l = TextRows(encoder);
        Tensor h1 = new Tensor(new TensorShape(l, dim), DType.F32); backend.Linear(h1, encoder, w1, b1);
        Tensor act = new Tensor(h1.Shape, DType.F32); backend.Gelu(act, h1); h1.Dispose();
        Tensor outT = new Tensor(new TensorShape(l, dim), DType.F32); backend.Linear(outT, act, w2, b2); act.Dispose();
        return outT;
    }

    /// <summary>Final AdaLN + projection: <c>proj(norm(x)·(1+scale)+shift)</c> with per-group shift/scale from
    /// <c>scale_shift_table[2,dim] + temb[G,dim]</c>. Returns rows <c>[S, outVec]</c>.</summary>
    public static Tensor FinalLayer(IBackend backend, Tensor hidden, Tensor temb, Tensor finalScaleShift,
        Tensor projOutW, Tensor? projOutB, int s, int dim, float eps, int tokensPerGroup)
    {
        int g = (int)temb.Shape[0];
        int outVec = (int)projOutW.Shape[0];
        if (g == 1)
        {
            // Device-resident single-group path (all non-per-frame-timestep Wan variants): the host version below
            // drains the FULL final hidden state D2H, modulates on the CPU, and re-uploads it for proj_out —
            // one full-hidden round-trip per forward.
            Tensor ssShift = new Tensor(new TensorShape(dim), DType.F32);
            backend.SliceRows(ssShift, finalScaleShift, 0);
            Tensor ssScale = new Tensor(new TensorShape(dim), DType.F32);
            backend.SliceRows(ssScale, finalScaleShift, 1);
            Tensor shift1 = new Tensor(new TensorShape(dim), DType.F32);
            backend.Add(shift1, ssShift, temb);
            ssShift.Dispose();
            Tensor scaleSum = new Tensor(new TensorShape(dim), DType.F32);
            backend.Add(scaleSum, ssScale, temb);
            ssScale.Dispose();
            Tensor scale1p = new Tensor(new TensorShape(dim), DType.F32);
            backend.AddScalar(scale1p, scaleSum, 1f);
            scaleSum.Dispose();
            Tensor normedDev = new Tensor(new TensorShape(s, dim), DType.F32);
            backend.LayerNormNoAffine(normedDev, hidden, eps);
            Tensor modded = new Tensor(new TensorShape(s, dim), DType.F32);
            backend.AffineBroadcastLastDim(modded, normedDev, scale1p, shift1);
            normedDev.Dispose(); scale1p.Dispose(); shift1.Dispose();
            Tensor projDev = new Tensor(new TensorShape(s, outVec), DType.F32);
            backend.Linear(projDev, modded, projOutW, projOutB);
            modded.Dispose();
            return projDev;
        }

        if ((long)g * tokensPerGroup == s)
        {
            // Multi-group device path (per-frame timesteps: S2V reference tokens, TI2V, Matrix-Game). The host
            // fallback below drains the FULL final hidden state D2H (a mid-forward DataPointer read = stream sync +
            // activation eviction — at S2V sizes ~180 MB ×2 CFG forwards per step), modulates on the CPU, and
            // re-uploads for proj_out; that churn is what forced S2V's per-step pool trim. Rank-3 [G, tokens, dim]
            // shapes drive the per-group broadcast in AffineBroadcastLastDim.
            Tensor ssShift = new Tensor(new TensorShape(1, dim), DType.F32);
            backend.SliceRows(ssShift, finalScaleShift, 0);
            Tensor ssScale = new Tensor(new TensorShape(1, dim), DType.F32);
            backend.SliceRows(ssScale, finalScaleShift, 1);
            Tensor onesRow = new Tensor(new TensorShape(1, dim), DType.F32);
            new Span<float>((float*)onesRow.DataPointer, dim).Fill(1f);
            Tensor shiftG = new Tensor(new TensorShape(g, dim), DType.F32);
            backend.AffineBroadcastLastDim(shiftG, temb, onesRow, ssShift);
            Tensor scaleG = new Tensor(new TensorShape(g, dim), DType.F32);
            backend.AffineBroadcastLastDim(scaleG, temb, onesRow, ssScale);
            ssShift.Dispose(); ssScale.Dispose(); onesRow.Dispose();
            Tensor scale1pG = new Tensor(new TensorShape(g, dim), DType.F32);
            backend.AddScalar(scale1pG, scaleG, 1f);
            scaleG.Dispose();
            Tensor normedG = new Tensor(new TensorShape([(long)g, tokensPerGroup, dim]), DType.F32);
            backend.LayerNormNoAffine(normedG, hidden, eps);
            Tensor moddedG = new Tensor(normedG.Shape, DType.F32);
            backend.AffineBroadcastLastDim(moddedG, normedG, scale1pG, shiftG);
            normedG.Dispose(); scale1pG.Dispose(); shiftG.Dispose();
            Tensor projG = new Tensor(new TensorShape(s, outVec), DType.F32);
            backend.Linear(projG, moddedG, projOutW, projOutB);
            moddedG.Dispose();
            return projG;
        }

        // Host reference — only reachable for layouts where the groups don't tile the sequence evenly.
        float* ss = (float*)finalScaleShift.DataPointer;
        float* em = (float*)temb.DataPointer;
        Tensor shift = new Tensor(new TensorShape(g, dim), DType.F32);
        Tensor scale = new Tensor(new TensorShape(g, dim), DType.F32);
        float* shp = (float*)shift.DataPointer; float* scp = (float*)scale.DataPointer;
        for (int gi = 0; gi < g; gi++)
            for (int d = 0; d < dim; d++)
            {
                shp[gi * dim + d] = ss[d] + em[gi * dim + d];
                scp[gi * dim + d] = ss[dim + d] + em[gi * dim + d];
            }

        Tensor normed = new Tensor(new TensorShape(s, dim), DType.F32);
        DiTUtils.LayerNormNoAffine(normed, hidden, 1, s, dim, eps);
        float* np = (float*)normed.DataPointer;
        for (int i = 0; i < s; i++)
        {
            long go = (long)(i / tokensPerGroup) * dim;
            for (int d = 0; d < dim; d++) np[i * dim + d] = np[i * dim + d] * (1f + scp[go + d]) + shp[go + d];
        }
        shift.Dispose(); scale.Dispose();

        Tensor proj = new Tensor(new TensorShape(s, outVec), DType.F32);
        backend.Linear(proj, normed, projOutW, projOutB);
        normed.Dispose();
        return proj;
    }

    /// <summary>Row-concatenates <paramref name="top"/> <c>[a, dim]</c> over <paramref name="bottom"/> <c>[b, dim]</c> → <c>[a+b, dim]</c>.</summary>
    public static Tensor ConcatRows(Tensor top, Tensor bottom, int dim)
    {
        int a = (int)top.Shape[0], b = (int)bottom.Shape[0];
        Tensor o = new Tensor(new TensorShape(a + b, dim), DType.F32);
        Buffer.MemoryCopy((float*)top.DataPointer, (float*)o.DataPointer, (long)a * dim * 4, (long)a * dim * 4);
        Buffer.MemoryCopy((float*)bottom.DataPointer, (float*)o.DataPointer + (long)a * dim, (long)b * dim * 4, (long)b * dim * 4);
        return o;
    }

    /// <summary>Copies a tensor's contiguous data into a fresh F32 <c>[rows, cols]</c> view (Conv3d weight → linear).</summary>
    public static Tensor Reshape2d(Tensor t, int rows, int cols)
    {
        Tensor src = t.DType == DType.F32 ? t : t.CastTo(DType.F32);
        Tensor o = new Tensor(new TensorShape(rows, cols), DType.F32);
        Buffer.MemoryCopy((float*)src.DataPointer, (float*)o.DataPointer, (long)rows * cols * 4, (long)rows * cols * 4);
        if (!ReferenceEquals(src, t)) src.Dispose();
        return o;
    }
}
