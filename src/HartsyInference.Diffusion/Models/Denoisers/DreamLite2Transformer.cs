using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Backends.Reduction;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>DreamLite2 U-DiT. F32 activations are token-major except at the latent boundaries.</summary>
public sealed class DreamLite2Transformer(IBackend backend, IReadOnlyDictionary<string, Tensor> weights)
{
    private const int Width = 1152, Channels = 384;
    private static readonly AttentionLayer SelfAttention = new(new AttentionLayerConfig
    {
        Heads = 36, KvHeads = 36, HeadDim = 32, AllowF16 = true
    });
    private static readonly AttentionLayer CrossAttention = new(new AttentionLayerConfig
    {
        Heads = 16, KvHeads = 16, HeadDim = 72, AllowF16 = true
    });

    /// <summary>Projects unpadded final Qwen states once per condition.</summary>
    public Tensor Project(Tensor states)
    {
        if (states.DType != DType.F32 || states.Shape.Rank != 2 || states.Shape[1] != 1024)
            throw new ArgumentException("Expected [tokens,1024] F32 Qwen states.", nameof(states));
        using Tensor norm = New(states);
        backend.LayerNormNoAffine(norm, states, 1e-6f);
        using Tensor first = Linear(norm, "caption_projection.linear_1");
        backend.Gelu(first, first);
        using Tensor second = Linear(first, "caption_projection.linear_2");
        Tensor result = New(second);
        backend.RmsNorm(result, second, weights["caption_norm.weight"], 1e-5f);
        return result;
    }

    /// <summary>Predicts flow at a training timestep in [0,1000] for one NCHW latent.</summary>
    public Tensor Predict(Tensor latent, Tensor text, float timestep, CancellationToken cancel,
        IReadOnlyList<Tensor>? references = null, Tensor? negative = null, float cfgScale = 1f)
    {
        if (text.DType != DType.F32 || text.Shape.Rank != 2 || text.Shape[1] != Width)
            throw new ArgumentException("Expected projected F32 caption states.", nameof(text));
        if (latent.Shape.Rank != 4) throw new ArgumentException("Expected NCHW latents.", nameof(latent));
        int h = (int)latent.Shape[2], w = (int)latent.Shape[3];
        if (latent.Shape[0] != 1 || latent.Shape[1] != 32 || h % 4 != 0 || w % 4 != 0 || latent.DType != DType.F32)
            throw new ArgumentException("Expected [1,32,H,W] F32 with dimensions divisible by four.", nameof(latent));
        using Tensor basis = Matrix(1, 256);
        DiTUtils.SinusoidalTimestepEmbedding(basis, timestep, 1);
        using Tensor film = Embed(basis, "dl2_time_mlp.1", "dl2_time_mlp.3");
        using Tensor time = Embed(basis, "time_embed.emb.timestep_embedder.linear_1", "time_embed.emb.timestep_embedder.linear_2");
        using Tensor modulation = Linear(time, "time_embed.linear");
        using Tensor input = Matrix(h * w, 32);
        backend.Transpose2D(input, latent, 32, h * w);
        using Tensor stem = Linear(input, "dl2_patch_embed");
        using Tensor low = Down(stem, film, 0, h, w, out Tensor[] outer);
        try
        {
            using Tensor mid = Down(low, film, 1, h / 2, w / 2, out Tensor[] inner);
            try
            {
                int count = h * w / 16;
                bool edit = references is { Count: > 0 };
                using Tensor cos = Matrix(checked(count * (1 + (references?.Count ?? 0))), 32);
                using Tensor sin = New(cos);
                FillRotaryTables(cos, sin, w / 4, count);

                Tensor[] rotary = [cos, sin];
                backend.PreloadWeights(rotary);
                try
                {
                    // All guidance branches share the target's down path and skips. Only the middle is mutated.
                    if (negative == null) return Branch(text, mid, false);
                    using Tensor scratch = New(mid);
                    using Tensor positive = Branch(text, scratch, false);
                    using Tensor? imageOnly = edit ? Branch(negative, scratch, false) : null;
                    using Tensor uncond = Branch(negative, mid, edit);
                    return imageOnly == null ? CfgHelper.ApplyCfg(uncond, positive, cfgScale)
                        : CfgHelper.ApplyDualCfg(positive, imageOnly, uncond, 4, 1.5f);

                }
                finally { backend.FreeWeights(rotary); }

                Tensor Branch(Tensor caption, Tensor target, bool zeroReferences)
                {
                    using Tensor? packed = edit ? Pack(mid, references!, film, h, w, zeroReferences, cancel) : null;
                    if (!edit && target != mid) backend.CopyInto(target, mid);
                    for (int i = 0; i < 20; i++)
                    {
                        cancel.ThrowIfCancellationRequested();
                        string prefix = i < 2 ? $"full_attention_blocks_before.{i}" :
                            i < 18 ? $"transformer_blocks.{i - 2}" : $"full_attention_blocks_after.{i - 18}";
                        Block(packed ?? target, caption, modulation, prefix, cos, sin, i is >= 2 and < 18);
                    }
                    if (packed != null) packed.AsSpan<float>()[..(count * Width)].CopyTo(target.AsSpan<float>());
                    using Tensor up = Up(target, film, 1, h / 2, w / 2, inner);
                    using Tensor high = Up(up, film, 0, h, w, outer);
                    using Tensor prediction = Linear(high, "dl2_unpatch");
                    Tensor result = New(latent);
                    backend.Transpose2D(result, prediction, h * w, 32);
                    return result;
                }
            }
            finally { Release(inner); }
        }
        finally { Release(outer); }
    }

    private Tensor Pack(Tensor target, IReadOnlyList<Tensor> references, Tensor film, int h, int w,
        bool zero, CancellationToken cancel)
    {
        int rows = h * w / 16;
        Tensor packed = Matrix(checked(rows * (1 + references.Count)), Width);
        try
        {
            target.AsSpan<float>().CopyTo(packed.AsSpan<float>());
            using Tensor input = Matrix(h * w, 32);
            for (int i = 0; i < references.Count; i++)
            {
                cancel.ThrowIfCancellationRequested();
                Tensor reference = references[i];
                if (reference.DType != DType.F32 || reference.Shape.Rank != 4 || reference.Shape[0] != 1
                    || reference.Shape[1] != 32 || reference.Shape[2] != h || reference.Shape[3] != w)
                    throw new ArgumentException("DreamLite2 reference latents must match the target grid.");
                if (zero) input.AsSpan<float>().Clear();
                else backend.Transpose2D(input, reference, 32, h * w);
                using Tensor stem = Linear(input, "dl2_patch_embed");
                using Tensor low = Down(stem, film, 0, h, w, out _, retain: false);
                using Tensor mid = Down(low, film, 1, h / 2, w / 2, out _, retain: false);
                mid.AsSpan<float>().CopyTo(packed.AsSpan<float>()[((1 + i) * rows * Width)..]);
            }
            return packed;
        }
        catch
        {
            packed.Dispose();
            throw;
        }
    }

    private static void Release(Tensor[] skips)
    {
        foreach (Tensor? skip in skips) skip?.Dispose();
    }

    private static Tensor Matrix(int rows, int cols) => new(new TensorShape(rows, cols), DType.F32);

    private static Tensor New(Tensor like) => new(like.Shape, DType.F32);

    private Tensor Linear(Tensor x, string name)
    {
        Tensor weight = weights[name + ".weight"];
        int cols = (int)weight.Shape[0];
        using Tensor? flattened = weight.Shape.Rank == 4 ? weight.Reshape(new TensorShape(cols, (int)x.Shape[1])) : null;
        Tensor output = Matrix((int)x.Shape[0], cols);
        backend.Linear(output, x, flattened ?? weight, weights.GetValueOrDefault(name + ".bias"));
        return output;
    }

    private Tensor Embed(Tensor basis, string first, string second)
    {
        using Tensor hidden = Linear(basis, first);
        backend.Silu(hidden, hidden);
        Tensor result = Linear(hidden, second);
        backend.Silu(result, result);
        return result;
    }

    private Tensor Down(Tensor x, Tensor film, int level, int h, int w, out Tensor[] skips, bool retain = true)
    {
        skips = retain ? new Tensor[3] : [];
        try
        {
            for (int i = 0; i < 3; i++)
            {
                ConvNext(x, film, $"dl2_down_blocks_L{level}.{i}", h, w);
                if (!retain) continue;
                skips[i] = New(x);
                backend.CopyInto(skips[i], x);
            }
            string name = $"dl2_downsample{level}";
            using Tensor nchw = new(new TensorShape(1, Channels, h, w), DType.F32);
            backend.Transpose2D(nchw, x, h * w, Channels);
            using Tensor norm = New(nchw);
            backend.GroupNorm(norm, nchw, weights[name + ".0.weight"], weights[name + ".0.bias"], 32, 1e-5f);
            int c = level == 0 ? Channels : Width;
            using Tensor down = new(new TensorShape(1, c, h / 2, w / 2), DType.F32);
            backend.Conv2D(down, norm, weights[name + ".1.weight"], weights[name + ".1.bias"], 2, 2, 0, 0);
            Tensor result = Matrix(h * w / 4, c);
            backend.Transpose2D(result, down, c, h * w / 4);
            return result;
        }
        catch
        {
            Release(skips);
            throw;
        }
    }

    private Tensor Up(Tensor x, Tensor film, int level, int h, int w, Tensor[] skips)
    {
        using Tensor shuffled = Linear(x, $"dl2_upsample{level}.0");
        using Tensor pair = Matrix(h * w, 2 * Channels);
        using Tensor image = new(new TensorShape(1, Channels, h, w), DType.F32);
        PixelShuffles.UnpatchifyTokens(backend, image, shuffled, Channels, h / 2, w / 2, 2, innerChannelFastest: false);
        Tensor current = Matrix(h * w, Channels);
        try
        {
            backend.Transpose2D(current, image, Channels, h * w);
            for (int i = 0; i < skips.Length; i++)
            {
                backend.Concat(pair, [current, skips[skips.Length - 1 - i]], 1);
                current.Dispose();
                current = Linear(pair, $"dl2_skip_fuse_L{level}.{i}");
                ConvNext(current, film, $"dl2_up_blocks_L{level}.{i}", h, w);
            }
            return current;
        }
        catch
        {
            current.Dispose();
            throw;
        }
    }

    private void ConvNext(Tensor x, Tensor film, string name, int h, int w)
    {
        using Tensor image = new(new TensorShape(1, Channels, h, w), DType.F32);
        backend.Transpose2D(image, x, h * w, Channels);
        using Tensor filtered = New(image);
        backend.Conv2dDepthwise(filtered, image, weights[name + ".dwconv.weight"], weights[name + ".dwconv.bias"], 1, 1, 3, 3);
        using Tensor depth = New(x);
        backend.Transpose2D(depth, filtered, Channels, h * w);
        using Tensor norm = New(x);
        backend.LayerNorm(norm, depth, weights[name + ".norm.weight"], weights[name + ".norm.bias"], 1e-6f);
        using Tensor hidden = Linear(norm, name + ".pw1");
        backend.GeluErf(hidden, hidden);
        using Tensor output = Linear(hidden, name + ".pw2");
        using Tensor affine = Linear(film, name + ".film.1");
        ModulationSpec mod = ModulationSpec.Packed(affine, 2 * Channels, 0, Channels, h * w, ScaleMode.OnePlus);
        backend.NormModulate(NormModulateCall.Rows(norm, output, NormKind.None, 0).WithModulation(mod));
        backend.Add(x, x, norm);
    }

    private void Block(Tensor x, Tensor text, Tensor time, string name, Tensor cos, Tensor sin, bool linear)
    {
        using Tensor factors = New(time);
        using Tensor table = weights[name + ".scale_shift_table"].Reshape(time.Shape);
        backend.Add(factors, table, time);
        using Tensor norm = New(x);
        using Tensor gate = Matrix(1, Width);
        Modulate(x, norm, factors, 0);
        using Tensor self = Attention(norm, norm, name + ".attn1", 32, cos, sin, linear);
        backend.SliceLastDim(gate, factors, 2 * Width);
        backend.GatedResidualLastDim(x, x, self, gate);
        using Tensor cross = Attention(x, text, name + ".attn2", 72, cos, sin, false);
        backend.Add(x, x, cross);
        Modulate(x, norm, factors, 3 * Width);
        using Tensor hidden = Linear(norm, name + ".ff.fc1");
        backend.GeluErf(hidden, hidden);
        using Tensor output = Linear(hidden, name + ".ff.fc2");
        backend.SliceLastDim(gate, factors, 5 * Width);
        backend.GatedResidualLastDim(x, x, output, gate);
    }

    private void Modulate(Tensor x, Tensor norm, Tensor factors, int offset)
    {
        ModulationSpec mod = ModulationSpec.Packed(factors, 6 * Width, offset + Width, offset, x.Shape[0], ScaleMode.OnePlus);
        backend.NormModulate(NormModulateCall.Rows(norm, x, NormKind.LayerNorm, 1e-6f).WithModulation(mod));
    }

    private Tensor Attention(Tensor x, Tensor context, string name, int dim, Tensor cos, Tensor sin, bool linear)
    {
        bool fused = dim == 32 && weights.ContainsKey(name + ".qkv.weight");
        using Tensor query = fused ? New(x) : NormalizedProjection(x, name, "q", dim);
        using Tensor key = fused ? New(x) : NormalizedProjection(context, name, "k", dim);
        using Tensor value = fused ? New(x) : Linear(context, name + ".to_v");
        if (fused)
        {
            using Tensor qkv = Linear(x, name + ".qkv");
            backend.QkvSplitNorm(query, key, value, qkv, weights[name + ".norm_q.weight"], weights[name + ".norm_k.weight"], 1e-5f);
        }
        if (linear)
        {
            using Tensor result = LinearAttention(query, key, value, cos, sin);
            return Linear(result, name + ".to_out.0");
        }
        if (dim == 32)
        {
            Rotate(query, cos, sin);
            Rotate(key, cos, sin);
        }
        AttentionLayer attention = weights[name + ".to_out.0.weight"].DType == DType.F16
            ? (dim == 32 ? SelfAttention : CrossAttention)
            : AttentionLayer.Shared(Width / dim, dim);
        using Tensor attended = attention.AttendFlat(backend, query, key, value, query.Shape, default);
        return Linear(attended, name + ".to_out.0");
    }

    private Tensor NormalizedProjection(Tensor x, string name, string kind, int dim)
    {
        using Tensor projection = Linear(x, name + ".to_" + kind);
        TensorShape shape = projection.Shape;
        using Tensor heads = projection.IntoShape(new TensorShape((int)shape[0] * (Width / dim), dim));
        using Tensor normalized = New(heads);
        backend.RmsNorm(normalized, heads, weights[name + ".norm_" + kind + ".weight"], 1e-5f);
        return normalized.IntoShape(shape);
    }

    private void Rotate(Tensor x, Tensor cos, Tensor sin) =>
        backend.Rotary(RotaryCall.Rows(x, cos, sin, x.Shape[0], Width / 32, 32, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));

    private static void FillRotaryTables(Tensor cos, Tensor sin, int gridWidth, int count)
    {
        Span<float> c = cos.AsSpan<float>(), s = sin.AsSpan<float>();
        // Split-half M-RoPE. Each ordered reference advances time by ten.
        for (int row = 0; row < cos.Shape[0]; row++)
        {
            int pixel = row % count;
            for (int i = 0; i < 16; i++)
            {
                float angle = i < 4 ? row / count * 10 * MathF.Pow(10000, -i / 4f)
                    : (i < 10 ? pixel / gridWidth : pixel % gridWidth) * MathF.Pow(10000, -((i - 4) % 6) / 6f);
                int j = row * 32 + i;
                (s[j], c[j]) = MathF.SinCos(angle);
                c[j + 16] = c[j];
                s[j + 16] = s[j];
            }
        }
    }

    private Tensor LinearAttention(Tensor query, Tensor key, Tensor value, Tensor cos, Tensor sin)
    {
        const int heads = Width / 32;
        int tokens = (int)query.Shape[0];
        backend.Elu(query, query, 1f);
        backend.AddScalar(query, query, 1f);
        backend.Elu(key, key, 1f);
        backend.AddScalar(key, key, 1f);

        // Each unrotated query head is normalized by its dot product with the sum of its keys.
        using Tensor one = Matrix(1, 1);
        backend.Fill(one, 1f);
        using Tensor sums = Matrix(1, Width);
        StridedView columns = new([Width, tokens], [1, Width]);
        StridedView ones = new([Width, tokens], [0, 0]);
        backend.SumProducts(sums, key, one, new SumProductsSpec(columns, ones, 1, ProductTerms.Dot));
        using Tensor divisor = Matrix(tokens, heads);
        StridedView rows = StridedView.Of([tokens, heads, 32]);
        StridedView broadcast = new([tokens, heads, 32], [0, 32, 1]);
        backend.SumProducts(divisor, query, sums, new SumProductsSpec(rows, broadcast, 2, ProductTerms.Dot));
        backend.Clamp(divisor, divisor, 1e-6f, float.PositiveInfinity);
        using Tensor inverse = New(divisor);
        backend.Reciprocal(inverse, divisor);

        // Only the numerator uses rotated features.
        Rotate(query, cos, sin);
        Rotate(key, cos, sin);
        using Tensor qHeads = new(new TensorShape(heads, tokens, 32), DType.F32);
        using Tensor kHeads = New(qHeads);
        using Tensor vHeads = New(qHeads);
        backend.Permute0213(qHeads, query, tokens, heads, 32);
        backend.Permute0213(kHeads, key, tokens, heads, 32);
        backend.Permute0213(vHeads, value, tokens, heads, 32);
        using Tensor kt = new(new TensorShape(heads, 32, tokens), DType.F32);
        backend.Transpose2D(kt, kHeads, tokens, 32);
        using Tensor kv = new(new TensorShape(heads, 32, 32), DType.F32);
        backend.BatchedMatMul(kv, kt, vHeads);
        using Tensor numerator = New(qHeads);
        backend.BatchedMatMul(numerator, qHeads, kv);
        Tensor result = New(query);
        backend.Permute0213(result, numerator, heads, tokens, 32);
        backend.GroupScale(result, result, inverse, GroupScaleSpec.PerGroup(32, heads, GateFunction.Identity));
        return result;
    }
}
