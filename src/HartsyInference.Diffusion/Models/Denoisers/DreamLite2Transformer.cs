using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>DreamLite2 U-DiT. Host F32 activations are token-major except at the latent boundaries.</summary>
public sealed class DreamLite2Transformer(IBackend backend, IReadOnlyDictionary<string, Tensor> weights)
{
    private const int Width = 1152, Channels = 384;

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
        IReadOnlyList<Tensor>? references = null, bool zeroReferences = false)
    {
        if (text.DType != DType.F32 || text.Shape.Rank != 2 || text.Shape[1] != Width)
            throw new ArgumentException("Expected projected F32 caption states.", nameof(text));
        if (latent.Shape.Rank != 4) throw new ArgumentException("Expected NCHW latents.", nameof(latent));
        int h = (int)latent.Shape[2], w = (int)latent.Shape[3];
        if (latent.Shape[0] != 1 || latent.Shape[1] != 32 || h % 4 != 0 || w % 4 != 0 || latent.DType != DType.F32)
            throw new ArgumentException("Expected [1,32,H,W] F32 with dimensions divisible by four.", nameof(latent));
        using Tensor basis = Matrix(1, 256);
        for (int i = 0; i < 128; i++)
        {
            float angle = timestep * MathF.Pow(10000, -i / 128f);
            basis.AsSpan<float>()[i] = MathF.Cos(angle);
            basis.AsSpan<float>()[128 + i] = MathF.Sin(angle);
        }
        using Tensor film = Embed(basis, "dl2_time_mlp.1", "dl2_time_mlp.3");
        using Tensor time = Embed(basis, "time_embed.emb.timestep_embedder.linear_1", "time_embed.emb.timestep_embedder.linear_2");
        using Tensor modulation = Linear(time, "time_embed.linear");
        using Tensor input = Matrix(h * w, 32);
        Transpose(latent, input, 32, h * w);
        using Tensor stem = Linear(input, "dl2_patch_embed");
        using Tensor low = Down(stem, film, 0, h, w, out Tensor[] outer);
        try
        {
            using Tensor mid = Down(low, film, 1, h / 2, w / 2, out Tensor[] inner);
            try
            {
                int count = h * w / 16;
                using Tensor? packed = references is { Count: > 0 }
                    ? Pack(mid, references, film, h, w, zeroReferences, cancel) : null;
                for (int i = 0; i < 20; i++)
                {
                    cancel.ThrowIfCancellationRequested();
                    string prefix = i < 2 ? $"full_attention_blocks_before.{i}" :
                        i < 18 ? $"transformer_blocks.{i - 2}" : $"full_attention_blocks_after.{i - 18}";
                    Block(packed ?? mid, text, modulation, prefix, w / 4, count, i is >= 2 and < 18);
                }
                if (packed != null) packed.AsSpan<float>()[..(count * Width)].CopyTo(mid.AsSpan<float>());
                using Tensor up = Up(mid, film, 1, h / 2, w / 2, inner);
                using Tensor high = Up(up, film, 0, h, w, outer);
                using Tensor prediction = Linear(high, "dl2_unpatch");
                Tensor result = New(latent);
                Transpose(prediction, result, h * w, 32);
                return result;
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
                else Transpose(reference, input, 32, h * w);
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

    private static void Transpose(Tensor source, Tensor destination, int rows, int cols)
    {
        Span<float> x = source.AsSpan<float>(), y = destination.AsSpan<float>();
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) y[j * rows + i] = x[i * cols + j];
    }

    private Tensor Linear(Tensor x, string name)
    {
        Tensor weight = weights[name + ".weight"];
        int cols = (int)weight.Shape[0];
        using Tensor matrix = weight.Reshape(new TensorShape(cols, (int)x.Shape[1]));
        Tensor output = Matrix((int)x.Shape[0], cols);
        backend.Linear(output, x, matrix, weights.GetValueOrDefault(name + ".bias"));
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
                x.AsSpan<float>().CopyTo(skips[i].AsSpan<float>());
            }
            string name = $"dl2_downsample{level}";
            using Tensor nchw = new(new TensorShape(1, Channels, h, w), DType.F32);
            Transpose(x, nchw, h * w, Channels);
            using Tensor norm = New(nchw);
            backend.GroupNorm(norm, nchw, weights[name + ".0.weight"], weights[name + ".0.bias"], 32, 1e-5f);
            int c = level == 0 ? Channels : Width;
            using Tensor down = new(new TensorShape(1, c, h / 2, w / 2), DType.F32);
            backend.Conv2D(down, norm, weights[name + ".1.weight"], weights[name + ".1.bias"], 2, 2, 0, 0);
            Tensor result = Matrix(h * w / 4, c);
            Transpose(down, result, c, h * w / 4);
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
        Span<float> joined = pair.AsSpan<float>(), source = shuffled.AsSpan<float>();
        for (int p = 0; p < h * w; p++)
        {
            int pixel = (p / w / 2 * (w / 2) + p % w / 2) * Channels * 4;
            int offset = p / w % 2 * 2 + p % 2;
            for (int c = 0; c < Channels; c++) joined[p * Channels * 2 + c] = source[pixel + c * 4 + offset];
        }
        Tensor? current = null;
        try
        {
            for (int i = 0; i < 3; i++)
            {
                Span<float> skip = skips[2 - i].AsSpan<float>();
                for (int p = 0; p < h * w; p++)
                {
                    Span<float> row = joined.Slice(p * Channels * 2, Channels * 2);
                    if (current != null) current.AsSpan<float>().Slice(p * Channels, Channels).CopyTo(row);
                    skip.Slice(p * Channels, Channels).CopyTo(row[Channels..]);
                }
                current?.Dispose();
                current = Linear(pair, $"dl2_skip_fuse_L{level}.{i}");
                ConvNext(current, film, $"dl2_up_blocks_L{level}.{i}", h, w);
            }
            return current!;
        }
        catch
        {
            current?.Dispose();
            throw;
        }
    }

    private void ConvNext(Tensor x, Tensor film, string name, int h, int w)
    {
        using Tensor depth = New(x);
        Span<float> y = depth.AsSpan<float>(), input = x.AsSpan<float>();
        Span<float> taps = weights[name + ".dwconv.weight"].AsSpan<float>();
        Span<float> bias = weights[name + ".dwconv.bias"].AsSpan<float>();
        for (int p = 0; p < h * w; p++)
        {
            Span<float> row = y.Slice(p * Channels, Channels);
            bias.CopyTo(row);
            for (int k = 0; k < 49; k++)
            {
                int r = p / w + k / 7 - 3, col = p % w + k % 7 - 3;
                if ((uint)r >= h || (uint)col >= w) continue;
                int start = (r * w + col) * Channels;
                for (int c = 0; c < Channels; c++) row[c] += input[start + c] * taps[c * 49 + k];
            }
        }
        using Tensor norm = New(x);
        backend.LayerNorm(norm, depth, weights[name + ".norm.weight"], weights[name + ".norm.bias"], 1e-6f);
        using Tensor hidden = Linear(norm, name + ".pw1");
        backend.GeluErf(hidden, hidden);
        using Tensor output = Linear(hidden, name + ".pw2");
        using Tensor affine = Linear(film, name + ".film.1");
        Span<float> factors = affine.AsSpan<float>(), value = output.AsSpan<float>();
        for (int j = 0; j < input.Length; j++)
            input[j] += value[j] * (1 + factors[j % Channels]) + factors[Channels + j % Channels];
    }

    private void Block(Tensor x, Tensor text, Tensor time, string name, int gridWidth, int count, bool linear)
    {
        using Tensor factors = New(time);
        Span<float> affine = factors.AsSpan<float>(), table = weights[name + ".scale_shift_table"].AsSpan<float>();
        ReadOnlySpan<float> modulation = time.AsReadOnlySpan<float>();
        for (int i = 0; i < affine.Length; i++) affine[i] = table[i] + modulation[i];
        using Tensor norm = New(x);
        Modulate(x, norm, affine);
        using Tensor self = Attention(norm, norm, name + ".attn1", 32, gridWidth, count, linear);
        Residual(x, self, affine[(2 * Width)..]);
        using Tensor cross = Attention(x, text, name + ".attn2", 72, gridWidth, count, false);
        Residual(x, cross, default);
        Modulate(x, norm, affine[(3 * Width)..]);
        using Tensor hidden = Linear(norm, name + ".ff.fc1");
        backend.GeluErf(hidden, hidden);
        using Tensor output = Linear(hidden, name + ".ff.fc2");
        Residual(x, output, affine[(5 * Width)..]);
    }

    private void Modulate(Tensor x, Tensor norm, ReadOnlySpan<float> factors)
    {
        backend.LayerNormNoAffine(norm, x, 1e-6f);
        Span<float> values = norm.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
            values[i] = values[i] * (1 + factors[Width + i % Width]) + factors[i % Width];
    }

    private static void Residual(Tensor x, Tensor update, ReadOnlySpan<float> gate)
    {
        Span<float> values = x.AsSpan<float>(), delta = update.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] += delta[i] * (gate.IsEmpty ? 1 : gate[i % Width]);
    }

    private Tensor Attention(Tensor x, Tensor context, string name, int dim, int gridWidth, int count, bool linear)
    {
        using Tensor query = Linear(x, name + ".to_q");
        using Tensor key = Linear(context, name + ".to_k");
        using Tensor value = Linear(context, name + ".to_v");
        Normalize(query, name + ".norm_q.weight", dim);
        Normalize(key, name + ".norm_k.weight", dim);
        if (linear)
        {
            using Tensor result = LinearAttention(query, key, value, gridWidth, count);
            return Linear(result, name + ".to_out.0");
        }
        if (dim == 32)
        {
            Rotate(query, gridWidth, count);
            Rotate(key, gridWidth, count);
        }
        using Tensor attended = AttentionLayer.Shared(Width / dim, dim).AttendFlat(backend, query, key, value, query.Shape, default);
        return Linear(attended, name + ".to_out.0");
    }

    private void Normalize(Tensor x, string key, int dim)
    {
        using Tensor heads = x.Reshape(new TensorShape((int)x.Shape[0] * (Width / dim), dim));
        backend.RmsNorm(heads, heads, weights[key], 1e-5f);
    }

    private static void Rotate(Tensor tensor, int gridWidth, int count)
    {
        Span<float> values = tensor.AsSpan<float>();
        // Split-half M-RoPE. Each ordered reference advances time by ten.
        for (int row = 0; row < tensor.Shape[0]; row++)
        {
            for (int i = 0; i < 16; i++)
            {
                int pixel = row % count;
                float angle = i < 4 ? row / count * 10 * MathF.Pow(10000, -i / 4f)
                    : (i < 10 ? pixel / gridWidth : pixel % gridWidth) * MathF.Pow(10000, -((i - 4) % 6) / 6f);
                (float sin, float cos) = MathF.SinCos(angle);
                for (int j = row * Width + i; j < (row + 1) * Width; j += 32)
                {
                    float a = values[j], b = values[j + 16];
                    values[j] = a * cos - b * sin;
                    values[j + 16] = a * sin + b * cos;
                }
            }
        }
    }

    private static Tensor LinearAttention(Tensor query, Tensor key, Tensor value, int gridWidth, int count)
    {
        Span<float> q = query.AsSpan<float>(), k = key.AsSpan<float>(), v = value.AsSpan<float>();
        using Tensor sums = Matrix(1, Width);
        Span<float> sum = sums.AsSpan<float>();
        sum.Clear();
        for (int i = 0; i < q.Length; i++)
        {
            q[i] = q[i] >= 0 ? q[i] + 1 : MathF.Exp(q[i]);
            k[i] = k[i] >= 0 ? k[i] + 1 : MathF.Exp(k[i]);
            sum[i % Width] += k[i];
        }
        // Only the numerator uses rotated features.
        using Tensor divisor = Matrix((int)query.Shape[0], Width / 32);
        Span<float> den = divisor.AsSpan<float>();
        for (int i = 0; i < q.Length; i += 32)
        {
            float dot = 0;
            for (int j = 0; j < 32; j++) dot += q[i + j] * sum[i % Width + j];
            den[i / 32] = MathF.Max(dot, 1e-6f);
        }
        Rotate(query, gridWidth, count);
        Rotate(key, gridWidth, count);
        using Tensor scratch = Matrix(32, 32);
        Span<float> kv = scratch.AsSpan<float>();
        Tensor result = New(query);
        Span<float> y = result.AsSpan<float>();
        for (int head = 0; head < Width; head += 32)
        {
            kv.Clear();
            for (int p = head; p < q.Length; p += Width)
                for (int i = 0; i < 32; i++)
                    for (int j = 0; j < 32; j++) kv[i * 32 + j] += v[p + i] * k[p + j];
            for (int p = head; p < q.Length; p += Width)
            {
                for (int i = 0; i < 32; i++)
                {
                    float dot = 0;
                    for (int j = 0; j < 32; j++) dot += kv[i * 32 + j] * q[p + j];
                    y[p + i] = dot / den[p / 32];
                }
            }
        }
        return result;
    }
}
