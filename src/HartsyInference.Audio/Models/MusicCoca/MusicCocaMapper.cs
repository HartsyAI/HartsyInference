using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tflite;

namespace HartsyInference.Audio.Models.MusicCoca;

/// <summary>MusicCoCa's text-to-audio-space mapper rebuilt from <c>mapper.tflite</c>: one rectified-flow step from
/// Gaussian noise. The noise (768) is projected to 12 latent tokens of 256; 8 conditioned layers (RMSNorm with a scale
/// and shift from <c>[c, c, text embedding]</c>, self-attention of 8 heads of 64 with half-split RoPE, a learned sink
/// key and value, logits capped at <c>30·tanh(x/30)</c>, then the same modulation around a tanh-GELU MLP) run from the
/// WHILE body's stacked weights; the tokens are projected back to 768.</summary>
internal sealed class MusicCocaMapper : IDisposable
{
    internal const string Fingerprint = "3e1f4a317b59b1c6fe1803c537c5e56250646b48f6f495d022b832acc2617198";
    private const int Width = 768;
    private const int Tokens = 12;
    private const int Model = 256;
    private const int Heads = 8;
    private const int HeadDim = 64;
    private const int Hidden = 1024;
    private const int Condition = 1024;
    private const int RotaryPairs = 32;
    private const int LayerCount = 8;
    private const int Body = 2;
    private const float Eps = 1e-6f;
    private const float QueryScale = 0.125f;
    private const float LogitCap = 30f;

    private readonly MusicCocaGraph _graph;
    private readonly float[] _conditionPrefix;
    private readonly Tensor _inputProjection, _inputBias, _outputProjection, _outputBias;
    private readonly float[] _frequencies;
    private readonly float[] _positions;
    private readonly int[] _qkvOrder = new int[3];
    // Per-layer views of the WHILE body's stacked constants, built once.
    private readonly Tensor[] _attnModulation, _attnModulationBias, _attnNorm, _qkv, _attnOut;
    private readonly Tensor[] _ffnModulation, _ffnModulationBias, _ffnNorm, _up, _upBias, _down, _downBias;
    private readonly Tensor _sinkKey, _sinkValue;

    public MusicCocaMapper(string path)
    {
        _graph = new MusicCocaGraph(path, Fingerprint);
        try
        {
            IReadOnlyList<TfliteOperator> main = _graph.Model.Subgraphs[0].Operators;
            TfliteOperator concat = Expect(main[1], TfliteBuiltinOperator.Concatenation);
            _conditionPrefix = [.. _graph.Values<float>(concat, 0), .. _graph.Values<float>(concat, 1)];
            if (_conditionPrefix.Length + Width != Condition)
            {
                throw new InvalidDataException(
                    "The mapper condition is not two learned prefixes and the text embedding.");
            }
            TfliteOperator inProj = Expect(main[2], TfliteBuiltinOperator.FullyConnected);
            _inputProjection = _graph.Constant(inProj, 1, Tokens * Model, Width);
            _inputBias = _graph.Constant(inProj, 2, Tokens * Model);
            TfliteOperator outProj = Expect(main[6], TfliteBuiltinOperator.FullyConnected);
            _outputProjection = _graph.Constant(outProj, 1, Width, Tokens * Model);
            _outputBias = _graph.Constant(outProj, 2, Width);

            IReadOnlyList<TfliteOperator> body = _graph.Model.Subgraphs[Body].Operators;
            _attnModulationBias = Stacked(body[3], 2 * Model);
            _attnModulation = Stacked(body[5], Condition, 2 * Model);
            _attnNorm = Stacked(body[7], Model);
            _qkv = Stacked(body[9], Model, 3 * Heads * HeadDim);
            _sinkKey = _graph.Constant(Body, Expect(body[10], TfliteBuiltinOperator.Slice), 0, LayerCount, Heads,
                HeadDim);
            _sinkValue = _graph.Constant(Body, Expect(body[11], TfliteBuiltinOperator.Slice), 0, LayerCount, Heads,
                HeadDim);
            _attnOut = Stacked(body[12], Model, Heads * HeadDim);
            _ffnModulationBias = Stacked(body[13], 2 * Model);
            _ffnModulation = Stacked(body[14], Condition, 2 * Model);
            _upBias = Stacked(body[15], Hidden);
            _up = Stacked(body[16], Model, Hidden);
            _downBias = Stacked(body[17], Model);
            _down = Stacked(body[18], Hidden, Model);
            _ffnNorm = Stacked(body[19], Model);
            // The fused projection is sliced along its "3" axis; the slice begins say which part is Q, K and V.
            int[] parts = [42, 44, 46];
            for (int p = 0; p < parts.Length; p++)
            {
                _qkvOrder[p] = _graph.Values<int>(Expect(body[parts[p]], TfliteBuiltinOperator.Slice), 1, Body)[2];
            }
            _frequencies = [.. _graph.Values<float>(Expect(body[53], TfliteBuiltinOperator.Mul), 1, Body)];
            // Positions are cumsum(mask) − 1 clamped at 0, computed in int32 in the graph.
            ReadOnlySpan<int> ones = _graph.Values<int>(Expect(body[48], TfliteBuiltinOperator.Cumsum), 0, Body);
            _positions = new float[Tokens];
            int sum = 0;
            for (int t = 0; t < Tokens; t++)
            {
                sum += ones[t];
                _positions[t] = Math.Max(sum - 1, 0);
            }
            if (_frequencies.Length != RotaryPairs || _qkvOrder.Distinct().Count() != 3)
            {
                throw new InvalidDataException(
                    "The mapper's rotary table or fused QKV slices are not the expected layout.");
            }
        }
        catch
        {
            _graph.Dispose();
            throw;
        }
    }

    /// <summary>Maps a raw (unnormalized) text embedding to audio space with the given noise, as upstream's
    /// <c>mapper.invoke</c>; the result is unnormalized.</summary>
    public float[] Map(IBackend backend, ReadOnlySpan<float> textEmbedding, ReadOnlySpan<float> noise)
    {
        if (textEmbedding.Length != Width || noise.Length != Width)
        {
            throw new ArgumentException($"The mapper takes a {Width}-d embedding and {Width}-d noise.");
        }
        using ExactGemmScope exact = new(backend);
        using Tensor condition = new(new TensorShape(1, Condition), DType.F32);
        _conditionPrefix.CopyTo(condition.AsSpan<float>());
        textEmbedding.CopyTo(condition.AsSpan<float>()[_conditionPrefix.Length..]);
        using Tensor noiseRow = new(new TensorShape(1, Width), DType.F32);
        noise.CopyTo(noiseRow.AsSpan<float>());
        using Tensor x = new(new TensorShape(Tokens, Model), DType.F32);
        using (Tensor projected = new(new TensorShape(1, Tokens * Model), DType.F32))
        {
            backend.Linear(projected, noiseRow, _inputProjection, _inputBias);
            projected.AsSpan<float>().CopyTo(x.AsSpan<float>());
        }
        for (int l = 0; l < LayerCount; l++)
        {
            AttentionBlock(backend, x, condition, l);
            FeedForwardBlock(backend, x, condition, l);
        }
        using Tensor flat = x.Reshape(new TensorShape(1, Tokens * Model));
        using Tensor output = new(new TensorShape(1, Width), DType.F32);
        backend.Linear(output, flat, _outputProjection, _outputBias);
        // The graph's Euler step at t = 1, noise + (−1)·(noise − out), kept in this order for the same rounding.
        float[] result = new float[Width];
        ReadOnlySpan<float> o = output.AsSpan<float>();
        for (int i = 0; i < Width; i++)
        {
            result[i] = noise[i] + ((noise[i] - o[i]) * -1f);
        }
        return result;
    }

    /// <summary>Every weight the backend reads (the sink key and value are read on the host).</summary>
    public IEnumerable<Tensor> EnumerateWeights() =>
        new[] { _inputProjection, _inputBias, _outputProjection, _outputBias }
            .Concat(_attnNorm).Concat(_attnModulation).Concat(_qkv).Concat(_attnOut)
            .Concat(_ffnNorm).Concat(_ffnModulation).Concat(_up).Concat(_down);

    public void Dispose() => _graph.Dispose();

    private void AttentionBlock(IBackend backend, Tensor x, Tensor condition, int layer)
    {
        using Tensor h = Modulated(backend, x, condition, _attnNorm[layer], _attnModulation[layer],
            _attnModulationBias[layer]);
        using Tensor qkv = new(new TensorShape(Tokens, 3 * Heads * HeadDim), DType.F32);
        backend.MatMul(qkv, h, _qkv[layer]);
        TensorShape headShape = new(1, Heads, Tokens + 1, HeadDim);
        using Tensor q = new(new TensorShape(1, Heads, Tokens, HeadDim), DType.F32);
        using Tensor k = new(headShape, DType.F32);
        using Tensor v = new(headShape, DType.F32);
        SplitHeads(qkv, q, k, v, layer);
        using Tensor attended = new(new TensorShape(1, Heads, Tokens, HeadDim), DType.F32);
        AttentionCall call = AttentionCall.FromFlashAttention(attended, q, k, v, Tokens + 1, causal: false, qOffset: 0,
            scale: QueryScale, softcap: LogitCap, sink: null, slidingWindow: 0, alibiSlopes: null);
        backend.Attention(in call);
        using Tensor merged = new(new TensorShape(Tokens, Heads * HeadDim), DType.F32);
        Span<float> m = merged.AsSpan<float>();
        ReadOnlySpan<float> a = attended.AsSpan<float>();
        for (int hd = 0; hd < Heads; hd++)
        {
            for (int t = 0; t < Tokens; t++)
            {
                a.Slice(((hd * Tokens) + t) * HeadDim, HeadDim).CopyTo(m.Slice((t * Heads * HeadDim) + (hd * HeadDim)));
            }
        }
        using Tensor projected = new(new TensorShape(Tokens, Model), DType.F32);
        backend.Linear(projected, merged, _attnOut[layer], null);
        backend.Add(x, projected, x);
    }

    private void FeedForwardBlock(IBackend backend, Tensor x, Tensor condition, int layer)
    {
        using Tensor h = Modulated(backend, x, condition, _ffnNorm[layer], _ffnModulation[layer],
            _ffnModulationBias[layer]);
        using Tensor up = new(new TensorShape(Tokens, Hidden), DType.F32);
        backend.MatMul(up, h, _up[layer]);
        AddRow(up, _upBias[layer]);
        backend.Gelu(up, up);
        using Tensor down = new(new TensorShape(Tokens, Model), DType.F32);
        backend.MatMul(down, up, _down[layer]);
        AddRow(down, _downBias[layer]);
        backend.Add(x, down, x);
    }

    /// <summary><c>RMSNorm(x)·scale·(1 + s) + t</c>, with <c>(s, t)</c> projected from the condition.</summary>
    private static Tensor Modulated(IBackend backend, Tensor x, Tensor condition, Tensor norm, Tensor modulation,
        Tensor bias)
    {
        Tensor h = new(new TensorShape(Tokens, Model), DType.F32);
        backend.RmsNorm(h, x, norm, Eps);
        using Tensor mod = new(new TensorShape(1, 2 * Model), DType.F32);
        backend.MatMul(mod, condition, modulation);
        AddRow(mod, bias);
        ReadOnlySpan<float> st = mod.AsSpan<float>();
        Span<float> rows = h.AsSpan<float>();
        for (int t = 0; t < Tokens; t++)
        {
            Span<float> row = rows.Slice(t * Model, Model);
            for (int c = 0; c < Model; c++)
            {
                row[c] = (row[c] * (st[c] + 1f)) + st[Model + c];
            }
        }
        return h;
    }

    /// <summary>Splits the fused projection into head-major Q and rotary-encoded K and V with the sink in row 0. The
    /// sink logit uses the unscaled query, so the sink key is stored times 1/scale (8, exact in binary).</summary>
    private void SplitHeads(Tensor qkv, Tensor q, Tensor k, Tensor v, int layer)
    {
        ReadOnlySpan<float> fused = qkv.AsSpan<float>();
        ReadOnlySpan<float> sinkKey = _sinkKey.AsSpan<float>().Slice(layer * Heads * HeadDim, Heads * HeadDim);
        ReadOnlySpan<float> sinkValue = _sinkValue.AsSpan<float>().Slice(layer * Heads * HeadDim, Heads * HeadDim);
        Span<float> qs = q.AsSpan<float>(), ks = k.AsSpan<float>(), vs = v.AsSpan<float>();
        int stride = 3 * Heads * HeadDim;
        for (int h = 0; h < Heads; h++)
        {
            Span<float> kSink = ks.Slice(h * (Tokens + 1) * HeadDim, HeadDim);
            for (int d = 0; d < HeadDim; d++)
            {
                kSink[d] = sinkKey[(h * HeadDim) + d] / QueryScale;
            }
            sinkValue.Slice(h * HeadDim, HeadDim).CopyTo(vs.Slice(h * (Tokens + 1) * HeadDim, HeadDim));
            for (int t = 0; t < Tokens; t++)
            {
                ReadOnlySpan<float> row = fused.Slice(t * stride, stride);
                int part = (h * HeadDim);
                Rotate(row.Slice((_qkvOrder[0] * Heads * HeadDim) + part, HeadDim),
                    qs.Slice(((h * Tokens) + t) * HeadDim, HeadDim), t);
                Rotate(row.Slice((_qkvOrder[1] * Heads * HeadDim) + part, HeadDim),
                    ks.Slice(((h * (Tokens + 1)) + t + 1) * HeadDim, HeadDim), t);
                row.Slice((_qkvOrder[2] * Heads * HeadDim) + part, HeadDim)
                    .CopyTo(vs.Slice(((h * (Tokens + 1)) + t + 1) * HeadDim, HeadDim));
            }
        }
    }

    private void Rotate(ReadOnlySpan<float> source, Span<float> destination, int token)
    {
        for (int i = 0; i < RotaryPairs; i++)
        {
            float angle = _positions[token] * _frequencies[i];
            float sin = MathF.Sin(angle), cos = MathF.Cos(angle);
            float x1 = source[i], x2 = source[i + RotaryPairs];
            destination[i] = (x1 * cos) - (x2 * sin);
            destination[i + RotaryPairs] = (x2 * cos) + (x1 * sin);
        }
    }

    private static void AddRow(Tensor rows, Tensor bias)
    {
        Span<float> values = rows.AsSpan<float>();
        ReadOnlySpan<float> b = bias.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
        {
            values[i] += b[i % b.Length];
        }
    }

    private Tensor[] Stacked(TfliteOperator slice, params long[] perLayer) =>
        _graph.Unstack(_graph.Constant(Body, Expect(slice, TfliteBuiltinOperator.Slice), 0, [LayerCount, .. perLayer]));

    private static TfliteOperator Expect(TfliteOperator op, TfliteBuiltinOperator code) => op.BuiltinCode == code
        ? op : throw new InvalidDataException($"Mapper op {op} is not {code}; the graph layout changed.");
}
