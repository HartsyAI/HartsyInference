using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.DeFormer;

internal sealed partial class DeFormerNetwork
{
    private const int Head = 64;

    /// <summary>Rows for one joint attention group. The first half rotates by flat position and the second by position within a stream.</summary>
    private sealed class Positions : IDisposable
    {
        internal Tensor Cos { get; }
        internal Tensor Sin { get; }

        internal Positions(int streams, int length)
        {
            int tokens = checked(streams * length);
            Cos = new Tensor(new TensorShape(tokens, Head / 2), DType.F32);
            Sin = new Tensor(Cos.Shape, DType.F32);
            Span<float> cos = Cos.AsSpan<float>();
            Span<float> sin = Sin.AsSpan<float>();
            for (int i = 0; i < Head / 2; i++)
            {
                float frequency = 1f / MathF.Pow(10000f, (float)(i % (Head / 4)) / (Head / 4));
                for (int t = 0; t < tokens; t++)
                {
                    float angle = (i < Head / 4 ? t : t % length) * frequency;
                    (sin[t * (Head / 2) + i], cos[t * (Head / 2) + i]) = MathF.SinCos(angle);
                }
            }
        }

        public void Dispose()
        {
            Cos.Dispose();
            Sin.Dispose();
        }
    }

    private void Attention(string name, Tensor rows, Positions positions)
    {
        int count = (int)rows.Shape[0];
        int dim = (int)rows.Shape[1];
        int tokens = (int)positions.Cos.Shape[0];
        int heads = dim / Head;
        TensorShape layout = new(count / tokens, heads, tokens, Head);
        using Tensor norm = new(rows.Shape, DType.F32);
        Normalize(name + ".norm", norm, rows);
        string attention = name + ".attn";
        using Tensor packed = new(new TensorShape(count, 3 * dim), DType.F32);
        Project(attention + ".qkv", packed, norm);
        using Tensor query = new(rows.Shape, DType.F32);
        using Tensor key = new(rows.Shape, DType.F32);
        using Tensor value = new(rows.Shape, DType.F32);
        _backend.Split([query, key, value], packed, 1);
        using Tensor q = new(layout, DType.F32);
        using Tensor k = new(layout, DType.F32);
        using Tensor v = new(layout, DType.F32);
        Rotate(query, q, attention + ".q_norm.scale");
        Rotate(key, k, attention + ".k_norm.scale");
        _backend.Permute0213(v, value, tokens, heads, Head);
        using Tensor attended = new(layout, DType.F32);
        _backend.ScaledDotProductAttention(attended, q, k, v, null, 1f / MathF.Sqrt(Head));
        using Tensor context = new(rows.Shape, DType.F32);
        _backend.Permute0213(context, attended, heads, tokens, Head);
        using Tensor projected = new(rows.Shape, DType.F32);
        Project(attention + ".out", projected, context);
        _backend.Add(rows, rows, projected);

        void Rotate(Tensor input, Tensor output, string scale)
        {
            using Tensor transposed = new(layout, DType.F32);
            _backend.Permute0213(transposed, input, tokens, heads, Head);
            _backend.RmsNorm(output, transposed, _weights[scale], 1e-6f);
            _backend.Rotary(RotaryCall.HeadMajor(output, positions.Cos, positions.Sin,
                RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix));
        }
    }

    /// <summary>Applies a block's row-wise normalization, MLP and residual update without reordering rows.</summary>
    internal void FeedForward(string name, Tensor rows)
    {
        using Tensor norm = new(rows.Shape, DType.F32);
        Normalize(name + ".norm", norm, rows);
        using Tensor hidden = new(new TensorShape(rows.Shape[0], 4 * rows.Shape[1]), DType.F32);
        Project(name + ".mlp.0", hidden, norm);
        using Tensor activated = new(hidden.Shape, DType.F32);
        _backend.GeluErf(activated, hidden);
        using Tensor residual = new(rows.Shape, DType.F32);
        Project(name + ".mlp.2", residual, activated);
        _backend.Add(rows, rows, residual);
    }

    private void Normalize(string name, Tensor output, Tensor input) =>
        _backend.LayerNorm(output, input, _weights[name + ".weight"], _weights[name + ".bias"], 1e-5f);

    private void Project(string name, Tensor output, Tensor input) =>
        _backend.Linear(output, input, _weights[name + ".weight"], _weights[name + ".bias"]);
}
