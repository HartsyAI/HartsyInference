using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Multimodal;

/// <summary>A pre-LayerNorm vision transformer block with non-gated GELU and 2-D rotary attention.</summary>
internal static class VisionTransformerOps
{
    internal static void RunBlock(IBackend backend, Tensor output, Tensor input, IReadOnlyDictionary<string, Tensor> weights,
        string prefix, Tensor cos, Tensor sin, Tensor? mask, int heads, int intermediate,
        float eps, RotaryPairing pairing, RopeTableLayout ropeLayout, bool exactGelu)
    {
        int tokens = (int)input.Shape[1], hidden = (int)input.Shape[2], head = hidden / heads;
        Tensor Required(string suffix) => weights[prefix + suffix];
        Tensor? Optional(string suffix) => weights.GetValueOrDefault(prefix + suffix);
        TensorShape flatShape = input.Shape;
        TensorShape tokenShape = new(1, tokens, heads, head);
        TensorShape headShape = new(1, heads, tokens, head);
        using Tensor residual = new(flatShape, DType.F32);
        {
            using Tensor norm = new(flatShape, DType.F32);
            using Tensor q = new(tokenShape, DType.F32);
            using Tensor k = new(tokenShape, DType.F32);
            using Tensor v = new(tokenShape, DType.F32);
            backend.LayerNorm(norm, input, Required(".ln1.weight"), Required(".ln1.bias"), eps);
            backend.Linear(q, norm, Required(".attn_q.weight"), Optional(".attn_q.bias"));
            backend.Linear(k, norm, Required(".attn_k.weight"), Optional(".attn_k.bias"));
            backend.Linear(v, norm, Required(".attn_v.weight"), Optional(".attn_v.bias"));
            norm.Dispose();
            backend.Rotary(RotaryCall.TokenMajor(q, cos, sin, pairing, ropeLayout));
            backend.Rotary(RotaryCall.TokenMajor(k, cos, sin, pairing, ropeLayout));
            using Tensor qHead = new(headShape, DType.F32);
            using Tensor kHead = new(headShape, DType.F32);
            using Tensor vHead = new(headShape, DType.F32);
            backend.Permute0213(qHead, q, tokens, heads, head);
            backend.Permute0213(kHead, k, tokens, heads, head);
            backend.Permute0213(vHead, v, tokens, heads, head);
            q.Dispose(); k.Dispose(); v.Dispose();

            using Tensor attended = new(headShape, DType.F32);
            backend.ScaledDotProductAttention(attended, qHead, kHead, vHead, mask, 1f / MathF.Sqrt(head));
            qHead.Dispose(); kHead.Dispose(); vHead.Dispose();

            using Tensor attendedFlat = new(flatShape, DType.F32);
            backend.Permute0213(attendedFlat, attended, heads, tokens, head);
            attended.Dispose();
            using Tensor projected = new(flatShape, DType.F32);
            backend.Linear(projected, attendedFlat, Required(".attn_out.weight"), Optional(".attn_out.bias"));
            backend.Add(residual, input, projected);
        }

        TensorShape expandedShape = new(1, tokens, intermediate);
        using Tensor expanded = new(expandedShape, DType.F32);
        {
            using Tensor norm = new(flatShape, DType.F32);
            backend.LayerNorm(norm, residual, Required(".ln2.weight"), Required(".ln2.bias"), eps);
            backend.Linear(expanded, norm, Required(".ffn_up.weight"), Optional(".ffn_up.bias"));
        }
        using Tensor activated = new(expandedShape, DType.F32);
        if (exactGelu) backend.GeluErf(activated, expanded);
        else backend.Gelu(activated, expanded);
        expanded.Dispose();
        using Tensor down = new(flatShape, DType.F32);
        backend.Linear(down, activated, Required(".ffn_down.weight"), Optional(".ffn_down.bias"));
        backend.Add(output, residual, down);
        backend.Sync();
    }
}
