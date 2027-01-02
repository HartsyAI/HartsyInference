using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Multimodal;

/// <summary>A pre-LayerNorm vision transformer block with non-gated GELU and 2-D rotary attention.</summary>
internal static class VisionTransformerOps
{
    /// <summary>Returns an F32 weight in backend layout. Mapped F32 tensors borrow the GGUF file.</summary>
    internal static Tensor ReadGgufWeight(GgufLoader weights, string name, TensorShape shape)
    {
        using Tensor source = weights.GetTensor(name);
        if (source.Shape.Rank != shape.Rank)
            throw new InvalidDataException($"Vision tensor {name} has an incompatible shape {source.Shape}.");
        for (int axis = 0; axis < shape.Rank; axis++)
        {
            if (source.Shape[shape.Rank - axis - 1] != shape[axis])
                throw new InvalidDataException($"Vision tensor {name} has an incompatible shape {source.Shape}.");
        }
        if (source.DType == DType.F32)
            return source.Reshape(shape);
        if (source.DType.IsQuantized)
        {
            using Tensor decoded = GgufDequantizer.Dequantize(source, DType.F32);
            return decoded.IntoShape(shape);
        }
        if (source.DType == DType.BF16 || source.DType == DType.F16)
        {
            using Tensor decoded = TensorCasts.EnsureF32(source);
            return decoded.IntoShape(shape);
        }
        throw new InvalidDataException($"Vision tensor {name} has unsupported dtype {source.DType}.");
    }

    /// <summary>Reads and releases one mapped pre-norm block, including its optional residual scales.</summary>
    internal static void RunMappedBlock(IBackend backend, Tensor output, Tensor input, int index, Tensor cos, Tensor sin,
        Tensor? mask, int heads, int intermediate, float epsilon, Func<string, TensorShape, Tensor> readWeight, bool layerScale = false)
    {
        int hidden = checked((int)input.Shape[2]);
        string prefix = $"v.blk.{index}";
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        try
        {
            foreach (string norm in new[] { ".ln1", ".ln2" })
            {
                weights.Add(prefix + norm + ".weight", readWeight(prefix + norm + ".weight", new TensorShape(hidden)));
                weights.Add(prefix + norm + ".bias", readWeight(prefix + norm + ".bias", new TensorShape(hidden)));
            }
            foreach (string projection in new[] { ".attn_q", ".attn_k", ".attn_v", ".attn_out" })
                AddProjection(projection, hidden, hidden);
            AddProjection(".ffn_up", intermediate, hidden);
            AddProjection(".ffn_down", hidden, intermediate);
            if (layerScale)
            {
                weights.Add(prefix + ".ls1.weight", readWeight(prefix + ".ls1.weight", new TensorShape(hidden)));
                weights.Add(prefix + ".ls2.weight", readWeight(prefix + ".ls2.weight", new TensorShape(hidden)));
            }
            RunBlock(backend, output, input, weights, prefix, cos, sin, mask, heads, intermediate,
                epsilon, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix, exactGelu: true);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }

        void AddProjection(string name, int rows, int cols)
        {
            string key = prefix + name;
            weights.Add(key + ".weight", readWeight(key + ".weight", new TensorShape(rows, cols)));
            weights.Add(key + ".bias", readWeight(key + ".bias", new TensorShape(rows)));
        }
    }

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
            if (Optional(".ls1.weight") is { } scale)
                backend.GatedResidualLastDim(residual, input, projected, scale);
            else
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
        if (Optional(".ls2.weight") is { } ffnScale)
            backend.GatedResidualLastDim(output, residual, down, ffnScale);
        else
            backend.Add(output, residual, down);
        backend.Sync();
    }
}
