using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using static HartsyInference.LLM.Inkling2.Inkling2Ops;

namespace HartsyInference.LLM.Inkling2;

public sealed partial class Inkling2Dspark
{
    /// <summary>Each draft layer projects committed target features and masked draft inputs with separate K/V weights.</summary>
    private sealed class Stage : IDisposable
    {
        private readonly Inkling2Dspark _owner;
        private readonly Inkling2Sequence.Visit _cache;
        private readonly Tensor _ctxK, _ctxV, _ctxKNorm, _attnNorm, _q, _k, _v, _qNorm, _kNorm, _output;
        private readonly Tensor _ffnNorm, _gate, _up, _down;
        private readonly bool _sliding;

        internal Tensor Mix { get; }
        internal Tensor MixNorm { get; }

        internal Stage(Inkling2Dspark owner, int layer)
        {
            _owner = owner;
            DraftConfig c = owner._cfg;
            int q = checked(c.Heads * c.Dim), kv = checked(c.KvHeads * c.Dim);
            Tensor Get(string key, int rows, int cols = 0) => Weight(owner._weights, $"blk.{layer}.{key}.weight", rows, cols);
            Mix = Get("ctx_mix", c.Layers.Length);
            MixNorm = Get("ctx_norm", c.Hidden);
            _ctxK = Get("attn_k_ctx", kv, c.Hidden);
            _ctxV = Get("attn_v_ctx", kv, c.Hidden);
            _ctxKNorm = Get("attn_k_ctx_norm", c.Dim);
            _attnNorm = Get("attn_norm", c.Hidden);
            _q = Get("attn_q", q, c.Hidden);
            _k = Get("attn_k", kv, c.Hidden);
            _v = Get("attn_v", kv, c.Hidden);
            _qNorm = Get("attn_q_norm", c.Dim);
            _kNorm = Get("attn_k_norm", c.Dim);
            _output = Get("attn_output", c.Hidden, q);
            _ffnNorm = Get("ffn_norm", c.Hidden);
            _gate = Get("ffn_gate", c.Inner, c.Hidden);
            _up = Get("ffn_up", c.Inner, c.Hidden);
            _down = Get("ffn_down", c.Hidden, c.Inner);
            _sliding = c.Sliding[layer];
            Inkling2Config config = owner._target with { KvHeads = c.KvHeads, HeadDim = c.Dim, Window = c.Window };
            // A partially injected target chunk must never wrap onto the committed sliding window.
            int chunk = owner._backend.Device.IsCuda ? Inkling2Transformer.CudaChunkSize : Inkling2Transformer.HostChunkSize;
            _cache = new Inkling2Sequence.Visit(config, _sliding, config.MaxContext, chunk);
        }

        internal void SavePrefix(Inkling2Sequence.PrefixBackup backup, int count) =>
            _cache.SavePages(backup, _owner._length, count);

        internal void Inject(Tensor mix, Tensor cos, Tensor sin)
        {
            // The host rewrites mix for each stage. Each upload must observe the current row weights.
            using Tensor input = mix.Reshape(mix.Shape);
            Store(input, _ctxK, _ctxV, _ctxKNorm, cos, sin);
        }

        private void Store(Tensor input, Tensor keys, Tensor values, Tensor norm, Tensor cos, Tensor sin)
        {
            using Tensor k = Linear(_owner._backend, input, keys);
            using Tensor v = Linear(_owner._backend, input, values);
            Rotate(k, norm, cos, sin, _owner._cfg.KvHeads);
            int width = (int)k.Shape[1];
            for (int i = 0; i < k.Shape[0]; i++)
            {
                Span<float> pair = _cache.Append(_owner._length + i);
                k.AsReadOnlySpan<float>().Slice(i * width, width).CopyTo(pair);
                v.AsReadOnlySpan<float>().Slice(i * width, width).CopyTo(pair[width..]);
            }
        }

        private void Rotate(Tensor input, Tensor norm, Tensor cos, Tensor sin, int heads)
        {
            DraftConfig c = _owner._cfg;
            HostMath.RmsNormRows(input.AsSpan<float>(), norm.AsReadOnlySpan<float>(), c.Dim, c.Eps);
            _owner._host.Rotary(RotaryCall.Rows(input, cos, sin, input.Shape[0], heads, c.Dim, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
        }

        internal void Forward(Tensor block, Tensor cos, Tensor sin)
        {
            IBackend backend = _owner._backend;
            using Tensor normalized = new(block.Shape, DType.F32);
            NormalizeBlock(normalized, block, _attnNorm);
            using Tensor q = Linear(backend, normalized, _q);
            Rotate(q, _qNorm, cos, sin, _owner._cfg.Heads);
            Store(normalized, _k, _v, _kNorm, cos, sin);
            using Tensor attended = new(q.Shape, DType.F32);
            Attend(q, attended);
            using Tensor projected = Linear(backend, attended, _output);
            Add(block, projected);

            using Tensor input = new(block.Shape, DType.F32);
            NormalizeBlock(input, block, _ffnNorm);
            using Tensor gate = Linear(backend, input, _gate);
            using Tensor up = Linear(backend, input, _up);
            using Tensor activated = new(gate.Shape, DType.F32);
            using Tensor product = new(gate.Shape, DType.F32);
            backend.Silu(activated, gate);
            backend.Mul(product, activated, up);
            using Tensor down = Linear(backend, product, _down);
            Add(block, down);
        }

        private void NormalizeBlock(Tensor output, Tensor input, Tensor weight)
        {
            input.AsReadOnlySpan<float>().CopyTo(output.AsSpan<float>());
            HostMath.RmsNormRows(output.AsSpan<float>(), weight.AsReadOnlySpan<float>(), _owner._cfg.Hidden, _owner._cfg.Eps);
        }

        private static void Add(Tensor block, Tensor delta)
        {
            Span<float> result = block.AsSpan<float>();
            ReadOnlySpan<float> values = delta.AsReadOnlySpan<float>();
            for (int i = 0; i < result.Length; i++) result[i] += values[i];
        }

        private void Attend(Tensor q, Tensor output)
        {
            // DSpark uses noncausal attention inside the block. The first query sets the window for all masks.
            DraftConfig c = _owner._cfg;
            int first = _sliding ? Math.Max(0, _owner._length - c.Window) : 0;
            int rows = (int)q.Shape[0], count = _owner._length - first + rows;
            float scale = 1f / MathF.Sqrt(c.Dim);
            using Tensor scratch = new(new TensorShape(count), DType.F32);
            Span<float> scores = scratch.AsSpan<float>();
            for (int i = 0; i < rows * c.Heads; i++)
            {
                int channel = (i % c.Heads) / (c.Heads / c.KvHeads) * c.Dim;
                ReadOnlySpan<float> query = q.AsReadOnlySpan<float>().Slice(i * c.Dim, c.Dim);
                for (int j = 0; j < count; j++)
                    scores[j] = HostMath.Dot(query, _cache.Read(first + j, channel, c.Dim)) * scale;
                SamplerMath.Softmax(scores, scores);
                Span<float> sum = output.AsSpan<float>().Slice(i * c.Dim, c.Dim);
                sum.Clear();
                for (int j = 0; j < count; j++)
                {
                    ReadOnlySpan<float> value = _cache.Read(first + j, c.KvHeads * c.Dim + channel, c.Dim);
                    for (int d = 0; d < c.Dim; d++) sum[d] += value[d] * scores[j];
                }
            }
        }

        public void Dispose() => _cache.Dispose();
    }
}
