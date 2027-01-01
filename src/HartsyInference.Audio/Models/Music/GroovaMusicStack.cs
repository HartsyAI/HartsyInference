using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>Bidirectional attention and SwiGLU shared by the GroovaMusic feature encoder and velocity estimator.</summary>
internal sealed class GroovaMusicStack : IDisposable
{
    private const int Heads = 16;
    private const float Epsilon = 1e-6f;
    private readonly Block[] _blocks;
    private readonly Tensor _norm;
    private readonly int _headDim;
    private readonly Tensor _cos, _sin;

    internal GroovaMusicStack(IReadOnlyDictionary<string, Tensor> weights, string prefix, int depth, int tokens)
    {
        _norm = weights[prefix + ".norm.weight"];
        _headDim = checked((int)_norm.ElementCount) / Heads;
        RopeFrequencyPlan plan = RopeFrequencyPlan.Create(new RopeSpec { AxisDims = [_headDim], Theta = 10000 });
        _blocks = new Block[depth];
        AttentionLayerConfig config = new() { Heads = Heads, KvHeads = Heads, HeadDim = _headDim };
        // Keep both guidance branches in token order when the backend accepts the batch and its mask.
        AttentionLayerConfig packed = config with
        {
            Projection = AttentionProjection.FusedSlice,
            TokenMajorRoute = AttentionRoute.TokenMajor,
            TokenMajorBatches = true,
        };
        for (int i = 0; i < depth; i++)
        {
            string layer = $"{prefix}.layers.{i}.";
            string attention = layer + "self_attn.";
            bool fused = weights.TryGetValue(attention + "qkv_proj.weight", out Tensor? qkv);
            AttentionLayerWeights projections = fused ? new()
            {
                Qkv = qkv,
                QkvBias = weights.GetValueOrDefault(attention + "qkv_proj.bias"),
                Output = weights[attention + "o_proj.weight"],
            } : new()
            {
                Query = weights[attention + "q_proj.weight"],
                Key = weights[attention + "k_proj.weight"],
                Value = weights[attention + "v_proj.weight"],
                QueryBias = weights.GetValueOrDefault(attention + "q_proj.bias"),
                KeyBias = weights.GetValueOrDefault(attention + "k_proj.bias"),
                ValueBias = weights.GetValueOrDefault(attention + "v_proj.bias"),
                Output = weights[attention + "o_proj.weight"],
            };
            AttentionLayer attentionLayer = new(fused ? packed : config, projections);
            _blocks[i] = new Block(attentionLayer, weights[layer + "input_layernorm.weight"], weights[layer + "post_attention_layernorm.weight"],
                weights[layer + (fused ? "mlp.gate_up_proj.weight" : "mlp.gate_proj.weight")],
                fused ? null : weights[layer + "mlp.up_proj.weight"], weights[layer + "mlp.down_proj.weight"]);
        }
        _cos = new(new TensorShape(tokens, _headDim), DType.F32);
        _sin = new(_cos.Shape, DType.F32);
        Span<float> positions = stackalloc float[tokens];
        for (int i = 0; i < tokens; i++) positions[i] = i;
        MultiAxisRopeTables.BuildRows(plan, positions, tokens, RopeAngleOrder.MultiplyByInverse,
            RopeTableLayout.RotateHalf, _headDim, RopeTablePadding.Identity, _cos.AsSpan<float>(), _sin.AsSpan<float>());
    }

    public void Dispose()
    {
        _cos.Dispose();
        _sin.Dispose();
    }

    internal IEnumerable<Tensor> Tables => [_cos, _sin];

    /// <summary>Updates flattened batches of token rows in place, restarting rotary positions per batch item.</summary>
    internal void Forward(IBackend backend, Tensor rows, int tokens, Tensor? historyMask, CancellationToken cancel)
    {
        QkRotation rotation = new(QkRotationKind.RotateHalf, _cos, _sin);
        using Tensor norm = new(rows.Shape, rows.DType);
        using Tensor gate = new(new TensorShape(rows.Shape[0], _blocks[0].Down.Shape[1]), rows.DType);
        using Tensor up = new(new TensorShape(rows.Shape[0], _blocks[0].Gate.Shape[0]), rows.DType);
        TensorShape batched = new(rows.Shape[0] / tokens, tokens, rows.Shape[1]);
        for (int i = 0; i < _blocks.Length; i++)
        {
            cancel.ThrowIfCancellationRequested();
            Block block = _blocks[i];
            using Tensor input = new(rows.Shape, rows.DType);
            backend.RmsNorm(input, rows, block.AttentionNorm, Epsilon);
            AttentionCallContext context = new()
            {
                QueryRotation = rotation, KeyRotation = rotation, Bias = i < 5 ? historyMask : null,
            };
            using Tensor source = input.IntoShape(batched);
            using Tensor attended = block.Attention.Forward(backend, source, source, context);
            using Tensor flat = attended.IntoShape(rows.Shape);
            backend.Add(rows, rows, flat);
            backend.RmsNorm(norm, rows, block.MlpNorm, Epsilon);
            if (block.Up is null)
            {
                backend.Linear(up, norm, block.Gate, null);
                backend.Glu(gate, up, GluSpec.SwiGlu);
            }
            else
            {
                backend.Linear(gate, norm, block.Gate, null);
                backend.Linear(up, norm, block.Up, null);
                backend.Silu(gate, gate);
                backend.Mul(gate, gate, up);
            }
            backend.Linear(norm, gate, block.Down, null);
            backend.Add(rows, rows, norm);
        }
        backend.RmsNorm(rows, rows, _norm, Epsilon);
    }

    private sealed record Block(AttentionLayer Attention, Tensor AttentionNorm, Tensor MlpNorm, Tensor Gate, Tensor? Up, Tensor Down);
}
