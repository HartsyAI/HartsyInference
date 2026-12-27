using HartsyInference.Core.Backends.Routing;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Engine.Placement;

/// <summary>GPU casts by physical layer and logits stage, and the largest single transient cast.</summary>
internal sealed record WeightCastProfile(long[] Layers, long Head, long Largest)
{
    /// <summary>Potential retained bytes when every resident projection has been exercised.</summary>
    internal long Total => checked(Layers.Sum() + Head);

    /// <summary>Largest workspace that is needed even when persistent casts are enabled.</summary>
    internal long LargestAlwaysTransient { get; init; }

    /// <summary>Reads a layer index using the same bounds as the stage planner.</summary>
    internal static bool TryLayer(string name, out int layer, out int dot)
    {
        layer = -1;
        dot = name.StartsWith("blk.", StringComparison.Ordinal) ? name.IndexOf('.', 4) : -1;
        return dot > 4 && dot < name.Length - 1 && int.TryParse(name.AsSpan(4, dot - 4), out layer) && layer is >= 0 and < 65536;
    }

    /// <summary>Consumes each physical projection once, after loader conversions and before fusion.</summary>
    internal sealed class Builder(int layerCount, bool fuse, bool grouped)
    {
        private readonly Dictionary<int, Block> _blocks = [];
        private readonly bool _qkFusion = EngineKnobs.QkFusion.Value;
        private readonly bool _fp8F32 = EngineKnobs.Fp8F32.Value;
        private long _head, _largest, _alwaysTransient;
        private bool _biasedRouter;

        /// <summary>Matches the high-precision GEMM setting captured at backend construction.</summary>
        internal bool HighPrecisionGemm { get; init; } = EngineKnobs.HighPrecisionGemm.Value;

        /// <summary>When set, profile the resident Vulkan hybrid route with its actual GEMM setting.</summary>
        internal bool? VulkanF16Gemm { get; init; }

        /// <summary>Accounts for an ordinary matrix or a stack of independently castable expert views.</summary>
        internal void Add(string name, DType type, long elements, long experts = 0)
        {
            if (VulkanF16Gemm is bool f16)
            {
                AddVulkan(name, type, elements, experts, f16);
                return;
            }
            if (name.EndsWith(".exp_probs_b.bias", StringComparison.Ordinal)) _biasedRouter = true;
            // CublasGemmPlan.ResolveGemmDtype uses F32 inputs here. High-precision BF16 upcasts are transient.
            bool transient = type == DType.BF16 && HighPrecisionGemm;
            if (!type.IsQuantized && !type.IsFp8 && !transient) return;
            int width = transient || type.IsFp8 && _fp8F32 ? sizeof(float) : sizeof(ushort);
            long bytes = checked(elements * width);
            bool fusedExperts = experts > 0 && name.EndsWith(".ffn_gate_up_exps.weight", StringComparison.Ordinal);
            long views = fusedExperts ? checked(2 * experts) : experts;
            long projection = views > 0 && elements > 0 ? checked(((elements - 1) / views + 1) * width) : bytes;
            Observe(type, projection);
            long cached = transient ? 0 : bytes;
            if (!TryLayer(name, out int index, out int dot) || index >= layerCount)
            {
                _head = checked(_head + cached);
                return;
            }
            if (!_blocks.TryGetValue(index, out Block? block)) _blocks.Add(index, block = new Block());
            block.Bytes = checked(block.Bytes + cached);
            string key = name[(dot + 1)..];
            if (experts is >= 8 and <= MoeRouteArgs.MaxExperts && type.IsQuantized && type != DType.NVFP4
                && (fusedExperts ? elements / 2 : elements) <= int.MaxValue)
            {
                switch (key)
                {
                    case "ffn_gate_up_exps.weight": block.ExpertGate = block.ExpertUp = (type, bytes / 2); break;
                    case "ffn_gate_exps.weight": block.ExpertGate = (type, bytes); break;
                    case "ffn_up_exps.weight": block.ExpertUp = (type, bytes); break;
                    case "ffn_down_exps.weight": block.ExpertDown = bytes; break;
                }
            }
            if (!fuse) return;
            switch (key)
            {
                case "attn_q.weight": block.Q = (type, bytes); break;
                case "attn_k.weight": block.K = (type, bytes); break;
                case "attn_v.weight": block.V = (type, bytes); break;
                case "ffn_gate.weight": block.Gate = (type, bytes); break;
                case "ffn_up.weight": block.Up = (type, bytes); break;
            }
        }

        // Qwen35 uses F32 activations and outputs. Vulkan casts BF16 through F32 to reach F16.
        // Packed GGUF projections widen per call, even with retention enabled. The two-pass path
        // holds the F16 dequantization and F32 destination together. Expert views run one at a time.
        private void AddVulkan(string name, DType type, long elements, long experts, bool f16)
        {
            checked
            {
                int width = type.IsQuantized || type.IsFp8 ? (f16 ? 2 : 6)
                    : type == DType.BF16 ? (f16 ? 6 : 4) : type == DType.F16 && !f16 ? 4 : 0;
                if (width == 0 || elements == 0) return;
                long views = experts > 0 && name.EndsWith(".ffn_gate_up_exps.weight", StringComparison.Ordinal)
                    ? experts * 2 : Math.Max(1, experts);
                long projection = ((elements - 1) / views + 1) * width;
                _largest = Math.Max(_largest, projection);
                if (type.IsQuantized) _alwaysTransient = Math.Max(_alwaysTransient, projection);
                else _head += elements * width; // Vulkan currently has a single stage.
            }
        }

        /// <summary>Resolves dtype-compatible fusions and grouped CUDA caches independently of descriptor order.</summary>
        internal WeightCastProfile Build()
        {
            int count = layerCount == int.MaxValue ? _blocks.Keys.DefaultIfEmpty(-1).Max() + 1 : layerCount;
            long[] layers = new long[count];
            foreach ((int layer, Block b) in _blocks)
            {
                layers[layer] = b.Bytes;
                // TryExpertsGroupedBatched uses a distinct cache marker. RoutedExpertWindow owns the per-call scratch.
                if (grouped && !_biasedRouter && b.ExpertDown > 0 && b.ExpertGate == b.ExpertUp && b.ExpertGate.Bytes == b.ExpertDown)
                    layers[layer] = checked(layers[layer] + 3 * b.ExpertDown);
                if (b.Q.Type == b.K.Type && (b.Q.Type == b.V.Type || _qkFusion))
                    Observe(b.Q.Type, checked(b.Q.Bytes + b.K.Bytes + (b.Q.Type == b.V.Type ? b.V.Bytes : 0)));
                if (b.Gate.Type == b.Up.Type) Observe(b.Gate.Type, checked(b.Gate.Bytes + b.Up.Bytes));
            }
            return new WeightCastProfile(layers, _head, _largest) { LargestAlwaysTransient = _alwaysTransient };
        }

        private void Observe(DType type, long bytes)
        {
            _largest = Math.Max(_largest, bytes);
            if (type == DType.BF16) _alwaysTransient = Math.Max(_alwaysTransient, bytes);
        }

        private sealed class Block
        {
            internal long Bytes, ExpertDown;
            internal (DType Type, long Bytes) Q, K, V, Gate, Up, ExpertGate, ExpertUp;
        }
    }
}
