using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Placement;

/// <summary>CPU Qwen35Model.Load. The caller charges the complete mapping to physical RAM
/// separately from the private copies made here. A repeated Loop layer has only one set of weights.</summary>
internal static class HybridCpuProfile
{
    private readonly record struct Weight(GgufTensorDescriptor Descriptor, DType Type, long Bytes, long Owned);

    internal static HybridMemoryProfile Measure(IEnumerable<GgufTensorDescriptor> descriptors, bool untile, long recurrent,
        long hostKv, long attentionKv, int context, int slots, SenseNovaLoopConfig? loop, bool[]? linear, long hidden, long inner)
    {
        checked
        {
            long mapped = 0, owned = 0, draft = 0, projection = 0, head = 0, embedding = 0, vocab = 0, bias = 0;
            bool separate = false;
            Dictionary<string, Weight> weights = new(StringComparer.Ordinal);
            foreach (GgufTensorDescriptor d in descriptors)
            {
                string name = d.Name;
                long count = d.Shape.ElementCount, f32 = count * sizeof(float);
                mapped += d.DType.ComputeByteCount(count);
                bool expanded = Qwen35Model.ExpandProjection(d.DType, true, null);
                if (expanded) owned += f32;
                if (name.EndsWith(".scale", StringComparison.Ordinal)) continue;
                bool convert = Qwen35Model.NeedsHostFloat(name, d.Shape.Rank) && d.DType != DType.F32;
                // The convolution is converted from the original file tensor, even after expansion.
                if (convert && (!expanded || name.Contains("ssm_conv1d", StringComparison.Ordinal))) owned += f32;
                DType type = expanded || convert ? DType.F32 : d.DType;
                long bytes = type.ComputeByteCount(count), copy = expanded || convert ? f32 : 0;
                if (Qwen35Model.IsSlotBeyondPlan(name, slots))
                {
                    if (loop is not null) draft += copy;
                    continue;
                }
                weights.Add(name, new(d, type, bytes, copy));
                long cast = type == DType.F16 || type == DType.BF16 ? f32 : 0;
                if (name == "token_embd.weight")
                {
                    if (d.Shape.Rank != 2 || d.Shape[0] <= 0 || d.Shape[1] <= 0 || hidden != 0 && hidden != d.Shape[0])
                        throw new InvalidDataException("Invalid GGUF embedding dimensions.");
                    hidden = d.Shape[0];
                    vocab = d.Shape[1];
                    embedding = cast;
                    if (Qwen35Model.NeedsEmbeddingCopy(type, loop is not null)) owned += f32;
                }
                else if (name == "output.weight")
                {
                    separate = true;
                    head = cast;
                }
                else if (name.EndsWith(".exp_probs_b.bias", StringComparison.Ordinal))
                {
                    // MoeFeedForward.HostVector copies the trained selection bias into a managed array.
                    bias += f32;
                }
                else if (cast > 0)
                {
                    // LinearTransB widens one projection or one expert slice, after fused projections split.
                    if (d.Shape.Rank == 3 && name.Contains("_exps.", StringComparison.Ordinal))
                        cast /= Math.Max(1, d.Shape[2]);
                    if (name.EndsWith(".ssm_beta_alpha.weight", StringComparison.Ordinal)) cast /= 2;
                    if (name.EndsWith(".attn_qkv_gate.weight", StringComparison.Ordinal) && d.Shape.Rank == 2 && d.Shape[1] > inner)
                        cast = Math.Max(inner, d.Shape[1] - inner) * d.Shape[0] * sizeof(float);
                    projection = Math.Max(projection, cast);
                }
            }

            if (vocab <= 0) throw new InvalidDataException("Missing hybrid token_embd.weight.");
            if (separate)
            {
                TensorShape output = weights["output.weight"].Descriptor.Shape;
                if (output.Rank != 2 || output[0] != hidden || output[1] != vocab)
                    throw new InvalidDataException("The hybrid output.weight shape does not match the embedding.");
            }
            long peak = owned, routers = 0;
            long streams = loop?.Streams ?? 0, flat = streams * hidden, mix = streams * (streams + 2);
            // Real headers have a bounded slot count. Descriptor-only measurements may omit it.
            int layers = slots == int.MaxValue ? 0 : slots;
            for (int slot = 0; slot < layers; slot++)
            {
                int physical = loop?.Plan[slot] ?? slot;
                if (loop is not null && loop.FirstSlot(physical) != slot) continue;
                string prefix = $"blk.{slot}.";
                bool isLinear = weights.ContainsKey(prefix + "ssm_a");
                if (loop is not null && isLinear != linear![slot])
                    throw new InvalidDataException($"The tensors at Loop slot {slot} disagree with its recurrent mask.");
                if (untile && isLinear)
                {
                    // Take leaves the original private allocations on the model's ownership list.
                    Rows("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight");
                    Rows("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight");
                    // Put releases the replaced buffer after its replacement is complete.
                    Replace("ssm_a");
                    Replace("ssm_dt.bias");
                    Replace("ssm_conv1d.weight");
                    Replace("ssm_out.weight");
                }
                if (loop is not null && physical >= loop.MhcStart && physical < loop.MhcEnd)
                {
                    Router("hc_attn_fn");
                    Router("hc_ffn_fn");
                }

                Weight Require(string key) => weights.TryGetValue(prefix + key, out Weight w) ? w
                    : throw new InvalidDataException($"Missing hybrid weight '{prefix}{key}'.");

                void Rows(string fused, string first, string second)
                {
                    owned += weights.TryGetValue(prefix + fused, out Weight w) ? w.Bytes : Require(first).Bytes + Require(second).Bytes;
                    peak = Math.Max(peak, owned + routers);
                }

                void Replace(string key)
                {
                    Weight w = Require(key);
                    peak = Math.Max(peak, owned + routers + w.Bytes);
                    owned += w.Bytes - w.Owned;
                }

                void Router(string key)
                {
                    Weight w = Require(key + ".weight"), b = Require(key + ".bias");
                    TensorShape shape = w.Descriptor.Shape, bias = b.Descriptor.Shape;
                    if (w.Type != DType.F32 || b.Type != DType.F32 || shape.Rank != 2 || shape[0] != flat || shape[1] != mix
                        || bias.Rank != 1 || bias[0] != mix)
                        throw new InvalidDataException($"Invalid mHC router '{prefix}{key}'.");
                    routers += w.Bytes + b.Bytes;
                    peak = Math.Max(peak, owned + routers);
                }
            }
            // PrepareSenseNovaWeights drops MTP before construction. ConfigureLoop copies managed
            // routers into native tensors after creating the host recurrent state, before its mirrors.
            owned = owned - draft + bias;
            if (loop is not null) owned += routers + (flat + 3 + streams) * sizeof(float);
            peak = Math.Max(peak, owned + recurrent + routers);
            return new HybridMemoryProfile(mapped, peak, owned + 2 * recurrent + hostKv * context,
                recurrent, 0, 0, attentionKv, hostKv, 0, 0)
            {
                CpuProjectionScratch = projection,
                CpuLogitsScratch = (hidden + vocab) * sizeof(float) + Math.Max(vocab * sizeof(float), separate ? head : embedding),
                // Route holds the old and normalized streams, mixes, pre/post, comb and its transpose.
                LoopWorkspacePerToken = (2 * flat + 4 * streams + 3 * streams * streams) * sizeof(float),
            };
        }
    }
}
