using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Maps the released model.llm checkpoint into the text decoder's row-major GGUF layout.</summary>
internal static class Inkling2HfWeights
{
    private const string Prefix = "model.llm.";
    private const string Queries = Prefix + "middle_cycle_cross_pass_queries";
    private const string KvQueries = Prefix + "middle_cycle_cross_pass_kv_queries";

    /// <summary>Returns borrowed weights and transfers ownership of new views and converted matrices to the caller.</summary>
    internal static Dictionary<string, Tensor> Map(IReadOnlyDictionary<string, Tensor> raw, HashSet<Tensor> owned, Inkling2Config config)
    {
        Dictionary<string, Tensor> mapped = new(StringComparer.Ordinal);
        using CpuBackend cpu = new();
        foreach ((string key, Tensor source) in raw)
        {
            if (!key.StartsWith(Prefix, StringComparison.Ordinal) || key is Queries or KvQueries) continue;
            if (key.Contains(".mlp.experts.", StringComparison.Ordinal))
            {
                // w13 is interleaved. Keep the original layout and companions together until routing selects an expert.
                mapped.Add(key, source);
                continue;
            }

            string name = key[Prefix.Length..];
            Tensor tensor = source;
            if (name.EndsWith(".static_w", StringComparison.Ordinal) || name.EndsWith(".rel_logits_proj.proj", StringComparison.Ordinal))
            {
                if (source.Shape.Rank != 2) throw new InvalidDataException($"Expected a matrix for '{key}'.");
                int rows = checked((int)source.Shape[0]), cols = checked((int)source.Shape[1]);
                tensor = new Tensor(new TensorShape(cols, rows), DType.F32);
                owned.Add(tensor);
                using Tensor? wide = source.DType == DType.F32 ? null : source.CastTo(DType.F32);
                cpu.Transpose2D(tensor, wide ?? source, rows, cols);
                if (name.EndsWith(".static_w", StringComparison.Ordinal))
                {
                    // Static taps in the dynamic convolution start with the current token. GGUF starts with the oldest.
                    Span<float> values = tensor.AsSpan<float>();
                    for (int i = 0; i < cols; i++) values.Slice(i * rows, rows).Reverse();
                }
            }
            else if (name.EndsWith("sconv.weight", StringComparison.Ordinal) && source.Shape.Rank == 3)
            {
                if (source.Shape[1] != 1) throw new InvalidDataException($"Expected one channel per group for '{key}'.");
                tensor = source.Reshape(new TensorShape(source.Shape[0], source.Shape[2]));
                owned.Add(tensor);
            }
            mapped.Add(MapName(name), tensor);
        }

        int width = config.HiddenSize;
        int core = config.CoreEnd - config.CoreStart;
        TensorShape shape = new(2L * core, width);
        if (!raw.TryGetValue(Queries, out Tensor? q) || !raw.TryGetValue(KvQueries, out Tensor? kv) ||
            q.Shape != shape || kv.Shape != shape || q.DType != DType.F32 || kv.DType != DType.F32)
            throw new InvalidDataException($"Inkling 2 cross-pass query banks must both be F32 {shape}.");
        for (int i = 0; i < core; i++)
        {
            Tensor messages = new(new TensorShape(4, width), DType.F32);
            owned.Add(messages);
            Span<float> dst = messages.AsSpan<float>();
            int offset = checked(2 * i * width);
            q.AsReadOnlySpan<float>().Slice(offset, width).CopyTo(dst);
            kv.AsReadOnlySpan<float>().Slice(offset, 2 * width).CopyTo(dst[width..]);
            q.AsReadOnlySpan<float>().Slice(offset + width, width).CopyTo(dst[(3 * width)..]);
            mapped.Add($"blk.{config.CoreStart + i}.loop_msg_query.weight", messages);
        }
        return mapped;
    }

    private static string MapName(string name)
    {
        string[] parts = name.Split('.', 3);
        if (parts is ["attn_res", "attn_queries", string index] && int.TryParse(index, out int i))
            return $"blk.{checked(i + 1)}.attn_res_query.weight";
        if (parts is ["attn_res", "mlp_queries", string layer]) return $"blk.{layer}.ffn_res_query.weight";
        if (parts is ["layers", string block, string suffix]) return $"blk.{block}.{LayerKey(suffix)}";
        return name switch
        {
            "embed.weight" => "token_embd.weight",
            "embed_norm.weight" => "token_embd_norm.weight",
            "unembed.weight" => "output.weight",
            "norm.weight" => "output_norm.weight",
            "attn_res.output_query" => "output_res_query.weight",
            _ => throw new NotSupportedException($"Unknown Inkling 2 text weight '{name}'."),
        };
    }

    private static string LayerKey(string name)
    {
        if (name.StartsWith("controllers.", StringComparison.Ordinal) && name.EndsWith("_weight", StringComparison.Ordinal))
        {
            string[] fields = name[..^"_weight".Length].Split('.');
            if (fields.Length != 3 || fields[2] is not ("down" or "gain" or "forget"))
                throw new NotSupportedException($"Unknown Inkling 2 controller '{name}'.");
            string kind = fields[1] switch
            {
                "attn" => "q",
                "mlp" => "ffn",
                "k" or "v" => fields[1],
                _ => throw new NotSupportedException($"Unknown Inkling 2 controller '{name}'."),
            };
            return $"loop_{kind}_ctrl_{fields[2]}.weight";
        }
        return name switch
        {
            "attn.wq_du.weight" => "attn_q.weight",
            "attn.wk_dv.weight" => "attn_k.weight",
            "attn.wv_dv.weight" => "attn_v.weight",
            "attn.wo_ud.weight" => "attn_output.weight",
            "attn.wr_du.weight" => "attn_rel.weight",
            "attn.gate_attn.weight" => "attn_gate.weight",
            "attn.q_l2_clip.scale" => "attn_q_clip.weight",
            "attn.attn_sink_proj.weight" => "attn_sink_proj.weight",
            "attn.rel_l2_clip.scale" => "attn_rel_clip.weight",
            "attn.rel_logits_proj.proj" => "attn_rel_bias.weight",
            "attn.k_sconv.weight" or "attn.k_sconv.static_w" => "attn_k_conv.weight",
            "attn.v_sconv.weight" or "attn.v_sconv.static_w" => "attn_v_conv.weight",
            "attn.k_sconv.weight_proj" => "attn_k_conv_proj.weight",
            "attn.v_sconv.weight_proj" => "attn_v_conv_proj.weight",
            "attn_sconv.weight" => "attn_post_conv.weight",
            "mlp_sconv.weight" => "ffn_post_conv.weight",
            "attn_norm.weight" => "attn_norm.weight",
            "q_input_norm.weight" => "attn_q_inp_norm.weight",
            "k_input_norm.weight" => "attn_k_inp_norm.weight",
            "v_input_norm.weight" => "attn_v_inp_norm.weight",
            "mlp_norm.weight" => "ffn_norm.weight",
            "mlp.gate.weight" => "ffn_gate_inp.weight",
            "mlp.gate.bias" => "exp_probs_b.bias",
            _ => throw new NotSupportedException($"Unknown Inkling 2 layer weight '{name}'."),
        };
    }
}
