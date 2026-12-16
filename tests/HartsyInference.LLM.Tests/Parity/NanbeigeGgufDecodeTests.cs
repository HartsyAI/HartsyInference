using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>The engine's decode of a Nanbeige4.3-3B GGUF against the safetensors checkpoint it was converted from, as a relative RMS error per tensor type. NANBEIGE_MODEL is the first safetensors shard,
/// NANBEIGE_GGUF the file. Measured 2026-12-16 on the official Q4_K_M: the embedding and head (Q6_K) differ by 1.8 %; after the folded norms are accounted for, the query and key matrices differ by 8.4 to
/// 8.9 % (Q4_K), 4.4 to 4.8 % (Q5_K), 2.4 % (Q6_K) and 1.2 % (Q8_0), the gate matrix by 8.4 % (Q4_K): plain block quantization, smooth by type. The file is not a plain rounding of the checkpoint: its
/// converter folds a per-channel scale from the matrices that follow a norm into that norm's weight (the norm vectors differ from the checkpoint's by up to 3x), and trades a scale between value and
/// output projections and between up and down projections, so only those effective matrices (and the end-to-end logits, <see cref="NanbeigeParityTests"/>) are comparable with the checkpoint.</summary>
public sealed class NanbeigeGgufDecodeTests
{
    private readonly ITestOutputHelper _output;

    public NanbeigeGgufDecodeTests(ITestOutputHelper output) => _output = output;

    /// <summary>llama.cpp's <c>permute</c>: rows (head, half, i) become (head, i, half).</summary>
    private static float[] PermuteRows(ReadOnlySpan<float> w, int rows, int cols, int heads)
    {
        int headDim = rows / heads;
        float[] result = new float[w.Length];
        for (int h = 0; h < heads; h++)
        {
            for (int half = 0; half < 2; half++)
            {
                for (int i = 0; i < headDim / 2; i++)
                {
                    int from = h * headDim + half * (headDim / 2) + i;
                    int to = h * headDim + i * 2 + half;
                    w.Slice(from * cols, cols).CopyTo(result.AsSpan(to * cols, cols));
                }
            }
        }
        return result;
    }

    private static void ScaleColumns(float[] w, float[] scale)
    {
        int cols = scale.Length;
        for (int i = 0; i < w.Length; i++) w[i] *= scale[i % cols];
    }

    private sealed class Pair : IDisposable
    {
        private readonly List<SafeTensorsLoader> _shards = [];
        private readonly Dictionary<string, SafeTensorsLoader> _owner = new(StringComparer.Ordinal);

        public Pair(string shard, string gguf)
        {
            foreach (string path in Directory.GetFiles(Path.GetDirectoryName(shard)!, "model-*.safetensors").Order(StringComparer.Ordinal))
            {
                SafeTensorsLoader s = new();
                s.Load(path);
                _shards.Add(s);
                foreach (string name in s.Descriptors.Keys) _owner[name] = s;
            }
            Gguf.Load(gguf);
        }

        public GgufLoader Gguf { get; } = new();

        public float[] Checkpoint(string name)
        {
            using Tensor t = ProjectionOps.EnsureF32(_owner[name].GetTensor(name));
            return t.AsReadOnlySpan<float>().ToArray();
        }

        public (float[] Data, DType Type) File(string name)
        {
            using Tensor packed = Gguf.GetTensor(name);
            using Tensor t = ProjectionOps.EnsureF32(packed);
            return (t.AsReadOnlySpan<float>().ToArray(), packed.DType);
        }

        public void Dispose()
        {
            Gguf.Dispose();
            foreach (SafeTensorsLoader s in _shards) s.Dispose();
        }
    }

    private static double RelativeRms(ReadOnlySpan<float> got, ReadOnlySpan<float> want)
    {
        double err = 0, norm = 0;
        for (int i = 0; i < got.Length; i++)
        {
            double e = (double)got[i] - want[i];
            err += e * e;
            norm += (double)want[i] * want[i];
        }
        return Math.Sqrt(err / norm);
    }

    [RealWeightsFact("NANBEIGE_MODEL", "NANBEIGE_GGUF")]
    [Trait("Category", "Integration")]
    public void TheEmbeddingAndTheHead_AreAsCloseToTheCheckpointAsTheirQuantizationAllows()
    {
        using Pair pair = new(Environment.GetEnvironmentVariable("NANBEIGE_MODEL")!, Environment.GetEnvironmentVariable("NANBEIGE_GGUF")!);
        foreach ((string hf, string gg) in new[] { ("model.embed_tokens.weight", "token_embd.weight"), ("lm_head.weight", "output.weight") })
        {
            (float[] got, DType type) = pair.File(gg);
            double rel = RelativeRms(got, pair.Checkpoint(hf));
            _output.WriteLine($"{hf} {type}: relative RMS {rel:P2}");
            Assert.True(rel < 0.05, $"{hf} decodes to {rel:P1} relative RMS from the checkpoint; {type} rounding stays near 2 %, so the mapping or the decoder is at fault");
        }
    }

    [RealWeightsFact("NANBEIGE_MODEL", "NANBEIGE_GGUF")]
    [Trait("Category", "Integration")]
    public void TheQueryKeyAndGateMatrices_AreAsCloseToTheCheckpointAsTheirQuantizationAllows()
    {
        using Pair pair = new(Environment.GetEnvironmentVariable("NANBEIGE_MODEL")!, Environment.GetEnvironmentVariable("NANBEIGE_GGUF")!);
        int layers = (int)pair.Gguf.Metadata.GetInteger("nanbeige.block_count");
        int heads = (int)pair.Gguf.Metadata.GetInteger("nanbeige.attention.head_count");
        int kvHeads = (int)pair.Gguf.Metadata.GetInteger("nanbeige.attention.head_count_kv");
        Dictionary<string, (double Err, double Ref, int Count, double Worst)> byKind = [];
        for (int l = 0; l < layers; l++)
        {
            float[] inHf = pair.Checkpoint($"model.layers.{l}.input_layernorm.weight"), inGg = pair.File($"blk.{l}.attn_norm.weight").Data;
            float[] postHf = pair.Checkpoint($"model.layers.{l}.post_attention_layernorm.weight"), postGg = pair.File($"blk.{l}.ffn_norm.weight").Data;
            foreach ((string hf, string gg, float[] nh, float[] ng) in new[]
            {
                ("self_attn.q_proj", "attn_q", inHf, inGg), ("self_attn.k_proj", "attn_k", inHf, inGg), ("mlp.gate_proj", "ffn_gate", postHf, postGg),
            })
            {
                // The matrix after a norm is compared with that norm's weight folded in: the file moves a per-channel scale between the two.
                float[] want = pair.Checkpoint($"model.layers.{l}.{hf}.weight");
                (float[] got, DType type) = pair.File($"blk.{l}.{gg}.weight");
                ScaleColumns(want, nh);
                ScaleColumns(got, ng);
                int cols = nh.Length, rows = want.Length / cols;
                float[] expected = hf.StartsWith("self_attn.q", StringComparison.Ordinal) ? PermuteRows(want, rows, cols, heads)
                    : hf.StartsWith("self_attn.k", StringComparison.Ordinal) ? PermuteRows(want, rows, cols, kvHeads) : want;
                double rel = RelativeRms(got, expected);
                string kind = $"{hf} {type}";
                byKind.TryGetValue(kind, out (double Err, double Ref, int Count, double Worst) acc);
                byKind[kind] = (acc.Err + rel * rel, acc.Ref + 1, acc.Count + 1, Math.Max(acc.Worst, rel));
            }
        }
        foreach (KeyValuePair<string, (double Err, double Ref, int Count, double Worst)> kv in byKind.OrderBy(static k => k.Key, StringComparer.Ordinal))
        {
            _output.WriteLine($"{kv.Key,-24} tensors {kv.Value.Count,3}: mean relative RMS {Math.Sqrt(kv.Value.Err / kv.Value.Ref):P2}, worst {kv.Value.Worst:P2}");
            Assert.True(kv.Value.Worst < 0.15, $"{kv.Key}: worst tensor {kv.Value.Worst:P1} relative RMS; block quantization stays below 10 %");
        }
    }
}
