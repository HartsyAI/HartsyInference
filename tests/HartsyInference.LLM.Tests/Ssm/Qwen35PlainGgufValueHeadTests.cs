using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using static HartsyInference.LLM.Tests.Ssm.SenseNovaLoopGgufTests;
using static HartsyInference.LLM.Tests.Ssm.SenseNovaLoopReference;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>A plain <c>qwen35</c> GGUF with more value heads than key heads. llama.cpp's converter (<c>conversion/qwen.py</c>,
/// <c>_LinearAttentionVReorderBase</c>) writes the value heads of every linear-attention layer in tiled order; the engine reads them
/// grouped, so the loader must move them. The tiny file here is written by an independent re-statement of that converter, and must load into the
/// same model as the Hugging Face route.</summary>
public sealed unsafe class Qwen35PlainGgufValueHeadTests
{
    private const string PlainConfig = """
        { "text_config": {
            "hidden_size": 32, "num_hidden_layers": 4, "vocab_size": 40, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "layer_types": ["linear_attention", "linear_attention", "full_attention", "full_attention"],
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 64, "tie_word_embeddings": true,
            "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0], "mrope_interleaved": true } } }
        """;

    private static readonly int[] Ids = [3, 17, 5, 29, 8, 1, 22];

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TinyPlainGguf_LoadsIntoTheSameModelAsTheHuggingFaceRoute(bool fused)
    {
        (Dictionary<string, float[]> raw, Dictionary<string, Tensor> hf) = SenseNovaLoopTests.TinyWeights(11, 2);
        foreach (string key in hf.Keys.Where(static k => k.Contains("mhc_")).ToList()) hf.Remove(key);
        string path = Path.Combine(Path.GetTempPath(), $"qwen35_plain_tiled_{Guid.NewGuid():N}.gguf");
        try
        {
            WritePlainTinyGguf(path, raw, fused);
            using CpuBackend backend = new();
            using Qwen35Model fromHf = Qwen35Model.FromHuggingFace(hf, Qwen35HfConfig.FromJson(PlainConfig), 32);
            float[] want = fromHf.ForwardHiddenStates(backend, Ids);

            using Qwen35Model fromGguf = Qwen35Model.Load(path);
            float[] got = fromGguf.ForwardHiddenStates(backend, Ids);

            double rel = RelativeRms(want, got);
            Assert.True(rel < 1e-5, $"plain qwen35 GGUF vs the Hugging Face route: hidden states relRMS {rel}");
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void TiedQ8EmbeddingUsesThePlannedRepresentationAndTheSameHostGather()
    {
        (Dictionary<string, float[]> raw, Dictionary<string, Tensor> hf) = SenseNovaLoopTests.TinyWeights(11, 2);
        string path = Path.Combine(Path.GetTempPath(), $"qwen35_packed_{Guid.NewGuid():N}.gguf");
        try
        {
            WritePlainTinyGguf(path, raw, fused: true, quantizedEmbedding: true);
            using CpuBackend backend = new();
            using Qwen35Model packed = Qwen35Model.Load(path, 32, false, new HashSet<DType> { DType.Q8_0 });
            using Qwen35Model expanded = Qwen35Model.Load(path, 32, true);
            using Qwen35Model partial = Qwen35Model.Load(path, 32, false, new HashSet<DType> { DType.Q4_K });
            Assert.Equal(DType.Q8_0, packed.HeadTable.DType);
            Assert.Equal(DType.F32, expanded.HeadTable.DType);
            Assert.Equal(DType.F32, partial.HeadTable.DType);
            float[] expected = expanded.ForwardHiddenStates(backend, Ids);
            Assert.Equal(expected, packed.ForwardHiddenStates(backend, Ids));
            Assert.Equal(expected, partial.ForwardHiddenStates(backend, Ids));
        }
        finally
        {
            foreach (Tensor tensor in hf.Values) tensor.Dispose();
            File.Delete(path);
        }
    }

    [Fact]
    public void QuantizedSsmOut_KeepsItsTypeWhenAskedAndTheBlocksDivideTheHeadWidth()
    {
        // 128-wide heads against Q8_0's 32-element blocks: a head is four whole blocks, so the columns move as bytes and the type stays.
        const int keyHeads = 2, repeat = 2, headCols = 128, rows = 6, cols = keyHeads * repeat * headCols;
        float[] grouped = SenseNovaLoopTests.Gaussian(new Random(21), rows * cols, 1f);
        using Tensor tiled = GgufQuantizer.Quantize(Matrix(TileColumns(grouped, rows, headCols, keyHeads, repeat), rows, cols), DType.Q8_0);
        using Tensor tiledValues = GgufDequantizer.Dequantize(tiled, DType.F32);
        float[] expected = TileColumns(tiledValues.AsReadOnlySpan<float>().ToArray(), rows, headCols, keyHeads, repeat, inverse: true);
        List<Tensor> owned = [];
        Tensor back = Qwen35Model.UntileColumns(tiled, keyHeads, repeat, headCols, owned, keepWholeBlocks: true);
        Assert.Equal(DType.Q8_0, back.DType);
        using Tensor widened = GgufDequantizer.Dequantize(back, DType.F32);
        Assert.Equal(expected, widened.AsReadOnlySpan<float>().ToArray());
        foreach (Tensor t in owned) t.Dispose();
    }

    /// <summary>Qwen3.5-4B (16 key heads, 32 value heads) from the official Hugging Face release against unsloth's Q8_0 GGUF of it, both on the CPU
    /// and in F32 compute. Set <c>HARTSY_QWEN35_4B_GGUF</c> to the GGUF file and <c>HARTSY_QWEN35_4B_CONFIG</c> to the release folder's config.json.</summary>
    [HartsyInference.Tests.RealWeightsFact("HARTSY_QWEN35_4B_GGUF", "HARTSY_QWEN35_4B_CONFIG")]
    [Trait("Category", "Integration")]
    public void Real_Qwen35_4B_Q8Gguf_MatchesTheHuggingFaceRelease()
    {
        string gguf = Environment.GetEnvironmentVariable("HARTSY_QWEN35_4B_GGUF")!;
        string dir = Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_QWEN35_4B_CONFIG"))!;
        int[] ids = [248045, 846, 198, 3710, 369, 279, 6864, 315, 9625, 30];
        using CpuBackend backend = new();
        float[] viaGguf;
        using (Qwen35Model model = Qwen35Model.Load(gguf, 64, dequantizeToF32: true))
            viaGguf = model.ForwardLastLogits(backend, ids);

        List<SafeTensorsLoader> loaders = [];
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        try
        {
            foreach (string shard in Directory.GetFiles(dir, "*.safetensors").Order())
            {
                SafeTensorsLoader loader = new();
                loaders.Add(loader);
                loader.Load(shard);
                foreach (KeyValuePair<string, Tensor> entry in loader.GetAllTensors()) weights[entry.Key] = entry.Value;
            }
            Qwen35HfConfig config = Qwen35HfConfig.FromJson(File.ReadAllText(Path.Combine(dir, "config.json")));
            using Qwen35Model model = Qwen35Model.FromHuggingFace(weights, config, 64, Qwen35HfConfig.LanguageModelPrefix(weights));
            float[] viaHf = model.ForwardLastLogits(backend, ids);

            double rel = RelativeRms(viaHf, viaGguf);
            int top = Array.IndexOf(viaHf, viaHf.Max());
            int topGguf = Array.IndexOf(viaGguf, viaGguf.Max());
            double meanHf = viaHf.Average(), meanGguf = viaGguf.Average(), cov = 0, varHf = 0, varGguf = 0, maxDiff = 0;
            for (int i = 0; i < viaHf.Length; i++)
            {
                cov += (viaHf[i] - meanHf) * (viaGguf[i] - meanGguf);
                varHf += (viaHf[i] - meanHf) * (viaHf[i] - meanHf);
                varGguf += (viaGguf[i] - meanGguf) * (viaGguf[i] - meanGguf);
                maxDiff = Math.Max(maxDiff, Math.Abs(viaHf[i] - (double)viaGguf[i]));
            }
            Console.WriteLine($"Real_Qwen35_4B: logits relRMS {rel:E3}, correlation {cov / Math.Sqrt(varHf * varGguf):F6}, max |difference| {maxDiff:F4}, "
                + $"top-1 HF {top} GGUF {topGguf}, max logit HF {viaHf.Max():F3}");
            Assert.Equal(top, topGguf);
            Assert.True(rel < 0.08, $"Q8_0 GGUF vs the BF16 release: logits relRMS {rel}");
        }
        finally
        {
            foreach (SafeTensorsLoader loader in loaders) loader.Dispose();
        }
    }

    /// <summary>The same two files, tensor by tensor and without the noise of a forward pass: after the untile, every reordered tensor of four layers
    /// must equal the Hugging Face tensor at Q8_0 rounding, where the tiled bytes the file holds differ from it by order of one.</summary>
    [HartsyInference.Tests.RealWeightsFact("HARTSY_QWEN35_4B_GGUF", "HARTSY_QWEN35_4B_CONFIG")]
    [Trait("Category", "Integration")]
    public void Real_Qwen35_4B_Q8Gguf_UntiledTensorsEqualTheHuggingFaceTensors()
    {
        string gguf = Environment.GetEnvironmentVariable("HARTSY_QWEN35_4B_GGUF")!;
        string dir = Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_QWEN35_4B_CONFIG"))!;
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(gguf);
        Dictionary<string, Tensor> w = GgufModelLoader.RelabelRank2ToPyTorchOrder(handle.Weights);
        foreach (string key in w.Keys.Where(static k => k.Contains("ssm_conv1d", StringComparison.Ordinal)).ToList()) w[key] = handle.Weights[key];
        // The file's own order, kept as the control; separate views, because the untile disposes the views it replaces.
        Dictionary<string, Tensor> tiled = GgufModelLoader.RelabelRank2ToPyTorchOrder(handle.Weights);
        foreach (string key in tiled.Keys.Where(static k => k.Contains("ssm_conv1d", StringComparison.Ordinal)).ToList()) tiled[key] = handle.Weights[key];
        List<Tensor> owned = [];
        List<SafeTensorsLoader> loaders = [];
        try
        {
            Dictionary<string, Tensor> hf = new(StringComparer.Ordinal);
            foreach (string shard in Directory.GetFiles(dir, "*.safetensors").Order())
            {
                SafeTensorsLoader loader = new();
                loaders.Add(loader);
                loader.Load(shard);
                foreach (KeyValuePair<string, Tensor> entry in loader.GetAllTensors()) hf[entry.Key] = entry.Value;
            }
            string prefix = Qwen35HfConfig.LanguageModelPrefix(hf);
            Qwen35Model.PreparePlainLinearAttention(w, handle.Weights, 32, 16, 32, 128, 128, 4, owned);

            foreach (int layer in new[] { 0, 1, 2, 4 })
            {
                string g = $"blk.{layer}", h = $"{prefix}.layers.{layer}.linear_attn";
                CheckAgainst(w, tiled, $"{g}.attn_qkv.weight", Flat(hf[$"{h}.in_proj_qkv.weight"]), 0.02);
                CheckAgainst(w, tiled, $"{g}.attn_gate.weight", Flat(hf[$"{h}.in_proj_z.weight"]), 0.02);
                CheckAgainst(w, tiled, $"{g}.ssm_beta.weight", Flat(hf[$"{h}.in_proj_b.weight"]), 0.02);
                CheckAgainst(w, tiled, $"{g}.ssm_alpha.weight", Flat(hf[$"{h}.in_proj_a.weight"]), 0.02);
                CheckAgainst(w, tiled, $"{g}.ssm_out.weight", Flat(hf[$"{h}.out_proj.weight"]), 0.02);
                CheckAgainst(w, tiled, $"{g}.ssm_conv1d.weight", Flat(hf[$"{h}.conv1d.weight"]), 1e-5);
                CheckAgainst(w, tiled, $"{g}.ssm_dt.bias", Flat(hf[$"{h}.dt_bias"]), 1e-5);
                float[] aLog = Flat(hf[$"{h}.A_log"]);
                CheckAgainst(w, tiled, $"{g}.ssm_a", aLog.Select(static v => -MathF.Exp(v)).ToArray(), 1e-5);
                Assert.Equal(DType.F16, w[$"{g}.ssm_out.weight"].DType);   // widened: the default, as on every route before this one
            }
        }
        finally
        {
            foreach (SafeTensorsLoader loader in loaders) loader.Dispose();
            foreach (Tensor t in owned) t.Dispose();
        }
    }

    private static float[] Flat(Tensor t)
    {
        using Tensor f32 = t.CastTo(DType.F32);
        return f32.AsReadOnlySpan<float>().ToArray();
    }

    private static float[] Flat(Dictionary<string, Tensor> w, string key)
    {
        Tensor t = w[key];
        if (!t.DType.IsQuantized) return t.DType == DType.F32 ? t.AsReadOnlySpan<float>().ToArray() : Flat(t);
        using Tensor f32 = GgufDequantizer.Dequantize(t, DType.F32);
        return f32.AsReadOnlySpan<float>().ToArray();
    }

    private static void CheckAgainst(Dictionary<string, Tensor> untiled, Dictionary<string, Tensor> tiled, string key, float[] want, double bound)
    {
        double after = RelativeRms(want, Flat(untiled, key));
        double before = RelativeRms(want, Flat(tiled, key));
        Console.WriteLine($"{key}: relRMS to the Hugging Face tensor, as the file stores it {before:E3}, after the untile {after:E3}");
        Assert.True(after < bound, $"{key}: relative error {after:E3} after the untile (bound {bound})");
        Assert.True(before > 10 * bound, $"{key}: the file's own order should differ from the release ({before:E3}); is this model tiled at all?");
    }

    private static double RelativeRms(float[] want, float[] got)
    {
        double num = 0, den = 0;
        for (int i = 0; i < want.Length; i++)
        {
            num += (want[i] - (double)got[i]) * (want[i] - (double)got[i]);
            den += (double)want[i] * want[i];
        }
        return Math.Sqrt(num / den);
    }

    /// <summary>Writes the tiny checkpoint as llama.cpp's converter lays out a plain Qwen3.5 file: separate or fused qkv, gate, beta and alpha projections, the
    /// value heads of every linear-attention layer tiled, <c>A_log</c> as <c>-exp</c>, one added to every norm weight but the linear-attention norm.</summary>
    private static void WritePlainTinyGguf(string path, Dictionary<string, float[]> hf, bool fused, bool quantizedEmbedding = false)
    {
        const string root = "model.language_model";
        const string arch = "qwen35";
        int layers = Linear.Length, keyWidth = KeyHeads * KeyDim, repeat = ValueHeads / KeyHeads;
        List<Tensor> keep = [];
        using GgufWriter writer = new(path);
        writer.SetMetadata("general.architecture", arch);
        writer.SetMetadata($"{arch}.block_count", (uint)layers);
        writer.SetMetadata($"{arch}.context_length", 64u);
        writer.SetMetadata($"{arch}.embedding_length", (uint)Hidden);
        writer.SetMetadata($"{arch}.feed_forward_length", (uint)Ffn);
        writer.SetMetadata($"{arch}.attention.head_count", (uint)Heads);
        writer.SetMetadata($"{arch}.attention.head_count_kv", (uint)KvHeads);
        writer.SetMetadata($"{arch}.attention.key_length", (uint)HeadDim);
        writer.SetMetadata($"{arch}.attention.value_length", (uint)HeadDim);
        writer.SetMetadata($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        writer.SetMetadata($"{arch}.attention.recurrent_layers", Linear);
        writer.SetMetadata($"{arch}.full_attention_interval", 4u);
        writer.SetMetadata($"{arch}.rope.dimension_count", (uint)RotaryDim);
        writer.SetMetadata($"{arch}.rope.dimension_sections", new[] { 1, 1, 0, 0 });
        writer.SetMetadata($"{arch}.rope.freq_base", (float)RopeTheta);
        writer.SetMetadata($"{arch}.ssm.conv_kernel", (uint)ConvKernel);
        writer.SetMetadata($"{arch}.ssm.state_size", (uint)KeyDim);
        writer.SetMetadata($"{arch}.ssm.group_count", (uint)KeyHeads);
        writer.SetMetadata($"{arch}.ssm.time_step_rank", (uint)ValueHeads);
        writer.SetMetadata($"{arch}.ssm.inner_size", (uint)(ValueHeads * ValueDim));

        void Add(string name, float[] data, int rows, int cols)
        {
            Tensor t = cols > 0 ? Matrix(data, rows, cols) : Vector(data);
            keep.Add(t);
            if (quantizedEmbedding && name == "token_embd.weight")
            {
                t = GgufQuantizer.Quantize(t, DType.Q8_0);
                keep.Add(t);
            }
            writer.AddTensor(name, t);
        }
        float[] OnePlus(float[] w) => w.Select(v => v + 1f).ToArray();

        Add("token_embd.weight", hf[$"{root}.embed_tokens.weight"], Vocab, Hidden);
        Add("output_norm.weight", OnePlus(hf[$"{root}.norm.weight"]), 0, 0);
        for (int l = 0; l < layers; l++)
        {
            string src = $"{root}.layers.{l}", dst = $"blk.{l}";
            Add($"{dst}.attn_norm.weight", OnePlus(hf[$"{src}.input_layernorm.weight"]), 0, 0);
            Add($"{dst}.post_attention_norm.weight", OnePlus(hf[$"{src}.post_attention_layernorm.weight"]), 0, 0);
            Add($"{dst}.ffn_gate.weight", hf[$"{src}.mlp.gate_proj.weight"], Ffn, Hidden);
            Add($"{dst}.ffn_up.weight", hf[$"{src}.mlp.up_proj.weight"], Ffn, Hidden);
            Add($"{dst}.ffn_down.weight", hf[$"{src}.mlp.down_proj.weight"], Hidden, Ffn);
            if (Linear[l])
            {
                int convDim = 2 * keyWidth + ValueHeads * ValueDim;
                float[] qkv = TileRows(hf[$"{src}.linear_attn.in_proj_qkv.weight"], Hidden, 2 * keyWidth, ValueDim, KeyHeads, repeat);
                float[] z = TileRows(hf[$"{src}.linear_attn.in_proj_z.weight"], Hidden, 0, ValueDim, KeyHeads, repeat);
                float[] b = TileRows(hf[$"{src}.linear_attn.in_proj_b.weight"], Hidden, 0, 1, KeyHeads, repeat);
                float[] a = TileRows(hf[$"{src}.linear_attn.in_proj_a.weight"], Hidden, 0, 1, KeyHeads, repeat);
                if (fused)
                {
                    // llama.cpp since 2026-11-12 (3ba1ce0e2) fuses the projections: qkv rows then z rows, beta rows then alpha rows.
                    Add($"{dst}.attn_qkv_gate.weight", qkv.Concat(z).ToArray(), convDim + ValueHeads * ValueDim, Hidden);
                    Add($"{dst}.ssm_beta_alpha.weight", b.Concat(a).ToArray(), 2 * ValueHeads, Hidden);
                }
                else
                {
                    Add($"{dst}.attn_qkv.weight", qkv, convDim, Hidden);
                    Add($"{dst}.attn_gate.weight", z, ValueHeads * ValueDim, Hidden);
                    Add($"{dst}.ssm_beta.weight", b, ValueHeads, Hidden);
                    Add($"{dst}.ssm_alpha.weight", a, ValueHeads, Hidden);
                }
                Add($"{dst}.ssm_conv1d.weight", TileRows(hf[$"{src}.linear_attn.conv1d.weight"], ConvKernel, 2 * keyWidth, ValueDim, KeyHeads, repeat), convDim, ConvKernel);
                float[] aLog = hf[$"{src}.linear_attn.A_log"].Select(v => -(float)Math.Exp(v)).ToArray();
                Add($"{dst}.ssm_a", TileRows(aLog, 1, 0, 1, KeyHeads, repeat), 0, 0);
                Add($"{dst}.ssm_dt.bias", TileRows(hf[$"{src}.linear_attn.dt_bias"], 1, 0, 1, KeyHeads, repeat), 0, 0);
                Add($"{dst}.ssm_norm.weight", hf[$"{src}.linear_attn.norm.weight"], 0, 0);
                Add($"{dst}.ssm_out.weight", TileColumns(hf[$"{src}.linear_attn.out_proj.weight"], Hidden, ValueDim, KeyHeads, repeat), Hidden, ValueHeads * ValueDim);
            }
            else
            {
                Add($"{dst}.attn_q.weight", hf[$"{src}.self_attn.q_proj.weight"], Heads * HeadDim * 2, Hidden);
                Add($"{dst}.attn_k.weight", hf[$"{src}.self_attn.k_proj.weight"], KvHeads * HeadDim, Hidden);
                Add($"{dst}.attn_v.weight", hf[$"{src}.self_attn.v_proj.weight"], KvHeads * HeadDim, Hidden);
                Add($"{dst}.attn_output.weight", hf[$"{src}.self_attn.o_proj.weight"], Hidden, Heads * HeadDim);
                Add($"{dst}.attn_q_norm.weight", OnePlus(hf[$"{src}.self_attn.q_norm.weight"]), 0, 0);
                Add($"{dst}.attn_k_norm.weight", OnePlus(hf[$"{src}.self_attn.k_norm.weight"]), 0, 0);
            }
        }
        writer.Flush();
        foreach (Tensor t in keep) t.Dispose();
    }
}
