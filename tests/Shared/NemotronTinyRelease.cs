using System.Text.Json.Nodes;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Tests;

/// <summary>A tiny random Nemotron Decision release folder (one 16-wide layer, a byte-level tokenizer of 256 symbols plus six control tokens), linked into the LLM and API test projects.</summary>
public static class NemotronTinyRelease
{
    public const int Hidden = 16;
    public const int Vocab = 263;
    public const int ImStart = 256, ImEnd = 257, Think = 258, ThinkClose = 259, Readout = 260, StateEnd = 261;

    /// <summary>Reads longer than this many tokens are refused (original_max_position_embeddings of the tiny config).</summary>
    public const int Unscaled = 1000;

    private static string[] ByteSymbols()
    {
        // GPT-2's byte-to-unicode table: printable bytes stand for themselves, the rest are shifted to 256 and up.
        List<int> printable = [.. Enumerable.Range('!', '~' - '!' + 1), .. Enumerable.Range(0xA1, 0xAC - 0xA1 + 1), .. Enumerable.Range(0xAE, 0xFF - 0xAE + 1)];
        string[] symbols = new string[256];
        int shifted = 0;
        for (int b = 0; b < 256; b++) symbols[b] = char.ConvertFromUtf32(printable.Contains(b) ? b : 256 + shifted++);
        return symbols;
    }

    private static string TokenizerJson()
    {
        JsonObject vocab = [];
        string[] symbols = ByteSymbols();
        for (int b = 0; b < 256; b++) vocab[symbols[b]] = b;
        // The reader wants at least one merge; two symbols no label or request here puts side by side keep the vocabulary at bytes plus controls.
        vocab[symbols['~'] + symbols['`']] = 262;
        (string Literal, int Id)[] specials = [("<|im_start|>", ImStart), ("<|im_end|>", ImEnd), ("<think>", Think), ("</think>", ThinkClose), ("<SPECIAL_100>", Readout), ("<SPECIAL_101>", StateEnd)];
        JsonArray added = [];
        foreach ((string literal, int id) in specials) added.Add(new JsonObject { ["id"] = id, ["content"] = literal, ["special"] = true });
        return new JsonObject { ["added_tokens"] = added, ["model"] = new JsonObject { ["type"] = "BPE", ["vocab"] = vocab, ["merges"] = new JsonArray(symbols['~'] + " " + symbols['`']) } }.ToJsonString();
    }

    private static string ConfigJson() => $$"""
        {"architectures":["NemotronForDecision"],"model_type":"ministral3","is_causal":false,"sliding_window":null,"hidden_size":{{Hidden}},"num_hidden_layers":1,
         "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"intermediate_size":32,"vocab_size":{{Vocab}},"max_position_embeddings":4096,"rms_norm_eps":1e-5,
         "attention_bias":false,"tie_word_embeddings":false,"state_end_token_id":{{StateEnd}},
         "rope_parameters":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":{{Unscaled}},"rope_theta":10000.0,"beta_fast":32.0,"beta_slow":1.0,"mscale":1.0,"mscale_all_dim":1.0} }
        """;

    public static string DecisionJson() => $$"""
        {"labels":{"choice":["A","B","C"],"score":["A","B","C"],"noul":["A","B"]},"temperature":{"choice":1.0,"score":1.0,"noul":1.0},"noul_options":["false","true"],
         "max_questions":8,"max_input_tokens":4000,"readout_token_id":{{Readout}},"state_end_token_id":{{StateEnd}},"decision_attention_layout":"state_sees_own_question"}
        """;

    private static Tensor Random(Random rng, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = (float)((rng.NextDouble() - 0.5) * 0.4);
        return t;
    }

    private static Tensor Ones(int n)
    {
        Tensor t = new(new TensorShape(n), DType.F32);
        t.AsSpan<float>().Fill(1f);
        return t;
    }

    /// <summary>Writes the release; <paramref name="head"/> replaces the random <c>lm_head</c> when given, and <paramref name="fp8Query"/> stores the first layer's query projection as per-tensor FP8
    /// (an E4M3 weight with its <c>weight_scale</c> and <c>input_scale</c>), the way the mixed release stores its FP8 projections.</summary>
    public static void Write(string directory, Tensor? head = null, bool fp8Query = false, bool bf16Norm = false)
    {
        File.WriteAllText(Path.Combine(directory, "config.json"), ConfigJson());
        File.WriteAllText(Path.Combine(directory, "decision.json"), DecisionJson());
        File.WriteAllText(Path.Combine(directory, "tokenizer.json"), TokenizerJson());
        Random rng = new(7);
        Dictionary<string, Tensor> w = new()
        {
            ["model.embed_tokens.weight"] = Random(rng, Vocab, Hidden),
            ["lm_head.weight"] = head ?? Random(rng, Vocab, Hidden),
            ["model.norm.weight"] = Ones(Hidden),
            ["model.layers.0.input_layernorm.weight"] = Ones(Hidden),
            ["model.layers.0.post_attention_layernorm.weight"] = Ones(Hidden),
            ["model.layers.0.self_attn.q_proj.weight"] = Random(rng, 16, Hidden),
            ["model.layers.0.self_attn.k_proj.weight"] = Random(rng, 8, Hidden),
            ["model.layers.0.self_attn.v_proj.weight"] = Random(rng, 8, Hidden),
            ["model.layers.0.self_attn.o_proj.weight"] = Random(rng, Hidden, 16),
            ["model.layers.0.mlp.gate_proj.weight"] = Random(rng, 32, Hidden),
            ["model.layers.0.mlp.up_proj.weight"] = Random(rng, 32, Hidden),
            ["model.layers.0.mlp.down_proj.weight"] = Random(rng, Hidden, 32),
        };
        if (fp8Query)
        {
            Tensor q = new(new TensorShape(16, Hidden), DType.F8E4M3);
            Span<byte> bytes = q.AsSpan<byte>();
            for (int i = 0; i < bytes.Length; i++) bytes[i] = (byte)(rng.Next(0, 0x7E) | (rng.Next(2) << 7));
            w["model.layers.0.self_attn.q_proj.weight"].Dispose();
            w["model.layers.0.self_attn.q_proj.weight"] = q;
            foreach (string suffix in new[] { "weight_scale", "input_scale" })
            {
                Tensor scale = new(new TensorShape(1), DType.F32);
                scale.AsSpan<float>()[0] = 0.02f;
                w[$"model.layers.0.self_attn.q_proj.{suffix}"] = scale;
            }
        }
        try
        {
            if (bf16Norm)
            {
                using Tensor norm = w["model.norm.weight"];
                w["model.norm.weight"] = norm.CastTo(DType.BF16);
            }
            SafeTensorsWriter.Save(Path.Combine(directory, "model.safetensors"), w);
        }
        finally
        {
            foreach (Tensor t in w.Values) t.Dispose();
        }
    }
}
