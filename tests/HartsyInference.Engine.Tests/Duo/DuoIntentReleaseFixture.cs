using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>A tiny Duo Intent release (the B4 Qwen3-VL fixture's layers with a 151,700-row embedding and head, a Duo-shaped adapter, a gap-free
/// byte-level tokenizer and a protocol manifest whose hashes match), written to a folder.</summary>
internal static class DuoIntentReleaseFixture
{
    private const int Vocab = 151_681, BaseVocab = 151_700, Rank = 2;

    private static readonly Dictionary<string, int> Specials = new()
    {
        ["<|endoftext|>"] = 151643, ["<|im_start|>"] = 151644, ["<|im_end|>"] = 151645, ["<|vision_start|>"] = 151652,
        ["<|vision_end|>"] = 151653, ["<|image_pad|>"] = 151655, ["<|video_pad|>"] = 151656, ["<wait>"] = 151676, ["<blank>"] = 151677,
        ["<chunk_708>"] = 151679, ["<speak>"] = 151680,
    };

    /// <summary>Writes <c>intent/</c> and <c>intent_adapter/</c> under <paramref name="root"/>.</summary>
    public static (string Base, string Adapter, int Hidden, int Layers) Write(string root)
    {
        List<Tensor> owned = [];
        Tensor RandomTensor(Random random, int rows, int cols, float scale)
        {
            Tensor t = new(new TensorShape(rows, cols), DType.F32);
            Span<float> span = t.AsSpan<float>();
            for (int i = 0; i < span.Length; i++)
            {
                span[i] = (float)(random.NextDouble() * 2 - 1) * scale;
            }
            owned.Add(t);
            return t;
        }
        try
        {
        string fixture = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl");
        string baseDir = Path.Combine(root, "intent"), adapterDir = Path.Combine(root, "intent_adapter");
        Directory.CreateDirectory(baseDir);
        Directory.CreateDirectory(adapterDir);
        JsonObject config = JsonNode.Parse(File.ReadAllText(Path.Combine(fixture, "config.json")))!.AsObject();
        config["text_config"]!["vocab_size"] = BaseVocab;
        config["image_token_id"] = Specials["<|image_pad|>"];
        config["video_token_id"] = Specials["<|video_pad|>"];
        config["vision_start_token_id"] = Specials["<|vision_start|>"];
        config["vision_end_token_id"] = Specials["<|vision_end|>"];
        File.WriteAllText(Path.Combine(baseDir, "config.json"), config.ToJsonString());
        foreach (string name in new[] { "preprocessor_config.json", "video_preprocessor_config.json" })
        {
            File.Copy(Path.Combine(fixture, name), Path.Combine(baseDir, name));
        }
        int hidden = config["text_config"]!["hidden_size"]!.GetValue<int>();
        int layers = config["text_config"]!["num_hidden_layers"]!.GetValue<int>();
        Random random = new(2026);
        using (SafeTensorsLoader loader = new())
        {
            loader.Load(Path.Combine(fixture, "model.safetensors"));
            Dictionary<string, Tensor> weights = loader.GetAllTensors();
            weights["model.language_model.embed_tokens.weight"] = RandomTensor(random, BaseVocab, hidden, 0.5f);
            weights["lm_head.weight"] = RandomTensor(random, BaseVocab, hidden, 0.5f);
            SafeTensorsWriter.Save(Path.Combine(baseDir, "model.safetensors"), weights);

            Dictionary<string, Tensor> adapter = new()
            {
                ["base_model.model.model.language_model.embed_tokens.token_adapter.trainable_tokens_delta"] = RandomTensor(random, 4, hidden, 0.5f),
                ["base_model.model.lm_head.lora_A.weight"] = RandomTensor(random, Rank, hidden, 0.3f),
                ["base_model.model.lm_head.lora_B.weight"] = RandomTensor(random, Vocab, Rank, 0.3f),
            };
            for (int layer = 0; layer < layers; layer++)
            {
                foreach (string p in new[] { "q", "k", "v", "o" })
                {
                    Tensor w = weights[$"model.language_model.layers.{layer}.self_attn.{p}_proj.weight"];
                    string key = $"base_model.model.model.language_model.layers.{layer}.self_attn.{p}_proj";
                    adapter[key + ".lora_A.weight"] = RandomTensor(random, Rank, (int)w.Shape[1], 0.3f);
                    adapter[key + ".lora_B.weight"] = RandomTensor(random, (int)w.Shape[0], Rank, 0.3f);
                }
            }
            SafeTensorsWriter.Save(Path.Combine(adapterDir, "adapter_model.safetensors"), adapter);
        }
        File.WriteAllText(Path.Combine(adapterDir, "adapter_config.json"), $$"""
            {"peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none", "r": {{Rank}}, "lora_alpha": 4,
             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"], "trainable_token_indices": [151676, 151677, 151679, 151680]}
            """);
        WriteTokenizer(Path.Combine(adapterDir, "tokenizer.json"));
        File.WriteAllText(Path.Combine(adapterDir, "chat_template.jinja"), "{# ChatML #}");
        string Sha(string file) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Path.Combine(adapterDir, file)))).ToLowerInvariant();
        File.WriteAllText(Path.Combine(adapterDir, "protocol_manifest.json"), $$$"""
            {"schema": "duplex_qwenvl_checkpoint_v1", "h50_layer": 4, "tokenizer_json_sha256": "{{{Sha("tokenizer.json")}}}",
             "chat_template_sha256": "{{{Sha("chat_template.jinja")}}}", "chunk_tokens": {"708": {"id": 151679, "text": "<chunk_708>"} },
             "special_tokens": {"wait": {"id": 151676, "text": "<wait>"}, "blank": {"id": 151677, "text": "<blank>"},
                                "speak": {"id": 151680, "text": "<speak>"}, "emotions": {} },
             "trainable_token_ids": [151676, 151677, 151679, 151680],
             "training_options": {"explicit_speak_token": true, "speak_token": {"id": 151680, "text": "<speak>"} } }
            """);
        return (baseDir, adapterDir, hidden, layers);
        }
        finally
        {
            foreach (Tensor t in owned)
            {
                t.Dispose();
            }
        }
    }

    /// <summary>A gap-free byte-level BPE with one merge: the 256 byte symbols, "hi", filler entries up to 151,643, then the added tokens.</summary>
    private static void WriteTokenizer(string path)
    {
        JsonObject vocab = [];
        for (int b = 0; b < 256; b++)
        {
            vocab[ByteLevelCodec.EncodeBytes([(byte)b])] = b;
        }
        vocab["hi"] = 256;   // one merge: the BPE core needs at least one
        for (int id = 257; id < 151_643; id++)
        {
            vocab[$"filler{id}"] = id;
        }
        JsonArray added = [];
        Dictionary<int, string> byId = Specials.ToDictionary(kv => kv.Value, kv => kv.Key);
        for (int id = 151_643; id < Vocab; id++)
        {
            added.Add(new JsonObject
            {
                ["id"] = id, ["content"] = byId.TryGetValue(id, out string? s) ? s : $"<|extra_{id}|>", ["special"] = true,
                ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false,
            });
        }
        JsonObject root = new()
        {
            ["version"] = "1.0", ["added_tokens"] = added, ["normalizer"] = null,
            ["pre_tokenizer"] = new JsonObject
            {
                ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["trim_offsets"] = false, ["use_regex"] = true,
            },
            ["decoder"] = new JsonObject { ["type"] = "ByteLevel" },
            ["model"] = new JsonObject { ["type"] = "BPE", ["vocab"] = vocab, ["merges"] = new JsonArray(new JsonArray("h", "i")) },
        };
        File.WriteAllText(path, root.ToJsonString(new JsonSerializerOptions { WriteIndented = false }));
        using FileStream stream = File.OpenRead(path);
        ILlmTokenizer check = HfTokenizerJson.LoadByteLevelBpe(stream);
        Assert.Equal([Specials["<wait>"]], check.Encode("<wait>", addSpecial: true));
    }
}
