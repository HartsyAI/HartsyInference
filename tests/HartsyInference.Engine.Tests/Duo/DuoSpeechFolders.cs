using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>Recogniser folders for the selection tests: layouts whose files the resolver checks (empty weights, real configs' model types), and a
/// tiny random Whisper checkpoint that loads and decodes on the CPU.</summary>
internal static class DuoSpeechFolders
{
    /// <summary>A Whisper checkpoint's layout with empty weights and tokenizer files, under <paramref name="folder"/>.</summary>
    public static string Whisper(string folder)
    {
        Directory.CreateDirectory(folder);
        foreach (string name in (string[])["vocab.json", "merges.txt", "model.safetensors"])
        {
            File.WriteAllText(Path.Combine(folder, name), "");
        }
        File.WriteAllText(Path.Combine(folder, "config.json"), """{"model_type":"whisper"}""");
        return folder;
    }

    /// <summary>A Duo release's speech folder layout under <paramref name="speech"/>: <c>recognizer/</c> and <c>forced-aligner/</c> with the files
    /// the loader reads, the configs carrying the released model types and the weights empty.</summary>
    public static string Speech(string speech)
    {
        string recognizer = Path.Combine(speech, "recognizer"), aligner = Path.Combine(speech, "forced-aligner");
        Directory.CreateDirectory(recognizer);
        Directory.CreateDirectory(aligner);
        File.WriteAllText(Path.Combine(recognizer, "config.json"), """{"model_type":"qwen3_asr","thinker_config":{"model_type":"qwen3_asr"}}""");
        File.WriteAllText(Path.Combine(aligner, "config.json"),
            """{"model_type":"qwen3_asr","thinker_config":{"model_type":"qwen3_forced_aligner"}}""");
        foreach (string name in (string[])["tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors"])
        {
            File.WriteAllText(Path.Combine(recognizer, name), "");
        }
        foreach (string name in (string[])["tokenizer_config.json", "model-00001-of-00001.safetensors"])
        {
            File.WriteAllText(Path.Combine(aligner, name), "");
        }
        return speech;
    }

    /// <summary>A tiny random Whisper (two 8-wide layers each side, the multilingual vocabulary) written as a Hugging Face folder: a
    /// <c>config.json</c> with no release's geometry, so the loader reads it from the file, a byte-level <c>vocab.json</c> and empty merges, and
    /// no <c>generation_config.json</c>. It loads and decodes; what it hears is noise.</summary>
    public static string TinyWhisper(string folder)
    {
        const int Hidden = 8, Ffn = 16, Layers = 2, Mels = 80, Vocab = 51_865, AudioPositions = 1500, TextPositions = 448;
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "config.json"), JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["model_type"] = "whisper", ["vocab_size"] = Vocab, ["num_mel_bins"] = Mels, ["d_model"] = Hidden, ["encoder_layers"] = Layers,
            ["decoder_layers"] = Layers, ["encoder_attention_heads"] = 2, ["decoder_attention_heads"] = 2, ["encoder_ffn_dim"] = Ffn,
            ["decoder_ffn_dim"] = Ffn, ["max_source_positions"] = AudioPositions, ["max_target_positions"] = TextPositions, ["pad_token_id"] = 50_257,
            ["scale_embedding"] = false,
        }));
        Dictionary<string, int> vocab = [];
        for (int b = 0; b < 256; b++)
        {
            vocab[ByteToken(b)] = b;
        }
        vocab["<|endoftext|>"] = 50_257;
        File.WriteAllText(Path.Combine(folder, "vocab.json"), JsonSerializer.Serialize(vocab));
        File.WriteAllText(Path.Combine(folder, "merges.txt"), "#version: 0.2\n");

        Random random = new(2026);
        Dictionary<string, Tensor> weights = [];
        void Make(string name, params int[] dims)
        {
            Tensor t = new(new TensorShape(Array.ConvertAll(dims, d => (long)d)), DType.F32);
            Span<float> span = t.AsSpan<float>();
            for (int i = 0; i < span.Length; i++)
            {
                span[i] = (float)(random.NextDouble() - 0.5) * 0.4f;
            }
            weights[name] = t;
        }
        void Norm(string name)
        {
            Make(name + ".weight", Hidden);
            weights[name + ".weight"].AsSpan<float>().Fill(1f);
            Make(name + ".bias", Hidden);
            weights[name + ".bias"].AsSpan<float>().Clear();
        }
        void Attention(string name)
        {
            foreach (string proj in (string[])["q_proj", "k_proj", "v_proj", "out_proj"])
            {
                Make($"{name}.{proj}.weight", Hidden, Hidden);
                if (proj != "k_proj")
                {
                    Make($"{name}.{proj}.bias", Hidden);
                }
            }
        }
        void FeedForward(string layer)
        {
            Make($"{layer}.fc1.weight", Ffn, Hidden);
            Make($"{layer}.fc1.bias", Ffn);
            Make($"{layer}.fc2.weight", Hidden, Ffn);
            Make($"{layer}.fc2.bias", Hidden);
            Norm($"{layer}.final_layer_norm");
        }
        try
        {
            Make("model.encoder.conv1.weight", Hidden, Mels, 3);
            Make("model.encoder.conv1.bias", Hidden);
            Make("model.encoder.conv2.weight", Hidden, Hidden, 3);
            Make("model.encoder.conv2.bias", Hidden);
            Make("model.encoder.embed_positions.weight", AudioPositions, Hidden);
            Make("model.decoder.embed_tokens.weight", Vocab, Hidden);
            Make("model.decoder.embed_positions.weight", TextPositions, Hidden);
            for (int i = 0; i < Layers; i++)
            {
                string encoder = $"model.encoder.layers.{i}", decoder = $"model.decoder.layers.{i}";
                Norm($"{encoder}.self_attn_layer_norm");
                Attention($"{encoder}.self_attn");
                FeedForward(encoder);
                Norm($"{decoder}.self_attn_layer_norm");
                Attention($"{decoder}.self_attn");
                Norm($"{decoder}.encoder_attn_layer_norm");
                Attention($"{decoder}.encoder_attn");
                FeedForward(decoder);
            }
            Norm("model.encoder.layer_norm");
            Norm("model.decoder.layer_norm");
            SafeTensorsWriter.Save(Path.Combine(folder, "model.safetensors"), weights);
        }
        finally
        {
            foreach (Tensor t in weights.Values)
            {
                t.Dispose();
            }
        }
        return folder;
    }

    /// <summary>GPT-2's printable stand-in for byte <paramref name="b"/>.</summary>
    private static string ByteToken(int b)
    {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if (printable)
        {
            return ((char)b).ToString();
        }
        int shifted = 0;
        for (int i = 0; i < b; i++)
        {
            bool p = (i >= '!' && i <= '~') || (i >= 0xA1 && i <= 0xAC) || (i >= 0xAE && i <= 0xFF);
            if (!p)
            {
                shifted++;
            }
        }
        return ((char)(256 + shifted)).ToString();
    }
}
