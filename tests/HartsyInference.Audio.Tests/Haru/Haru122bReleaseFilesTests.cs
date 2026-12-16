using HartsyInference.Audio.Models.Haru;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Haru;

/// <summary>The pinned Haru-122B release as its small files describe it, with none of the weights. <c>HARU122B_HEADERS</c> names a folder holding the
/// release's <c>config.json</c>, <c>tokenizer.json</c>, <c>codec.safetensors</c> and <c>160e/</c> files (both GGUF parts and the audio file) at their real sizes:
/// each holds the real header and is zeros after it (a sparse file), so the loaders see the release's metadata, tensor names, shapes and types and
/// map the same offsets, while no weight byte is real. Opt-in; <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> makes a missing folder a failure. Nothing here says
/// the model speaks: it says the files the engine asks for are there, in the types and shapes it expects.</summary>
public sealed class Haru122bReleaseFilesTests(ITestOutputHelper output)
{
    private const string FirstShard = "Haru-122B-A10B-Preview-NVFP4-JA-160e-00001-of-00002.gguf";
    private const string AudioFile = "Haru-122B-A10B-Preview-NVFP4-audio.safetensors";

    private static string? Folder()
    {
        string? dir = Environment.GetEnvironmentVariable("HARU122B_HEADERS");
        if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
        {
            return dir;
        }
        Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", "HARU122B_HEADERS does not name the release's header folder.");
        return null;
    }

    private static string Find(string dir, string name) =>
        Directory.EnumerateFiles(dir, name, SearchOption.AllDirectories).FirstOrDefault() ?? throw new FileNotFoundException($"{name} is not under {dir}");

    [Fact]
    public void TheConfig_AndTheGgufMetadata_AgreeOnTheTrunk()
    {
        if (Folder() is not string dir) return;
        HaruConfig config = HaruConfig.FromJson(File.ReadAllText(Find(dir, "config.json")));
        using GgufLoader gguf = new();
        gguf.Load(Find(dir, FirstShard));
        GgufMetadata meta = gguf.Metadata;
        Assert.Equal("qwen35moe", meta.GetString("general.architecture"));
        Assert.Equal(config.Lm.NumLayers, (int)meta.GetUInt32("qwen35moe.block_count"));
        Assert.Equal(config.Lm.HiddenSize, (int)meta.GetUInt32("qwen35moe.embedding_length"));
        // The configuration names the unpruned 256 experts; the file's own count is the one the engine reads.
        Assert.Equal(160, (int)meta.GetUInt32("qwen35moe.expert_count"));
        Assert.Equal(8, (int)meta.GetUInt32("qwen35moe.expert_used_count"));
        output.WriteLine($"config says {config.Lm.NumExperts} experts, the file {meta.GetUInt32("qwen35moe.expert_count")}");
    }

    [Fact]
    public void TheGgufTokenizer_GivesTheSpeechTokensTheirIds_AndTheSameIdsAsTokenizerJsonOnText()
    {
        if (Folder() is not string dir) return;
        HaruConfig config = HaruConfig.FromJson(File.ReadAllText(Find(dir, "config.json")));
        using GgufLoader gguf = new();
        gguf.Load(Find(dir, FirstShard));
        GgufTokenizer fromGguf = HaruTokenizer.FromGguf(gguf.Metadata, config);
        Assert.Equal(config.PadTokenId, fromGguf.SpecialId(HaruTokenizer.PadLiteral));
        Assert.Equal(config.EopTokenId, fromGguf.SpecialId(HaruTokenizer.EopLiteral));

        GgufTokenizer fromJson = HfTokenizerJson.LoadByteLevelBpe(File.OpenRead(Find(dir, "tokenizer.json")));
        // The release's tokenizer.json lacks the speech control tokens, which is why the engine reads the GGUF's own vocabulary.
        Assert.Null(fromJson.SpecialId(HaruTokenizer.PadLiteral));
        string[] texts =
        [
            "こんにちは。今日はいい天気ですね。おすすめの朝ごはんを教えてください。",
            "Hello. It is a nice day today. Can you suggest a good breakfast?",
            "You are Haru, a friendly assistant. Answer briefly and kindly.",
            "<|im_start|>system\nYou are Haru, a friendly assistant.<|im_end|>\n<|im_start|>user\nこんにちは<|im_end|>\n<|im_start|>assistant\n",
            "日本語と English が混ざった文、数字 12345、記号 !?#、改行\n\nと空白   です。",
            "<|endoftext|><|im_start|><|im_end|>",
        ];
        foreach (string text in texts)
        {
            foreach (bool addSpecial in new[] { true, false })
            {
                Assert.True(fromJson.Encode(text, addSpecial).AsSpan().SequenceEqual(fromGguf.Encode(text, addSpecial)),
                    $"the two tokenizers differ on '{text[..Math.Min(30, text.Length)]}' (addSpecial {addSpecial})");
            }
        }
        output.WriteLine($"{texts.Length} texts give the same ids from the GGUF and from tokenizer.json");
    }

    [Fact]
    public void TheWholeLoad_FindsEveryTensorItAsksFor_InTheTypesAndShapesTheFilesHold()
    {
        if (Folder() is not string dir) return;
        HaruConfig config = HaruConfig.FromJson(File.ReadAllText(Find(dir, "config.json")));
        using HaruGgufCheckpoint checkpoint = HaruGgufCheckpoint.Open(Find(dir, FirstShard), [Find(dir, AudioFile), Find(dir, "codec.safetensors")],
            capacity: 64, dequantizeToF32: false);
        // The head and the codec read every tensor they need from the speech files and check its shape (the codec's stored weights stay as they are).
        using HaruMeanFlowHead head = new(config.Head);
        head.LoadWeights(checkpoint.Speech);
        Assert.NotNull(HaruCodec.Create(config.Codec, checkpoint.Speech, keepStoredWeight: false));
        // The trunk is opened and the speech tensors mapped; the language model then reads every one it needs and checks the trunk against the config.
        using HaruLm lm = new(config, checkpoint.Speech, checkpoint.TakeTrunk(), capacity: 64);
        List<Tensor> experts = lm.Trunk.EnumerateExpertWeights().ToList();
        Assert.Equal(3 * config.Lm.NumLayers * 160, experts.Count);
        Assert.All(experts, static t => Assert.Equal(DType.NVFP4, t.DType));
        output.WriteLine($"{experts.Count} expert matrices, all NVFP4");
    }
}
