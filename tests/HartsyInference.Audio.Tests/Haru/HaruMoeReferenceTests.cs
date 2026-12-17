using HartsyInference.Audio.Models.Haru;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Haru;

/// <summary>Haru-122B's language model against the upstream PyTorch modules (<c>tools/haru/haru_moe_reference.py</c>, CPU F32, upstream
/// <c>higurashi-ai/Haru</c> @ 91b24507, transformers 5.25.1) on a tiny checkpoint with the 122B's structure: a Qwen3.5 mixture of experts
/// whose router carries a trained bias, an untied head, and experts that the GGUF stores as NVFP4 with one output scale per expert and
/// projection, with the value heads in llama.cpp's tiled order. Both ways the engine reads it answer to the same expected file: the
/// Hugging Face tensors, and the GGUF trunk with the speech parts beside it.</summary>
public sealed class HaruMoeReferenceTests(ITestOutputHelper output)
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Haru");

    private static string Fixture(string name) => Path.Combine(Dir, name);

    private static HaruConfig Config(string experts = "6") =>
        HaruConfig.FromJson(File.ReadAllText(Fixture("haru_moe_tiny_config.json")).Replace("\"num_experts\": 6", $"\"num_experts\": {experts}", StringComparison.Ordinal));

    [Fact]
    public void HuggingFaceRoute_MatchesUpstream()
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Fixture("haru_moe_tiny.safetensors"));
        HaruConfig config = Config();
        using HaruLm lm = new(config, weights.GetAllTensors(), capacity: 64);
        using CpuBackend backend = new();
        (float hidden, float logits, float stream) = HaruReferenceModel.CompareLanguageModel(lm, config, backend, Fixture("haru_moe_tiny_expected.safetensors"));
        output.WriteLine($"Hugging Face route: hidden states {hidden:E3}, text logits {logits:E3}, PAD/EOP logits {stream:E3}");
        Assert.True(hidden < 5e-5f, $"hidden states: relative error {hidden:E3}");
        Assert.True(logits < 5e-5f, $"text logits: relative error {logits:E3}");
        Assert.True(stream < 5e-5f, $"PAD/EOP logits: relative error {stream:E3}");
    }

    [Fact]
    public void GgufRoute_MatchesUpstream_WithTheExpertCountFromTheFile()
    {
        // The config still names the unpruned bank (the release says 256 where its files keep 160): the file decides.
        HaruConfig config = Config(experts: "8");
        Assert.Equal(8, config.Lm.NumExperts);
        using HaruGgufCheckpoint checkpoint = HaruGgufCheckpoint.Open(Fixture("haru_moe_tiny.gguf"), [Fixture("haru_moe_tiny_audio.safetensors")],
            capacity: 64, dequantizeToF32: true);
        using HaruLm lm = new(config, checkpoint.Speech, checkpoint.TakeTrunk(), capacity: 64);
        using CpuBackend backend = new();
        (float hidden, float logits, float stream) = HaruReferenceModel.CompareLanguageModel(lm, config, backend, Fixture("haru_moe_tiny_expected.safetensors"));
        output.WriteLine($"GGUF route: hidden states {hidden:E3}, text logits {logits:E3}, PAD/EOP logits {stream:E3}");
        Assert.True(hidden < 5e-5f, $"hidden states: relative error {hidden:E3}");
        Assert.True(logits < 5e-5f, $"text logits: relative error {logits:E3}");
        Assert.True(stream < 5e-5f, $"PAD/EOP logits: relative error {stream:E3}");
    }

    [Fact]
    public void GgufRoute_KeepsTheExpertsPacked_AndEachProjectionCarriesItsOwnScale_AsTheF32RouteFoldsIt()
    {
        string gguf = Fixture("haru_moe_tiny.gguf");
        string[] audio = [Fixture("haru_moe_tiny_audio.safetensors")];
        using HaruGgufCheckpoint packed = HaruGgufCheckpoint.Open(gguf, audio, capacity: 64, dequantizeToF32: false);
        using HaruGgufCheckpoint expanded = HaruGgufCheckpoint.Open(gguf, audio, capacity: 64, dequantizeToF32: true);
        using Qwen35Model packedTrunk = packed.TakeTrunk();
        using Qwen35Model foldedTrunk = expanded.TakeTrunk();
        Tensor[] packedExperts = [.. packedTrunk.EnumerateExpertWeights()];
        Tensor[] foldedExperts = [.. foldedTrunk.EnumerateExpertWeights()];

        Assert.Equal(foldedExperts.Length, packedExperts.Length);
        Assert.All(packedExperts, static t => Assert.Equal(DType.NVFP4, t.DType));
        Assert.True(packedExperts.Select(static t => t.Fp8ScaleFactor).Distinct().Count() > 1, "the fixture must carry scales that differ");
        float widest = 0f;
        for (int i = 0; i < packedExperts.Length; i++)
        {
            using Tensor values = GgufDequantizer.Dequantize(packedExperts[i], DType.F32);
            float factor = packedExperts[i].Fp8ScaleFactor;
            ReadOnlySpan<float> unscaled = values.AsReadOnlySpan<float>();
            ReadOnlySpan<float> folded = foldedExperts[i].AsReadOnlySpan<float>();
            Assert.Equal(folded.Length, unscaled.Length);
            for (int j = 0; j < folded.Length; j++)
            {
                widest = MathF.Max(widest, MathF.Abs(unscaled[j] * factor - folded[j]));
            }
        }
        output.WriteLine($"packed expert x its scale against the F32 route over {packedExperts.Length} projections: widest difference {widest:E3}");
        Assert.Equal(0f, widest);
    }

    [Fact]
    public void RouterBias_ChangesWhichExpertsRun()
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Fixture("haru_moe_tiny.safetensors"));
        Dictionary<string, Tensor> tensors = weights.GetAllTensors();
        foreach (string key in tensors.Keys.Where(static k => k.EndsWith(".mlp.expert_bias", StringComparison.Ordinal)).ToList())
        {
            tensors.Remove(key);
        }
        HaruConfig config = Config() with { HasRouterBias = false };
        using HaruLm lm = new(config, tensors, capacity: 64);
        using CpuBackend backend = new();
        (float hidden, _, _) = HaruReferenceModel.CompareLanguageModel(lm, config, backend, Fixture("haru_moe_tiny_expected.safetensors"));
        output.WriteLine($"without the bias: hidden states {hidden:E3}");
        Assert.True(hidden > 1e-2f, $"a model that ignores the router bias must differ from the reference; relative error was {hidden:E3}");
    }

    [Fact]
    public void TrunkAndConfig_MustAgreeOnTheRouterBias_TheLayerCountAndTheHead()
    {
        HaruConfig config = Config(experts: "8");
        // A trunk that picks its experts on the bias against a config that does not name one (and the reverse is refused by the load itself).
        using (SafeTensorsLoader weights = new())
        {
            weights.Load(Fixture("haru_moe_tiny.safetensors"));
            Assert.Throws<InvalidDataException>(() => new HaruLm(config with { HasRouterBias = false }, weights.GetAllTensors(), capacity: 64));
        }
        // A GGUF trunk of four layers against a config of three.
        using (HaruGgufCheckpoint checkpoint = Open())
        {
            HaruConfig shorter = config with { Lm = config.Lm with { NumLayers = config.Lm.NumLayers - 1 } };
            Assert.Throws<InvalidDataException>(() => new HaruLm(shorter, checkpoint.Speech, checkpoint.TakeTrunk(), capacity: 64));
        }
        // A GGUF trunk with its own head against a config that ties the head to the embedding.
        using (HaruGgufCheckpoint checkpoint = Open())
        {
            HaruConfig tied = config with { Lm = config.Lm with { TieWordEmbeddings = true } };
            Assert.Throws<InvalidDataException>(() => new HaruLm(tied, checkpoint.Speech, checkpoint.TakeTrunk(), capacity: 64));
        }
        // The same trunk against the config that describes it loads.
        using (HaruGgufCheckpoint checkpoint = Open())
        {
            using HaruLm lm = new(config, checkpoint.Speech, checkpoint.TakeTrunk(), capacity: 64);
        }

        static HaruGgufCheckpoint Open() =>
            HaruGgufCheckpoint.Open(Fixture("haru_moe_tiny.gguf"), [Fixture("haru_moe_tiny_audio.safetensors")], capacity: 64, dequantizeToF32: true);
    }
}
