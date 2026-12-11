using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Parity;

/// <summary>The magic prompt's LoRA from both releases (Ideogram's PEFT folder and ComfyUI's one file) on the tiny Qwen3-VL fixture: the vision features
/// and the logits equal those of a checkpoint with the same deltas merged into its weights by hand, CPU F32.</summary>
public sealed class Ideogram46MagicPromptLoraTests : IDisposable
{
    private const int Rank = 2;
    private const float Alpha = 6f;

    private static readonly string Fixture = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl");
    private static readonly string[] Modules =
        ["layers.0.self_attn.q_proj", "layers.1.mlp.down_proj", "visual.blocks.0.attn.qkv", "visual.blocks.1.mlp.linear_fc2", "visual.merger.linear_fc1",
            "visual.deepstack_merger_list.1.linear_fc2"];

    private readonly string _dir = Directory.CreateTempSubdirectory("hartsy-magic-lora-").FullName;
    private readonly CpuBackend _backend = new();
    private readonly SafeTensorsLoader _expected = new(), _weights = new();

    public Ideogram46MagicPromptLoraTests()
    {
        _expected.Load(Path.Combine(Fixture, "expected.safetensors"));
        _weights.Load(Path.Combine(Fixture, "model.safetensors"));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BothReleasesEqualTheMergedModel(bool comfy)
    {
        Dictionary<string, (Tensor Down, Tensor Up)> factors = [];
        Dictionary<string, Tensor> merged = new(_weights.GetAllTensors());
        for (int i = 0; i < Modules.Length; i++)
        {
            string key = WeightKey(Modules[i]);
            using Tensor weight = merged[key].CastTo(DType.F32);
            (Tensor down, Tensor up) = (Random(Rank, weight.Shape[1], 2 * i), Random(weight.Shape[0], Rank, 2 * i + 1));
            factors[Modules[i]] = (down, up);
            merged[key] = Merge(weight, down, up, Alpha / Rank);
        }
        string mergedDir = Directory.CreateDirectory(Path.Combine(_dir, "merged")).FullName, loraDir = Directory.CreateDirectory(Path.Combine(_dir, "lora")).FullName;
        foreach (string file in Directory.GetFiles(Fixture, "*.json")) File.Copy(file, Path.Combine(mergedDir, Path.GetFileName(file)));
        SafeTensorsWriter.Save(Path.Combine(mergedDir, "model.safetensors"), merged);
        if (comfy) WriteComfy(loraDir, factors); else WritePeft(loraDir, factors);

        Ideogram46MagicPromptLora lora = Ideogram46MagicPromptLora.Open(loraDir);
        Assert.Equal((2, 4), (lora.Text.Count, lora.Vision.Count));
        using Qwen3VlChatModel adapted = Qwen3VlChatModel.Open(Fixture, _backend,
            new Qwen3VlChatModelOptions { TextAdapter = new Qwen3VlTextAdapter { Deltas = lora.Text }, VisionDeltas = lora.Vision });
        using Qwen3VlChatModel baked = Qwen3VlChatModel.Open(mergedDir, _backend);
        using Qwen3VlChatModel plain = Qwen3VlChatModel.Open(Fixture, _backend);
        (float[] vision, float[] logits) = Run(adapted);
        (float[] bakedVision, float[] bakedLogits) = Run(baked);
        (float[] plainVision, float[] plainLogits) = Run(plain);
        Assert.InRange(RelRms(vision, bakedVision), 0, 1e-5);
        Assert.InRange(RelRms(logits, bakedLogits), 0, 1e-5);
        Assert.True(RelRms(plainVision, bakedVision) > 1e-2 && RelRms(plainLogits, bakedLogits) > 1e-2, "the deltas are too small to show a miss");
    }

    /// <summary>The magic prompt over an INT8 encoder with its LoRA is refused before anything loads, with the bf16 encoder named; a bf16 encoder is not.</summary>
    [Fact]
    public void AnInt8EncoderIsRefusedAndABf16EncoderIsNot()
    {
        string int8 = Path.Combine(_dir, "int8.safetensors"), bf16 = Path.Combine(_dir, "bf16.safetensors");
        using Tensor flags = new(new TensorShape(72), DType.U8);
        using Tensor weight = new(new TensorShape(4, 4), DType.F32);
        SafeTensorsWriter.Save(int8, new Dictionary<string, Tensor> { ["model.layers.0.mlp.up_proj.comfy_quant"] = flags, ["model.layers.0.mlp.up_proj.weight"] = weight });
        SafeTensorsWriter.Save(bf16, new Dictionary<string, Tensor> { ["model.layers.0.mlp.up_proj.weight"] = weight });

        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => Ideogram46MagicPrompt.RefuseInt8Encoder(int8));
        Assert.Contains("bf16 Qwen3-VL-8B encoder", refused.Message);
        Ideogram46MagicPrompt.RefuseInt8Encoder(bf16);
    }

    [Fact]
    public void AFactorOutsideTheModelOrWithoutItsPartnerIsRefused()
    {
        using Tensor factor = Random(Rank, Rank, 1);
        string path = Path.Combine(_dir, "lora.safetensors");
        const string stem = "text_encoders.transformer.model.layers.0.mlp.up_proj";
        foreach (Dictionary<string, Tensor> file in new Dictionary<string, Tensor>[]
        {
            new() { [stem + ".lora_A.weight"] = factor },
            new() { ["text_encoders.transformer.model.norm.lora_A.weight"] = factor, ["text_encoders.transformer.model.norm.lora_B.weight"] = factor },
            new() { [stem + ".lora_A.weight"] = factor, [stem + ".lora_B.weight"] = factor, [stem + ".diff"] = factor },
        })
        {
            SafeTensorsWriter.Save(path, file);
            Assert.Throws<InvalidDataException>(() => Ideogram46MagicPromptLora.Open(_dir));
        }
        File.Delete(path);
        Assert.Throws<FileNotFoundException>(() => Ideogram46MagicPromptLora.Open(_dir));
    }

    public void Dispose()
    {
        _backend.Dispose();
        _expected.Dispose();
        _weights.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private (float[] Vision, float[] Logits) Run(Qwen3VlChatModel model)
    {
        using Tensor rgb = _expected.GetTensor("image_rgb");
        using Qwen3VlEncodedVision image = model.EncodeImage(rgb);
        float[] vision = [.. image.Blocks[0].MergedTokens.AsReadOnlySpan<float>(), .. image.Blocks[0].Deepstack.SelectMany(t => t.AsReadOnlySpan<float>().ToArray())];
        int vocabulary = model.Decoder.Config.Text.VocabSize;
        using Qwen3VlDecodeSession session = model.OpenSession();
        float[] logits = session.Forward([3, 5, 7, 11, 13], [], (hidden, tokens) =>
        {
            using Tensor all = model.Decoder.Model.ProjectLogits(_backend, hidden, tokens);
            return all.AsReadOnlySpan<float>()[..(tokens * vocabulary)].ToArray();
        });
        return (vision, logits);
    }

    private string WeightKey(string module)
    {
        string[] candidates = [$"model.language_model.{module}.weight", $"model.{module}.weight", $"{module}.weight"];
        return candidates.First(_weights.Descriptors.ContainsKey);
    }

    private static void WriteComfy(string folder, Dictionary<string, (Tensor Down, Tensor Up)> factors)
    {
        Dictionary<string, Tensor> tensors = [];
        using Tensor alpha = new(new TensorShape(1), DType.F32);
        alpha.AsSpan<float>()[0] = Alpha;
        foreach ((string module, (Tensor down, Tensor up)) in factors)
        {
            string stem = "text_encoders.transformer." + (module.StartsWith("visual.", StringComparison.Ordinal) ? module : "model." + module);
            (tensors[stem + ".lora_A.weight"], tensors[stem + ".lora_B.weight"], tensors[stem + ".alpha"]) = (down.CastTo(DType.BF16), up.CastTo(DType.BF16), alpha);
        }
        SafeTensorsWriter.Save(Path.Combine(folder, "qwen3vl_magic_prompt_lora_bf16.safetensors"), tensors);
    }

    private static void WritePeft(string folder, Dictionary<string, (Tensor Down, Tensor Up)> factors)
    {
        Dictionary<string, Tensor> tensors = [];
        foreach ((string module, (Tensor down, Tensor up)) in factors)
        {
            string stem = "base_model.model.model." + (module.StartsWith("visual.", StringComparison.Ordinal) ? module : "language_model." + module);
            (tensors[stem + ".lora_A.weight"], tensors[stem + ".lora_B.weight"]) = (down, up);
        }
        SafeTensorsWriter.Save(Path.Combine(folder, "adapter_model.safetensors"), tensors);
        File.WriteAllText(Path.Combine(folder, "adapter_config.json"), """
            {"peft_type": "LORA", "bias": "none", "r": 2, "lora_alpha": 6, "target_modules": ["q_proj", "down_proj", "qkv", "linear_fc1", "linear_fc2"]}
            """);
    }

    private static Tensor Merge(Tensor weight, Tensor down, Tensor up, float scale)
    {
        Tensor merged = weight.CastTo(DType.F32);
        Span<float> w = merged.AsSpan<float>();
        ReadOnlySpan<float> a = down.AsReadOnlySpan<float>(), b = up.AsReadOnlySpan<float>();
        int columns = (int)weight.Shape[1];
        for (int row = 0; row < weight.Shape[0]; row++)
        {
            for (int column = 0; column < columns; column++)
            {
                for (int r = 0; r < Rank; r++) w[row * columns + column] += scale * b[row * Rank + r] * a[r * columns + column];
            }
        }
        return merged;
    }

    private static Tensor Random(long rows, long columns, int seed)
    {
        Tensor values = new(new TensorShape(rows, columns), DType.F32);
        Random random = new(seed);
        // Multiples of 1/256, which BF16 holds exactly, so the BF16 file and the F32 one carry the same factors.
        foreach (ref float value in values.AsSpan<float>()) value = random.Next(-50, 51) / 256f;
        return values;
    }

    private static double RelRms(float[] actual, float[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, sum = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            error += Math.Pow(actual[i] - (double)expected[i], 2);
            sum += Math.Pow(expected[i], 2);
        }
        return Math.Sqrt(error / sum);
    }
}
