using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Lora;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The key spellings and shapes of the four published YuE2 LoRA files (read from their safetensors headers; the alpha values here are made up), written with empty data at the released
/// geometry: each must load as YuE2 and land on the split weights the converter produces. Layers 0 and 27 stand for all 28.</summary>
public sealed class Yue2LoraRealKeyListTests : IDisposable
{
    private static readonly int[] _layers = [0, 27];

    private readonly string _folder = Directory.CreateTempSubdirectory("yue2-lora-keys").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static Tensor Empty(DType dtype, params long[] shape) => new(new TensorShape(shape), dtype);

    /// <summary>The native file's spelling: bare <c>layers.N.module.lora_A</c> / <c>.lora_B</c> in BF16, rank 64, no alpha.</summary>
    private static void AddNative(Dictionary<string, Tensor> tensors)
    {
        foreach (int layer in _layers)
        {
            foreach ((string module, long outRows, long inCols) in new (string, long, long)[]
            {
                ("self_attn.q_proj", 2048, 2048), ("self_attn.k_proj", 1024, 2048), ("self_attn.v_proj", 1024, 2048), ("self_attn.o_proj", 2048, 2048),
                ("mlp.gate_proj", 6144, 2048), ("mlp.up_proj", 6144, 2048), ("mlp.down_proj", 2048, 6144),
            })
            {
                tensors[$"layers.{layer}.{module}.lora_A"] = Empty(DType.BF16, 64, inCols);
                tensors[$"layers.{layer}.{module}.lora_B"] = Empty(DType.BF16, outRows, 64);
            }
        }
    }

    /// <summary>The ComfyUI spelling under <paramref name="root"/> with a fused <c>qkv_proj</c> and <c>gate_up_proj</c>. <paramref name="rank"/> is each
    /// projection's rank: the fused pairs are that times three and times two.</summary>
    private static void AddFused(Dictionary<string, Tensor> tensors, string root, int rank, string down, string up, bool mlp = true)
    {
        foreach (int layer in _layers)
        {
            string prefix = $"{root}.layers.{layer}";
            tensors[$"{prefix}.self_attn.qkv_proj.{down}.weight"] = Empty(DType.BF16, 3 * rank, 2048);
            tensors[$"{prefix}.self_attn.qkv_proj.{up}.weight"] = Empty(DType.BF16, 4096, 3 * rank);
            tensors[$"{prefix}.self_attn.o_proj.{down}.weight"] = Empty(DType.BF16, rank, 2048);
            tensors[$"{prefix}.self_attn.o_proj.{up}.weight"] = Empty(DType.BF16, 2048, rank);
            if (!mlp)
            {
                continue;
            }
            tensors[$"{prefix}.mlp.gate_up_proj.{down}.weight"] = Empty(DType.BF16, 2 * rank, 2048);
            tensors[$"{prefix}.mlp.gate_up_proj.{up}.weight"] = Empty(DType.BF16, 12288, 2 * rank);
            tensors[$"{prefix}.mlp.down_proj.{down}.weight"] = Empty(DType.BF16, rank, 6144);
            tensors[$"{prefix}.mlp.down_proj.{up}.weight"] = Empty(DType.BF16, 2048, rank);
        }
    }

    private LoraFile Load(string name, Dictionary<string, Tensor> tensors)
        => LoraFile.Load(Yue2LoraTestFiles.Save(Path.Combine(_folder, name + ".safetensors"), tensors));

    private static string[] Targets(LoraFile file, LoraTarget target) => [.. file.Layers.Where(l => l.Target == target).Select(l => l.TargetKey).Order(StringComparer.Ordinal)];

    /// <summary>The split keys of the seven projections (or just the four attention ones) of layers 0 and 27.</summary>
    private static string[] Expected(bool mlp = true)
    {
        string[] modules = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", .. mlp ? new[] { "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" } : []];
        return [.. _layers.SelectMany(layer => modules.Select(module => $"model.layers.{layer}.{module}.weight")).Order(StringComparer.Ordinal)];
    }

    [Fact]
    public void TheNativeLanguageModelFileLoadsAsYue2OnTheLanguageStack()
    {
        Dictionary<string, Tensor> tensors = [];
        AddNative(tensors);
        using LoraFile file = Load("native", tensors);

        Assert.Equal(LoraFormat.Yue2, file.Format);
        Assert.Equal(Expected(), Targets(file, LoraTarget.TextEncoder2));
        Assert.Equal(file.Layers.Count, Targets(file, LoraTarget.TextEncoder2).Length);
        Assert.Empty(file.FullWeightDiffs);
        // Shapes after the cut: q is 2048 rows, k and v 1024, gate and up 6144.
        Assert.Equal([2048L, 1024L, 1024L], Rows(file, "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight", "model.layers.0.self_attn.v_proj.weight"));
        Assert.All(file.Layers, l => Assert.Equal(1f, l.Delta.Scale));
    }

    [Fact]
    public void TheComfyInstrumentalFileLoadsAsYue2AndCutsTheFusedProjectionsIntoTheSameKeysAsTheNativeOne()
    {
        Dictionary<string, Tensor> tensors = [];
        AddFused(tensors, "text_encoders.model", 64, "lora_down", "lora_up");
        using LoraFile file = Load("comfy", tensors);

        Assert.Equal(LoraFormat.Yue2, file.Format);
        Assert.Equal(Expected(), Targets(file, LoraTarget.TextEncoder2));
        Assert.Equal(2 * 7, file.Layers.Count);
        Assert.Equal([2048L, 1024L, 1024L, 6144L, 6144L],
            Rows(file, "model.layers.27.self_attn.q_proj.weight", "model.layers.27.self_attn.k_proj.weight", "model.layers.27.self_attn.v_proj.weight",
                "model.layers.27.mlp.gate_proj.weight", "model.layers.27.mlp.up_proj.weight"));
        // The fused pair's rank is 3r for qkv and 2r for gate_up, and each cut keeps it: the other rows of the block-diagonal are zero in the real file.
        Assert.Equal(192, file.Layers.First(l => l.TargetKey == "model.layers.0.self_attn.q_proj.weight").Rank);
        Assert.Equal(128, file.Layers.First(l => l.TargetKey == "model.layers.0.mlp.up_proj.weight").Rank);
    }

    [Fact]
    public void TheMixedFileLoadsBothStacksAndItsFourFullWeightDiffs()
    {
        Dictionary<string, Tensor> tensors = [];
        AddFused(tensors, "text_encoders.model", 64, "lora_down", "lora_up");
        AddFused(tensors, "diffusion_model.model", 32, "lora_down", "lora_up");
        tensors["diffusion_model.llm2vae.diff"] = Empty(DType.F32, 64, 2048);
        tensors["diffusion_model.llm2vae.diff_b"] = Empty(DType.F32, 64);
        tensors["diffusion_model.vae2llm.diff"] = Empty(DType.F32, 2048, 64);
        tensors["diffusion_model.vae2llm.diff_b"] = Empty(DType.F32, 2048);
        using LoraFile file = Load("mixed", tensors);

        Assert.Equal(LoraFormat.Yue2, file.Format);
        Assert.Equal(Expected(), Targets(file, LoraTarget.TextEncoder2));
        Assert.Equal(Expected(), Targets(file, LoraTarget.Transformer));
        Assert.Equal(["llm2vae.bias", "llm2vae.weight", "vae2llm.bias", "vae2llm.weight"],
            file.FullWeightDiffs.Select(d => d.TargetKey).Order(StringComparer.Ordinal));
        Assert.All(file.FullWeightDiffs, d => Assert.Equal(LoraTarget.Transformer, d.Target));
        Assert.Equal(2 * 7 + 2 * 7, file.Layers.Count);
    }

    [Fact]
    public void TheAttentionOnlyFileWithScalarAlphasLoadsOnTheLanguageStackWithItsOwnScale()
    {
        Dictionary<string, Tensor> tensors = [];
        AddFused(tensors, "text_encoders.model", 8, "lora_A", "lora_B", mlp: false);
        foreach (int layer in _layers)
        {
            tensors[$"text_encoders.model.layers.{layer}.self_attn.qkv_proj.alpha"] = Empty(DType.F32);
            tensors[$"text_encoders.model.layers.{layer}.self_attn.o_proj.alpha"] = Empty(DType.F32);
            foreach (string name in new[] { "qkv_proj", "o_proj" })
            {
                // The file ships one scalar alpha per module; here each equals its rank, so the scale is one before strength.
                tensors[$"text_encoders.model.layers.{layer}.self_attn.{name}.alpha"].AsSpan<float>()[0] = name == "qkv_proj" ? 24f : 8f;
            }
        }
        using LoraFile file = Load("attention", tensors);

        Assert.Equal(LoraFormat.Yue2, file.Format);
        Assert.Equal(Expected(mlp: false), Targets(file, LoraTarget.TextEncoder2));
        Assert.All(file.Layers, l => Assert.Equal(1f, l.Delta.Scale));
    }

    private static long[] Rows(LoraFile file, params string[] keys) => [.. keys.Select(key => file.Layers.First(l => l.TargetKey == key).Delta.OutFeatures)];
}
