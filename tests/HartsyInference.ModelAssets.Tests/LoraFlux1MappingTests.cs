using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>FLUX.1 LoRA files in each spelling keep their format and their targets: kohya <c>lora_unet_</c> with the 7·H single-block
/// <c>linear1</c> cut into q, k, v and <c>proj_mlp</c>, ComfyUI BFL names under <c>diffusion_model.</c>, and diffusers/PEFT names. FLUX.1's
/// MLP ratio is 4, so its shapes are what tells it apart from FLUX.2 (ratio 3) when the names are shared.</summary>
public sealed class LoraFlux1MappingTests : IDisposable
{
    private const int Hidden = 8;
    private const int Rank = 2;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"lora_flux1_tests_{Guid.NewGuid():N}");
    private readonly List<Tensor> _owned = [];

    public LoraFlux1MappingTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    [Fact]
    public void AKohyaFlux1FileKeepsItsFormatAndSplitsLinear1IntoFourWithTheMlpLast()
    {
        string path = Save("kohya", "lora_unet_", ".lora_down.weight", ".lora_up.weight",
        [
            ("double_blocks_0_img_attn_qkv", 3 * Hidden, Hidden),
            ("double_blocks_0_txt_attn_proj", Hidden, Hidden),
            ("double_blocks_0_img_mlp_0", 4 * Hidden, Hidden),
            ("double_blocks_0_txt_mlp_2", Hidden, 4 * Hidden),
            ("double_blocks_0_img_mod_lin", 6 * Hidden, Hidden),
            ("single_blocks_0_linear1", 7 * Hidden, Hidden),
            ("single_blocks_0_linear2", Hidden, 5 * Hidden),
            ("single_blocks_0_modulation_lin", 3 * Hidden, Hidden),
            ("time_in_in_layer", Hidden, 256),
            ("final_layer_linear", 64, Hidden),
        ]);

        using LoraFile file = LoraFile.Load(path);

        Assert.Equal(LoraFormat.KohyaFlux, file.Format);
        AssertTargets(file, new Dictionary<string, long>
        {
            ["transformer_blocks.0.attn.to_q.weight"] = Hidden,
            ["transformer_blocks.0.attn.to_k.weight"] = Hidden,
            ["transformer_blocks.0.attn.to_v.weight"] = Hidden,
            ["transformer_blocks.0.attn.to_add_out.weight"] = Hidden,
            ["transformer_blocks.0.ff.net.0.proj.weight"] = 4 * Hidden,
            ["transformer_blocks.0.ff_context.net.2.weight"] = Hidden,
            ["transformer_blocks.0.norm1.linear.weight"] = 6 * Hidden,
            ["single_transformer_blocks.0.attn.to_q.weight"] = Hidden,
            ["single_transformer_blocks.0.attn.to_k.weight"] = Hidden,
            ["single_transformer_blocks.0.attn.to_v.weight"] = Hidden,
            ["single_transformer_blocks.0.proj_mlp.weight"] = 4 * Hidden,
            ["single_transformer_blocks.0.proj_out.weight"] = Hidden,
            ["single_transformer_blocks.0.norm.linear.weight"] = 3 * Hidden,
            ["time_text_embed.timestep_embedder.linear_1.weight"] = Hidden,
            ["proj_out.weight"] = 64,
        });
    }

    [Fact]
    public void AComfyBflFlux1FileKeepsItsFormatAndTheKohyaTable()
    {
        string path = Save("comfy", "diffusion_model.", ".lora_A.weight", ".lora_B.weight",
        [
            ("double_blocks.0.img_attn.qkv", 3 * Hidden, Hidden),
            ("double_blocks.0.img_mlp.0", 4 * Hidden, Hidden),
            ("single_blocks.0.linear1", 7 * Hidden, Hidden),
            ("single_blocks.0.linear2", Hidden, 5 * Hidden),
        ]);

        using LoraFile file = LoraFile.Load(path);

        Assert.Equal(LoraFormat.ComfyBflDit, file.Format);
        AssertTargets(file, new Dictionary<string, long>
        {
            ["transformer_blocks.0.attn.to_q.weight"] = Hidden,
            ["transformer_blocks.0.attn.to_k.weight"] = Hidden,
            ["transformer_blocks.0.attn.to_v.weight"] = Hidden,
            ["transformer_blocks.0.ff.net.0.proj.weight"] = 4 * Hidden,
            ["single_transformer_blocks.0.attn.to_q.weight"] = Hidden,
            ["single_transformer_blocks.0.attn.to_k.weight"] = Hidden,
            ["single_transformer_blocks.0.attn.to_v.weight"] = Hidden,
            ["single_transformer_blocks.0.proj_mlp.weight"] = 4 * Hidden,
            ["single_transformer_blocks.0.proj_out.weight"] = Hidden,
        });
    }

    [Theory]
    [InlineData("transformer.")]
    [InlineData("diffusion_model.")]
    public void DiffusersAndComfyWrappersPreserveCanonicalTargets(string wrapper)
    {
        string path = Save("diffusers", wrapper, ".lora_A.weight", ".lora_B.weight",
        [
            ("transformer_blocks.0.attn.to_q", Hidden, Hidden),
            ("transformer_blocks.0.ff.net.0.proj", 4 * Hidden, Hidden),
            ("transformer_blocks.0.ff.net.2", Hidden, 4 * Hidden),
            ("single_transformer_blocks.0.proj_mlp", 4 * Hidden, Hidden),
            ("single_transformer_blocks.0.proj_out", Hidden, 5 * Hidden),
        ]);

        using LoraFile file = LoraFile.Load(path);

        Assert.Equal(LoraFormat.DiffusersFlux, file.Format);
        AssertTargets(file, new Dictionary<string, long>
        {
            ["transformer_blocks.0.attn.to_q.weight"] = Hidden,
            ["transformer_blocks.0.ff.net.0.proj.weight"] = 4 * Hidden,
            ["transformer_blocks.0.ff.net.2.weight"] = Hidden,
            ["single_transformer_blocks.0.proj_mlp.weight"] = 4 * Hidden,
            ["single_transformer_blocks.0.proj_out.weight"] = Hidden,
        });
    }

    private static void AssertTargets(LoraFile file, Dictionary<string, long> expectedRows)
    {
        Assert.Equal(expectedRows.Keys.Order(StringComparer.Ordinal), file.Layers.Select(l => l.TargetKey).Order(StringComparer.Ordinal));
        foreach (LoraLayer layer in file.Layers)
            Assert.Equal(expectedRows[layer.TargetKey], layer.Delta.OutFeatures);
    }

    private string Save(string name, string prefix, string downSuffix, string upSuffix, (string Module, int Out, int In)[] modules)
    {
        Dictionary<string, Tensor> tensors = [];
        foreach ((string module, int outFeatures, int inFeatures) in modules)
        {
            tensors[prefix + module + downSuffix] = Matrix(Rank, inFeatures);
            tensors[prefix + module + upSuffix] = Matrix(outFeatures, Rank);
        }
        string path = Path.Combine(_dir, name + ".safetensors");
        SafeTensorsWriter.Save(path, tensors);
        return path;
    }

    private Tensor Matrix(int rows, int cols)
    {
        Tensor tensor = new(new TensorShape(rows, cols), DType.F32);
        _owned.Add(tensor);
        tensor.AsSpan<float>().Fill(0.01f);
        return tensor;
    }
}
