using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.ModelAssets.Lora.Mappers;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>YuE2 LoRA files: which ones the detector claims, and that the native and the ComfyUI spelling of one adapter merge to the same weights
/// as <c>W + strength * alpha/rank * B * A</c>, worked out here by hand, in the right projection of the right stack.</summary>
public sealed class Yue2LoraMapperTests : IDisposable
{
    private const float Tolerance = 1e-5f;
    private const int Layers = 2;

    private readonly string _folder = Directory.CreateTempSubdirectory("yue2-lora-mapper").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static Dictionary<string, SafeTensorDescriptor> Descriptors(params string[] keys)
    {
        Dictionary<string, SafeTensorDescriptor> descriptors = [];
        foreach (string key in keys)
        {
            descriptors[key] = new SafeTensorDescriptor { Name = key, DType = DType.F16, Shape = new TensorShape(2, 8), DataOffset = 0, ByteLength = 32 };
        }
        return descriptors;
    }

    [Theory]
    [InlineData("layers.0.self_attn.q_proj.lora_A")]
    [InlineData("layers.12.mlp.down_proj.lora_B")]
    [InlineData("model.layers.3.self_attn.o_proj.lora_A")]
    [InlineData("layers.0.nar_self_attn.q_proj.lora_down.weight")]
    [InlineData("layers.4.nar_mlp.gate_proj.lora_A.weight")]
    [InlineData("text_encoders.model.layers.0.self_attn.qkv_proj.lora_down.weight")]
    [InlineData("text_encoders.model.layers.9.mlp.gate_up_proj.lora_B.weight")]
    [InlineData("diffusion_model.model.layers.0.self_attn.qkv_proj.lora_up.weight")]
    [InlineData("diffusion_model.model.layers.27.mlp.gate_up_proj.lora_down.weight")]
    public void DetectClaimsEveryYue2Spelling(string key)
    {
        Assert.Equal(LoraFormat.Yue2, LoraFormatDetector.Detect(Descriptors(key)));
    }

    [Theory]
    // The bare name every PEFT export of a plain transformer uses: the .weight suffix keeps it a bare checkpoint.
    [InlineData(LoraFormat.DiffusersBareDit, "layers.0.self_attn.q_proj.lora_A.weight", "layers.0.self_attn.q_proj.lora_B.weight")]
    [InlineData(LoraFormat.DiffusersBareDit, "layers.0.self_attn.q_proj.lora_down.weight", "layers.0.self_attn.q_proj.lora_up.weight")]
    [InlineData(LoraFormat.DiffusersBareDit, "layers.5.mlp.down_proj.lora_A.weight", "layers.5.mlp.down_proj.lora_B.weight")]
    // Another family's wrapper roots over the same module names.
    [InlineData(LoraFormat.DiffusersFlux, "transformer.layers.0.self_attn.q_proj.lora_A.weight", "transformer.layers.0.self_attn.q_proj.lora_B.weight")]
    [InlineData(LoraFormat.ComfyZImageDit, "diffusion_model.layers.0.attention.to_q.lora_A.weight", "diffusion_model.layers.0.attention.to_q.lora_B.weight")]
    public void DetectLeavesOtherFamiliesTheirOldFormat(LoraFormat expected, params string[] keys)
    {
        Assert.Equal(expected, LoraFormatDetector.Detect(Descriptors(keys)));
    }

    [Theory]
    // Lance has the same vae2llm and llm2vae modules; they mark no file as YuE2's, so its LoRAs keep the format they get without this arm.
    [InlineData("vae2llm.lora_A.weight", "vae2llm.lora_B.weight")]
    [InlineData("vae2llm.lora_A", "vae2llm.lora_B")]
    [InlineData("diffusion_model.vae2llm.lora_down.weight", "diffusion_model.vae2llm.lora_up.weight")]
    [InlineData("diffusion_model.vae2llm.diff", "diffusion_model.vae2llm.diff_b")]
    [InlineData("diffusion_model.llm2vae.diff", "diffusion_model.llm2vae.diff_b")]
    public void DetectDoesNotClaimAFileThroughVae2LlmOrLlm2Vae(params string[] keys)
    {
        Assert.NotEqual(LoraFormat.Yue2, LoraFormatDetector.Detect(Descriptors(keys)));
    }

    [Theory]
    // o_proj and down_proj alone carry nothing only YuE2 has, even under the two roots its ComfyUI files use.
    [InlineData("text_encoders.model.layers.0.self_attn.o_proj.lora_down.weight")]
    [InlineData("diffusion_model.model.layers.0.mlp.down_proj.lora_up.weight")]
    public void DetectDoesNotClaimAFileOnlyThroughModulesOtherModelsShare(string key)
    {
        Assert.NotEqual(LoraFormat.Yue2, LoraFormatDetector.Detect(Descriptors(key)));
    }

    private string Write(string name, Dictionary<string, Tensor> tensors) => Yue2LoraTestFiles.Save(Path.Combine(_folder, name + ".safetensors"), tensors);

    /// <summary>Parses <paramref name="path"/> at the tiny geometry. The loader stays open while the layers are used.</summary>
    private static (LoraFile File, SafeTensorsLoader Loader) Parse(string path)
    {
        SafeTensorsLoader loader = new();
        loader.Load(path);
        LoraFormat format = LoraFormatDetector.Detect(loader.Descriptors);
        Assert.Equal(LoraFormat.Yue2, format);
        IReadOnlyList<LoraLayer> layers = Yue2LoraMapper.ParseLayers(loader, Yue2LoraTestFiles.Tiny, out IReadOnlyList<LoraFullWeightDiff> diffs);
        LoraFile file = new() { FilePath = path, Format = format, Layers = layers, FullWeightDiffs = diffs };
        return (file, loader);
    }

    private static Dictionary<string, Tensor> BaseWeights(int seed, out Dictionary<string, float[]> copies)
    {
        copies = [];
        Dictionary<string, Tensor> weights = [];
        for (int layer = 0; layer < Layers; layer++)
        {
            foreach ((string module, string path, int outRows, int inCols) in Yue2LoraTestFiles.Modules)
            {
                float[] values = new float[outRows * inCols];
                for (int i = 0; i < values.Length; i++)
                {
                    values[i] = ((seed + layer * 7 + i * 13) % 29 - 14) / 40f;
                }
                string key = $"model.layers.{layer}.{path}.weight";
                weights[key] = Yue2LoraTestFiles.From(values, outRows, inCols);
                copies[key] = values;
            }
        }
        return weights;
    }

    /// <summary>The weight a merge must produce, by hand: W + strength * scale * (B x A).</summary>
    private static float[] Expected(float[] weight, float[] up, float[] down, int outRows, int inCols, float scale)
    {
        float[] result = (float[])weight.Clone();
        for (int row = 0; row < outRows; row++)
        {
            for (int col = 0; col < inCols; col++)
            {
                float sum = 0f;
                for (int r = 0; r < Yue2LoraTestFiles.Rank; r++)
                {
                    sum += up[row * Yue2LoraTestFiles.Rank + r] * down[r * inCols + col];
                }
                result[row * inCols + col] += scale * sum;
            }
        }
        return result;
    }

    private static void AssertClose(float[] expected, Tensor actual, string what)
    {
        ReadOnlySpan<float> values = actual.AsSpan<float>();
        Assert.Equal(expected.Length, values.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(MathF.Abs(expected[i] - values[i]) < Tolerance, $"{what}[{i}]: expected {expected[i]}, got {values[i]}");
        }
    }

    /// <summary>Merges the adapter at <paramref name="path"/> into fresh tiny stacks at model strength 0.75 and text-encoder strength 0.5, and checks every
    /// projection of both against the hand-computed result. Returns the merged weights so two spellings can be compared with each other.</summary>
    private static Dictionary<string, float[]> MergeAndCheck(string path, bool acoustic, float? alpha, out Dictionary<string, float[]> untouched)
    {
        const float modelStrength = 0.75f;
        const float encoderStrength = 0.5f;
        (LoraFile file, SafeTensorsLoader loader) = Parse(path);
        using (loader)
        {
            Dictionary<string, Tensor> ar = BaseWeights(1, out Dictionary<string, float[]> arBase);
            Dictionary<string, Tensor> nar = BaseWeights(2, out Dictionary<string, float[]> narBase);
            using CpuBackend backend = new();
            using LoraStack stack = new();
            stack.Add(file, modelStrength, encoderStrength);
            int merged = stack.ApplyToWeights(backend, transformerWeights: nar, textEncoder2Weights: ar);
            Assert.Equal(Layers * Yue2LoraTestFiles.Modules.Length, merged);

            Dictionary<string, Tensor> hit = acoustic ? nar : ar;
            Dictionary<string, float[]> hitBase = acoustic ? narBase : arBase;
            Dictionary<string, float[]> missBase = acoustic ? arBase : narBase;
            Dictionary<string, Tensor> miss = acoustic ? ar : nar;
            float strength = acoustic ? modelStrength : encoderStrength;
            Dictionary<string, float[]> result = [];
            for (int layer = 0; layer < Layers; layer++)
            {
                Dictionary<string, float[]> down = Yue2LoraTestFiles.Down(layer);
                Dictionary<string, float[]> up = Yue2LoraTestFiles.Up(layer);
                foreach ((string module, string modulePath, int outRows, int inCols) in Yue2LoraTestFiles.Modules)
                {
                    string key = $"model.layers.{layer}.{modulePath}.weight";
                    float scale = strength * (alpha is null ? 1f : alpha.Value / Yue2LoraTestFiles.Rank);
                    float[] expected = Expected(hitBase[key], up[module], down[module], outRows, inCols, scale);
                    AssertClose(expected, hit[key], $"{(acoustic ? "acoustic" : "ar")} {key}");
                    result[key] = [.. hit[key].AsSpan<float>()];
                    // The other stack is untouched: the adapter's target is part of what it is.
                    AssertClose(missBase[key], miss[key], $"other stack {key}");
                }
            }
            untouched = missBase;
            return result;
        }
    }

    [Theory]
    [InlineData(false, null)]
    [InlineData(false, 4f)]
    [InlineData(true, null)]
    [InlineData(true, 4f)]
    public void TheNativeSpellingMergesToWPlusStrengthTimesScaleTimesBA(bool acoustic, float? alpha)
    {
        string path = Write("native", Yue2LoraTestFiles.Native(Layers, acoustic, alpha));
        MergeAndCheck(path, acoustic, alpha, out _);
    }

    [Theory]
    [InlineData(false, null)]
    [InlineData(false, 4f)]
    [InlineData(true, null)]
    [InlineData(true, 4f)]
    public void TheComfySpellingMergesToWPlusStrengthTimesScaleTimesBAWithEachRowInItsOwnProjection(bool acoustic, float? alpha)
    {
        string path = Write("comfy", Yue2LoraTestFiles.Comfy(Layers, acoustic, alpha));
        MergeAndCheck(path, acoustic, alpha, out _);
    }

    [Fact]
    public void ThePeftNamedComfySuffixesMergeToTheSameWeights()
    {
        string path = Write("comfy-peft", Yue2LoraTestFiles.Comfy(Layers, acoustic: false, alpha: null, style: "lora_A"));
        MergeAndCheck(path, acoustic: false, alpha: null, out _);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BothSpellingsOfOneAdapterGiveTheSameWeightsForEveryModule(bool acoustic)
    {
        Dictionary<string, float[]> native = MergeAndCheck(Write("native", Yue2LoraTestFiles.Native(Layers, acoustic, null)), acoustic, null, out _);
        Dictionary<string, float[]> comfy = MergeAndCheck(Write("comfy", Yue2LoraTestFiles.Comfy(Layers, acoustic, null)), acoustic, null, out _);

        Assert.Equal(Layers * Yue2LoraTestFiles.Modules.Length, native.Count);
        foreach ((string key, float[] expected) in native)
        {
            Assert.Equal(expected, comfy[key]);
        }
    }

    [Fact]
    public void TheTestAdapterGivesEveryProjectionItsOwnDelta()
    {
        // If two projections' deltas were equal, a cut on the wrong rows or swapped gate and up could not be seen.
        Dictionary<string, float[]> down = Yue2LoraTestFiles.Down(0);
        Dictionary<string, float[]> up = Yue2LoraTestFiles.Up(0);
        string[] modules = ["q", "k", "v", "gate", "up"];
        List<float[]> deltas = [];
        foreach (string module in modules)
        {
            (string _, string _, int outRows, int inCols) = Yue2LoraTestFiles.Modules.First(m => m.Module == module);
            deltas.Add(Expected(new float[outRows * inCols], up[module], down[module], outRows, inCols, 1f));
        }
        for (int a = 0; a < deltas.Count; a++)
        {
            for (int b = a + 1; b < deltas.Count; b++)
            {
                int common = Math.Min(deltas[a].Length, deltas[b].Length);
                Assert.NotEqual(deltas[a][..common], deltas[b][..common]);
            }
        }
    }

    [Fact]
    public void TheFullWeightDiffsOfAnAcousticFileAddToTheWeightAndBiasAtModelStrength()
    {
        float[] weightDiff = Enumerable.Range(0, 8 * 4).Select(i => (i % 5 - 2) / 8f).ToArray();
        float[] biasDiff = Enumerable.Range(0, 8).Select(i => (i - 3) / 16f).ToArray();
        Dictionary<string, Tensor> tensors = new()
        {
            // The diffs are read once a block marks the file; this native o_proj pair is that mark.
            ["layers.0.self_attn.o_proj.lora_A"] = Yue2LoraTestFiles.From(new float[2 * 8], 2, 8),
            ["layers.0.self_attn.o_proj.lora_B"] = Yue2LoraTestFiles.From(new float[8 * 2], 8, 2),
            ["diffusion_model.vae2llm.diff"] = Yue2LoraTestFiles.From(weightDiff, 8, 4),
            ["diffusion_model.vae2llm.diff_b"] = Yue2LoraTestFiles.From(biasDiff, 8),
        };
        string path = Write("diff", tensors);
        float[] weight = Enumerable.Range(0, 8 * 4).Select(i => i / 10f).ToArray();
        float[] bias = Enumerable.Range(0, 8).Select(i => -i / 10f).ToArray();
        Dictionary<string, Tensor> nar = new()
        {
            ["vae2llm.weight"] = Yue2LoraTestFiles.From(weight, 8, 4),
            ["vae2llm.bias"] = Yue2LoraTestFiles.From(bias, 8),
        };
        Dictionary<string, Tensor> ar = new() { ["model.layers.0.self_attn.o_proj.weight"] = Yue2LoraTestFiles.From(new float[64], 8, 8) };

        // The released geometry is enough: neither the diffs nor the o_proj pair name a fused projection.
        using LoraFile file = LoraFile.Load(path);
        using CpuBackend backend = new();
        using LoraStack stack = new();
        stack.Add(file, 0.5f, 0.25f);
        stack.ApplyToWeights(backend, transformerWeights: nar, textEncoder2Weights: ar);

        Assert.Equal(LoraFormat.Yue2, file.Format);
        AssertClose(weight.Zip(weightDiff, (w, d) => w + 0.5f * d).ToArray(), nar["vae2llm.weight"], "vae2llm.weight");
        AssertClose(bias.Zip(biasDiff, (w, d) => w + 0.5f * d).ToArray(), nar["vae2llm.bias"], "vae2llm.bias");
    }

    [Fact]
    public void AFullWeightDiffOnAFusedProjectionIsRefusedByKey()
    {
        Dictionary<string, Tensor> tensors = new()
        {
            ["text_encoders.model.layers.0.self_attn.qkv_proj.diff"] = Yue2LoraTestFiles.From(new float[16 * 8], 16, 8),
        };
        string path = Write("fused-diff", tensors);
        using SafeTensorsLoader loader = new();
        loader.Load(path);

        NotSupportedException error = Assert.Throws<NotSupportedException>(
            () => Yue2LoraMapper.ParseLayers(loader, Yue2LoraTestFiles.Tiny, out IReadOnlyList<LoraFullWeightDiff> _));
        Assert.Contains("text_encoders.model.layers.0.self_attn.qkv_proj.diff", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnAdapterWithOnlyHalfOfEachPairIsRefusedRatherThanLoadedEmpty()
    {
        Dictionary<string, Tensor> tensors = new()
        {
            ["layers.0.self_attn.q_proj.lora_A"] = Yue2LoraTestFiles.From(new float[2 * 8], 2, 8),
        };
        string path = Write("half", tensors);
        using SafeTensorsLoader loader = new();
        loader.Load(path);

        Assert.Throws<NotSupportedException>(
            () => Yue2LoraMapper.ParseLayers(loader, Yue2LoraTestFiles.Tiny, out IReadOnlyList<LoraFullWeightDiff> _));
    }
}
