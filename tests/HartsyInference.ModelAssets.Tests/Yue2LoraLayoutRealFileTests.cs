using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The two layouts of the published instrument adapter, the native bare file and the ComfyUI file with fused projections, are the same 196 factor pairs. This reads both real files and
/// asks what the engine makes of each: the weight-space delta of every split weight as the merge computes it, and the merged BF16 weights of one layer. Local files only.</summary>
public sealed class Yue2LoraLayoutRealFileTests(ITestOutputHelper output)
{
    private const string Folder = @"E:\Models\yue2\loras\mothersuperior-947f2f4b\";
    private const string Native = Folder + "ar_lora_inst_v3abc.bf16.safetensors";
    private const string Comfy = Folder + "ar_lora_inst_v3abc_comfyui.safetensors";
    private const string Checkpoint = @"E:\Models\yue2\checkpoints\yue2_3b_bf16.safetensors";

    /// <summary>The delta <c>scale · Up · Down</c> of one split weight, as the merge computes it on the CPU.</summary>
    private static Tensor Delta(LoraLayer layer, CpuBackend cpu)
    {
        Tensor delta = layer.Delta.ComputeF32(cpu);
        float scale = layer.Delta.Scale;
        foreach (ref float value in delta.AsSpan<float>())
        {
            value *= scale;
        }
        return delta;
    }

    /// <summary>F32 rounding of one low-rank sum: the delta the engine computed against the same product worked out in double on a sample of its entries.</summary>
    private static double RoundingNoise(LoraLayer layer, Tensor got)
    {
        using Tensor up = layer.LoraUp.CastTo(DType.F32);
        using Tensor down = layer.LoraDown.CastTo(DType.F32);
        int rank = (int)up.Shape[1], inCols = (int)down.Shape[1];
        ReadOnlySpan<float> u = up.AsReadOnlySpan<float>(), d = down.AsReadOnlySpan<float>(), engine = got.AsReadOnlySpan<float>();
        double worst = 0;
        for (int row = 0; row < up.Shape[0]; row += 211)
        {
            for (int col = 0; col < inCols; col += 97)
            {
                double sum = 0;
                for (int r = 0; r < rank; r++)
                {
                    sum += (double)u[row * rank + r] * d[r * inCols + col];
                }
                worst = Math.Max(worst, Math.Abs(sum * layer.Delta.Scale - engine[row * inCols + col]));
            }
        }
        return worst;
    }

    [PresentFileFact(Native)]
    [Trait("Category", "Integration")]
    public void BothLayoutsGiveTheSameDeltaForEveryOneOfTheSplitWeights()
    {
        Assert.True(File.Exists(Comfy), Comfy);
        using CpuBackend cpu = new();
        using LoraFile native = LoraFile.Load(Native), comfy = LoraFile.Load(Comfy);
        Assert.Equal(LoraFormat.Yue2, native.Format);
        Assert.Equal(LoraFormat.Yue2, comfy.Format);
        Assert.Equal(196, native.Layers.Count);
        Dictionary<string, LoraLayer> comfyLayers = comfy.Layers.ToDictionary(layer => layer.TargetKey);
        Assert.Equal(native.Layers.Select(l => l.TargetKey).Order(), comfyLayers.Keys.Order());

        double worst = 0, largest = 0, nativeNoise = 0, comfyNoise = 0;
        string worstKey = "";
        int maxNativeRank = 0, maxComfyRank = 0;
        foreach (LoraLayer a in native.Layers)
        {
            LoraLayer b = comfyLayers[a.TargetKey];
            maxNativeRank = Math.Max(maxNativeRank, a.Rank);
            maxComfyRank = Math.Max(maxComfyRank, b.Rank);
            using Tensor x = Delta(a, cpu), y = Delta(b, cpu);
            ReadOnlySpan<float> xs = x.AsReadOnlySpan<float>(), ys = y.AsReadOnlySpan<float>();
            Assert.Equal(xs.Length, ys.Length);
            double keyWorst = 0;
            for (int i = 0; i < xs.Length; i++)
            {
                keyWorst = Math.Max(keyWorst, Math.Abs(xs[i] - ys[i]));
                largest = Math.Max(largest, Math.Abs(xs[i]));
            }
            if (keyWorst > worst)
            {
                worst = keyWorst;
                worstKey = a.TargetKey;
            }
            nativeNoise = Math.Max(nativeNoise, RoundingNoise(a, x));
            comfyNoise = Math.Max(comfyNoise, RoundingNoise(b, y));
        }
        output.WriteLine($"196 split weights; the ranks the engine sees: native up to {maxNativeRank}, Comfy up to {maxComfyRank}.");
        output.WriteLine($"largest |delta| {largest:G6}; largest difference native vs Comfy {worst:G4} (weight {worstKey}); F32 rounding against double: native {nativeNoise:G4}, Comfy {comfyNoise:G4}.");
        Assert.True(worst <= 4 * Math.Max(nativeNoise, comfyNoise) + 1e-7 * largest, $"the layouts differ by {worst}, rounding noise is {Math.Max(nativeNoise, comfyNoise)}");
    }

    private static Tensor Own(Tensor view)
    {
        Tensor copy = new(view.Shape, view.DType);
        view.AsReadOnlySpan<byte>().CopyTo(copy.AsSpan<byte>());
        return copy;
    }

    /// <summary>The seven split weights of the language stack's layer <paramref name="layer"/>, owned BF16 copies cut from the released fused ones.</summary>
    private static Dictionary<string, Tensor> Layer(CheckpointSource source, int layer)
    {
        string prefix = $"text_encoders.model.layers.{layer}.";
        Tensor qkv = source.Weights[prefix + "self_attn.qkv_proj.weight"], gateUp = source.Weights[prefix + "mlp.gate_up_proj.weight"];
        string own = $"model.layers.{layer}.";
        return new Dictionary<string, Tensor>
        {
            [own + "self_attn.q_proj.weight"] = Own(qkv.SliceRows(0, 2048)),
            [own + "self_attn.k_proj.weight"] = Own(qkv.SliceRows(2048, 1024)),
            [own + "self_attn.v_proj.weight"] = Own(qkv.SliceRows(3072, 1024)),
            [own + "self_attn.o_proj.weight"] = Own(source.Weights[prefix + "self_attn.o_proj.weight"]),
            [own + "mlp.gate_proj.weight"] = Own(gateUp.SliceRows(0, 6144)),
            [own + "mlp.up_proj.weight"] = Own(gateUp.SliceRows(6144, 6144)),
            [own + "mlp.down_proj.weight"] = Own(source.Weights[prefix + "mlp.down_proj.weight"]),
        };
    }

    private static Dictionary<string, Tensor> Merged(string lora, CheckpointSource source, int layer, CpuBackend cpu, float strength)
    {
        Dictionary<string, Tensor> weights = Layer(source, layer);
        using LoraFile file = LoraFile.Load(lora);
        using LoraStack stack = new();
        stack.Add(file, strength, strength);
        int merged = stack.ApplyToWeights(cpu, transformerWeights: new Dictionary<string, Tensor>(), textEncoder2Weights: weights);
        Assert.Equal(7, merged);
        // The stack owns the merged tensors and frees them with itself, so the caller gets copies.
        return weights.ToDictionary(entry => entry.Key, entry => Own(entry.Value));
    }

    [PresentFileFact(Checkpoint)]
    [Trait("Category", "Integration")]
    public void BothLayoutsMergeIntoTheSameBf16WeightsOfARealLayer()
    {
        Assert.True(File.Exists(Native) && File.Exists(Comfy));
        using CpuBackend cpu = new();
        using CheckpointSource source = CheckpointSource.Open(Checkpoint);
        foreach (int layer in new[] { 0, 13, 27 })
        {
            Dictionary<string, Tensor> plain = Layer(source, layer);
            Dictionary<string, Tensor> native = Merged(Native, source, layer, cpu, 1f);
            Dictionary<string, Tensor> comfy = Merged(Comfy, source, layer, cpu, 1f);
            foreach ((string key, Tensor a) in native)
            {
                using Tensor x = a.CastTo(DType.F32), y = comfy[key].CastTo(DType.F32), w = plain[key].CastTo(DType.F32);
                float movedBy = 0, worst = 0, heaviest = 0;
                int differing = 0;
                ReadOnlySpan<float> xs = x.AsReadOnlySpan<float>(), ys = y.AsReadOnlySpan<float>(), ws = w.AsReadOnlySpan<float>();
                for (int i = 0; i < xs.Length; i++)
                {
                    movedBy = Math.Max(movedBy, Math.Abs(xs[i] - ws[i]));
                    heaviest = Math.Max(heaviest, Math.Abs(ws[i]));
                    float d = Math.Abs(xs[i] - ys[i]);
                    if (d > 0)
                    {
                        differing++;
                    }
                    worst = Math.Max(worst, d);
                }
                output.WriteLine($"layer {layer} {key}: merge moves the BF16 weight by up to {movedBy:G4}; native vs Comfy differ in {differing} of {xs.Length} entries, by up to {worst:G4}");
                // One BF16 step of the largest weight is the most a different summation order can move a merged entry.
                float step = heaviest / 128f;
                Assert.True(worst <= step, $"{key}: {worst} is more than one BF16 step ({step})");
            }
        }
    }
}
