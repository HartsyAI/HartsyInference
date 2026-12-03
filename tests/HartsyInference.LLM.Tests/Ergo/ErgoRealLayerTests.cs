using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Ergo;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ergo;

/// <summary>One real MoE layer of Amazon's MXFP4 checkpoint (layer 1, in <c>model-00003-of-00065.safetensors</c>, 9.7 GB) through the engine against transformers' own modules loaded with the same weights
/// (<c>tools/ergo-reference/layer_stream.py</c>: float32, only the routed experts the router selects dequantized). The input is 5 random positions; the references are committed (0.7 MB).
/// Needs <c>HARTSY_ERGO_LAYER_SHARD</c> to name the shard file, with the checkpoint's <c>config.json</c> and <c>model.safetensors.index.json</c> beside it; skipped otherwise.</summary>
public sealed class ErgoRealLayerTests(ITestOutputHelper output)
{
    private static string Ref(int layer, string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", $"layer{layer}", name);

    [RealWeightsFact("HARTSY_ERGO_LAYER_SHARD")]
    public void RealLayerOne_MatchesTransformers_OnTheCpu()
    {
        using CpuBackend cpu = new();
        RunLayer(cpu, "cpu", 1, 1e-4f);
    }

    [RealWeightsFact("HARTSY_ERGO_LAYER_SHARD")]
    [Trait("Category", "GpuIntegration")]
    public void RealLayerOne_MatchesTransformers_OnCuda()
    {
        if (!HartsyInference.Cuda.CudaContext.IsAvailable()) { output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        using HartsyInference.Cuda.CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        // CUDA's default GEMMs round dense operands, so the bound is the rounding one rather than the CPU's.
        RunLayer(cuda, "cuda", 1, 2e-2f);
    }

    /// <summary>Layer 3 is the first global layer: no RoPE and no window. Its shard (<c>model-00005-of-00065.safetensors</c>) must be beside the first one.</summary>
    [RealWeightsFact("HARTSY_ERGO_LAYER_SHARD")]
    public void RealGlobalLayerThree_MatchesTransformers_OnTheCpu()
    {
        string shard = Path.Combine(Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_ERGO_LAYER_SHARD"))!, "model-00005-of-00065.safetensors");
        if (!File.Exists(shard)) { output.WriteLine($"SKIPPED: {shard} is not there"); return; }
        using CpuBackend cpu = new();
        RunLayer(cpu, "cpu", 3, 1e-4f);
    }

    /// <summary>Layer 0 is the dense ReLU-squared layer (width 32768). Its shard (<c>model-00002-of-00065.safetensors</c>, 1.4 GB) must be beside the first one.</summary>
    [RealWeightsFact("HARTSY_ERGO_LAYER_SHARD")]
    public void RealDenseLayerZero_MatchesTransformers_OnTheCpu()
    {
        string shard = Path.Combine(Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_ERGO_LAYER_SHARD"))!, "model-00002-of-00065.safetensors");
        if (!File.Exists(shard)) { output.WriteLine($"SKIPPED: {shard} is not there"); return; }
        using CpuBackend cpu = new();
        RunLayer(cpu, "cpu", 0, 1e-4f);
    }

    private void RunLayer(HartsyInference.Core.Backends.IBackend backend, string label, int layer, float relativeBound)
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_ERGO_LAYER_SHARD"))!;
        (long[] shape, float[] input) = NpyReader.ReadFloat32(Ref(layer, "input.npy"));
        (_, float[] want) = NpyReader.ReadFloat32(Ref(layer, "layer_output.npy"));
        int t = (int)shape[0], hidden = (int)shape[1];
        using ErgoHfLoader loader = ErgoHfLoader.LoadLayers(directory, firstLayer: layer, count: 1, new ErgoLoadOptions { WidenToF32 = true });
        using GenericTransformer model = loader.CreateTransformer();
        using KvCache cache = new(1, 1, loader.Config.NumKeyValueHeads, loader.Config.HeadDim);
        using Tensor embeds = new(new TensorShape(1, t, hidden), DType.F32);
        input.CopyTo(embeds.AsSpan<float>());

        using Tensor output_ = model.ForwardEmbeds(backend, embeds, t, 0, cache, applyFinalNorm: false);

        ReadOnlySpan<float> got = output_.AsReadOnlySpan<float>();
        Assert.Equal(want.Length, got.Length);
        float worst = 0, largest = 0;
        double dot = 0, a = 0, b = 0;
        for (int i = 0; i < want.Length; i++)
        {
            worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
            largest = MathF.Max(largest, MathF.Abs(want[i]));
            dot += (double)want[i] * got[i];
            a += (double)want[i] * want[i];
            b += (double)got[i] * got[i];
        }
        double cosine = dot / Math.Sqrt(a * b);
        output.WriteLine($"{label}: layer {layer} on real weights: largest difference {worst:E3} against a largest value of {largest:F2}, cosine {cosine:F8}");
        Assert.True(cosine >= 0.9999, $"cosine {cosine}");
        Assert.True(worst <= relativeBound * largest, $"largest difference {worst:E3} against {largest}");
    }
}
