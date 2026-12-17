using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>The released int8 language stack on the card with the instrument adapter in its two layouts: the native file and the ComfyUI one, which holds the same factor pairs padded to block-diagonal.
/// The first-step logits of a fixed prompt are compared native against Comfy and set beside two references that say how large a difference is already noise: the difference one BF16 rounding step of the adapter
/// makes (strength 1 against 1 plus 2^-8), and the difference the adapter makes at all (against the base).</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Yue2LoraRealStackCardTests(ITestOutputHelper output)
{
    private const string Checkpoint = @"E:\Models\yue2\checkpoints\yue2_3b_int8_convrot.safetensors";
    private const string Native = @"E:\Models\yue2\loras\mothersuperior-947f2f4b\ar_lora_inst_v3abc.bf16.safetensors";
    private const string Comfy = @"E:\Models\yue2\loras\mothersuperior-947f2f4b\ar_lora_inst_v3abc_comfyui.safetensors";

    /// <summary>A fixed 64-token prompt spread over the vocabulary.</summary>
    private static readonly int[] Prompt = [.. Enumerable.Range(0, 64).Select(i => (i * 7919 + 13) % 60000)];

    private static float[] FirstStepLogits(CudaBackend cuda, string? file, float strength)
    {
        using CheckpointSource source = CheckpointSource.Open(Checkpoint);
        using Yue2Weights weights = Yue2CheckpointConverter.Convert(source.Weights);
        MusicLoadContext context = new()
        {
            Backend = cuda,
            Loras = file is null ? null : new LoraStack { Entries = [new LoraEntry { Model = file, Weight = strength, TextEncoderWeight = strength }] },
        };
        using MergedLoraStack? stack = MusicLoras.Merge(context, "YuE2", weights.Ar, new Dictionary<string, Tensor>());
        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackend(weights.Ar, cuda);
        using Yue2ArLm lm = new(Yue2Config.V1);
        lm.LoadWeights(weights.Ar);
        using IKvCache cache = lm.CreateCache(Prompt.Length + 1);
        float[] logits = Yue2ArLm.AllocateLogits(Yue2Phase.Semantic);
        lm.Forward(cuda, Prompt, posStart: 0, cache, logits, Yue2Phase.Semantic);
        cuda.Sync();
        float[] copy = [.. logits];
        lm.Dispose();
        cuda.FreePreloadedWeights();
        return copy;
    }

    private static (float Largest, int At) Difference(float[] a, float[] b)
    {
        float worst = 0;
        int at = -1;
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(float.IsFinite(a[i]) && float.IsFinite(b[i]), $"logit {i}: {a[i]} vs {b[i]}");
            float d = MathF.Abs(a[i] - b[i]);
            if (d > worst)
            {
                worst = d;
                at = i;
            }
        }
        return (worst, at);
    }

    [CudaPresentFileFact(Checkpoint)]
    [Trait("Category", "GpuIntegration")]
    public void TheNativeAndTheComfyLayoutGiveFirstStepLogitsThatDifferByNoMoreThanOneRoundingStepOfTheAdapter()
    {
        Assert.True(File.Exists(Native) && File.Exists(Comfy));
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        float[] plain = FirstStepLogits(cuda, null, 0f);
        float[] native = FirstStepLogits(cuda, Native, 1f);
        float[] nativeAgain = FirstStepLogits(cuda, Native, 1f);
        float[] comfy = FirstStepLogits(cuda, Comfy, 1f);
        float[] nudged = FirstStepLogits(cuda, Native, 1f + 1f / 256f);
        float largest = plain.Max(MathF.Abs);
        (float repeat, _) = Difference(native, nativeAgain);
        (float layouts, int at) = Difference(native, comfy);
        (float step, _) = Difference(native, nudged);
        (float adapter, _) = Difference(plain, native);
        output.WriteLine($"largest logit {largest:G6}; native run twice {repeat:G4}; native vs Comfy {layouts:G4} (at {at}); native vs adapter 1 + 2^-8 {step:G4}; base vs native {adapter:G4}");
        // The two layouts hold the same delta to the last bit, so only the order of the GEMM sums differs; that must stay well under the effect of the adapter itself.
        Assert.True(layouts <= 4 * Math.Max(step, 1e-3f * largest), $"the layouts differ by {layouts}; one rounding step of the adapter moves the logits by {step}");
        Assert.True(adapter > 20 * layouts, $"the adapter moves the logits by {adapter}, the layouts differ by {layouts}");
    }
}
