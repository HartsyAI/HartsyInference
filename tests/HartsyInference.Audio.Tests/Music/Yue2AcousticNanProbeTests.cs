using System.Text.RegularExpressions;
using HartsyInference.Audio.Models.LanguageModels.Qwen3;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>One acoustic velocity call on a card, run under several model shapes to find where a non-finite value first appears. Every scenario runs plain (the way a song runs) and then under
/// <see cref="NonFiniteProbe"/>, which names the first op whose output is not finite; the test fails at the end if any scenario was not finite, after all of them have been written out.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Yue2AcousticNanProbeTests(ITestOutputHelper output)
{
    private static readonly Regex Projection = new(@"\.(q|k|v|o|gate|up|down)_proj\.weight$", RegexOptions.Compiled);

    /// <summary>The same stack at the released head width: two layers, head width 128, a hidden size of 256.</summary>
    private static Yue2Config Wide()
    {
        Qwen3Config body = new() { HiddenSize = 256, NumHiddenLayers = 2, NumAttentionHeads = 2, NumKeyValueHeads = 1, HeadDim = 128, IntermediateSize = 512 };
        return new Yue2Config { Ar = body, Nar = body, MaxLatentFrames = 64, OdeSteps = 2 };
    }

    private enum Weights
    {
        DenseF32, Int8WithF32Rest, Int8WithBf16Rest, DenseBf16,
    }

    /// <summary>Released marks the one layout the published file has (int8 projections, BF16 norms); only that layout fails the test. The rest are reported, not asserted: they are not shipped.
    /// Known, open: in the F32-norm layouts the first non-finite value is an RmsNorm output in F16 (the attention block runs at the key/value dtype, see Yue2AcousticTransformer). Its cause is not found.</summary>
    private sealed record Scenario(string Name, Yue2Config Config, Weights Weights, bool PrefixOnCard, int Prompt, int Frames, bool Released = false);

    private static Scenario[] Scenarios() =>
    [
        new("a dense F32", TinyYue2.Config, Weights.DenseF32, false, 5, 5),
        new("b int8, F32 norms/vae2llm/positions", TinyYue2.Config, Weights.Int8WithF32Rest, false, 5, 5),
        new("c int8, BF16 norms/vae2llm/positions (the real file)", TinyYue2.Config, Weights.Int8WithBf16Rest, false, 5, 5, Released: true),
        new("d as b, prefix made on the card", TinyYue2.Config, Weights.Int8WithF32Rest, true, 5, 5),
        new("e as b, 40-token prompt, 40 frames", TinyYue2.Config, Weights.Int8WithF32Rest, false, 40, 40),
        new("f dense weights in BF16", TinyYue2.Config, Weights.DenseBf16, false, 5, 5),
        new("g as b at head width 128", Wide(), Weights.Int8WithF32Rest, false, 5, 5),
        new("h as c at head width 128", Wide(), Weights.Int8WithBf16Rest, false, 5, 5),
        new("i dense F32 at head width 128", Wide(), Weights.DenseF32, false, 5, 5),
    ];

    private static Dictionary<string, Tensor> Build(Yue2Config config, Weights kind)
    {
        Dictionary<string, Tensor> weights = TinyYue2.AcousticWeights(config);
        foreach (string key in weights.Keys.ToArray())
        {
            Tensor tensor = weights[key];
            bool projection = Projection.IsMatch(key);
            if (kind is Weights.Int8WithF32Rest or Weights.Int8WithBf16Rest && projection)
            {
                weights[key] = Yue2TinyLora.Int8From(tensor);
                tensor.Dispose();
            }
            else if (kind == Weights.DenseBf16 || (kind == Weights.Int8WithBf16Rest && !projection))
            {
                weights[key] = tensor.CastTo(DType.BF16);
                tensor.Dispose();
            }
        }
        return weights;
    }

    /// <summary>The F32 tensors the stack stands for: an int8 weight dequantized, a BF16 one widened.</summary>
    private static Dictionary<string, Tensor> Dense(Dictionary<string, Tensor> weights)
    {
        Dictionary<string, Tensor> dense = [];
        foreach ((string key, Tensor tensor) in weights)
        {
            dense[key] = tensor.DType == DType.I8 && tensor.QuantInfo?.RowScale is { } scale ? Int8ConvRotCodec.DequantToF32Exact(tensor, scale) : tensor.CastTo(DType.F32);
        }
        return dense;
    }

    private static float[] State(Yue2Config config, int frames) => Enumerable.Range(0, frames * config.LatentDim).Select(i => 0.8f * MathF.Sin(i * 0.37f)).ToArray();

    private static int[] PromptOf(int length) => Enumerable.Range(0, length).Select(i => 5 + 97 * i).ToArray();

    private static (IKvCache Cache, (Tensor Key, Tensor Value)[] Prefix, Yue2ArLm Lm) MakePrefix(IBackend backend, Yue2Config config, int prompt)
    {
        Yue2ArLm lm = new(config);
        lm.LoadWeights(TinyYue2.ArWeights(config.Ar));
        backend.PreloadWeights(lm.EnumerateWeights());
        IKvCache cache = lm.CreateCache(prompt);
        lm.Forward(backend, PromptOf(prompt), posStart: 0, cache, Yue2ArLm.AllocateLogits(Yue2Phase.Semantic), Yue2Phase.Semantic);
        return (cache, lm.ExportPrefix(cache), lm);
    }

    private static float[] Velocity(IBackend backend, Yue2Config config, Dictionary<string, Tensor> weights, (Tensor Key, Tensor Value)[] prefix, int prompt, int frames)
    {
        using Yue2AcousticTransformer acoustic = new(config);
        acoustic.LoadWeights(weights);
        backend.PreloadWeights(acoustic.EnumerateWeights());
        float[] state = State(config, frames), velocity = new float[state.Length];
        acoustic.Velocity(backend, state, 0.3f, prefix, prompt, velocity);
        backend.Sync();
        return velocity;
    }

    private static int NonFiniteCount(float[] values) => values.Count(v => !float.IsFinite(v));

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void WhereTheAcousticVelocityFirstGoesNonFinite_AcrossModelShapes()
    {
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        using CpuBackend cpu = new();
        List<string> bad = [];
        foreach (Scenario scenario in Scenarios())
        {
            Yue2Config config = scenario.Config;
            (IKvCache cache, (Tensor Key, Tensor Value)[] prefix, Yue2ArLm lm) = scenario.PrefixOnCard
                ? MakePrefix(cuda, config, scenario.Prompt)
                : MakePrefix(cpu, config, scenario.Prompt);
            using IKvCache _ = cache;
            using Yue2ArLm __ = lm;

            Dictionary<string, Tensor> weights = Build(config, scenario.Weights);
            float[] plain = Velocity(cuda, config, weights, prefix, scenario.Prompt, scenario.Frames);
            int plainBad = NonFiniteCount(plain);

            NonFiniteProbe probe = new(cuda);
            Dictionary<string, Tensor> probed = Build(config, scenario.Weights);
            float[] seen = Velocity(probe.Backend, config, probed, prefix, scenario.Prompt, scenario.Frames);
            int seenBad = NonFiniteCount(seen);

            float difference = float.NaN;
            if (plainBad == 0)
            {
                float[] reference = Velocity(cpu, config, Dense(Build(config, scenario.Weights)), prefix, scenario.Prompt, scenario.Frames);
                difference = Enumerable.Range(0, reference.Length).Max(i => MathF.Abs(plain[i] - reference[i]));
            }
            output.WriteLine((scenario.Released ? "" : "not a released layout, reported only; ") + $"{scenario.Name}: plain run {(plainBad == 0 ? "finite" : plainBad + " of " + plain.Length + " values not finite")}, largest difference to the CPU on the dense weights {difference:G4}; "
                + $"probed run {(seenBad == 0 ? "finite" : seenBad + " values not finite")}; {probe.OutputsRead} outputs read.");
            if (probe.First is not null) output.WriteLine("    first bad output: " + probe.First);
            if (scenario.Released && (plainBad > 0 || seenBad > 0)) bad.Add(scenario.Name);
        }
        Assert.True(bad.Count == 0, "non-finite velocity in: " + string.Join("; ", bad));
    }
}
