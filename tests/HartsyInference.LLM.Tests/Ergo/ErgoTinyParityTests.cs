using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Ergo;
using HartsyInference.LLM.Transformer;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ergo;

/// <summary>The engine's Ergo path (<see cref="ErgoHfLoader"/> and <see cref="GenericTransformer"/>) against transformers' <c>ErgoForCausalLM</c> on a tiny checkpoint in Amazon's native layout
/// (<c>tools/ergo-reference/make_tiny.py</c>, transformers at the pinned commit): 8 layers (two global), window 8, 8 experts with top-3 routing, a nonzero router bias, non-unit norm rows,
/// residual gates beyond ±7, and an all-zero expert. The engine runs in F32 on the BF16-rounded weights, which is what the reference's float32 run computes; the largest difference measured is 5e-6.</summary>
public sealed class ErgoTinyParityTests(ITestOutputHelper output)
{
    private const float StreamBound = 5e-5f;
    private const float LogitBound = 5e-5f;

    private static string Dir(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", "tiny", name);

    private static (long[] Shape, float[] Data) Npy(string mode, string file) => NpyReader.ReadFloat32(Path.Combine(Dir("reference"), mode, file));

    private static JsonElement Meta()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir("reference"), "meta.json")));
        return document.RootElement.Clone();
    }

    private static int[] Tokens() => [.. Meta().GetProperty("tokens").EnumerateArray().Select(static t => t.GetInt32())];

    private static float MaxDifference(ReadOnlySpan<float> want, ReadOnlySpan<float> got)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        for (int i = 0; i < want.Length; i++) worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        return worst;
    }

    private sealed class Engine : IDisposable
    {
        public readonly ErgoHfLoader Loader;
        public readonly GenericTransformer Model;
        public readonly CpuBackend Backend = new();

        public Engine(string layout, bool widen = true, Func<TransformerConfig, TransformerConfig>? alter = null, float gateFloor = 0f)
        {
            Loader = ErgoHfLoader.Load(Dir(layout), new ErgoLoadOptions { WidenToF32 = widen, ResidualAlphaSquaredFloor = gateFloor });
            Model = alter is null ? Loader.CreateTransformer() : Loader.CreateTransformer(alter(Loader.Transformer));
        }

        public int Layers => Loader.Config.NumHiddenLayers;

        public void Dispose()
        {
            Model.Dispose();
            Backend.Dispose();
            Loader.Dispose();
        }
    }

    [Theory]
    [InlineData("bf16")]
    [InlineData("mxfp4")]
    public void Prefill_MatchesTransformers_AtEveryLayerAndInTheLogits(string layout)
    {
        using Engine engine = new(layout);
        int[] tokens = Tokens();
        Dictionary<int, float[]> layers = [];
        using KvCache cache = new(engine.Layers, 1, engine.Loader.Config.NumKeyValueHeads, engine.Loader.Config.HeadDim);

        using Tensor hidden = engine.Model.ForwardStaged(LlmPlacement.Single(engine.Backend, engine.Layers), tokens, 0, cache,
            layerTap: (i, h) => layers[i] = h.AsReadOnlySpan<float>().ToArray());
        using Tensor logits = engine.Model.ProjectLogits(engine.Backend, hidden, tokens.Length);

        for (int i = 0; i < engine.Layers; i++)
        {
            float worst = MaxDifference(Npy("f32", $"layer_{i}.npy").Data, layers[i]);
            output.WriteLine($"{layout} layer {i}: largest difference {worst:E2}");
            Assert.True(worst <= StreamBound, $"{layout}: layer {i} differs from transformers by {worst:E3}, bound {StreamBound:E1}.");
        }
        Assert.True(MaxDifference(Npy("f32", "final_hidden.npy").Data, hidden.AsReadOnlySpan<float>()) <= StreamBound, $"{layout}: the final hidden state differs.");
        float logitWorst = MaxDifference(Npy("f32", "logits.npy").Data, logits.AsReadOnlySpan<float>());
        output.WriteLine($"{layout} logits: largest difference {logitWorst:E2}");
        Assert.True(logitWorst <= LogitBound, $"{layout}: logits differ from transformers by {logitWorst:E3}, bound {LogitBound:E1}.");
    }

    [Theory]
    [InlineData("bf16")]
    [InlineData("mxfp4")]
    public void CachedDecode_MatchesTransformers_AcrossTheWindowBoundary(string layout)
    {
        using Engine engine = new(layout);
        int[] tokens = Tokens();
        int prefill = Meta().GetProperty("prefill").GetInt32();
        (long[] shape, float[] reference) = Npy("f32", "decode_logits.npy");
        int vocab = (int)shape[1];
        LlmPlacement placement = LlmPlacement.Single(engine.Backend, engine.Layers);
        using KvCache cache = new(engine.Layers, 1, engine.Loader.Config.NumKeyValueHeads, engine.Loader.Config.HeadDim);

        for (int step = 0; step <= tokens.Length - prefill; step++)
        {
            ReadOnlySpan<int> chunk = step == 0 ? tokens.AsSpan(0, prefill) : tokens.AsSpan(prefill + step - 1, 1);
            using Tensor hidden = engine.Model.ForwardStaged(placement, chunk, step == 0 ? 0 : prefill + step - 1, cache);
            using Tensor logits = engine.Model.ProjectLogits(engine.Backend, hidden, chunk.Length);
            ReadOnlySpan<float> last = logits.AsReadOnlySpan<float>()[((chunk.Length - 1) * vocab)..];
            float worst = MaxDifference(reference.AsSpan(step * vocab, vocab), last);
            Assert.True(worst <= LogitBound, $"{layout}: cached step {step} (position {(step == 0 ? prefill - 1 : prefill + step - 1)}) differs from transformers by {worst:E3}, bound {LogitBound:E1}.");
        }
    }

    [Fact]
    public void TheMxfp4AndBf16Checkpoints_HoldTheSameWeights_SoTheirOutputsAgree()
    {
        int[] tokens = Tokens();
        float[] ofBf16, ofMxfp4;
        using (Engine a = new("bf16"))
        {
            using KvCache cache = new(a.Layers, 1, a.Loader.Config.NumKeyValueHeads, a.Loader.Config.HeadDim);
            using Tensor hidden = a.Model.ForwardStaged(LlmPlacement.Single(a.Backend, a.Layers), tokens, 0, cache);
            ofBf16 = hidden.AsReadOnlySpan<float>().ToArray();
        }
        using (Engine b = new("mxfp4"))
        {
            using KvCache cache = new(b.Layers, 1, b.Loader.Config.NumKeyValueHeads, b.Loader.Config.HeadDim);
            using Tensor hidden = b.Model.ForwardStaged(LlmPlacement.Single(b.Backend, b.Layers), tokens, 0, cache);
            ofMxfp4 = hidden.AsReadOnlySpan<float>().ToArray();
        }

        Assert.True(MaxDifference(ofBf16, ofMxfp4) <= 1e-5f);
    }

    [Fact]
    public void TheMxfp4Experts_AreViewsOfTheMappedStacks_NotCopies()
    {
        using ErgoHfLoader loader = ErgoHfLoader.Load(Dir("mxfp4"), new ErgoLoadOptions { WidenToF32 = true });

        Assert.Equal(7, loader.PackedExperts.Count);
        Assert.All(loader.PackedExperts.Values, experts => Assert.Equal(loader.Config.NumExperts, experts.Count));
        Assert.All(loader.PackedExperts.Values.SelectMany(static e => e), expert =>
        {
            Assert.Null(expert.Gate);
            Assert.Equal(DType.U8, expert.Up.Packed.DType);
            Assert.Equal(new TensorShape(96, 32), expert.Up.Packed.Shape);
            Assert.Equal(new TensorShape(64, 48), expert.Down.Packed.Shape);
        });
        // Neighbouring experts are adjacent in the stack: one up_proj stack is one allocation of E x 96 x 32 bytes.
        unsafe
        {
            IReadOnlyList<HartsyInference.LLM.Transformer.Quant.PackedMxfp4Expert> layer = loader.PackedExperts[1];
            Assert.Equal((long)layer[0].Up.Packed.DataPointer + 96 * 32, (long)layer[1].Up.Packed.DataPointer);
        }
    }

    [Fact]
    public void ABf16Checkpoint_TooLargeForPerExpertCopies_IsRefusedByName()
    {
        HartsyInference.Core.Exceptions.HartsyInferenceException ex = Assert.Throws<HartsyInference.Core.Exceptions.HartsyInferenceException>(
            () => ErgoHfLoader.Load(Dir("bf16"), new ErgoLoadOptions { MaxExpertCopyBytes = 1024 }));

        Assert.Contains("budget", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TheCopyBudget_CountsEveryMoeLayerTogether()
    {
        // One layer's per-expert copies are 8 x 64 x 96 x 2 x 2 bytes = 196608; seven MoE layers need 1376256. A budget that holds one layer but not seven must refuse.
        HartsyInference.Core.Exceptions.HartsyInferenceException ex = Assert.Throws<HartsyInference.Core.Exceptions.HartsyInferenceException>(
            () => ErgoHfLoader.Load(Dir("bf16"), new ErgoLoadOptions { MaxExpertCopyBytes = 300_000 }));

        Assert.Contains("7 MoE layers", ex.Message, StringComparison.Ordinal);
    }

    // The MXFP4 parity above proves the engine reads the nibble order and scale layout make_tiny.py writes (low nibble = even column, E8M0 bias 127, scales [E, out, in/32]); that those are the
    // bytes Amazon's repo holds is checked against the real BF16 repo in phase 8, not here.

    // Negative controls: each wrong convention must move the result far past the bounds above (measured 7.7e-2 to 4.3e0 against a bound of 5e-5), or the parity numbers would not be evidence.
    private float PrefillLogitDifference(Engine engine)
    {
        int[] tokens = Tokens();
        using KvCache cache = new(engine.Layers, 1, engine.Loader.Config.NumKeyValueHeads, engine.Loader.Config.HeadDim);
        using Tensor hidden = engine.Model.ForwardStaged(LlmPlacement.Single(engine.Backend, engine.Layers), tokens, 0, cache);
        using Tensor logits = engine.Model.ProjectLogits(engine.Backend, hidden, tokens.Length);
        return MaxDifference(Npy("f32", "logits.npy").Data, logits.AsReadOnlySpan<float>());
    }

    [Theory]
    [InlineData("window 7")]
    [InlineData("window 9")]
    [InlineData("split-half rope")]
    [InlineData("rope on global layers")]
    [InlineData("no expert output norm")]
    [InlineData("ReLU instead of ReLU squared")]
    [InlineData("gate floor 1e-3")]
    public void AWrongConvention_IsFarOutsideTheParityBounds(string control) => AssertControl("bf16", control);

    [Theory]
    [InlineData("window 7")]
    [InlineData("rope on global layers")]
    [InlineData("no expert output norm")]
    public void AWrongConvention_IsFarOutsideTheParityBounds_OnThePackedExpertsToo(string control) => AssertControl("mxfp4", control);

    private void AssertControl(string layout, string control)
    {
        Func<TransformerConfig, TransformerConfig>? alter = control switch
        {
            "window 7" => static c => c with { SlidingWindow = 7 },
            "window 9" => static c => c with { SlidingWindow = 9 },
            "split-half rope" => static c => c with { Rope = RopeStyle.SplitHalf },
            "rope on global layers" => static c => c with { NoRopeOnGlobalLayers = false },
            "no expert output norm" => static c => c with { Moe = c.Moe! with { ExpertOutputNorm = ExpertOutputNorm.None } },
            "ReLU instead of ReLU squared" => static c => c with { Activation = ActivationKind.Relu, Moe = c.Moe! with { Activation = ActivationKind.Relu } },
            _ => null,
        };
        using Engine engine = new(layout, alter: alter, gateFloor: control == "gate floor 1e-3" ? 1e-3f : 0f);

        float worst = PrefillLogitDifference(engine);

        output.WriteLine($"{control}: largest logit difference {worst:E2}");
        Assert.True(worst > 20 * LogitBound, $"'{control}' should break parity, but the logits differ by only {worst:E3}.");
    }

    [Fact]
    public void TheBf16Reference_DiffersFromTheExactRun_ByWhatItsRoundingCosts_WhichIsMeasuredNotClaimedAsParity()
    {
        using Engine engine = new("bf16");
        int[] tokens = Tokens();
        using KvCache cache = new(engine.Layers, 1, engine.Loader.Config.NumKeyValueHeads, engine.Loader.Config.HeadDim);
        using Tensor hidden = engine.Model.ForwardStaged(LlmPlacement.Single(engine.Backend, engine.Layers), tokens, 0, cache);
        using Tensor logits = engine.Model.ProjectLogits(engine.Backend, hidden, tokens.Length);
        (long[] shape, float[] reference) = Npy("bf16", "logits.npy");
        int vocab = (int)shape[1];

        float gap = MaxDifference(reference, logits.AsReadOnlySpan<float>());
        int sameNextToken = 0;
        for (int p = 0; p < tokens.Length; p++)
            if (reference.AsSpan(p * vocab, vocab).IndexOfMax() == logits.AsReadOnlySpan<float>().Slice(p * vocab, vocab).IndexOfMax()) sameNextToken++;

        output.WriteLine($"engine (exact) vs the BF16 reference: largest logit difference {gap:E2}, same next token at {sameNextToken} of {tokens.Length} positions");
        // The reference rounds each branch input and projection to BF16 and the engine's activations are F32. On a tiny random model that gap is large (a near-tie in the router can pick another expert),
        // so it is recorded here, not bounded tightly: it must exist (the two runs are not the same computation) and stay finite. Rounding the engine's branch boundaries to BF16 is not implemented.
        Assert.True(float.IsFinite(gap) && gap < 10f, $"{gap:E3}");
        // Measured 15 of 16; a wrong convention moves far more than one next-token pick.
        Assert.True(sameNextToken >= 13, $"only {sameNextToken} of {tokens.Length} next tokens agree with the BF16 reference");
    }

    [Fact]
    public void BfloatWeightsKeptAsStored_GiveTheSameResultAsWidenedOnes()
    {
        using Engine widened = new("bf16", widen: true);
        using Engine stored = new("bf16", widen: false);

        float gap = MaxDifference(PrefillLogits(widened), PrefillLogits(stored));

        output.WriteLine($"stored BF16 vs widened F32 weights: largest logit difference {gap:E2}");
        Assert.True(gap <= 1e-4f, $"{gap:E3}");
    }

    private static float[] PrefillLogits(Engine engine)
    {
        int[] tokens = Tokens();
        using KvCache cache = new(engine.Layers, 1, engine.Loader.Config.NumKeyValueHeads, engine.Loader.Config.HeadDim);
        using Tensor hidden = engine.Model.ForwardStaged(LlmPlacement.Single(engine.Backend, engine.Layers), tokens, 0, cache);
        using Tensor logits = engine.Model.ProjectLogits(engine.Backend, hidden, tokens.Length);
        return logits.AsReadOnlySpan<float>().ToArray();
    }
}

internal static class SpanArgmax
{
    public static int IndexOfMax(this ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++) if (values[i] > values[best]) best = i;
        return best;
    }
}
