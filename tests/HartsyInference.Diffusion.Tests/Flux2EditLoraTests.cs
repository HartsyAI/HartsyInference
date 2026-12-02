using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A LoRA on the FLUX.2 reference-edit path Open Vision Banana runs on, on a tiny random checkpoint. The recipe merges the
/// request's LoRAs into the converted weights with <see cref="RecipeLoraMerge"/> before <c>LoadWeights</c>; these tests repeat that
/// sequence (the recipe itself needs the Qwen3 encoder and the VAE) and compare the merged transformer against one built from
/// weights merged by hand in double precision. The adapters carry the diffusers/PEFT names a FLUX.2 Klein LoRA ships under. No real
/// Klein or Open Vision Banana adapter was run here.</summary>
public sealed unsafe class Flux2EditLoraTests : IDisposable
{
    private const int Hidden = IrisZTestData.Hidden;
    private const int Mlp = IrisZTestData.Mlp;
    private const int Channels = IrisZTestData.Channels;
    private const int Context = IrisZTestData.Context;
    private const int GridHeight = 2;
    private const int GridWidth = 3;
    private const int TextLength = 5;
    private const int Size = 32;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"flux2_edit_lora_tests_{Guid.NewGuid():N}");
    private readonly List<Tensor> _owned = [];
    private readonly Random _rng = new(4321);
    private readonly IDisposable _f32 = KnobProfile.Create("ovb-lora-test").With(EngineKnobs.DitF16, false).Push();

    public Flux2EditLoraTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _f32.Dispose();
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    /// <summary>The module names a Klein LoRA addresses on the converted tiny checkpoint, with each weight's [out, in]: the double
    /// block's image and text attention (including <c>to_out.0</c> and the text stream's <c>to_add_out</c>), the MLP's output
    /// projection, and a single block's split projection and fused output.</summary>
    private static readonly (string Module, int Out, int In)[] KleinModules =
    [
        ("transformer_blocks.0.attn.to_q", Hidden, Hidden),
        ("transformer_blocks.0.attn.to_out.0", Hidden, Hidden),
        ("transformer_blocks.0.attn.add_v_proj", Hidden, Hidden),
        ("transformer_blocks.0.attn.to_add_out", Hidden, Hidden),
        ("transformer_blocks.0.ff.linear_out", Hidden, Mlp),
        ("single_transformer_blocks.0.attn.to_k", Hidden, Hidden),
        ("single_transformer_blocks.1.attn.to_out", Hidden, Hidden + Mlp),
    ];

    [Fact]
    public void AKleinNamedLoraIsDetectedAsFlux2AndEveryModuleLandsOnAConvertedWeight()
    {
        string path = SaveKlein("klein", KleinModules);

        using LoraFile file = LoraFile.Load(path);
        // ff.linear_out is a FLUX.2-only module, so the file is read by the FLUX.2 mapper.
        Assert.Equal(LoraFormat.Flux2, file.Format);
        Assert.Equal(KleinModules.Length, file.Layers.Count);

        Dictionary<string, Tensor> converted = IrisZTestData.Converted(zeroModality: true);
        foreach (LoraLayer layer in file.Layers)
            Assert.True(converted.ContainsKey(layer.TargetKey), $"{layer.TargetKey} is not a converted FLUX.2 weight");
    }

    [Fact]
    public void TheMergedWeightsEqualTheHandMergedOnesAndEverythingElseIsTheSameTensor()
    {
        string path = SaveKlein("klein", KleinModules);
        const float strength = 0.7f;
        Dictionary<string, Tensor> weights = IrisZTestData.Converted(zeroModality: true);
        Dictionary<string, Tensor> untouched = new(weights);

        using MergedLoraStack? stack = Merge(path, strength, weights);

        Assert.NotNull(stack);
        Assert.Equal(KleinModules.Length, stack!.Report.Applied);
        Assert.Equal(0, stack.Report.SkippedMissing);
        Assert.Equal(0, stack.Report.SkippedShape);
        foreach ((string module, int _, int _) in KleinModules)
        {
            string key = module + ".weight";
            Assert.NotSame(untouched[key], weights[key]);
            AssertClose(ExpectedMerge(untouched[key], module, strength), Read(weights[key]), 1e-5f);
        }
        foreach (string key in untouched.Keys.Where(k => !KleinModules.Any(m => k == m.Module + ".weight")))
            Assert.Same(untouched[key], weights[key]);
    }

    /// <summary>The recipe holds an Open Vision Banana DiT in F16 (its fp32 shards narrow on load), so the merge runs against F16 bases:
    /// it accumulates in F32 and rounds once.</summary>
    [Fact]
    public void AnF16BaseIsMergedInF32AndRoundedOnce()
    {
        string path = SaveKlein("klein", KleinModules);
        Dictionary<string, Tensor> weights = IrisZTestData.Converted(zeroModality: true);
        foreach ((string module, int _, int _) in KleinModules)
        {
            Tensor half = weights[module + ".weight"].CastTo(DType.F16);
            _owned.Add(half);
            weights[module + ".weight"] = half;
        }
        Dictionary<string, Tensor> narrowed = new(weights);

        using MergedLoraStack? stack = Merge(path, 1.0f, weights);

        Assert.NotNull(stack);
        foreach ((string module, int _, int _) in KleinModules)
        {
            string key = module + ".weight";
            Assert.Equal(DType.F16, weights[key].DType);
            // The expectation starts from the F16-rounded base the merge saw; F16 keeps ~11 bits, so a few ulps of slack.
            AssertClose(ExpectedMerge(narrowed[key], module, 1.0f), Read(weights[key]), 2e-3f);
            Assert.NotEqual(Read(narrowed[key]), Read(weights[key]));
        }
    }

    /// <summary>The velocity of the merged transformer with two reference grids (the edit path's layout) equals that of a
    /// transformer loaded from the hand-merged weights, and the adapter moved it, so the comparison is not vacuous.</summary>
    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void TheReferenceEditVelocityMatchesTheHandMergedTransformer()
    {
        string path = SaveKlein("klein", KleinModules);
        const float strength = 0.8f;

        float[] baseline = Velocity(IrisZTestData.Converted(zeroModality: true));
        Dictionary<string, Tensor> merged = IrisZTestData.Converted(zeroModality: true);
        using MergedLoraStack? stack = Merge(path, strength, merged);
        float[] viaStack = Velocity(merged);
        Dictionary<string, Tensor> byHand = IrisZTestData.Converted(zeroModality: true);
        foreach ((string module, int _, int _) in KleinModules)
        {
            Tensor expected = FromFloats(byHand[module + ".weight"].Shape, ExpectedMerge(byHand[module + ".weight"], module, strength));
            byHand[module + ".weight"] = expected;
        }
        float[] reference = Velocity(byHand);

        float scale = reference.Max(MathF.Abs);
        float moved = MaxDifference(reference, baseline), drift = MaxDifference(reference, viaStack);
        Assert.True(moved > 1e-3f * scale, "the adapter must move the velocity, or this test proves nothing");
        Assert.True(drift <= 1e-4f * scale, $"merged vs hand-merged velocity drifts by {drift} (scale {scale})");
    }

    /// <summary>The whole edit pipeline: with the LoRA the image differs from the unmerged one, and it equals the image of a pipeline
    /// built on the hand-merged weights to within a byte's rounding.</summary>
    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void TheEditedImageChangesWithTheLoraAndMatchesTheHandMergedPipeline()
    {
        string path = SaveKlein("klein", KleinModules);
        const float strength = 1.0f;
        using Tensor reference = IrisZTestData.Random(new Random(9), 1, 3, Size, Size);

        byte[] plain = Edit(IrisZTestData.Converted(zeroModality: true), reference);
        Dictionary<string, Tensor> merged = IrisZTestData.Converted(zeroModality: true);
        using MergedLoraStack? stack = Merge(path, strength, merged);
        byte[] withLora = Edit(merged, reference);
        Dictionary<string, Tensor> byHand = IrisZTestData.Converted(zeroModality: true);
        foreach ((string module, int _, int _) in KleinModules)
            byHand[module + ".weight"] = FromFloats(byHand[module + ".weight"].Shape, ExpectedMerge(byHand[module + ".weight"], module, strength));
        byte[] handMerged = Edit(byHand, reference);

        int movedByLora = MaxByteDifference(plain, withLora);
        int drift = MaxByteDifference(handMerged, withLora);
        Assert.True(movedByLora >= 3, $"the LoRA moved the image by at most {movedByLora} levels");
        Assert.True(drift <= 1, $"the merged and hand-merged pipelines differ by {drift} levels");
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void StrengthZeroIsNotRefusedLeavesTheWeightsTheSameTensorsAndReproducesTheUnmergedImage()
    {
        string path = SaveKlein("klein", KleinModules);
        using Tensor reference = IrisZTestData.Random(new Random(9), 1, 3, Size, Size);
        byte[] plain = Edit(IrisZTestData.Converted(zeroModality: true), reference);
        Dictionary<string, Tensor> weights = IrisZTestData.Converted(zeroModality: true);
        Dictionary<string, Tensor> untouched = new(weights);

        using MergedLoraStack? stack = Merge(path, 0f, weights);

        Assert.NotNull(stack);
        Assert.Equal(0, stack!.Report.Applied);
        Assert.Equal(KleinModules.Length, stack.Report.ZeroStrengthMatched);
        foreach (KeyValuePair<string, Tensor> kv in untouched) Assert.Same(kv.Value, weights[kv.Key]);
        Assert.Equal(plain, Edit(weights, reference));
    }

    [Fact]
    public void ALoraWhoseEveryKeyMapsToNothingIsRefusedByName()
    {
        // A FLUX.1-spelled module: valid PEFT keys, but no converted FLUX.2 weight carries the name.
        string path = SaveKlein("foreign", [("transformer_blocks.0.attn.to_nothing", Hidden, Hidden), ("not_a_block.0.proj", Hidden, Hidden)]);
        Dictionary<string, Tensor> weights = IrisZTestData.Converted(zeroModality: true);
        Dictionary<string, Tensor> untouched = new(weights);

        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => Merge(path, 1f, weights));

        Assert.Contains("matched 0 weights", refused.Message, StringComparison.Ordinal);
        Assert.Contains("foreign.safetensors", refused.Message, StringComparison.Ordinal);
        foreach (KeyValuePair<string, Tensor> kv in untouched) Assert.Same(kv.Value, weights[kv.Key]);
    }

    [Fact]
    public void AKeyThatMapsToNothingBesideOnesThatDoIsReportedAndTheRestStillMerges()
    {
        (string, int, int)[] modules = [KleinModules[0], ("transformer_blocks.0.attn.to_nothing", Hidden, Hidden)];
        string path = SaveKlein("partial", modules);
        Dictionary<string, Tensor> weights = IrisZTestData.Converted(zeroModality: true);
        Dictionary<string, Tensor> untouched = new(weights);

        using MergedLoraStack? stack = Merge(path, 1f, weights);

        Assert.NotNull(stack);
        Assert.Equal(1, stack!.Report.Applied);
        Assert.Equal(1, stack.Report.SkippedMissing);
        AssertClose(ExpectedMerge(untouched["transformer_blocks.0.attn.to_q.weight"], "transformer_blocks.0.attn.to_q", 1f),
            Read(weights["transformer_blocks.0.attn.to_q.weight"]), 1e-5f);
    }

    [Fact]
    public void AnAdapterTrainedForAnotherWidthIsSkippedByShapeNotMerged()
    {
        // A rank-2 delta of [Hidden + 1, Hidden] against a [Hidden, Hidden] weight.
        (string, int, int)[] modules = [KleinModules[0], ("transformer_blocks.0.attn.to_k", Hidden + 1, Hidden)];
        string path = SaveKlein("shape", modules);
        Dictionary<string, Tensor> weights = IrisZTestData.Converted(zeroModality: true);
        Tensor wrongShapeBase = weights["transformer_blocks.0.attn.to_k.weight"];

        using MergedLoraStack? stack = Merge(path, 1f, weights);

        Assert.NotNull(stack);
        Assert.Equal(1, stack!.Report.Applied);
        Assert.Equal(1, stack.Report.SkippedShape);
        Assert.Same(wrongShapeBase, weights["transformer_blocks.0.attn.to_k.weight"]);
    }

    // ---- merge, forward and pipeline helpers ---------------------------------------------------------------------------------

    private static MergedLoraStack? Merge(string path, float strength, Dictionary<string, Tensor> weights) =>
        RecipeLoraMerge.Apply(
            [new LoraResolver.LoraSpec { FilePath = path, ModelStrength = strength, TencStrength = strength }],
            new CpuBackend(), new LoraMergeTargets { Transformer = weights }, "Flux2EditLoraTests");

    private static float[] Velocity(Dictionary<string, Tensor> weights)
    {
        using CpuBackend backend = new();
        using Flux2Transformer transformer = new(IrisZTestData.Config(modalities: 0));
        transformer.LoadWeights(weights);
        int gridTokens = GridHeight * GridWidth;
        using Tensor tokens = IrisZTestData.Random(new Random(3), 1, 3 * gridTokens, Channels);
        using Tensor text = IrisZTestData.Random(new Random(5), 1, TextLength, Context);
        using Tensor velocity = transformer.ForwardWithReferences(backend, tokens, text, 0.5f, GridHeight, GridWidth, [0f, 10f, 20f]);
        return velocity.AsReadOnlySpan<float>()[..(gridTokens * Channels)].ToArray();
    }

    private static byte[] Edit(Dictionary<string, Tensor> weights, Tensor reference)
    {
        using CpuBackend backend = new();
        using Flux2Transformer transformer = new(IrisZTestData.Config(modalities: 0));
        transformer.LoadWeights(weights);
        IrisZTestData.VaeWeights vaeWeights = new();
        VaeDecoder decoder = new(IrisZTestData.Vae);
        decoder.LoadWeights(vaeWeights);
        VaeEncoder encoder = new(IrisZTestData.Vae);
        encoder.LoadWeights(vaeWeights);
        using Tensor bnMean = IrisZTestData.Filled(0f, Channels);
        using Tensor bnVar = IrisZTestData.Filled(1f, Channels);
        using Tensor cond = IrisZTestData.Random(new Random(11), 1, TextLength, Context);
        using Flux2EditPipeline pipeline = new(backend, new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_4B), transformer, decoder,
            encoder, bnMean, bnVar, IrisZTestData.Config(modalities: 0), [9, 18, 27]);
        TextToImageRequest request = new() { Prompt = "", Width = Size, Height = Size, Steps = 3, CfgScale = 1f, Seed = 4 };
        return pipeline.EditEncoded(cond, null, [reference], request).Rgb;
    }

    // ---- adapter files and the independent merge -----------------------------------------------------------------------------

    /// <summary>Saves a diffusers/PEFT adapter, with <c>transformer.</c> keys and <c>lora_A</c>/<c>lora_B</c> matrices, for each module. An
    /// even-numbered module carries an <c>.alpha</c> different from its rank so that the scale is exercised.</summary>
    private string SaveKlein(string name, (string Module, int Out, int In)[] modules)
    {
        Dictionary<string, Tensor> tensors = [];
        for (int i = 0; i < modules.Length; i++)
        {
            (string module, int outFeatures, int inFeatures) = modules[i];
            int rank = 2 + i % 3;
            tensors[$"transformer.{module}.lora_A.weight"] = RandomMatrix(rank, inFeatures);
            tensors[$"transformer.{module}.lora_B.weight"] = RandomMatrix(outFeatures, rank);
            if (i % 2 == 0)
            {
                Tensor alpha = new(new TensorShape(1), DType.F32);
                _owned.Add(alpha);
                *(float*)alpha.DataPointer = rank * 1.5f;
                tensors[$"transformer.{module}.alpha"] = alpha;
            }
        }
        string path = Path.Combine(_dir, name + ".safetensors");
        SafeTensorsWriter.Save(path, tensors);
        _adapters[path] = tensors;
        return path;
    }

    private readonly Dictionary<string, Dictionary<string, Tensor>> _adapters = [];

    /// <summary>The base weight plus <c>strength · (alpha / rank) · B · A</c>, summed in double precision from the factors the file was written
    /// from, returned as F32 values. Independent of the engine's merge: it reads the test's own tensors, not the loaded layers.</summary>
    private float[] ExpectedMerge(Tensor baseWeight, string module, float strength)
    {
        Dictionary<string, Tensor> tensors = _adapters.Values.First(t => t.ContainsKey($"transformer.{module}.lora_A.weight"));
        float[] a = Read(tensors[$"transformer.{module}.lora_A.weight"]);
        float[] b = Read(tensors[$"transformer.{module}.lora_B.weight"]);
        int rank = (int)tensors[$"transformer.{module}.lora_A.weight"].Shape[0];
        int inF = (int)baseWeight.Shape[1], outF = (int)baseWeight.Shape[0];
        double scale = tensors.TryGetValue($"transformer.{module}.alpha", out Tensor? alpha) ? Read(alpha)[0] / (double)rank : 1.0;
        float[] baseData = Read(baseWeight);
        float[] expected = new float[baseData.Length];
        for (int o = 0; o < outF; o++)
        {
            for (int i = 0; i < inF; i++)
            {
                double sum = 0;
                for (int r = 0; r < rank; r++) sum += b[o * rank + r] * (double)a[r * inF + i];
                expected[o * inF + i] = (float)(baseData[o * inF + i] + strength * scale * sum);
            }
        }
        return expected;
    }

    private Tensor RandomMatrix(int rows, int cols)
    {
        Tensor tensor = new(new TensorShape(rows, cols), DType.F32);
        _owned.Add(tensor);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(_rng.NextDouble() * 0.2 - 0.1);
        return tensor;
    }

    private Tensor FromFloats(TensorShape shape, float[] values)
    {
        Tensor tensor = new(shape, DType.F32);
        _owned.Add(tensor);
        values.AsSpan().CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static float[] Read(Tensor tensor)
    {
        using Tensor f32 = tensor.CastTo(DType.F32);
        return f32.AsReadOnlySpan<float>().ToArray();
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        float scale = Math.Max(1f, expected.Max(MathF.Abs));
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= tolerance * scale, $"[{i}] expected {expected[i]}, got {actual[i]}");
    }

    private static float MaxDifference(float[] a, float[] b)
    {
        float max = 0f;
        for (int i = 0; i < a.Length; i++) max = MathF.Max(max, MathF.Abs(a[i] - b[i]));
        return max;
    }

    private static int MaxByteDifference(byte[] a, byte[] b)
    {
        Assert.Equal(a.Length, b.Length);
        int max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }
}
