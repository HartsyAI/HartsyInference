using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;

namespace HartsyInference.Diffusion.Tests;

/// <summary>FLUX.2 LoRAs in every spelling (diffusers/PEFT, ComfyUI BFL, bare BFL, kohya) on the tiny converted checkpoint. The expectation
/// never uses the mapper: each adapter's <c>strength·(alpha/rank)·B·A</c> is added in double precision to the FUSED weight it was trained
/// on (the BFL checkpoint, or the diffusers layout with <c>ff.linear_in</c> and <c>attn.to_qkv_mlp_proj</c> re-fused), and that hand-merged
/// checkpoint is run through <see cref="Flux2CheckpointConverter"/>. The converter's own row splits and the final layer's half swap are
/// therefore the reference the merged split weights are held to.</summary>
public sealed unsafe class Flux2LoraMapperTests : IDisposable
{
    private const int Hidden = IrisZTestData.Hidden;
    private const int Mlp = IrisZTestData.Mlp;
    private const int GridHeight = 2;
    private const int GridWidth = 3;
    private const int TextLength = 5;
    private const float Strength = 0.75f;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"flux2_lora_mapper_tests_{Guid.NewGuid():N}");
    private readonly List<Tensor> _owned = [];
    private readonly Random _rng = new(2468);
    private readonly IDisposable _f32 = KnobProfile.Create("flux2-lora-mapper-test").With(EngineKnobs.DitF16, false).Push();

    public Flux2LoraMapperTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _f32.Dispose();
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    /// <summary>An adapter on every linear of the checkpoint, in one spelling: the file reads as FLUX.2, every unit lands (0 skipped), and
    /// every converted weight equals the converter's split of the hand-merged fused checkpoint.</summary>
    [Theory]
    [InlineData(Spelling.Diffusers)]
    [InlineData(Spelling.ComfyBfl)]
    [InlineData(Spelling.BareBfl)]
    [InlineData(Spelling.Kohya)]
    public void AnAllLinearAdapterMergesWithNothingSkippedAndEqualsTheConvertedHandMerge(Spelling spelling)
    {
        Dictionary<string, Tensor> fused = FusedCheckpoint(spelling);
        Adapter adapter = SaveAdapter(spelling, AllLinear(fused));

        using LoraFile file = LoraFile.Load(adapter.Path);
        Assert.Equal(LoraFormat.Flux2, file.Format);
        Dictionary<string, Tensor> merged = IrisZTestData.Converted(zeroModality: true);
        using MergedLoraStack? stack = Merge(adapter.Path, merged);

        Assert.NotNull(stack);
        Assert.Equal(0, stack!.Report.SkippedMissing);
        Assert.Equal(0, stack.Report.SkippedShape);
        Assert.Equal(adapter.Modules.Sum(m => SplitCount(m.FusedKey)), stack.Report.Applied);
        AssertEqualWeights(HandMergedAndConverted(fused, adapter), merged);
    }

    /// <summary>The velocity of the transformer loaded from the merged weights equals that of one loaded from the converted hand merge,
    /// and the adapter moves it, so the comparison is not vacuous.</summary>
    [Theory]
    [InlineData(Spelling.Diffusers)]
    [InlineData(Spelling.Kohya)]
    public void TheMergedVelocityEqualsTheConvertedHandMerge(Spelling spelling)
    {
        Dictionary<string, Tensor> fused = FusedCheckpoint(spelling);
        Adapter adapter = SaveAdapter(spelling, AllLinear(fused));

        float[] baseline = Velocity(IrisZTestData.Converted(zeroModality: true));
        Dictionary<string, Tensor> merged = IrisZTestData.Converted(zeroModality: true);
        using MergedLoraStack? stack = Merge(adapter.Path, merged);
        float[] viaStack = Velocity(merged);
        float[] reference = Velocity(HandMergedAndConverted(fused, adapter));

        float scale = reference.Max(MathF.Abs);
        float moved = MaxDifference(reference, baseline), drift = MaxDifference(reference, viaStack);
        Assert.True(moved > 1e-3f * scale, "the adapter must move the velocity, or this test proves nothing");
        Assert.True(drift <= 1e-4f * scale, $"merged vs hand-merged velocity drifts by {drift} (scale {scale})");
    }

    /// <summary>A BFL file adapting one MLP or single-block module carries no FLUX.2-only name; its ratio-3 shape alone identifies it,
    /// where the FLUX.1 reading threw (linear1: 9·H rows are not divisible by 7) or missed (mlp and linear2 under FLUX.1 names).</summary>
    [Theory]
    [InlineData("double_blocks.0.img_mlp.0")]
    [InlineData("double_blocks.0.txt_mlp.2")]
    [InlineData("single_blocks.1.linear1")]
    [InlineData("single_blocks.0.linear2")]
    public void AOneModuleBflFileIsRecognizedByItsShapeAndMerges(string module)
    {
        foreach (Spelling spelling in new[] { Spelling.ComfyBfl, Spelling.Kohya })
        {
            Dictionary<string, Tensor> fused = FusedCheckpoint(spelling);
            Adapter adapter = SaveAdapter(spelling, [(module + ".weight", fused[module + ".weight"])]);

            using LoraFile file = LoraFile.Load(adapter.Path);
            Assert.Equal(LoraFormat.Flux2, file.Format);
            Dictionary<string, Tensor> merged = IrisZTestData.Converted(zeroModality: true);
            using MergedLoraStack? stack = Merge(adapter.Path, merged);

            Assert.Equal(0, stack!.Report.SkippedMissing + stack.Report.SkippedShape);
            Assert.Equal(SplitCount(module + ".weight"), stack.Report.Applied);
            AssertEqualWeights(HandMergedAndConverted(fused, adapter), merged);
        }
    }

    /// <summary>An attention-only BFL file has no FLUX.2 evidence and stays on the FLUX.1 reading, whose mapping of these modules is the
    /// same; it still merges fully.</summary>
    [Fact]
    public void AnAttentionOnlyBflFileKeepsTheFlux1ReadingAndStillMergesFully()
    {
        Dictionary<string, Tensor> fused = FusedCheckpoint(Spelling.ComfyBfl);
        Adapter adapter = SaveAdapter(Spelling.ComfyBfl,
        [
            ("double_blocks.0.img_attn.qkv.weight", fused["double_blocks.0.img_attn.qkv.weight"]),
            ("double_blocks.0.txt_attn.proj.weight", fused["double_blocks.0.txt_attn.proj.weight"]),
        ]);

        using LoraFile file = LoraFile.Load(adapter.Path);
        Assert.Equal(LoraFormat.ComfyBflDit, file.Format);
        Dictionary<string, Tensor> merged = IrisZTestData.Converted(zeroModality: true);
        using MergedLoraStack? stack = Merge(adapter.Path, merged);

        Assert.Equal(4, stack!.Report.Applied);
        Assert.Equal(0, stack.Report.SkippedMissing + stack.Report.SkippedShape);
        AssertEqualWeights(HandMergedAndConverted(fused, adapter), merged);
    }

    /// <summary>Modules the tiny checkpoint lacks resolve to their converted names (the guidance embedder), and what has no FLUX.2 weight
    /// is still handed to the stack: a text-encoder arm on its own component, an unknown kohya module for name resolution.</summary>
    [Fact]
    public void KohyaTopLevelModulesResolveAndUnknownOnesAreKeptForTheStackToReport()
    {
        Dictionary<string, Tensor> tensors = [];
        AddPair(tensors, "lora_unet_single_stream_modulation_lin", ".lora_down.weight", ".lora_up.weight", 3 * Hidden, Hidden);
        AddPair(tensors, "lora_unet_guidance_in_in_layer", ".lora_down.weight", ".lora_up.weight", Hidden, 256);
        AddPair(tensors, "lora_unet_guidance_in_out_layer", ".lora_down.weight", ".lora_up.weight", Hidden, Hidden);
        AddPair(tensors, "lora_unet_time_in_out_layer", ".lora_down.weight", ".lora_up.weight", Hidden, Hidden);
        AddPair(tensors, "lora_unet_double_blocks_0_img_mod_lin", ".lora_down.weight", ".lora_up.weight", 6 * Hidden, Hidden);
        AddPair(tensors, "lora_te1_text_model_encoder_layers_0_mlp_fc1", ".lora_down.weight", ".lora_up.weight", Hidden, Hidden);
        string path = Path.Combine(_dir, "top.safetensors");
        SafeTensorsWriter.Save(path, tensors);

        using LoraFile file = LoraFile.Load(path);

        Assert.Equal(LoraFormat.Flux2, file.Format);
        Dictionary<string, LoraLayer> byKey = file.Layers.ToDictionary(l => l.TargetKey);
        Assert.Equal(6, byKey.Count);
        Assert.Contains("single_stream_modulation.linear.weight", byKey.Keys);
        Assert.Contains("time_guidance_embed.guidance_embedder.linear_1.weight", byKey.Keys);
        Assert.Contains("time_guidance_embed.guidance_embedder.linear_2.weight", byKey.Keys);
        Assert.Contains("time_guidance_embed.timestep_embedder.linear_2.weight", byKey.Keys);
        Assert.Equal("double_blocks_0_img_mod_lin", byKey["lora_unet_double_blocks_0_img_mod_lin"].KohyaModuleName);
        Assert.Equal(LoraTarget.TextEncoder2, byKey["lora_te1_text_model_encoder_layers_0_mlp_fc1.weight"].Target);
    }

    /// <summary>What cannot be cut onto the split weights (a LoKr adapter on the single block's fused projection, a linear_in whose rows
    /// do not halve) is not applied and not dropped: the merge reports each as skipped, applies the rest, and nothing throws.</summary>
    [Fact]
    public void AnAdapterThatCannotBeCutIsReportedSkippedAndTheRestMerges()
    {
        Dictionary<string, Tensor> tensors = [];
        AddPair(tensors, "transformer.transformer_blocks.0.ff.linear_out", ".lora_A.weight", ".lora_B.weight", Hidden, Mlp);
        AddPair(tensors, "transformer.transformer_blocks.0.ff_context.linear_in", ".lora_A.weight", ".lora_B.weight", 2 * Mlp + 1, Hidden);
        tensors["transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lokr_w1"] = RandomMatrix(2, 2);
        tensors["transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lokr_w2"] = RandomMatrix((3 * Hidden + 2 * Mlp) / 2, Hidden / 2);
        string path = Path.Combine(_dir, "uncut.safetensors");
        SafeTensorsWriter.Save(path, tensors);
        Dictionary<string, Tensor> weights = IrisZTestData.Converted(zeroModality: true);
        Dictionary<string, Tensor> untouched = new(weights);

        using MergedLoraStack? stack = Merge(path, weights);

        Assert.Equal(1, stack!.Report.Applied);
        Assert.Equal(2, stack.Report.SkippedMissing);
        foreach (string key in untouched.Keys.Where(k => k != "transformer_blocks.0.ff.linear_out.weight"))
            Assert.Same(untouched[key], weights[key]);
    }

    /// <summary>A BFL or kohya LoKr / LoHa file with no FLUX.2-only module name is recognized by its factor shapes (LoKr: the
    /// products of the two factors' rows and columns; LoHa: the first factor's rows and columns). Its unfused modules merge onto
    /// their FLUX.2 names (where the FLUX.1 reading named <c>mlp.2</c>, <c>linear2</c> and <c>time_in</c> otherwise), and the
    /// adapter on a fused weight, which a Kronecker or Hadamard factor cannot be cut for, is reported in SkippedMissing.</summary>
    [Theory]
    [InlineData(Spelling.ComfyBfl, "lokr")]
    [InlineData(Spelling.Kohya, "lokr")]
    [InlineData(Spelling.ComfyBfl, "loha")]
    [InlineData(Spelling.Kohya, "loha")]
    public void ALyCorisBflFileIsRecognizedByItsFactorShapes(Spelling spelling, string kind)
    {
        Dictionary<string, Tensor> fused = FusedCheckpoint(spelling);
        (string Module, bool Fused)[] modules = kind == "lokr"
            ? [("double_blocks.0.img_mlp.2", false), ("time_in.in_layer", false), ("single_blocks.1.linear1", true)]
            : [("single_blocks.0.linear2", false), ("double_blocks.0.txt_mlp.2", false), ("double_blocks.0.img_attn.qkv", true)];
        Dictionary<string, Tensor> tensors = [];
        List<(string Key, float[] Delta)> expected = [];
        foreach ((string module, bool isFused) in modules)
        {
            Tensor weight = fused[module + ".weight"];
            string root = Root(spelling, module);
            float[] delta = kind == "lokr" ? AddLokr(tensors, root, weight.Shape) : AddLoha(tensors, root, weight.Shape);
            if (!isFused)
                expected.Add((module + ".weight", delta));
        }
        string path = Path.Combine(_dir, $"{spelling}_{kind}.safetensors");
        SafeTensorsWriter.Save(path, tensors);

        using LoraFile file = LoraFile.Load(path);
        Assert.Equal(LoraFormat.Flux2, file.Format);
        Dictionary<string, Tensor> merged = IrisZTestData.Converted(zeroModality: true);
        using MergedLoraStack? stack = Merge(path, merged);

        Assert.Equal(2, stack!.Report.Applied);
        Assert.Equal(1, stack.Report.SkippedMissing);
        AssertEqualWeights(ConvertedWithAdded(fused, expected), merged);
    }

    /// <summary>Full-weight diffs are cut by the same rows as the low-rank adapters (<c>linear1</c> / <c>to_qkv_mlp_proj</c> into
    /// five, <c>mlp.0</c> / <c>linear_in</c> and <c>qkv</c> by their splits, BFL's final adaLN half-swapped) and a norm diff lands on
    /// its converted name; the result equals the converter's split of the fused checkpoint plus <c>strength · diff</c>.</summary>
    [Theory]
    [InlineData(Spelling.ComfyBfl)]
    [InlineData(Spelling.Kohya)]
    [InlineData(Spelling.Diffusers)]
    public void FullWeightDiffsAreCutByTheConvertersRows(Spelling spelling)
    {
        Dictionary<string, Tensor> fused = FusedCheckpoint(spelling);
        string[] diffKeys = spelling == Spelling.Diffusers
            ?
            [
                "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight", "transformer_blocks.0.ff.linear_in.weight",
                "transformer_blocks.0.attn.add_k_proj.weight", "norm_out.linear.weight", "transformer_blocks.0.attn.norm_added_q.weight",
            ]
            :
            [
                "single_blocks.0.linear1.weight", "double_blocks.0.img_mlp.0.weight", "double_blocks.0.txt_attn.qkv.weight",
                "final_layer.adaLN_modulation.1.weight", "single_blocks.1.norm.query_norm.scale",
            ];
        Dictionary<string, Tensor> tensors = [];
        List<(string Key, float[] Delta)> expected = [];
        // A low-rank pair on a stream modulation, so that the file reads as FLUX.2 by name.
        string modulation = spelling == Spelling.Diffusers ? "double_stream_modulation_img.linear" : "double_stream_modulation_img.lin";
        expected.Add((modulation + ".weight", AddStandard(tensors, spelling, modulation, fused[modulation + ".weight"].Shape)));
        foreach (string key in diffKeys)
        {
            Tensor diff = RandomTensor(fused[key].Shape);
            tensors[Root(spelling, key[..key.LastIndexOf('.')]) + ".diff"] = diff;
            expected.Add((key, Read(diff).Select(v => v * Strength).ToArray()));
        }
        string path = Path.Combine(_dir, $"{spelling}_diffs.safetensors");
        SafeTensorsWriter.Save(path, tensors);

        using LoraFile file = LoraFile.Load(path);
        Assert.Equal(LoraFormat.Flux2, file.Format);
        Dictionary<string, Tensor> merged = IrisZTestData.Converted(zeroModality: true);
        using MergedLoraStack? stack = Merge(path, merged);

        Assert.Equal(0, stack!.Report.SkippedMissing + stack.Report.SkippedShape);
        // The modulation pair, then linear1 / to_qkv_mlp_proj (5), mlp.0 / linear_in (2), BFL qkv (3) or add_k_proj (1), adaLN, norm.
        Assert.Equal(spelling == Spelling.Diffusers ? 11 : 13, stack.Report.Applied);
        AssertEqualWeights(ConvertedWithAdded(fused, expected), merged);
    }

    /// <summary>A diff that cannot be cut (a bias diff on a single block's fused projection, whose q/k/v width a bias does not carry;
    /// a <c>mlp.0</c> diff with odd rows) or whose split target the checkpoint lacks (Klein has no biases) is counted in
    /// SkippedMissing under <c>allow</c>, and <c>lora.partialApplication=refuse</c> rejects the file before any weight is written.</summary>
    [Theory]
    [InlineData("allow")]
    [InlineData("refuse")]
    public void DiffsThatCannotLandAreCountedAndRefusedUnderRefuse(string policy)
    {
        Dictionary<string, Tensor> tensors = [];
        AddPair(tensors, "diffusion_model.double_stream_modulation_img.lin", ".lora_A.weight", ".lora_B.weight", 6 * Hidden, Hidden);
        tensors["diffusion_model.single_blocks.0.linear1.diff_b"] = RandomTensor(new TensorShape(3 * Hidden + 2 * Mlp));
        tensors["diffusion_model.double_blocks.0.img_mlp.0.diff"] = RandomTensor(new TensorShape(2 * Mlp + 1, Hidden));
        tensors["diffusion_model.double_blocks.0.txt_attn.qkv.diff_b"] = RandomTensor(new TensorShape(3 * Hidden));
        string path = Path.Combine(_dir, $"uncut_diffs_{policy}.safetensors");
        SafeTensorsWriter.Save(path, tensors);
        Dictionary<string, Tensor> weights = IrisZTestData.Converted(zeroModality: true);
        Dictionary<string, Tensor> untouched = new(weights);
        using IDisposable knob = KnobProfile.Create("flux2-lora-partial").With(EngineKnobs.LoraPartialApplication, policy).Push();

        if (policy == "refuse")
        {
            Assert.Throws<NotSupportedException>(() => Merge(path, weights));
            foreach (KeyValuePair<string, Tensor> kv in untouched) Assert.Same(kv.Value, weights[kv.Key]);
            return;
        }
        using MergedLoraStack? stack = Merge(path, weights);
        Assert.Equal(1, stack!.Report.Applied);
        Assert.Equal(1 + 1 + 3, stack.Report.SkippedMissing);
    }

    /// <summary>An incomplete group on a fused weight (an up matrix without its down) is skipped by the shared missing-matrix rule,
    /// not called a non-low-rank adapter, and the rest still merges.</summary>
    [Fact]
    public void AnIncompleteFusedGroupIsSkippedAndTheRestMerges()
    {
        Dictionary<string, Tensor> tensors = [];
        AddPair(tensors, "transformer.transformer_blocks.0.ff.linear_out", ".lora_A.weight", ".lora_B.weight", Hidden, Mlp);
        tensors["transformer.transformer_blocks.0.ff.linear_in.lora_B.weight"] = RandomMatrix(2 * Mlp, 2);
        string path = Path.Combine(_dir, "incomplete.safetensors");
        SafeTensorsWriter.Save(path, tensors);

        using LoraFile file = LoraFile.Load(path);

        LoraLayer layer = Assert.Single(file.Layers);
        Assert.Equal("transformer_blocks.0.ff.linear_out.weight", layer.TargetKey);
    }

    // ---- the fused checkpoints, the adapters and the independent merge --------------------------------------------------------

    /// <summary>A module's root in <paramref name="spelling"/>'s wrapper.</summary>
    private static string Root(Spelling spelling, string module) => spelling switch
    {
        Spelling.Diffusers => "transformer." + module,
        Spelling.ComfyBfl => "diffusion_model." + module,
        Spelling.BareBfl => module,
        _ => "lora_unet_" + module.Replace('.', '_'),
    };

    /// <summary>A low-rank pair at alpha = rank, returning its <c>strength · B·A</c>.</summary>
    private float[] AddStandard(Dictionary<string, Tensor> tensors, Spelling spelling, string module, TensorShape shape)
    {
        const int rank = 2;
        Tensor down = RandomMatrix(rank, (int)shape[1]), up = RandomMatrix((int)shape[0], rank);
        tensors[Root(spelling, module) + ".lora_down.weight"] = down;
        tensors[Root(spelling, module) + ".lora_up.weight"] = up;
        float[] a = Read(down), b = Read(up);
        return Product(b, a, (int)shape[0], rank, (int)shape[1], (o, i, s) => (float)(Strength * s));
    }

    /// <summary>A LoKr with both factors whole (scale 1): <c>ΔW = W1 ⊗ W2</c> with a 4×4 left factor. Returns <c>strength · ΔW</c>.</summary>
    private float[] AddLokr(Dictionary<string, Tensor> tensors, string root, TensorShape shape)
    {
        int outF = (int)shape[0], inF = (int)shape[1], r2 = outF / 4, c2 = inF / 4;
        Tensor w1 = RandomMatrix(4, 4), w2 = RandomMatrix(r2, c2);
        tensors[root + ".lokr_w1"] = w1;
        tensors[root + ".lokr_w2"] = w2;
        float[] left = Read(w1), right = Read(w2);
        float[] delta = new float[outF * inF];
        for (int o = 0; o < outF; o++)
        {
            for (int i = 0; i < inF; i++)
                delta[o * inF + i] = (float)(Strength * (double)left[o / r2 * 4 + i / c2] * right[o % r2 * c2 + i % c2]);
        }
        return delta;
    }

    /// <summary>A LoHa at alpha = rank (scale 1): <c>ΔW = (W1a·W1b) ⊙ (W2a·W2b)</c>. Returns <c>strength · ΔW</c>.</summary>
    private float[] AddLoha(Dictionary<string, Tensor> tensors, string root, TensorShape shape)
    {
        const int rank = 2;
        int outF = (int)shape[0], inF = (int)shape[1];
        Tensor w1a = RandomMatrix(outF, rank), w1b = RandomMatrix(rank, inF), w2a = RandomMatrix(outF, rank), w2b = RandomMatrix(rank, inF);
        tensors[root + ".hada_w1_a"] = w1a;
        tensors[root + ".hada_w1_b"] = w1b;
        tensors[root + ".hada_w2_a"] = w2a;
        tensors[root + ".hada_w2_b"] = w2b;
        float[] first = Product(Read(w1a), Read(w1b), outF, rank, inF, (o, i, s) => (float)s);
        float[] second = Product(Read(w2a), Read(w2b), outF, rank, inF, (o, i, s) => (float)s);
        return [.. first.Zip(second, (x, y) => (float)(Strength * (double)x * y))];
    }

    /// <summary><c>left [rows, rank] · right [rank, cols]</c> in double, each element passed through <paramref name="finish"/>.</summary>
    private static float[] Product(float[] left, float[] right, int rows, int rank, int cols, Func<int, int, double, float> finish)
    {
        float[] result = new float[rows * cols];
        for (int o = 0; o < rows; o++)
        {
            for (int i = 0; i < cols; i++)
            {
                double sum = 0;
                for (int r = 0; r < rank; r++) sum += left[o * rank + r] * (double)right[r * cols + i];
                result[o * cols + i] = finish(o, i, sum);
            }
        }
        return result;
    }

    /// <summary>The fused checkpoint with each dense delta added to its fused weight, then converted.</summary>
    private Dictionary<string, Tensor> ConvertedWithAdded(Dictionary<string, Tensor> fused, List<(string Key, float[] Delta)> deltas)
    {
        Dictionary<string, Tensor> merged = new(fused, StringComparer.Ordinal);
        foreach ((string key, float[] delta) in deltas)
        {
            float[] values = Read(merged[key]);
            for (int i = 0; i < values.Length; i++) values[i] += delta[i];
            merged[key] = FromFloats(fused[key].Shape, values);
        }
        return new Flux2CheckpointConverter(Hidden, Mlp).ConvertTransformer(merged);
    }

    private Tensor RandomTensor(TensorShape shape)
    {
        Tensor tensor = new(shape, DType.F32);
        _owned.Add(tensor);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(_rng.NextDouble() * 0.2 - 0.1);
        return tensor;
    }

    /// <summary>The checkpoint an adapter of <paramref name="spelling"/> was trained on: BFL names for the BFL and kohya spellings, and for
    /// the diffusers one the converted names with the two weights diffusers keeps fused (<c>ff*.linear_in</c>, <c>attn.to_qkv_mlp_proj</c>)
    /// put back together in the converter's row order.</summary>
    private Dictionary<string, Tensor> FusedCheckpoint(Spelling spelling)
    {
        if (spelling != Spelling.Diffusers)
            return IrisZTestData.Bfl(zeroModality: true);
        Dictionary<string, Tensor> converted = IrisZTestData.Converted(zeroModality: true);
        Dictionary<string, Tensor> fused = new(StringComparer.Ordinal);
        foreach ((string key, Tensor tensor) in converted)
        {
            if (!key.Contains("linear_in_gate", StringComparison.Ordinal) && !key.Contains("linear_in_up", StringComparison.Ordinal)
                && !(key.StartsWith("single_transformer_blocks.", StringComparison.Ordinal)
                    && (key.EndsWith(".attn.to_q.weight", StringComparison.Ordinal) || key.EndsWith(".attn.to_k.weight", StringComparison.Ordinal)
                        || key.EndsWith(".attn.to_v.weight", StringComparison.Ordinal))))
            {
                fused[key] = tensor;
            }
        }
        foreach (string ff in new[] { "transformer_blocks.0.ff", "transformer_blocks.0.ff_context" })
            fused[$"{ff}.linear_in.weight"] = Concat(converted, $"{ff}.linear_in_gate.weight", $"{ff}.linear_in_up.weight");
        for (int block = 0; block < 2; block++)
        {
            string attn = $"single_transformer_blocks.{block}.attn";
            fused[$"{attn}.to_qkv_mlp_proj.weight"] = Concat(converted, $"{attn}.to_q.weight", $"{attn}.to_k.weight", $"{attn}.to_v.weight",
                $"{attn}.linear_in_gate.weight", $"{attn}.linear_in_up.weight");
        }
        return fused;
    }

    /// <summary>Every linear weight of a fused checkpoint: the rank-2 weights other than the modality embedding table.</summary>
    private static (string FusedKey, Tensor Weight)[] AllLinear(Dictionary<string, Tensor> fused) =>
        [.. fused.Where(kv => kv.Value.Shape.Rank == 2 && kv.Key != Flux2CheckpointConverter.ModalityEmbeddingKey)
            .OrderBy(kv => kv.Key, StringComparer.Ordinal).Select(kv => (kv.Key, kv.Value))];

    /// <summary>Writes one random adapter per module in <paramref name="spelling"/>'s names and suffixes. Ranks vary, and every other
    /// module carries an alpha different from its rank so that the scale is exercised.</summary>
    private Adapter SaveAdapter(Spelling spelling, (string FusedKey, Tensor Weight)[] modules)
    {
        Dictionary<string, Tensor> tensors = [];
        List<AdapterModule> written = [];
        for (int i = 0; i < modules.Length; i++)
        {
            (string fusedKey, Tensor weight) = modules[i];
            string module = fusedKey[..^".weight".Length];
            int rank = 2 + i % 3;
            Tensor down = RandomMatrix(rank, (int)weight.Shape[1]);
            Tensor up = RandomMatrix((int)weight.Shape[0], rank);
            (string root, string downSuffix, string upSuffix) = spelling switch
            {
                Spelling.Diffusers => ("transformer." + module, ".lora_A.weight", ".lora_B.weight"),
                Spelling.ComfyBfl => ("diffusion_model." + module, ".lora_A.weight", ".lora_B.weight"),
                Spelling.BareBfl => (module, ".lora_down.weight", ".lora_up.weight"),
                _ => ("lora_unet_" + module.Replace('.', '_'), ".lora_down.weight", ".lora_up.weight"),
            };
            tensors[root + downSuffix] = down;
            tensors[root + upSuffix] = up;
            float alpha = rank;
            if (i % 2 == 0)
            {
                alpha = rank * 1.5f;
                Tensor scalar = new(new TensorShape(1), DType.F32);
                _owned.Add(scalar);
                *(float*)scalar.DataPointer = alpha;
                tensors[root + ".alpha"] = scalar;
            }
            written.Add(new AdapterModule(fusedKey, Read(down), Read(up), rank, alpha));
        }
        string path = Path.Combine(_dir, $"{spelling}_{Guid.NewGuid():N}.safetensors");
        SafeTensorsWriter.Save(path, tensors);
        return new Adapter(path, written);
    }

    /// <summary>The fused checkpoint with each adapter added to its fused weight in double precision, then converted.</summary>
    private Dictionary<string, Tensor> HandMergedAndConverted(Dictionary<string, Tensor> fused, Adapter adapter)
    {
        Dictionary<string, Tensor> merged = new(fused, StringComparer.Ordinal);
        foreach (AdapterModule module in adapter.Modules)
        {
            Tensor baseWeight = fused[module.FusedKey];
            int outF = (int)baseWeight.Shape[0], inF = (int)baseWeight.Shape[1];
            float[] values = Read(baseWeight);
            double scale = Strength * (module.Alpha / (double)module.Rank);
            for (int o = 0; o < outF; o++)
            {
                for (int i = 0; i < inF; i++)
                {
                    double sum = 0;
                    for (int r = 0; r < module.Rank; r++) sum += module.Up[o * module.Rank + r] * (double)module.Down[r * inF + i];
                    values[o * inF + i] = (float)(values[o * inF + i] + scale * sum);
                }
            }
            merged[module.FusedKey] = FromFloats(baseWeight.Shape, values);
        }
        return new Flux2CheckpointConverter(Hidden, Mlp).ConvertTransformer(merged);
    }

    /// <summary>How many converted weights the converter splits a fused key into.</summary>
    private static int SplitCount(string fusedKey)
    {
        if (fusedKey.EndsWith(".linear1.weight", StringComparison.Ordinal) || fusedKey.EndsWith(".to_qkv_mlp_proj.weight", StringComparison.Ordinal))
            return 5;
        if (fusedKey.EndsWith("_attn.qkv.weight", StringComparison.Ordinal))
            return 3;
        if (fusedKey.EndsWith("_mlp.0.weight", StringComparison.Ordinal) || fusedKey.EndsWith(".linear_in.weight", StringComparison.Ordinal))
            return 2;
        return 1;
    }

    private static MergedLoraStack? Merge(string path, Dictionary<string, Tensor> weights) =>
        RecipeLoraMerge.Apply(
            [new LoraResolver.LoraSpec { FilePath = path, ModelStrength = Strength, TencStrength = Strength }],
            new CpuBackend(), new LoraMergeTargets { Transformer = weights }, "Flux2LoraMapperTests");

    private static float[] Velocity(Dictionary<string, Tensor> weights)
    {
        using CpuBackend backend = new();
        using Flux2Transformer transformer = new(IrisZTestData.Config(modalities: 0));
        transformer.LoadWeights(weights);
        int gridTokens = GridHeight * GridWidth;
        using Tensor tokens = IrisZTestData.Random(new Random(3), 1, 3 * gridTokens, IrisZTestData.Channels);
        using Tensor text = IrisZTestData.Random(new Random(5), 1, TextLength, IrisZTestData.Context);
        using Tensor velocity = transformer.ForwardWithReferences(backend, tokens, text, 0.5f, GridHeight, GridWidth, [0f, 10f, 20f]);
        return velocity.AsReadOnlySpan<float>()[..(gridTokens * IrisZTestData.Channels)].ToArray();
    }

    private static void AssertEqualWeights(Dictionary<string, Tensor> expected, Dictionary<string, Tensor> actual)
    {
        Assert.Equal(expected.Keys.Order(StringComparer.Ordinal), actual.Keys.Order(StringComparer.Ordinal));
        foreach ((string key, Tensor tensor) in expected)
        {
            float[] want = Read(tensor), got = Read(actual[key]);
            float scale = Math.Max(1f, want.Max(MathF.Abs));
            for (int i = 0; i < want.Length; i++)
                Assert.True(MathF.Abs(want[i] - got[i]) <= 1e-5f * scale, $"{key}[{i}] expected {want[i]}, got {got[i]}");
        }
    }

    private void AddPair(Dictionary<string, Tensor> tensors, string root, string downSuffix, string upSuffix, int outFeatures, int inFeatures)
    {
        tensors[root + downSuffix] = RandomMatrix(2, inFeatures);
        tensors[root + upSuffix] = RandomMatrix(outFeatures, 2);
    }

    private Tensor Concat(Dictionary<string, Tensor> weights, params string[] keys)
    {
        List<float> values = [];
        long rows = 0;
        foreach (string key in keys)
        {
            values.AddRange(Read(weights[key]));
            rows += weights[key].Shape[0];
        }
        return FromFloats(new TensorShape(rows, weights[keys[0]].Shape[1]), [.. values]);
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

    private static float MaxDifference(float[] a, float[] b)
    {
        float max = 0f;
        for (int i = 0; i < a.Length; i++) max = MathF.Max(max, MathF.Abs(a[i] - b[i]));
        return max;
    }

    /// <summary>The key spellings a FLUX.2 trainer emits.</summary>
    public enum Spelling { Diffusers, ComfyBfl, BareBfl, Kohya }

    private sealed record AdapterModule(string FusedKey, float[] Down, float[] Up, int Rank, float Alpha);

    private sealed record Adapter(string Path, IReadOnlyList<AdapterModule> Modules);
}
