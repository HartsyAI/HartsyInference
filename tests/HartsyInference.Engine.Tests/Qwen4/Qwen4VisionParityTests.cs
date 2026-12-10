using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.Engine.Tests.Qwen4;

/// <summary>Qwen4 image input on the tiny vision checkpoint (<c>tests/python-reference/qwen4/dump_tiny_vision.py</c>, transformers c7dbc44, F32).
/// The tower is the reused Qwen3.5 safetensors tower, behind <c>IVlmImageEncoder</c> (<see cref="Qwen4VisionTower"/>). Checked against the reference:
/// the processor's patch rows, the merged features, the M-RoPE positions of the image prompt (width and height axes), the prefill logits, and a
/// greedy continuation of the prompt (token ids, exact).</summary>
public sealed class Qwen4VisionParityTests
{
    internal static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny_vision");

    // Stated before the run: F32 on both sides, 1e-3 absolute on patches, features and logits.
    private const float Tolerance = 1e-3f;

    internal const int ImageToken = 400;
    internal const int Patch = 16, Merge = 2;

    [Fact]
    public void ProcessorPatches_MatchTransformers()
    {
        using Qwen35VisionTower raw = LoadRawTower();
        using Tensor rgb = ReadRgb();
        (Tensor pixels, int gridT, int gridH, int gridW) = raw.Processor.Preprocess(rgb);
        using (pixels)
        {
            Assert.Equal((1, 16, 24), (gridT, gridH, gridW));
            AssertClose("processor patches", ReadExpected("patches"), pixels.AsReadOnlySpan<float>().ToArray());
        }
    }

    [Fact]
    public void TowerFeatures_MatchTransformers()
    {
        using IBackend backend = new CpuBackend();
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(backend, tower, pixels, Patch, Merge);

        Assert.Equal(96, features.Tokens);
        Assert.Equal(64, features.Hidden);
        Assert.Equal(new MRopeImageGrid(1, 8, 12), features.Grid);
        AssertClose("vision features", ReadExpected("vision_features"), features.Rows);
    }

    /// <summary>The M-RoPE positions of the image prompt against the reference's <c>get_rope_index</c>, on all three axes: the width axis
    /// (12 merged columns against 8 rows) is the one a transposed grid would fail.</summary>
    [Fact]
    public void ImagePrompt_MRopePositions_MatchTransformers()
    {
        int[] prompt = ReadIds("prompt_ids");
        int[] got = MRopePositions.Build(prompt, ImageToken, [new MRopeImageGrid(1, 8, 12)], out _);
        int[] want = ReadInt64("rope_positions");
        Assert.Equal(want, got);
    }

    [Fact]
    public void ImagePrompt_PrefillLogitsAndGreedyContinuation_MatchTransformers()
    {
        using IBackend backend = new CpuBackend();
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(backend, tower, pixels, Patch, Merge);

        int[] prompt = ReadIds("prompt_ids");
        int[] want = ReadIds("generated_ids");
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), backend);
        int[] positions = MRopePositions.Build(prompt, ImageToken, [features.Grid], out _);

        float[] hidden = model.HiddenWithImages(prompt, ImageToken, features.Rows, positions);
        AssertClose("prefill logits", ReadExpected("prefill_logits"), model.Project(hidden, prompt.Length));

        int[] got = Qwen4VisionDecode.Greedy(model, prompt, ImageToken, features.Rows, [features.Grid], want.Length);
        Assert.Equal(want, got);
    }

    /// <summary>Formula control: the same prompt with text positions (every axis the token index, the image's grid ignored) must move the
    /// prefill logits well past the tolerance, so the M-RoPE layout is exercised.</summary>
    [Fact]
    public void TextPositionsOnTheImagePrompt_MoveTheLogits()
    {
        using IBackend backend = new CpuBackend();
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(backend, tower, pixels, Patch, Merge);

        int[] prompt = ReadIds("prompt_ids");
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), backend);
        int[] text = new int[3 * prompt.Length];
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < prompt.Length; i++) text[a * prompt.Length + i] = i;

        float[] got = model.Project(model.HiddenWithImages(prompt, ImageToken, features.Rows, text), prompt.Length);
        float[] want = ReadExpected("prefill_logits");
        float max = 0;
        for (int i = 0; i < want.Length; i++) max = Math.Max(max, MathF.Abs(want[i] - got[i]));
        Assert.True(max > Tolerance, $"text positions moved the logits by only {max:E3}; the M-RoPE control has no power");
    }

    /// <summary>A decode step after the image prefill, on the carried state, must equal a full recompute of the extended sequence, where the new
    /// token sits at the text position the image run left on all three axes. Control: the same step at its row index moves the logits.</summary>
    [Fact]
    public void CachedStepAfterTheImage_MatchesFullRecompute()
    {
        using IBackend backend = new CpuBackend();
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(backend, tower, pixels, Patch, Merge);
        int[] prompt = ReadIds("prompt_ids");
        int next = ReadIds("generated_ids")[0];
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), backend);
        int[] positions = MRopePositions.Build(prompt, ImageToken, [features.Grid], out int nextPosition);
        int d = model.Config.HiddenSize, n = prompt.Length;

        using Qwen4DecodeState state = model.NewState();
        model.AdvanceWithImages(state, prompt, ImageToken, features.Rows, positions);
        Assert.Equal(nextPosition - n, state.PositionDelta);
        float[] cached = model.Project(model.Advance(state, [next], null), 1);

        int[] extended = new int[3 * (n + 1)];
        for (int a = 0; a < 3; a++)
        {
            Array.Copy(positions, a * n, extended, a * (n + 1), n);
            extended[a * (n + 1) + n] = nextPosition;
        }
        float[] full = model.HiddenWithImages([.. prompt, next], ImageToken, features.Rows, extended);
        AssertClose("cached step vs full recompute", model.Project(full.AsSpan(n * d, d).ToArray(), 1), cached, 1e-4f);

        using Qwen4DecodeState rowIndex = model.NewState();
        model.AdvanceWithImages(rowIndex, prompt, ImageToken, features.Rows, positions);
        rowIndex.PositionDelta = 0;
        float[] wrong = model.Project(model.Advance(rowIndex, [next], null), 1);
        float max = 0;
        for (int i = 0; i < wrong.Length; i++) max = Math.Max(max, MathF.Abs(wrong[i] - cached[i]));
        Assert.True(max > 1e-4f, $"the row-index position moved the step's logits by only {max:E3}; the position control has no power");
    }

    /// <summary>Decode steps after an image cross the indexer budget (104 tokens, so the selection goes live at position 107): the host indexer
    /// then takes the image rows the device cache kept waiting, with their M-RoPE positions. Each cached step must equal a full recompute of the
    /// extended sequence. Control: the same steps under the checkpoint's 4,096 budget differ, so the selection is exercised.</summary>
    [Fact]
    public void CachedStepsAfterTheImage_AcrossTheIndexerBudget_MatchFullRecompute()
    {
        const int budget = 104;
        using IBackend backend = new CpuBackend();
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(backend, tower, pixels, Patch, Merge);
        int[] prompt = ReadIds("prompt_ids");
        int[] generated = ReadIds("generated_ids");
        int[] steps = [.. generated, .. generated];
        int[] positions = MRopePositions.Build(prompt, ImageToken, [features.Grid], out int nextPosition);
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), backend, cfg => cfg with { IndexerBudget = budget });
        using Qwen4Model unbudgeted = Qwen4Model.Load(Path.Combine(Dir, "model"), backend);
        int d = model.Config.HiddenSize, n = prompt.Length;
        Assert.True(n < budget && n + steps.Length > budget + 4, "the steps no longer cross the budget");

        using Qwen4DecodeState state = model.NewState(), wide = unbudgeted.NewState();
        model.AdvanceWithImages(state, prompt, ImageToken, features.Rows, positions);
        unbudgeted.AdvanceWithImages(wide, prompt, ImageToken, features.Rows, positions);
        float[] cached = [], unselected = [];
        for (int s = 0; s < steps.Length; s++)
        {
            cached = model.Project(model.Advance(state, [steps[s]], null), 1);
            unselected = unbudgeted.Project(unbudgeted.Advance(wide, [steps[s]], null), 1);
            int total = n + s + 1;
            int[] extended = new int[3 * total];
            for (int a = 0; a < 3; a++)
            {
                Array.Copy(positions, a * n, extended, a * total, n);
                for (int t = 0; t <= s; t++) extended[a * total + n + t] = nextPosition + t;
            }
            float[] full = model.HiddenWithImages([.. prompt, .. steps[..(s + 1)]], ImageToken, features.Rows, extended);
            AssertClose($"cached step {s} vs full recompute", model.Project(full.AsSpan((total - 1) * d, d).ToArray(), 1), cached, 1e-4f);
        }
        float moved = 0;
        for (int i = 0; i < cached.Length; i++) moved = Math.Max(moved, MathF.Abs(cached[i] - unselected[i]));
        Assert.True(moved > 1e-4f, $"the budget moved the last step's logits by only {moved:E3}; the selection control has no power");
    }

    /// <summary>The step graph places a decode row at the row index, which an image moves off: every text step after an image runs eagerly
    /// with its positions spelled out and is counted, and a text-only sequence counts none.</summary>
    [Fact]
    public void DecodeAfterTheImage_SkipsTheStepGraph_AndIsCounted()
    {
        using IBackend backend = new CpuBackend();
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(backend, tower, pixels, Patch, Merge);
        int[] prompt = ReadIds("prompt_ids");
        int[] generated = ReadIds("generated_ids");
        int[] positions = MRopePositions.Build(prompt, ImageToken, [features.Grid], out _);
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), backend);
        model.UseStepGraph = true;

        using (Qwen4DecodeState text = model.NewState())
        {
            model.Advance(text, [.. generated], null);
            foreach (int id in generated) model.Advance(text, [id], null);
        }
        Assert.Equal(0, model.StepGraphStats.PositionOffsetSteps);

        using Qwen4DecodeState image = model.NewState();
        model.AdvanceWithImages(image, prompt, ImageToken, features.Rows, positions);
        Assert.NotEqual(0, image.PositionDelta);
        long eagerBefore = model.StepGraphStats.EagerSteps;
        foreach (int id in generated) model.Advance(image, [id], null);
        Assert.Equal(generated.Length, model.StepGraphStats.PositionOffsetSteps);
        Assert.Equal(eagerBefore + generated.Length, model.StepGraphStats.EagerSteps);
    }

    private static Qwen35VisionTower LoadRawTower()
    {
        string modelDir = Path.Combine(Dir, "model");
        return Qwen35VisionTower.Resolve(null, modelDir, Path.Combine(modelDir, "config.json"), "qwen4")
            ?? throw new InvalidOperationException("The tiny checkpoint holds no vision tower.");
    }

    internal static Qwen4VisionTower LoadTower() => new(LoadRawTower());

    /// <summary>The image as the encoder input: F32 RGB <c>[1, 3, H, W]</c> in <c>[0, 1]</c>.</summary>
    internal static Tensor ReadPixelValues()
    {
        using Tensor rgb = ReadRgb();
        return HostMath.Tensor(rgb.AsReadOnlySpan<float>(), 1, 3, rgb.Shape[1], rgb.Shape[2]);
    }

    private static Tensor ReadRgb()
    {
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(Dir, "expected.safetensors"));
        float[] rgb = expected.ReadF32("rgb", out int[] shape);
        return HostMath.Tensor(rgb, shape[0], shape[1], shape[2]);
    }

    internal static float[] ReadExpected(string name)
    {
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(Dir, "expected.safetensors"));
        return expected.ReadF32(name, out _);
    }

    private static int[] ReadInt64(string name)
    {
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(Dir, "expected.safetensors"));
        return expected.ReadI64(name).Select(v => (int)v).ToArray();
    }

    internal static int[] ReadIds(string key)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "meta.json")));
        return doc.RootElement.GetProperty(key).EnumerateArray().Select(e => e.GetInt32()).ToArray();
    }

    internal static void AssertClose(string what, float[] want, float[] got, float tolerance = Tolerance)
    {
        Assert.Equal(want.Length, got.Length);
        float max = 0, scale = 0;
        for (int i = 0; i < want.Length; i++)
        {
            max = Math.Max(max, MathF.Abs(want[i] - got[i]));
            scale = Math.Max(scale, MathF.Abs(want[i]));
        }
        Console.WriteLine($"{what}: max abs difference {max:E3} (reference max magnitude {scale:F4}, tolerance {tolerance:E0}).");
        Assert.True(max <= tolerance, $"{what}: max abs difference {max:E3} (reference max magnitude {scale:F4}) exceeds {tolerance:E0}.");
    }
}
