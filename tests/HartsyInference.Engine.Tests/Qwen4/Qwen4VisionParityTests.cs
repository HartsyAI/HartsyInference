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
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny_vision");

    // Stated before the run: F32 on both sides, 1e-3 absolute on patches, features and logits.
    private const float Tolerance = 1e-3f;

    private const int ImageToken = 400;
    private const int Patch = 16, Merge = 2;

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

    private static Qwen35VisionTower LoadRawTower()
    {
        string modelDir = Path.Combine(Dir, "model");
        return Qwen35VisionTower.Resolve(null, modelDir, Path.Combine(modelDir, "config.json"), "qwen4")
            ?? throw new InvalidOperationException("The tiny checkpoint holds no vision tower.");
    }

    private static Qwen4VisionTower LoadTower() => new(LoadRawTower());

    /// <summary>The image as the encoder input: F32 RGB <c>[1, 3, H, W]</c> in <c>[0, 1]</c>.</summary>
    private static Tensor ReadPixelValues()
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

    private static float[] ReadExpected(string name)
    {
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(Dir, "expected.safetensors"));
        return expected.ReadF32(name, out _);
    }

    private static int[] ReadInt64(string name)
    {
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(Dir, "expected.safetensors"));
        return expected.ReadI64(name).Select(v => (int)v).ToArray();
    }

    private static int[] ReadIds(string key)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "meta.json")));
        return doc.RootElement.GetProperty(key).EnumerateArray().Select(e => e.GetInt32()).ToArray();
    }

    private static void AssertClose(string what, float[] want, float[] got)
    {
        Assert.Equal(want.Length, got.Length);
        float max = 0, scale = 0;
        for (int i = 0; i < want.Length; i++)
        {
            max = Math.Max(max, MathF.Abs(want[i] - got[i]));
            scale = Math.Max(scale, MathF.Abs(want[i]));
        }
        Console.WriteLine($"{what}: max abs difference {max:E3} (reference max magnitude {scale:F4}, tolerance {Tolerance:E0}).");
        Assert.True(max <= Tolerance, $"{what}: max abs difference {max:E3} (reference max magnitude {scale:F4}) exceeds {Tolerance:E0}.");
    }
}
