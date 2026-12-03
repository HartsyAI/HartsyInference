using System.Security.Cryptography;
using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests;

/// <summary>What the RMBG 3.0 matte path does before and after the 8B transformer, against diffusers' own code on the same inputs
/// (<c>Fixtures/rmbg3_prep_diffusers.json</c>, written by <c>tools/rmbg3-parity/prep_reference.py</c> in the reference container; the file names the
/// diffusers commit, transformers, torch and Pillow builds and the processor it used). Inputs are the integer-formula pictures of
/// <see cref="Synth"/>, so no photo is needed. CPU only; no weights.</summary>
public sealed class Rmbg3PrepParityTests(ITestOutputHelper output)
{
    private static readonly string FixturePath = Path.Combine(AppContext.BaseDirectory, "Fixtures", "rmbg3_prep_diffusers.json");
    private static readonly Lazy<JsonDocument> Document = new(() => JsonDocument.Parse(File.ReadAllText(FixturePath)));

    public static IEnumerable<object[]> Cases() =>
        Document.Value.RootElement.GetProperty("cases").EnumerateArray().Select(c => new object[] { c.GetProperty("name").GetString()! });

    private static JsonElement Case(string name) =>
        Document.Value.RootElement.GetProperty("cases").EnumerateArray().Single(c => c.GetProperty("name").GetString() == name);

    /// <summary>The test picture, from integer arithmetic only (the same formula as <c>synth</c> in the dumper).</summary>
    private static ImageData Synth(int width, int height)
    {
        byte[] rgb = new byte[(long)width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int c = 0; c < 3; c++)
                    rgb[((long)y * width + x) * 3 + c] = (byte)(((long)x * 7 + (long)y * 13 + c * 61 + ((long)x * y % 97) * 2) % 256);
            }
        }
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    private static string Sha(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));

    private static (int W, int H) Pair(JsonElement array) => (array[0].GetInt32(), array[1].GetInt32());

    [Theory]
    [MemberData(nameof(Cases))]
    public void TrainedSize_IsDiffusersGetImageSize(string name)
    {
        JsonElement c = Case(name);
        (int sw, int sh) = Pair(c.GetProperty("source"));
        Assert.Equal(Pair(c.GetProperty("trained")), Fibo2EditImages.TrainedSize(sw, sh));
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void SigmaList_FollowsDiffusersDynamicShift(string name)
    {
        JsonElement c = Case(name);
        (int w, int h) = Pair(c.GetProperty("trained"));
        double mu = Fibo2Recipe.DynamicShift(w, h);
        Assert.Equal(c.GetProperty("mu").GetDouble(), mu, 12);

        FlowMatchEulerDiscreteScheduler scheduler = new(Fibo2Recipe.SchedulerShift(mu));
        scheduler.SetTimesteps(4);
        float[] sigmas = scheduler.Sigmas();
        uint[] expected = c.GetProperty("sigmaBits").EnumerateArray().Select(v => (uint)v.GetInt64()).ToArray();
        int bitDifferences = 0;
        float worstRelative = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float reference = BitConverter.UInt32BitsToSingle(expected[i]);
            if (BitConverter.SingleToUInt32Bits(sigmas[i]) != expected[i])
                bitDifferences++;
            if (reference != 0)
                worstRelative = Math.Max(worstRelative, Math.Abs(sigmas[i] - reference) / Math.Abs(reference));
        }
        output.WriteLine($"{name}: {expected.Length} sigmas, {bitDifferences} differ in bits, worst relative difference {worstRelative:E2}");
        Assert.Equal(expected.Length, sigmas.Length);
        // The engine shifts with its static float32 arithmetic (Fibo2Recipe.SchedulerShift) where diffusers' dynamic path casts and
        // shifts in another float32 order: equal to float32 rounding, not bit for bit (FlowMatchSigmaParityTests holds the bit-exact dynamic path).
        Assert.True(worstRelative < 1e-6f, $"worst relative difference {worstRelative:E2}");
    }

    [Fact]
    public void EditPrompt_IsDiffusersGetEditPrompt()
    {
        JsonElement root = Document.Value.RootElement;
        Assert.Equal(Rmbg3Matte.Instruction, root.GetProperty("instruction").GetString());
        Assert.Equal(root.GetProperty("editPrompt").GetString(), Fibo2EditPrompt.Build(Rmbg3Matte.Instruction, 1));
        Assert.Equal(root.GetProperty("editPrompt").GetString(),
            Fibo2EditPrompt.Build(JsonSerializer.Serialize(new { edit_instruction = Rmbg3Matte.Instruction }), 1));
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void TokenIds_AreTheQwen3VlProcessorsIds(string name)
    {
        JsonElement c = Case(name);
        JsonElement grid = c.GetProperty("gridThw");
        int pads = grid[1].GetInt32() / 2 * (grid[2].GetInt32() / 2);
        using Qwen3Tokenizer tokenizer = new(maxLength: 8192);
        int[] ids = Fibo2EditPrompt.Tokenize(tokenizer, Fibo2EditPrompt.Build(Rmbg3Matte.Instruction, 1), [pads]);
        byte[] bytes = new byte[ids.Length * 8];
        for (int i = 0; i < ids.Length; i++)
            BitConverter.TryWriteBytes(bytes.AsSpan(i * 8), (long)ids[i]);
        Assert.Equal(c.GetProperty("inputIdsLength").GetInt32(), ids.Length);
        Assert.Equal(c.GetProperty("inputIdsSha256").GetString(), Sha(bytes));
    }

    [Fact]
    public void MatteFromPicture_IsPilLumaThenLanczos()
    {
        JsonElement matte = Document.Value.RootElement.GetProperty("matte");
        (int pw, int ph) = Pair(matte.GetProperty("picture"));
        (int sw, int sh) = Pair(matte.GetProperty("source"));
        ImageData picture = Synth(pw, ph);
        byte[] alpha = Rmbg3Matte.AlphaFromPicture(picture.Rgb, pw, ph, sw, sh);
        string actual = Sha(alpha);
        if (actual != matte.GetProperty("matteSha256").GetString())
        {
            int[] expected = matte.GetProperty("matteBlocks").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            output.WriteLine($"matte differs; first 8 sampled values engine {string.Join(",", Sample(alpha, sw, sh).Take(8))} reference {string.Join(",", expected.Take(8))}");
        }
        Assert.Equal(matte.GetProperty("matteSha256").GetString(), actual);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void CoverCrop_AndVisionCopy_HaveDiffusersSizesAndTokenCounts(string name)
    {
        JsonElement c = Case(name);
        (int sw, int sh) = Pair(c.GetProperty("source"));
        (int w, int h) = Pair(c.GetProperty("trained"));
        Qwen3VlImageProcessor processor = new(Qwen3VlVisionConfig.Qwen3Vl8B, 3136, 1605632, imageMean: [0.5f, 0.5f, 0.5f], imageStd: [0.5f, 0.5f, 0.5f]);
        using Fibo2EditImages.Prepared prepared = Fibo2EditImages.Prepare([Synth(sw, sh)], w, h, processor, 32);

        byte[] crop = FromTensor(prepared.Pixels[0], static v => (v + 1f) * 127.5f);
        byte[] vision = FromTensor(prepared.Vision[0], static v => v * 255f, hwc: true);
        (int vw, int vh) = Pair(c.GetProperty("vision").GetProperty("size"));
        JsonElement grid = c.GetProperty("gridThw");
        Assert.Equal(grid[1].GetInt32() / 2 * (grid[2].GetInt32() / 2), prepared.PadCounts[0]);
        Assert.Equal(vw * vh * 3, vision.Length);

        double cropGap = BlockGap(crop, w, h, c.GetProperty("crop").GetProperty("blocks"));
        double visionGap = BlockGap(vision, vw, vh, c.GetProperty("vision").GetProperty("blocks"));
        output.WriteLine($"{name}: crop {w}x{h} block-mean gap {cropGap:F2}, vision {vw}x{vh} block-mean gap {visionGap:F2}; "
            + $"crop exact {Sha(crop) == c.GetProperty("crop").GetProperty("sha256").GetString()}, vision exact {Sha(vision) == c.GetProperty("vision").GetProperty("sha256").GetString()}");
        // The pixels are not asserted yet: the engine's cover-crop is bicubic where diffusers' is PIL Lanczos (see the gated per-pixel test and
        // docs/Research/RMBG3_EVALUATION.md). The sizes and the vision token count are the part that already agrees.
        Assert.True(cropGap < 1.0 && visionGap < 1.0, $"block means differ by {cropGap:F2} / {visionGap:F2} levels");
    }

    private static unsafe byte[] FromTensor(Tensor tensor, Func<float, float> toLevel, bool hwc = false)
    {
        int rank = tensor.Shape.Rank;
        int height = (int)tensor.Shape[rank - 2], width = (int)tensor.Shape[rank - 1];
        float* p = (float*)tensor.DataPointer;
        byte[] bytes = new byte[width * height * 3];
        for (int c = 0; c < 3; c++)
        {
            for (int i = 0; i < width * height; i++)
                bytes[i * 3 + c] = (byte)Math.Clamp(MathF.Round(toLevel(p[c * width * height + i]), MidpointRounding.ToEven), 0f, 255f);
        }
        return bytes;
    }

    /// <summary>Mean absolute difference between the picture's 16 x 16 block means and the reference's (the dumper's <c>blocks</c>).</summary>
    private static double BlockGap(byte[] rgb, int width, int height, JsonElement reference)
    {
        int[] expected = reference.EnumerateArray().Select(v => v.GetInt32()).ToArray();
        double total = 0;
        int index = 0;
        for (int i = 0; i < 16; i++)
        {
            int y0 = (int)(i * height / 16.0), y1 = (int)((i + 1) * height / 16.0);
            for (int j = 0; j < 16; j++)
            {
                int x0 = (int)(j * width / 16.0), x1 = (int)((j + 1) * width / 16.0);
                for (int c = 0; c < 3; c++)
                {
                    double sum = 0;
                    for (int y = y0; y < y1; y++)
                    {
                        for (int x = x0; x < x1; x++)
                            sum += rgb[(y * width + x) * 3 + c];
                    }
                    double mean = Math.Round(sum / ((y1 - y0) * (x1 - x0)), MidpointRounding.ToEven);
                    total += Math.Abs(mean - expected[index++]);
                }
            }
        }
        return total / expected.Length;
    }

    /// <summary>Per-pixel differences of the engine's crop and vision copy against the dumper's saved arrays. Skipped unless
    /// <c>RMBG3_PREP_DIR</c> names the dumper's <c>--out</c> folder (the <c>.crop.npy</c> and <c>.vision.npy</c> files, not committed).</summary>
    [PrepDirFact]
    public void CoverCrop_AndVisionCopy_PixelDifferencesAgainstTheSavedArrays()
    {
        string dir = Environment.GetEnvironmentVariable("RMBG3_PREP_DIR")!;
        Qwen3VlImageProcessor processor = new(Qwen3VlVisionConfig.Qwen3Vl8B, 3136, 1605632, imageMean: [0.5f, 0.5f, 0.5f], imageStd: [0.5f, 0.5f, 0.5f]);
        foreach (object[] row in Cases())
        {
            string name = (string)row[0];
            JsonElement c = Case(name);
            (int sw, int sh) = Pair(c.GetProperty("source"));
            (int w, int h) = Pair(c.GetProperty("trained"));
            using Fibo2EditImages.Prepared prepared = Fibo2EditImages.Prepare([Synth(sw, sh)], w, h, processor, 32);
            byte[] crop = FromTensor(prepared.Pixels[0], static v => (v + 1f) * 127.5f);
            byte[] vision = FromTensor(prepared.Vision[0], static v => v * 255f);
            output.WriteLine($"{name}: crop {Diff(crop, dir, name + ".crop.npy")}; vision {Diff(vision, dir, name + ".vision.npy")}");
        }
    }

    /// <summary>"max, mean, share above 1 level" of the engine's interleaved RGB bytes against a saved uint8 HWC array.</summary>
    private static string Diff(byte[] engine, string dir, string file)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(dir, file));
        int header = 10 + BitConverter.ToUInt16(bytes, 8);
        if (bytes.Length - header != engine.Length)
            return $"size {bytes.Length - header} vs engine {engine.Length}";
        int max = 0, over1 = 0;
        long total = 0;
        for (int i = 0; i < engine.Length; i++)
        {
            int d = Math.Abs(engine[i] - bytes[header + i]);
            max = Math.Max(max, d);
            total += d;
            if (d > 1)
                over1++;
        }
        return $"max {max}, mean {total / (double)engine.Length:F4}, over 1 level {over1 / (double)engine.Length:P3}";
    }

    private sealed class PrepDirFactAttribute : FactAttribute
    {
        public PrepDirFactAttribute()
        {
            string? dir = Environment.GetEnvironmentVariable("RMBG3_PREP_DIR");
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir))
                Skip = "RMBG3_PREP_DIR does not name the folder tools/rmbg3-parity/prep_reference.py wrote.";
        }
    }

    private static IEnumerable<int> Sample(byte[] grey, int width, int height)
    {
        for (int i = 0; i < 16; i++)
        {
            for (int j = 0; j < 16; j++)
                yield return grey[(i * (height - 1) / 15) * width + j * (width - 1) / 15];
        }
    }
}
