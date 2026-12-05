using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.LLM.Qwen4;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The quantized Qwen4 layouts the host reference decodes to F32: block-scaled FP8 (<c>weight_scale_inv</c>) and ModelOpt NVFP4
/// (<c>weight_scale</c>, <c>weight_scale_2</c>). Each test writes the tiny fixture's projections in the quantized layout to a temp folder,
/// then loads it. The FP8 decode is checked exactly against the codec's formula; the NVFP4 decode against the codec's stated round-trip bound;
/// both against the F32 logits within a bound measured on this fixture. Refusals are checked by name.</summary>
public sealed class Qwen4QuantizedCheckpointTests : IDisposable
{
    private static readonly string TinyModel = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny", "model");

    /// <summary>The token ids of the tiny fixture's <c>meta.json</c>.</summary>
    private static readonly int[] Ids = [3, 141, 255, 26, 5, 350, 89, 255, 12, 200, 44, 9];

    /// <summary>Block edge of the FP8 fixture: 16 by 16, so each projection has a multi-block scale grid (the released layout uses 128).</summary>
    private const int Fp8Block = 16;

    /// <summary>Bound on |logit(FP8) - logit(F32)| over the tiny fixture, for the rounding of every projection to E4M3 with 16-by-16 block scales.
    /// The measured value and the bound are recorded in docs/Checklists/MODEL_STATUS_LLM.md.</summary>
    private const float Fp8LogitBound = 0.12f;

    /// <summary>Bound on |logit(NVFP4) - logit(F32)| over the tiny fixture (E2M1 values, E4M3 scale per 16 elements); recorded with the FP8 bound
    /// in docs/Checklists/MODEL_STATUS_LLM.md.</summary>
    private const float Nvfp4LogitBound = 0.30f;

    private static readonly (float Value, byte Code)[] FiniteE4M3 = Enumerable.Range(0, 256)
        .Where(c => (c & 0x7F) != 0x7F)
        .Select(c => (Fp8BlockF32Codec.E4M3Value((byte)c), (byte)c))
        .ToArray();

    private readonly string _work;
    private readonly ITestOutputHelper _out;

    public Qwen4QuantizedCheckpointTests(ITestOutputHelper output)
    {
        _out = output;
        _work = Path.Combine(Path.GetTempPath(), "qwen4-quant-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_work);
    }

    public void Dispose()
    {
        try
        {
            Directory.Delete(_work, recursive: true);
        }
        catch (IOException e)
        {
            _out.WriteLine($"Could not remove {_work}: {e.Message}");
        }
    }

    private enum Layout { Fp8, Nvfp4 }

    private sealed record Quantized(Dictionary<string, float[]> Original, Dictionary<string, float[]> Expected, Dictionary<string, int[]> Shapes);

    // --- decode -------------------------------------------------------------------------------------------------------------------------------

    [Fact]
    public void Fp8_EveryQuantizedWeightDecodesToItsCodeTimesItsScale()
    {
        string dir = Path.Combine(_work, "fp8");
        Quantized q = WriteQuantized(dir, Layout.Fp8);
        Dictionary<string, float[]> loaded = LoadedWeights(dir);
        Assert.NotEmpty(q.Expected);
        foreach ((string key, float[] want) in q.Expected)
            Assert.Equal(want, loaded[key]);
    }

    [Fact]
    public void Fp8_ElementsWithinTheE4M3RoundingOfTheF32Weight()
    {
        string dir = Path.Combine(_work, "fp8");
        Quantized q = WriteQuantized(dir, Layout.Fp8);
        Dictionary<string, float[]> loaded = LoadedWeights(dir);
        foreach ((string key, float[] orig) in q.Original)
        {
            float[] got = loaded[key];
            int cols = q.Shapes[key][1];
            for (int r = 0; r < q.Shapes[key][0]; r++)
            for (int b0 = 0; b0 < cols; b0 += Fp8Block)
            {
                // E4M3 keeps 3 mantissa bits: a normal value rounds by at most 1/16 of itself, a subnormal one by half its step (2^-10 of the scale).
                float maxAbs = 0;
                for (int c = b0; c < Math.Min(b0 + Fp8Block, cols); c++) maxAbs = MathF.Max(maxAbs, MathF.Abs(orig[r * cols + c]));
                float bound = maxAbs / 16f + maxAbs / 65536f;
                for (int c = b0; c < Math.Min(b0 + Fp8Block, cols); c++)
                    Assert.True(MathF.Abs(orig[r * cols + c] - got[r * cols + c]) <= bound, $"{key}[{r},{c}]: |error| exceeds {bound}.");
            }
        }
    }

    [Fact]
    public void Fp8_LogitsWithinTheMeasuredBoundOfF32()
    {
        string dir = Path.Combine(_work, "fp8");
        WriteQuantized(dir, Layout.Fp8);
        float[] f32 = Logits(TinyModel);
        float d = MaxAbsDiff(f32, Logits(dir));
        _out.WriteLine($"FP8 (16x16 blocks) max |logit - F32 logit| = {d:G9}, bound {Fp8LogitBound}; max |F32 logit| = {MaxAbs(f32):G6}");
        Assert.True(d <= Fp8LogitBound, $"FP8 logits differ from F32 by {d}, bound {Fp8LogitBound}.");
    }

    [Fact]
    public void Nvfp4_ElementsWithinTheCodecRoundTripBound()
    {
        string dir = Path.Combine(_work, "nvfp4");
        Quantized q = WriteQuantized(dir, Layout.Nvfp4);
        Dictionary<string, float[]> loaded = LoadedWeights(dir);
        Assert.NotEmpty(q.Original);
        foreach ((string key, float[] orig) in q.Original)
        {
            float[] got = loaded[key];
            int cols = q.Shapes[key][1];
            for (int r = 0; r < q.Shapes[key][0]; r++)
            for (int b0 = 0; b0 < cols; b0 += 16)
            {
                // The codec's own bound for a block: MaxRoundTripError of the block maximum (blocks below its subnormal threshold are far
                // smaller than this tensor's block maxima, so the normal bound applies to every block here).
                float maxAbs = 0;
                for (int c = b0; c < b0 + 16; c++) maxAbs = MathF.Max(maxAbs, MathF.Abs(orig[r * cols + c]));
                float bound = ModelOptNvfp4Codec.MaxRoundTripError * maxAbs;
                for (int c = b0; c < b0 + 16; c++)
                    Assert.True(MathF.Abs(orig[r * cols + c] - got[r * cols + c]) <= bound, $"{key}[{r},{c}]: |error| exceeds {bound}.");
            }
        }
    }

    [Fact]
    public void Nvfp4_LogitsWithinTheMeasuredBoundOfF32()
    {
        string dir = Path.Combine(_work, "nvfp4");
        WriteQuantized(dir, Layout.Nvfp4);
        float[] f32 = Logits(TinyModel);
        float d = MaxAbsDiff(f32, Logits(dir));
        _out.WriteLine($"NVFP4 (ModelOpt) max |logit - F32 logit| = {d:G9}, bound {Nvfp4LogitBound}; max |F32 logit| = {MaxAbs(f32):G6}");
        Assert.True(d <= Nvfp4LogitBound, $"NVFP4 logits differ from F32 by {d}, bound {Nvfp4LogitBound}.");
    }

    // --- refusals -----------------------------------------------------------------------------------------------------------------------------

    [Fact]
    public void Fp8_WeightWithoutItsScaleGridIsRefusedByName()
    {
        string dir = Path.Combine(_work, "fp8-noscale");
        WriteQuantized(dir, Layout.Fp8, dropCompanions: true);
        InvalidDataException e = Assert.Throws<InvalidDataException>(() => Qwen4ReferenceModel.Load(dir));
        Assert.Contains("weight_scale_inv", e.Message);
        Assert.Contains("refused", e.Message);
    }

    [Fact]
    public void Nvfp4_WeightWithoutItsGlobalScaleIsRefusedByName()
    {
        string dir = Path.Combine(_work, "nvfp4-noglobal");
        WriteQuantized(dir, Layout.Nvfp4, dropCompanions: true);
        InvalidDataException e = Assert.Throws<InvalidDataException>(() => Qwen4ReferenceModel.Load(dir));
        Assert.Contains("weight_scale_2", e.Message);
    }

    [Fact]
    public void Fp8_StackedRank3WeightIsRefusedByName()
    {
        string file = Path.Combine(_work, "stacked.safetensors");
        WriteSafetensors(file,
        [
            ("w.weight", "F8_E4M3", [2, 16, 16], new byte[512]),
            ("w.weight_scale_inv", "F32", [2, 1, 1], new byte[8]),
        ]);
        using SafeTensorFile f = SafeTensorFile.Open(file);
        Dictionary<string, SafeTensorFile> files = new() { ["w.weight"] = f, ["w.weight_scale_inv"] = f };
        InvalidDataException e = Assert.Throws<InvalidDataException>(() => Qwen4QuantizedWeights.ReadFp8Block(files, "w.weight", 16, 16));
        Assert.Contains("rank 3", e.Message);
    }

    [Fact]
    public void Lora_RequestIsRefusedByName()
    {
        NotSupportedException e = Assert.Throws<NotSupportedException>(() => Qwen4ReferenceModel.Load(TinyModel, null, ["adapter_model.safetensors"]));
        Assert.Contains("LoRA is not built for Qwen4", e.Message);
        Assert.Contains("adapter_model.safetensors", e.Message);
    }

    // --- helpers ------------------------------------------------------------------------------------------------------------------------------

    private static Dictionary<string, float[]> LoadedWeights(string dir)
    {
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(dir, null);
        try { return new Dictionary<string, float[]>(loaded.Weights, StringComparer.Ordinal); }
        finally { foreach (IDisposable d in loaded.Owned) d.Dispose(); }
    }

    private static float[] Logits(string dir)
    {
        using Qwen4ReferenceModel model = Qwen4ReferenceModel.Load(dir);
        return model.Logits(Ids);
    }

    private static float MaxAbs(float[] a)
    {
        float m = 0;
        foreach (float x in a) m = MathF.Max(m, MathF.Abs(x));
        return m;
    }

    private static float MaxAbsDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float d = 0;
        for (int i = 0; i < a.Length; i++) d = MathF.Max(d, MathF.Abs(a[i] - b[i]));
        return d;
    }

    /// <summary>Writes the tiny fixture as one safetensors file in <paramref name="dir"/>: every tensor verbatim, except the projections the
    /// reference reads (2-D <c>layers.*.weight</c> outside the PLE layers), which are written in <paramref name="layout"/>.</summary>
    private static Quantized WriteQuantized(string dir, Layout layout, bool dropCompanions = false)
    {
        Directory.CreateDirectory(dir);
        Dictionary<string, float[]> original = new(StringComparer.Ordinal), expected = new(StringComparer.Ordinal);
        Dictionary<string, int[]> shapes = new(StringComparer.Ordinal);
        List<(string Key, string Dtype, int[] Shape, byte[] Data)> outTensors = [];
        foreach (string shard in Directory.GetFiles(TinyModel, "*.safetensors").OrderBy(f => f, StringComparer.Ordinal))
        {
            using SafeTensorFile f = SafeTensorFile.Open(shard);
            foreach (string key in f.Keys.OrderBy(k => k, StringComparer.Ordinal))
            {
                string dtype = f.DtypeOf(key);
                int[] shape = f.ShapeOf(key);
                bool quantizable = key.StartsWith("model.language_model.layers.", StringComparison.Ordinal) && key.EndsWith(".weight", StringComparison.Ordinal)
                    && !key.Contains(".ple.", StringComparison.Ordinal) && shape.Length == 2 && dtype is "F32" or "BF16";
                if (!quantizable)
                {
                    outTensors.Add((key, dtype, shape, f.ReadRawBytes(key, out _)));
                    continue;
                }
                int rows = shape[0], cols = shape[1];
                float[] v = f.ReadF32(key, out _);
                original[key] = v;
                shapes[key] = shape;
                if (layout == Layout.Fp8)
                {
                    (byte[] q, float[] grid) = Fp8Quantize(v, rows, cols, Fp8Block);
                    expected[key] = Fp8Expected(q, grid, rows, cols, Fp8Block);
                    outTensors.Add((key, "F8_E4M3", shape, q));
                    if (!dropCompanions)
                        outTensors.Add((key + "_scale_inv", "F32", [(rows + Fp8Block - 1) / Fp8Block, (cols + Fp8Block - 1) / Fp8Block],
                            MemoryMarshal.AsBytes(grid.AsSpan()).ToArray()));
                }
                else
                {
                    (byte[] packed, byte[] scales, float global) = ModelOptNvfp4Codec.Quantize(v, rows, cols);
                    outTensors.Add((key, "U8", [rows, cols / 2], packed));
                    if (!dropCompanions)
                    {
                        outTensors.Add((key + "_scale", "F8_E4M3", [rows, cols / 16], scales));
                        outTensors.Add((key + "_scale_2", "F32", [], BitConverter.GetBytes(global)));
                    }
                }
            }
        }
        WriteSafetensors(Path.Combine(dir, "model.safetensors"), outTensors);
        JsonNode config = JsonNode.Parse(File.ReadAllText(Path.Combine(TinyModel, "config.json")))!;
        config["quantization_config"] = new JsonObject
        {
            ["quant_method"] = layout == Layout.Fp8 ? "fp8" : "modelopt",
            ["weight_block_size"] = new JsonArray(JsonValue.Create(Fp8Block), JsonValue.Create(Fp8Block)),
        };
        File.WriteAllText(Path.Combine(dir, "config.json"), config.ToJsonString());
        return new Quantized(original, expected, shapes);
    }

    /// <summary>Nearest finite E4M3 code per element, with one F32 scale per <paramref name="b"/> by <paramref name="b"/> block (scale = block maximum / 448).</summary>
    private static (byte[] Q, float[] Grid) Fp8Quantize(float[] w, int rows, int cols, int b)
    {
        int gR = (rows + b - 1) / b, gC = (cols + b - 1) / b;
        byte[] q = new byte[rows * cols];
        float[] grid = new float[gR * gC];
        for (int gr = 0; gr < gR; gr++)
        for (int gc = 0; gc < gC; gc++)
        {
            int r1 = Math.Min((gr + 1) * b, rows), c1 = Math.Min((gc + 1) * b, cols);
            float maxAbs = 0;
            for (int r = gr * b; r < r1; r++)
            for (int c = gc * b; c < c1; c++) maxAbs = MathF.Max(maxAbs, MathF.Abs(w[r * cols + c]));
            float s = maxAbs == 0 ? 1f : maxAbs / 448f;
            grid[gr * gC + gc] = s;
            for (int r = gr * b; r < r1; r++)
            for (int c = gc * b; c < c1; c++) q[r * cols + c] = Nearest(w[r * cols + c] / s);
        }
        return (q, grid);
    }

    private static byte Nearest(float x)
    {
        byte best = 0;
        float bestDist = float.MaxValue;
        foreach ((float v, byte code) in FiniteE4M3)
        {
            float d = MathF.Abs(v - x);
            if (d < bestDist) { bestDist = d; best = code; }
        }
        return best;
    }

    private static float[] Fp8Expected(byte[] q, float[] grid, int rows, int cols, int b)
    {
        int gC = (cols + b - 1) / b;
        float[] o = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) o[r * cols + c] = Fp8BlockF32Codec.E4M3Value(q[r * cols + c]) * grid[(r / b) * gC + c / b];
        return o;
    }

    /// <summary>Writes a safetensors file: the 8-byte header length, the JSON header, then the tensor bytes in order.</summary>
    private static void WriteSafetensors(string path, IReadOnlyList<(string Key, string Dtype, int[] Shape, byte[] Data)> tensors)
    {
        JsonObject header = new();
        long offset = 0;
        foreach ((string key, string dtype, int[] shape, byte[] data) in tensors)
        {
            JsonArray dims = new();
            foreach (int d in shape) dims.Add(JsonValue.Create(d));
            header[key] = new JsonObject
            {
                ["dtype"] = dtype,
                ["shape"] = dims,
                ["data_offsets"] = new JsonArray(JsonValue.Create(offset), JsonValue.Create(offset + data.Length)),
            };
            offset += data.Length;
        }
        byte[] headerBytes = Encoding.UTF8.GetBytes(header.ToJsonString());
        using FileStream fs = File.Create(path);
        Span<byte> len = stackalloc byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(len, headerBytes.Length);
        fs.Write(len);
        fs.Write(headerBytes);
        foreach ((_, _, _, byte[] data) in tensors) fs.Write(data);
    }
}
