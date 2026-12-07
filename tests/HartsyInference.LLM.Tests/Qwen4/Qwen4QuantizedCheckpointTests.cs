using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.BlockScale;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The quantized Qwen4 layouts the host reference decodes to F32. Block-scaled FP8 (<c>weight_scale_inv</c>) writes the routed experts as one
/// stacked <c>[E, rows, cols]</c> tensor per projection; ModelOpt NVFP4 (<c>weight_scale</c>, <c>weight_scale_2</c>) writes them per expert. Each test
/// writes the tiny fixture in a quantized layout to a temp folder and loads it. The FP8 decode is checked exactly against the codec's formula; NVFP4
/// against a hand-worked block and the codec's round-trip bound; both against the F32 logits within a stated bound.</summary>
public sealed class Qwen4QuantizedCheckpointTests : IDisposable
{
    private static readonly string TinyModel = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny", "model");

    /// <summary>The token ids of the tiny fixture's <c>meta.json</c>.</summary>
    private static readonly int[] Ids = [3, 141, 255, 26, 5, 350, 89, 255, 12, 200, 44, 9];

    /// <summary>Block edge of the FP8 fixture: 16 by 16, so each projection has a multi-block scale grid (the released layout uses 128).</summary>
    private const int Fp8Block = 16;

    /// <summary>Bound on |logit(FP8) - logit(F32)| over the tiny fixture. Source: this test's output on the fixture, measured 0.0602; the bound is twice that.</summary>
    private const float Fp8LogitBound = 0.12f;

    /// <summary>Bound on |logit(NVFP4) - logit(F32)| over the tiny fixture. Source: this test's output on the fixture, measured 0.1426; the bound is twice that.</summary>
    private const float Nvfp4LogitBound = 0.30f;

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

    /// <summary><see cref="Original"/> holds the F32 weights each quantized tensor was made from; <see cref="Expected"/> the F32 values the FP8 decode
    /// must produce (code times scale); <see cref="Shapes"/> the tensor shapes.</summary>
    private sealed record Quantized(Dictionary<string, float[]> Original, Dictionary<string, float[]> Expected, Dictionary<string, int[]> Shapes);

    private sealed record Source(string Dtype, int[] Shape, byte[] Raw);

    // --- decode -------------------------------------------------------------------------------------------------------------------------------

    [Fact]
    public void Fp8_EveryQuantizedTensorDecodesToItsCodeTimesItsScale()
    {
        string dir = Path.Combine(_work, "fp8");
        Quantized q = WriteQuantized(dir, Layout.Fp8);
        Dictionary<string, float[]> loaded = LoadedWeights(dir);
        Assert.Contains(q.Shapes, s => s.Value.Length == 3);
        Assert.Contains(q.Expected, e => e.Key.EndsWith(".mlp.experts.gate_up_proj", StringComparison.Ordinal));
        foreach ((string key, float[] want) in q.Expected)
            Assert.Equal(want, loaded[key]);
    }

    [Fact]
    public void Fp8_ElementsWithinTheE4M3RoundingOfTheF32Weight()
    {
        string dir = Path.Combine(_work, "fp8");
        Quantized q = WriteQuantized(dir, Layout.Fp8);
        Dictionary<string, float[]> loaded = LoadedWeights(dir);
        foreach ((string key, float[] orig) in q.Original.Where(kv => q.Shapes[kv.Key].Length == 2))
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
    public void Fp8_LogitsWithinTheBoundOfF32()
    {
        string dir = Path.Combine(_work, "fp8");
        WriteQuantized(dir, Layout.Fp8);
        float[] f32 = Logits(TinyModel);
        float d = MaxAbsDiff(f32, Logits(dir));
        _out.WriteLine($"FP8 (16x16 blocks, stacked experts) max |logit - F32 logit| = {d:G9}, bound {Fp8LogitBound}; max |F32 logit| = {MaxAbs(f32):G6}");
        Assert.True(d <= Fp8LogitBound, $"FP8 logits differ from F32 by {d}, bound {Fp8LogitBound}.");
    }

    [Fact]
    public void Nvfp4_ElementsWithinTheCodecRoundTripBound()
    {
        string dir = Path.Combine(_work, "nvfp4");
        Quantized q = WriteQuantized(dir, Layout.Nvfp4);
        Dictionary<string, float[]> loaded = LoadedWeights(dir);
        Assert.Contains(q.Original, kv => kv.Key.Contains(".mlp.experts.0.", StringComparison.Ordinal));
        foreach ((string key, float[] orig) in q.Original)
        {
            float[] got = loaded[key];
            int cols = q.Shapes[key][1];
            for (int r = 0; r < q.Shapes[key][0]; r++)
            for (int b0 = 0; b0 < cols; b0 += 16)
            {
                // The codec's bound for a block: MaxRoundTripError of the block maximum. The fixture's blocks are far above its subnormal threshold.
                float maxAbs = 0;
                for (int c = b0; c < b0 + 16; c++) maxAbs = MathF.Max(maxAbs, MathF.Abs(orig[r * cols + c]));
                float bound = ModelOptNvfp4Codec.MaxRoundTripError * maxAbs;
                for (int c = b0; c < b0 + 16; c++)
                    Assert.True(MathF.Abs(orig[r * cols + c] - got[r * cols + c]) <= bound, $"{key}[{r},{c}]: |error| exceeds {bound}.");
            }
        }
    }

    [Fact]
    public void Nvfp4_BlockMatchesHandWorkedValues()
    {
        // One row of 16 elements. Scale: E4M3 0x38 = 1.0; global scale 2.0; so each element is 2 * e2m1(nibble). Nibbles, in element order:
        // 1 2 3 4 5 6 7 0 | 9 10 11 12 13 14 15 8. e2m1 magnitudes for 1..7: 0.5 1 1.5 2 3 4 6; nibble 8 is +0; the sign is bit 3.
        // Packed low nibble first: byte i holds elements 2i (low) and 2i+1 (high).
        string file = Path.Combine(_work, "hand.safetensors");
        WriteSafetensors(file,
        [
            ("w.weight", "U8", [1, 8], [0x21, 0x43, 0x65, 0x07, 0xA9, 0xCB, 0xED, 0x8F]),
            ("w.weight_scale", "F8_E4M3", [1, 1], [0x38]),
            ("w.weight_scale_2", "F32", [], BitConverter.GetBytes(2f)),
        ]);
        using SafeTensorFile f = SafeTensorFile.Open(file);
        Dictionary<string, SafeTensorFile> files = new() { ["w.weight"] = f, ["w.weight_scale"] = f, ["w.weight_scale_2"] = f };
        float[] got = Qwen4QuantizedWeights.ReadNvfp4(files, "w.weight");
        float[] want = [1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, 0];
        Assert.Equal(want, got);
    }

    [Fact]
    public void Nvfp4_LogitsWithinTheBoundOfF32()
    {
        string dir = Path.Combine(_work, "nvfp4");
        WriteQuantized(dir, Layout.Nvfp4);
        float[] f32 = Logits(TinyModel);
        float d = MaxAbsDiff(f32, Logits(dir));
        _out.WriteLine($"NVFP4 (ModelOpt, per-expert routed) max |logit - F32 logit| = {d:G9}, bound {Nvfp4LogitBound}; max |F32 logit| = {MaxAbs(f32):G6}");
        Assert.True(d <= Nvfp4LogitBound, $"NVFP4 logits differ from F32 by {d}, bound {Nvfp4LogitBound}.");
    }

    [Fact]
    public void DecodedHostBytes_CountsTheF32Size_NotTheFileSize()
    {
        string dir = Path.Combine(_work, "fp8");
        WriteQuantized(dir, Layout.Fp8);
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "config.json")));
        long file = new FileInfo(Path.Combine(dir, "model.safetensors")).Length;
        long decoded = Qwen4ReferenceModel.DecodedHostBytes(dir, cfg);
        Assert.True(decoded > file, $"decoded {decoded} bytes from a {file}-byte FP8 file.");
    }

    // --- refusals and checks ------------------------------------------------------------------------------------------------------------------

    [Fact]
    public void Fp8_WeightWithoutItsScaleGridIsRefusedByName()
    {
        string dir = Path.Combine(_work, "fp8-noscale");
        WriteQuantized(dir, Layout.Fp8, dropCompanions: true);
        InvalidDataException e = Assert.Throws<InvalidDataException>(() => Qwen4ReferenceModel.Load(dir));
        Assert.Contains("_scale_inv", e.Message);
        Assert.Contains("has no", e.Message);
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
    public void Fp8_ZeroBlockSizeKeepsTheArgumentExceptionOfTheCodec()
    {
        using Tensor weight = new(new TensorShape(2, 2), DType.F8E4M3);
        using Tensor scale = new(new TensorShape(1, 1), DType.F32);
        Assert.Throws<ArgumentOutOfRangeException>(() => Fp8BlockF32Codec.Dequantize(weight, scale, 0, 16));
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

    /// <summary>Writes the tiny fixture as one safetensors file in <paramref name="dir"/>. Every tensor is copied verbatim except: the 2-D projections the
    /// reference reads (<c>layers.*.weight</c> outside the PLE layers), which are quantized in <paramref name="layout"/>; and, for FP8, the per-expert
    /// routed projections, which are stacked into one <c>[E, rows, cols]</c> F8 tensor per gate_up and down. For NVFP4 the per-expert projections
    /// stay per expert and are quantized like the other projections.</summary>
    private static Quantized WriteQuantized(string dir, Layout layout, bool dropCompanions = false)
    {
        Directory.CreateDirectory(dir);
        Dictionary<string, Source> source = new(StringComparer.Ordinal);
        foreach (string shard in Directory.GetFiles(TinyModel, "*.safetensors").OrderBy(f => f, StringComparer.Ordinal))
        {
            using SafeTensorFile f = SafeTensorFile.Open(shard);
            foreach (string key in f.Keys)
                source[key] = new Source(f.DtypeOf(key), f.ShapeOf(key), f.ReadRawBytes(key, out _));
        }

        Dictionary<string, float[]> original = new(StringComparer.Ordinal), expected = new(StringComparer.Ordinal);
        Dictionary<string, int[]> shapes = new(StringComparer.Ordinal);
        List<(string Key, string Dtype, int[] Shape, byte[] Data)> outTensors = [];
        HashSet<string> consumed = new(StringComparer.Ordinal);

        if (layout == Layout.Fp8)
        {
            foreach (string probe in source.Keys.Where(k => k.EndsWith(".mlp.experts.0.gate_proj.weight", StringComparison.Ordinal)).OrderBy(k => k, StringComparer.Ordinal))
            {
                string experts = probe[..^".0.gate_proj.weight".Length];
                int count = 0;
                while (source.ContainsKey($"{experts}.{count}.gate_proj.weight")) count++;
                int inter = source[probe].Shape[0], hidden = source[probe].Shape[1];
                float[] gateUp = new float[count * 2 * inter * hidden], down = new float[count * hidden * inter];
                for (int x = 0; x < count; x++)
                {
                    string gate = $"{experts}.{x}.gate_proj.weight", up = $"{experts}.{x}.up_proj.weight", dn = $"{experts}.{x}.down_proj.weight";
                    Values(source[gate]).CopyTo(gateUp, x * 2 * inter * hidden);
                    Values(source[up]).CopyTo(gateUp, x * 2 * inter * hidden + inter * hidden);
                    Values(source[dn]).CopyTo(down, x * hidden * inter);
                    consumed.Add(gate);
                    consumed.Add(up);
                    consumed.Add(dn);
                }
                EmitFp8Stack(outTensors, original, expected, shapes, experts + ".gate_up_proj", gateUp, [count, 2 * inter, hidden], dropCompanions);
                EmitFp8Stack(outTensors, original, expected, shapes, experts + ".down_proj", down, [count, hidden, inter], dropCompanions);
            }
        }

        foreach (string key in source.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            if (consumed.Contains(key)) continue;
            Source s = source[key];
            bool isLayer = key.StartsWith("model.language_model.layers.", StringComparison.Ordinal) && !key.Contains(".ple.", StringComparison.Ordinal);
            if (isLayer && key.EndsWith(".weight", StringComparison.Ordinal) && s.Shape.Length == 2 && s.Dtype is "F32" or "BF16")
            {
                float[] v = Values(s);
                original[key] = v;
                shapes[key] = s.Shape;
                if (layout == Layout.Fp8)
                {
                    (byte[] q, float[] grid) = Fp8Quantize(v, s.Shape[0], s.Shape[1], Fp8Block);
                    expected[key] = Fp8Expected(q, grid, s.Shape[0], s.Shape[1], Fp8Block);
                    outTensors.Add((key, "F8_E4M3", s.Shape, q));
                    if (!dropCompanions) outTensors.Add((key + "_scale_inv", "F32", GridShape(s.Shape), Floats(grid)));
                }
                else
                {
                    AddNvfp4(outTensors, key, v, s.Shape, dropCompanions);
                }
                continue;
            }
            outTensors.Add((key, s.Dtype, s.Shape, s.Raw));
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

    /// <summary>Quantizes a stack <paramref name="shape"/> <c>[E, rows, cols]</c> as E matrices, each with its own scale grid, and writes the codes and the
    /// grids (<c>[E, gridRows, gridCols]</c>) under <paramref name="key"/>.</summary>
    private static void EmitFp8Stack(List<(string Key, string Dtype, int[] Shape, byte[] Data)> outTensors, Dictionary<string, float[]> original,
        Dictionary<string, float[]> expected, Dictionary<string, int[]> shapes, string key, float[] values, int[] shape, bool dropCompanions)
    {
        int count = shape[0], rows = shape[1], cols = shape[2], matrix = rows * cols;
        int[] grid = GridShape([rows, cols]);
        int gridLen = grid[0] * grid[1];
        byte[] codes = new byte[count * matrix];
        float[] grids = new float[count * gridLen], decoded = new float[count * matrix];
        for (int x = 0; x < count; x++)
        {
            (byte[] q, float[] g) = Fp8Quantize(values.AsSpan(x * matrix, matrix).ToArray(), rows, cols, Fp8Block);
            q.CopyTo(codes, x * matrix);
            g.CopyTo(grids, x * gridLen);
            Fp8Expected(q, g, rows, cols, Fp8Block).CopyTo(decoded, x * matrix);
        }
        original[key] = values;
        shapes[key] = shape;
        expected[key] = decoded;
        outTensors.Add((key, "F8_E4M3", shape, codes));
        if (!dropCompanions) outTensors.Add((key + "_scale_inv", "F32", [count, grid[0], grid[1]], Floats(grids)));
    }

    private static void AddNvfp4(List<(string Key, string Dtype, int[] Shape, byte[] Data)> outTensors, string key, float[] v, int[] shape, bool dropCompanions)
    {
        int rows = shape[0], cols = shape[1];
        (byte[] packed, byte[] scales, float global) = ModelOptNvfp4Codec.Quantize(v, rows, cols);
        outTensors.Add((key, "U8", [rows, cols / 2], packed));
        if (dropCompanions) return;
        outTensors.Add((key + "_scale", "F8_E4M3", [rows, cols / 16], scales));
        outTensors.Add((key + "_scale_2", "F32", [], BitConverter.GetBytes(global)));
    }

    /// <summary>The F32 values of a source tensor (F32 or BF16).</summary>
    private static float[] Values(Source s)
    {
        int n = s.Raw.Length / (s.Dtype == "BF16" ? 2 : 4);
        float[] v = new float[n];
        if (s.Dtype == "F32") MemoryMarshal.Cast<byte, float>(s.Raw).CopyTo(v);
        else
            for (int i = 0; i < n; i++) v[i] = BitConverter.Int32BitsToSingle((int)((uint)BinaryPrimitives.ReadUInt16LittleEndian(s.Raw.AsSpan(i * 2, 2)) << 16));
        return v;
    }

    private static int[] GridShape(int[] shape) => [(shape[0] + Fp8Block - 1) / Fp8Block, (shape[1] + Fp8Block - 1) / Fp8Block];

    private static byte[] Floats(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    /// <summary>Nearest finite E4M3 code per element, with one F32 scale per <paramref name="b"/> by <paramref name="b"/> block (scale = block maximum / 448).
    /// The rounding is <see cref="Tensor.CastTo"/>'s F32 to E4M3 conversion.</summary>
    private static (byte[] Q, float[] Grid) Fp8Quantize(float[] w, int rows, int cols, int b)
    {
        int gR = (rows + b - 1) / b, gC = (cols + b - 1) / b;
        float[] scaled = new float[rows * cols];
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
            for (int c = gc * b; c < c1; c++) scaled[r * cols + c] = w[r * cols + c] / s;
        }
        using Tensor x = new(new TensorShape(rows * cols), DType.F32);
        scaled.CopyTo(x.AsSpan<float>());
        using Tensor q8 = x.CastTo(DType.F8E4M3);
        return (q8.AsReadOnlySpan<byte>().ToArray(), grid);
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
