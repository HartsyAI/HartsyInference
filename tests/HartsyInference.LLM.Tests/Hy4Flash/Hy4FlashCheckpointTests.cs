using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Hy4Flash;

/// <summary>The checkpoint weight source: block-scaled e4m3 decoding (against torch's own float8 decoder), dtype handling of dense tensors, and an FP8 checkpoint against its exact
/// F32 twin, the values it decodes to. The FP8 model is not compared with the unquantized HF dump, which differs by quantization error.</summary>
public sealed class Hy4FlashCheckpointTests(ITestOutputHelper output)
{
    // Both Hy4.1 repositories have the same tokenizer blob. IDs from Hugging Face tokenizers with no special-token insertion.
    [RealWeightsFact("HARTSY_HY41_TOKENIZER")]
    [Trait("Category", "Integration")]
    public void ReleasedTokenizer_MatchesMultilingualIds()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_HY41_TOKENIZER"))!;
        (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(directory);
        ILlmTokenizer tokenizer = HfChatAssets.LoadTokenizer(directory, [120025], bos, eos);
        Assert.Equal(120000, tokenizer.BosId);
        Assert.Equal(120025, tokenizer.EosId);
        Assert.Equal([802, 5466, 19405, 63357, 13], tokenizer.Encode("The quick brown fox.", false));
        Assert.Equal([63820, 7227, 1935, 298, 32468, 8853, 2252, 320], tokenizer.Encode("水面倒影，橙色的球。", false));
        Assert.Equal([12433, 256, 6636, 5283, 36451, 98], tokenizer.Encode("Hello  123!\n🎥", false));
    }

    // First 4099 BF16 rows of the released lm_head, in a single shard with vocab_size reduced to match.
    // Two inputs exercise the destination row stride across the full tile and the three-row tail.
    [RealWeightsFact("HARTSY_HY41_HEAD_SLICE")]
    [Trait("Category", "Integration")]
    public void ReleasedHeadSlice_ProjectsBothSidesOfTileBoundary()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_HY41_HEAD_SLICE"))!;
        using Hy4FlashCheckpoint checkpoint = Hy4FlashCheckpoint.Open(directory);
        using CpuBackend backend = new();
        float[] input = [.. Enumerable.Range(0, 6144).Select(static i => (i * 187 % 257 - 128) / 64f)];
        Stopwatch timer = Stopwatch.StartNew();
        float[] actual = checkpoint.ProjectHead(backend, input, 2);
        timer.Stop();
        int[] indices = [0, 4095, 4096, 4097, 4098];
        float[] numpy = [1.5395687f, -1.9889321f, 2.2072392f, -2.8808715f, -0.36156058f, 0.02220464f, 2.4566894f, -2.388873f, 1.9641664f, -1.234765f];
        for (int i = 0; i < numpy.Length; i++)
            Assert.InRange(Math.Abs(actual[i / 5 * 4099 + indices[i % 5]] - numpy[i]), 0f, 1e-5f);
        output.WriteLine($"Two 4099-row projections in {timer.Elapsed.TotalMilliseconds:F2} ms. Tile boundary {actual[4095]}, {actual[4096]}.");
    }

    private static string DataDir
    {
        get
        {
            string? dir = AppContext.BaseDirectory;
            while (dir is not null && !Directory.Exists(Path.Combine(dir, "tests", "python-reference", "hy4_flash", "data"))) dir = Path.GetDirectoryName(dir);
            return dir is null ? throw new DirectoryNotFoundException("tests/python-reference/hy4_flash/data not found.") : Path.Combine(dir, "tests", "python-reference", "hy4_flash", "data");
        }
    }

    private static float[] Floats(string base64)
    {
        byte[] bytes = Convert.FromBase64String(base64);
        float[] values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }

    private static float MaxRelative(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        float scale = 1e-30f, worst = 0f;
        foreach (float v in expected) scale = MathF.Max(scale, MathF.Abs(v));
        for (int i = 0; i < expected.Length; i++) worst = MathF.Max(worst, MathF.Abs(expected[i] - actual[i]) / scale);
        return worst;
    }

    private static IEnumerable<string> QuantizedNames(int layers, int moeFrom, int visionLayers)
    {
        for (int v = 0; v < visionLayers; v++) yield return $"vit.layers.{v}.self_attn.o_proj.weight";
        for (int l = 0; l < layers; l++)
        {
            yield return $"model.layers.{l}.self_attn.o_proj.weight";
            yield return $"model.layers.{l}.self_attn.q_b_proj.weight";
            yield return $"model.layers.{l}.self_attn.linear_gate.weight";
            if (l < moeFrom) continue;
            yield return $"model.layers.{l}.mlp.experts.gate_up_proj";
            yield return $"model.layers.{l}.mlp.experts.down_proj";
        }
    }

    [Fact]
    public void BlockDequant_MatchesTorchsFloat8Decoder_IncludingPartialEdgeBlocks()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(DataDir, "fp8", "block_case.json")));
        JsonElement root = document.RootElement;
        long[] shape = [.. root.GetProperty("shape").EnumerateArray().Select(static e => e.GetInt64())];
        byte[] codes = Convert.FromBase64String(root.GetProperty("raw_b64").GetString()!);
        float[] scale = Floats(root.GetProperty("scale_b64").GetString()!);
        float[] expected = Floats(root.GetProperty("expected_b64").GetString()!);

        float[] actual = new float[codes.Length];
        Hy4FlashCheckpoint.DequantizeStack(codes, shape, scale, actual);
        Assert.Equal(expected.Length, actual.Length);
        float worst = MaxRelative(expected, actual);
        output.WriteLine($"block dequant max relative difference {worst:E2} over {actual.Length} values in 4 blocks (3 partial)");
        Assert.True(worst < 1e-7f, $"{worst:E2}");
    }

    [Fact]
    public void BlockDequant_RefusesAScaleGridOfTheWrongSize()
    {
        byte[] codes = new byte[130 * 150];
        float[] scale = new float[3];
        Assert.Throws<InvalidDataException>(() => Hy4FlashCheckpoint.DequantizeStack(codes, [1, 130, 150], scale, new float[codes.Length]));
    }

    [Theory]
    [InlineData(".")]
    [InlineData("fp8")]
    public void ExpertRead_EqualsTheCorrespondingMatrixWithinTheStack(string variant)
    {
        using Hy4FlashCheckpoint source = Hy4FlashCheckpoint.Open(Path.Combine(DataDir, variant));
        const string name = "model.layers.1.mlp.experts.down_proj";
        using Tensor stack = source.Read(name), second = source.ReadExpert(name, 1);
        int size = (int)second.ElementCount;
        Assert.True(second.AsReadOnlySpan<float>().SequenceEqual(stack.AsReadOnlySpan<float>().Slice(size, size)));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.ReadExpert(name, -1));
    }

    [Fact]
    public void PackedExpert_UsesTheMatchingScaleGroupRowAndExpert()
    {
        string dir = Directory.CreateTempSubdirectory("hy41-groups").FullName;
        try
        {
            File.Copy(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Hy4Flash", "v41-int4.config.json"), Path.Combine(dir, "config.json"));
            const string key = "model.layers.1.mlp.experts.down_proj";
            using Tensor codes = new(new TensorShape(2, 2, 17), DType.I32);
            using Tensor scales = new(new TensorShape(2, 2, 2), DType.BF16);
            codes.AsSpan<int>().Clear();
            codes.AsSpan<int>()[34..].Fill(unchecked((int)0xF9873210));
            for (int i = 0; i < 8; i++) scales.AsSpan<ushort>()[i] = TensorCasts.F32ToBf16Bits(i + 1);
            SafeTensorsWriter.Save(Path.Combine(dir, "w.safetensors"), new Dictionary<string, Tensor>
            {
                [key + "_packed"] = codes,
                [key + "_scale"] = scales,
            });
            using Hy4FlashCheckpoint checkpoint = Hy4FlashCheckpoint.Open(dir);
            using Tensor matrix = checkpoint.ReadExpert(key, 1);
            float[] nibble = [-8, -7, -6, -5, -1, 0, 1, 7];
            for (int i = 0; i < 272; i++)
                Assert.Equal(nibble[i % 8] * (5 + 2 * (i / 136) + i % 136 / 128), matrix.AsReadOnlySpan<float>()[i]);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void DenseTensors_KeepTheirValuesAndDtypes()
    {
        using Hy4FlashCheckpoint checkpoint = Hy4FlashCheckpoint.Open(Path.Combine(DataDir));
        using Hy4FlashCheckpoint fp8 = Hy4FlashCheckpoint.Open(Path.Combine(DataDir, "fp8"));
        using Tensor lookup = checkpoint.Read("model.layers.1.engram_layer.lookup_table");
        Assert.Equal(DType.I32, lookup.DType);
        Assert.Equal(250, lookup.ElementCount);

        const string norm = "model.layers.0.input_layernorm.weight";
        using Tensor a = checkpoint.Read(norm), b = fp8.Read(norm);
        Assert.Equal(DType.F32, b.DType);
        Assert.Equal(0f, MaxRelative(a.AsReadOnlySpan<float>(), b.AsReadOnlySpan<float>()));
    }

    // Round to nearest, ties to even, the way the fixture was written (data/bf16 is made from the F32 dump by the same rule).
    private static float ToBf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
        return BitConverter.UInt32BitsToSingle(bits);
    }

    [Fact]
    public void Bf16LayerNorm_ReadsAsTheRoundedFloatsOfTheDump()
    {
        using Hy4FlashCheckpoint bf16 = Hy4FlashCheckpoint.Open(Path.Combine(DataDir, "bf16"));
        using Hy4FlashCheckpoint dump = Hy4FlashCheckpoint.Open(DataDir);
        const string norm = "model.layers.0.input_layernorm.weight";
        using Tensor read = bf16.Read(norm);
        using Tensor reference = dump.Read(norm);
        Assert.Equal(DType.F32, read.DType);
        float[] expected = [.. reference.AsReadOnlySpan<float>().ToArray().Select(ToBf16)];
        Assert.Equal(expected, read.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void Bf16EngramTable_StaysBf16AndItsRowsDecodeExactly()
    {
        using Hy4FlashCheckpoint bf16 = Hy4FlashCheckpoint.Open(Path.Combine(DataDir, "bf16"));
        using Hy4FlashCheckpoint dump = Hy4FlashCheckpoint.Open(DataDir);
        const string table = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
        using Tensor read = bf16.Read(table);
        using Tensor reference = dump.Read(table);
        Assert.Equal(DType.BF16, read.DType);
        int dim = checked((int)reference.Shape[1]);
        Hy4FlashEngramRows rows = new(read);
        float[] got = new float[dim];
        foreach (long row in new long[] { 0, 1, rows.Rows / 2, rows.Rows - 1 })
        {
            rows.Read(row, got);
            float[] expected = [.. reference.AsReadOnlySpan<float>().Slice(checked((int)row * dim), dim).ToArray().Select(ToBf16)];
            Assert.Equal(expected, got);
        }
    }

    [Fact]
    public void F16Tensor_IsRefusedAndTheErrorNamesIt()
    {
        string dir = Path.Combine(Path.GetTempPath(), "hy4-f16-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            File.Copy(Path.Combine(DataDir, "config.json"), Path.Combine(dir, "config.json"));
            const string name = "model.layers.0.input_layernorm.weight";
            byte[] header = System.Text.Encoding.UTF8.GetBytes($"{{\"{name}\":{{\"dtype\":\"F16\",\"shape\":[48],\"data_offsets\":[0,96]}}}}");
            using (FileStream stream = File.Create(Path.Combine(dir, "weights.safetensors")))
            {
                stream.Write(BitConverter.GetBytes((long)header.Length));
                stream.Write(header);
                stream.Write(new byte[96]);
            }
            using Hy4FlashCheckpoint checkpoint = Hy4FlashCheckpoint.Open(dir);
            InvalidDataException error = Assert.Throws<InvalidDataException>(() => checkpoint.Read(name));
            Assert.Contains(name, error.Message);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Fp8Checkpoint_DequantizesEveryQuantizedTensorToTheTwinExactly()
    {
        using Hy4FlashCheckpoint fp8 = Hy4FlashCheckpoint.Open(Path.Combine(DataDir, "fp8"));
        using Hy4FlashCheckpoint twin = Hy4FlashCheckpoint.Open(Path.Combine(DataDir, "fp8_twin"));
        Assert.True(fp8.Config.IsFp8);
        Assert.False(twin.Config.IsFp8);
        int count = 0;
        foreach (string name in QuantizedNames(fp8.Config.NumHiddenLayers, moeFrom: 1, visionLayers: 3))
        {
            using Tensor decoded = fp8.Read(name);
            using Tensor reference = twin.Read(name);
            Assert.Equal(DType.F32, decoded.DType);
            Assert.Equal(reference.Shape.ToString(), decoded.Shape.ToString());
            float worst = MaxRelative(reference.AsReadOnlySpan<float>(), decoded.AsReadOnlySpan<float>());
            Assert.True(worst < 1e-7f, $"{name}: {worst:E2}");
            count++;
        }
        Assert.Equal(16, count);
    }

    [Fact]
    public void Fp8Model_MatchesItsTwinModel_OverTheWholeSequence()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(DataDir, "inputs_text.json")));
        int[] ids = [.. document.RootElement.GetProperty("input_ids").EnumerateArray().Select(static e => e.GetInt32())];
        CpuBackend backend = new();
        using Hy4FlashCheckpoint fp8 = Hy4FlashCheckpoint.Open(Path.Combine(DataDir, "fp8"));
        using Hy4FlashCheckpoint twin = Hy4FlashCheckpoint.Open(Path.Combine(DataDir, "fp8_twin"));
        using Hy4FlashModel quantized = new(backend, fp8.Config, fp8, 64);
        using Hy4FlashModel reference = new(backend, twin.Config, twin, 64);
        using Hy4FlashSequenceState a = quantized.CreateState(), b = reference.CreateState();
        float[] got = quantized.Forward(ids, a, allRows: true);
        float[] want = reference.Forward(ids, b, allRows: true);
        float worst = MaxRelative(want, got);
        output.WriteLine($"fp8 model vs its F32 twin, logits: max relative difference {worst:E2}");
        Assert.True(worst < 1e-5f, $"{worst:E2}");

        using JsonDocument hf = JsonDocument.Parse(File.ReadAllText(Path.Combine(DataDir, "inputs_text.json")));
        float[] dump = NpyReader.ReadFloat32(Path.Combine(DataDir, "text__logits.npy")).Data;
        output.WriteLine($"fp8 model vs the unquantized HF dump, logits: max relative difference {MaxRelative(dump, got):E2} (quantization error, not asserted)");
    }
}
