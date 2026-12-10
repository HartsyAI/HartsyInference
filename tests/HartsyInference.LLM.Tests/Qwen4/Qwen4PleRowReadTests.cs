using System.Runtime.InteropServices;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class Qwen4PleWarmupKnobCollection
{
    public const string Name = "Qwen4PleWarmupKnob";
}

/// <summary>The n-gram table reads of the Qwen4 PLE layer: concurrent reads give the serial result bit for bit, the background warm-up changes
/// no value, and releasing it mid-run is clean.</summary>
[Collection(Qwen4PleWarmupKnobCollection.Name)]
public sealed unsafe class Qwen4PleRowReadTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Theory]
    [InlineData(false, 1)]
    [InlineData(false, 7)]
    [InlineData(true, 1)]
    [InlineData(true, 9)]
    public void ConcurrentRowReads_EqualSerialReads_BitForBit(bool quantized, int tokens)
    {
        DType dtype = quantized ? DType.IQ4_NL : DType.F32;
        Qwen4Config cfg = Config(dtype);
        int rows = cfg.PleHeads * 7;
        int width = cfg.PleEmbedDim / cfg.PleHeads;
        using Tensor table = Table(dtype, rows, width);
        Dictionary<string, IRowTable> concurrent = Qwen4GgufWeights.PleRows(Metadata(cfg), table, cfg);
        Dictionary<string, IRowTable> serial = [];
        Dictionary<string, IRowTable> overlapped = [];
        foreach ((string key, IRowTable value) in concurrent)
        {
            serial[key] = new SerialRowTable(value, concurrent: false);
            overlapped[key] = new SerialRowTable(value, concurrent: true);
        }
        Qwen4PleLayer parallelLayer = Qwen4PleLayer.Create(cfg, cfg.PleLayers[0], Weights(cfg), concurrent);
        Qwen4PleLayer overlappedLayer = Qwen4PleLayer.Create(cfg, cfg.PleLayers[0], Weights(cfg), overlapped);
        Qwen4PleLayer serialLayer = Qwen4PleLayer.Create(cfg, cfg.PleLayers[0], Weights(cfg), serial);
        Random random = new(11);
        int[] ids = Enumerable.Range(0, tokens).Select(_ => random.Next(200)).ToArray();
        float[] x = new float[tokens * cfg.HcCount * cfg.HiddenSize];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() - 0.5);

        float[] expected = serialLayer.Forward(x, ids);
        AssertBitEqual(expected, parallelLayer.Forward(x, ids));
        AssertBitEqual(expected, overlappedLayer.Forward(x, ids));
    }

    [Fact]
    public void ReadRowF32_EqualsReadRowsF32_ForAQuantizedTable()
    {
        Qwen4Config cfg = Config(DType.IQ4_NL);
        int rows = cfg.PleHeads * 7;
        int width = cfg.PleEmbedDim / cfg.PleHeads;
        using Tensor table = Table(DType.IQ4_NL, rows, width);
        IRowTable source = Qwen4GgufWeights.PleRows(Metadata(cfg), table, cfg).Values.First();
        float[] one = new float[width];
        for (int row = 0; row < rows; row++)
        {
            source.ReadRowF32("k", row, one);
            float[] oracle = source.ReadRowsF32("k", row, 1, out _);
            Assert.Equal(oracle, one);
        }
    }

    [Theory]
    [InlineData("on")]
    [InlineData("off")]
    [InlineData("auto")]
    public void TinyGguf_Logits_DoNotDependOnTheWarmupMode(string mode)
    {
        string dir = Path.Combine(Root, "tiny_ple");
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "model", "config.json")));
        string gguf = Path.Combine(Root, "tiny_gguf", "tiny_ple_qwen4exp_f32.gguf");
        float[] baseline = Logits(cfg, gguf, "off");
        float[] withMode = Logits(cfg, gguf, mode);
        Assert.Equal(baseline.Length, withMode.Length);
        for (int i = 0; i < baseline.Length; i++) Assert.Equal(BitConverter.SingleToInt32Bits(baseline[i]), BitConverter.SingleToInt32Bits(withMode[i]));
    }

    [Theory]
    [InlineData("on", 1, 0, true)]
    [InlineData("off", 1L << 40, 1L << 50, false)]
    [InlineData("auto", 100, 125, true)]
    [InlineData("auto", 100, 124, false)]
    [InlineData(null, 100, 1000, true)]
    public void Decide_FollowsTheModeAndTheFreeRam(string? mode, long table, long free, bool expected)
    {
        Assert.Equal(expected, Qwen4PleWarmup.Decide(mode, table, free, out string chosen));
        Assert.False(string.IsNullOrEmpty(chosen));
    }

    [Fact]
    public void Decide_AutoWithUnknownRam_StaysOff() => Assert.False(Qwen4PleWarmup.Decide("auto", 100, null, out _));

    [Fact]
    public void Decide_RefusesAMisspelledMode() => Assert.Throws<ArgumentException>(() => Qwen4PleWarmup.Decide("maybe", 1, 1, out _));

    [Fact]
    public void Warmup_ReachesTheEndOfTheRange()
    {
        const long length = 8L << 20;
        byte* buffer = (byte*)NativeMemory.AllocZeroed((nuint)length);
        try
        {
            using Qwen4PleWarmup warmup = Qwen4PleWarmup.Start(buffer, length, run: true);
            Assert.True(warmup.IsRunning);
            Assert.True(SpinWait.SpinUntil(() => warmup.BytesTouched == length, TimeSpan.FromSeconds(30)));
        }
        finally
        {
            NativeMemory.Free(buffer);
        }
    }

    [Fact]
    public void Warmup_DisposedWhileRunning_StopsBeforeTheRangeEnds()
    {
        const long length = 2L << 30;
        byte* buffer = (byte*)NativeMemory.AllocZeroed((nuint)length);
        try
        {
            Qwen4PleWarmup warmup = Qwen4PleWarmup.Start(buffer, length, run: true);
            warmup.Dispose();
            long touched = warmup.BytesTouched;
            Assert.InRange(touched, 0, length);
            warmup.Dispose();
            Assert.Equal(touched, warmup.BytesTouched);
        }
        finally
        {
            NativeMemory.Free(buffer);
        }
    }

    [Fact]
    public void Warmup_Finished_MarksTheTableResident()
    {
        const long length = 4L << 20;
        byte* buffer = (byte*)NativeMemory.AllocZeroed((nuint)length);
        try
        {
            using ManualResetEventSlim done = new();
            using Qwen4PleWarmup warmup = Qwen4PleWarmup.Start(buffer, length, run: true, onComplete: done.Set);
            Assert.True(done.Wait(TimeSpan.FromSeconds(30)));
            Assert.Equal(length, warmup.BytesTouched);
        }
        finally
        {
            NativeMemory.Free(buffer);
        }
    }

    [Fact]
    public void Warmup_StoppedEarly_DoesNotMarkTheTableResident()
    {
        const long length = 2L << 30;
        byte* buffer = (byte*)NativeMemory.AllocZeroed((nuint)length);
        bool marked = false;
        try
        {
            Qwen4PleWarmup warmup = Qwen4PleWarmup.Start(buffer, length, run: true, onComplete: () => marked = true);
            warmup.Dispose();
            Assert.Equal(warmup.BytesTouched >= length, marked);
        }
        finally
        {
            NativeMemory.Free(buffer);
        }
    }

    [Fact]
    public void ResidentTable_GivesTheSameRowsAsBefore()
    {
        Qwen4Config cfg = Config(DType.F32);
        using Tensor table = Table(DType.F32, cfg.PleHeads * 7, cfg.PleEmbedDim / cfg.PleHeads);
        Dictionary<string, IRowTable> rows = Qwen4GgufWeights.PleRows(Metadata(cfg), table, cfg);
        Qwen4PleLayer layer = Qwen4PleLayer.Create(cfg, cfg.PleLayers[0], Weights(cfg), rows);
        int[] ids = [3, 9, 27, 81, 5];
        float[] x = new float[ids.Length * cfg.HcCount * cfg.HiddenSize];
        for (int i = 0; i < x.Length; i++) x[i] = i % 13 * 0.01f;
        float[] before = layer.Forward(x, ids);
        rows.Values.First().MarkResident();
        AssertBitEqual(before, layer.Forward(x, ids));
    }

    [Fact]
    public void Warmup_NotRun_StartsNoThread()
    {
        byte local = 0;
        using Qwen4PleWarmup warmup = Qwen4PleWarmup.Start(&local, 1, run: false);
        Assert.False(warmup.IsRunning);
    }

    private static float[] Logits(Qwen4Config cfg, string gguf, string mode)
    {
        KnobStore.Set(EngineKnobs.Qwen4PleWarmup, mode);
        try
        {
            Qwen4Weights weights = Qwen4GgufWeights.Load(gguf, cfg);
            using HartsyInference.Core.Backends.Cpu.CpuBackend backend = new();
            using Qwen4Model model = Qwen4Model.FromWeights(backend, weights);
            return model.Logits(Qwen4EngineParityTests.ReadIds(Path.Combine(Root, "tiny_ple")));
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.Qwen4PleWarmup);
        }
    }

    internal static Qwen4Config Config(DType dtype)
    {
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(Root, "tiny_ple", "model", "config.json")));
        // A quantized row must be whole 32-value blocks.
        return dtype == DType.F32 ? cfg : cfg with { PleEmbedDim = cfg.PleHeads * 32 };
    }

    internal static GgufMetadata Metadata(Qwen4Config cfg)
    {
        long[] sizes = new long[cfg.PleHeads];
        long[] offsets = new long[cfg.PleHeads];
        for (int j = 0; j < sizes.Length; j++)
        {
            sizes[j] = 7;
            offsets[j] = j * 7;
        }
        GgufMetadata meta = new();
        meta.Add("qwen4exp.ple.layer_multipliers", Enumerable.Range(0, cfg.NgramSize).Select(static i => 1000003L + i * 7919L).ToArray());
        meta.Add("qwen4exp.ple.head_offsets", offsets);
        meta.Add("qwen4exp.ple.head_vocab_sizes", sizes);
        return meta;
    }

    internal static Tensor Table(DType dtype, int rows, int width)
    {
        Random random = new(5);
        Tensor table = new(new TensorShape(rows, width), dtype);
        if (dtype == DType.F32)
        {
            Span<float> values = table.AsSpan<float>();
            for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() - 0.5);
            return table;
        }
        // IQ4_NL blocks: an fp16 scale of 1.0, then 16 random nibble bytes.
        Span<byte> bytes = new((byte*)table.DataPointer, (int)table.DType.ComputeByteCount(table.ElementCount));
        for (int b = 0; b + 18 <= bytes.Length; b += 18)
        {
            bytes[b] = 0x00;
            bytes[b + 1] = 0x3C;
            for (int i = 2; i < 18; i++) bytes[b + i] = (byte)random.Next(256);
        }
        return table;
    }

    internal static Dictionary<string, float[]> Weights(Qwen4Config cfg)
    {
        int d = cfg.HiddenSize, D = cfg.HcCount * d, E = cfg.PleEmbedDim, K = cfg.PleConvKernel;
        string p = $"model.language_model.layers.{cfg.PleLayers[0]}.ple.";
        Random random = new(3);
        float[] Fill(int n) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() - 0.5) * 0.2f).ToArray();
        return new Dictionary<string, float[]>(StringComparer.Ordinal)
        {
            [p + "key_proj.weight"] = Fill(D * E),
            [p + "value_proj.weight"] = Fill(d * E),
            [p + "norm_key.weight"] = Fill(D),
            [p + "norm_query.weight"] = Fill(D),
            [p + "norm_conv.weight"] = Fill(D),
            [p + "conv1d.weight"] = Fill(D * K),
        };
    }

    internal static void AssertBitEqual(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
    }

    /// <summary>The same table without the memory hint: serial and allocating (the path every table took before the reads overlapped), or with the layer's
    /// no-hint overlapped decodes when <paramref name="concurrent"/>.</summary>
    private sealed class SerialRowTable(IRowTable inner, bool concurrent) : IRowTable
    {
        public bool ConcurrentReads => concurrent;

        public void ReadRowF32(string key, long row, Span<float> destination)
        {
            if (concurrent) inner.ReadRowF32(key, row, destination);
            else inner.ReadRowsF32(key, row, 1, out int width).AsSpan(0, width).CopyTo(destination);
        }

        public int[] ShapeOf(string key) => inner.ShapeOf(key);

        public long[] ReadI64(string key) => inner.ReadI64(key);

        public float[] ReadRowsF32(string key, long firstRow, int rowCount, out int width) => inner.ReadRowsF32(key, firstRow, rowCount, out width);
    }
}
