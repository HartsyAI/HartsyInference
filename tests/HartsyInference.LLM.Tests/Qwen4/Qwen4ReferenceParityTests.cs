using System.Text.Json;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The Qwen4 CPU reference must match transformers (c7dbc44, F32) on tiny randomized checkpoints: every residual
/// stream and the logits, with and without the per-layer n-gram embedding. Fixtures come from
/// <c>tests/python-reference/qwen4/dump_tiny.py</c>, run in the Docker reference image.</summary>
public sealed class Qwen4ReferenceParityTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    // Stated before the run: F32 on both sides; a full-model tolerance of 1e-3 absolute on logits and streams.
    private const float Tolerance = 1e-3f;

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void Logits_MatchTransformers(string fixture)
    {
        string dir = Path.Combine(Root, fixture);
        int[] ids = ReadIds(dir);
        using Qwen4ReferenceModel model = Qwen4ReferenceModel.Load(Path.Combine(dir, "model"));
        float[] want = ReadExpected(dir, "logits");
        AssertClose("logits", want, model.Logits(ids));
    }

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void ResidualStreams_MatchTransformers_EveryLayer(string fixture)
    {
        string dir = Path.Combine(Root, fixture);
        int[] ids = ReadIds(dir);
        int layers = ReadMeta(dir).GetProperty("num_layers").GetInt32();
        using Qwen4ReferenceModel model = Qwen4ReferenceModel.Load(Path.Combine(dir, "model"));
        float[][] streams = model.Streams(ids);
        Assert.Equal(layers, streams.Length);
        for (int i = 0; i < layers; i++)
        {
            AssertClose($"layer_{i}", ReadExpected(dir, $"layer_{i}"), streams[i]);
        }
    }

    /// <summary>The stored hash buffers equal the reference's own formula (splitmix64 multipliers and the prime head sizes),
    /// so the table the model reads is the one the checkpoint was built with.</summary>
    [Fact]
    public void NgramBuffers_MatchReferenceFormula()
    {
        string dir = Path.Combine(Root, "tiny_ple");
        string modelDir = Path.Combine(dir, "model");
        using Qwen4ReferenceModel model = Qwen4ReferenceModel.Load(modelDir);
        using SafeTensorFile shard = FindPleShard(modelDir);
        string ek = "model.language_model.layers.1.ple.ple_embedding.";
        long[] mult = shard.ReadI64(ek + "layer_multipliers");
        long[] sizes = shard.ReadI64(ek + "ngram_heads_vocab_sizes");
        long[] offsets = shard.ReadI64(ek + "ngram_heads_offsets");
        JsonElement cfg = ReadConfigText(modelDir);

        ulong unigram = (ulong)cfg.GetProperty("vocab_size").GetInt64();
        int ngram = cfg.GetProperty("ngram_size").GetInt32();
        int perNgram = cfg.GetProperty("heads_per_ngram").GetInt32();
        long baseVocab = cfg.GetProperty("ngram_vocab_size_base").GetInt64();
        long seed = 1234;

        long[] wantMult = ReferenceMultipliers(unigram, ngram, ple: 0, seed);
        Assert.Equal(wantMult, mult);

        int heads = (ngram - 1) * perNgram;
        long[] wantSizes = new long[heads];
        long[] wantOffsets = new long[heads];
        long running = 0;
        for (int h = 0; h < heads; h++)
        {
            wantSizes[h] = NthPrimeAfter(baseVocab - 1, 0 * heads + h + 1);
            wantOffsets[h] = running;
            running += wantSizes[h];
        }
        Assert.Equal(wantSizes, sizes);
        Assert.Equal(wantOffsets, offsets);
    }

    /// <summary>Negative control: a different prompt must move the logits far beyond the tolerance, and a corrupted reference
    /// must be flagged by the comparison.</summary>
    [Fact]
    public void NegativeControl_ComparisonHasPower()
    {
        string dir = Path.Combine(Root, "tiny");
        int[] ids = ReadIds(dir);
        using Qwen4ReferenceModel model = Qwen4ReferenceModel.Load(Path.Combine(dir, "model"));
        float[] want = ReadExpected(dir, "logits");

        int[] other = (int[])ids.Clone();
        other[^1] = (other[^1] + 17) % 250;
        float[] a = model.Logits(ids), b = model.Logits(other);
        float moved = 0;
        for (int i = 0; i < a.Length; i++) moved = MathF.Max(moved, MathF.Abs(a[i] - b[i]));
        Assert.True(moved > 10 * Tolerance, $"a changed prompt moved the logits only {moved}; the tolerance cannot detect real differences");

        float[] corrupted = (float[])want.Clone();
        corrupted[corrupted.Length / 2] += 0.05f;
        Assert.IsType<Xunit.Sdk.TrueException>(Record.Exception(() => AssertClose("corrupted", corrupted, a)));
    }

    /// <summary>Selection control: with the budget restored to dense (every key), the logits must leave the sparse reference's
    /// tolerance. A parity check that ignored the indexer would pass on the dense fixture and fail here.</summary>
    [Fact]
    public void NegativeControl_IndexerSelectionIsExercised()
    {
        string dir = Path.Combine(Root, "tiny_sparse");
        using Qwen4ReferenceModel dense = Qwen4ReferenceModel.Load(Path.Combine(dir, "model"), c => c with { IndexerBudget = 4096 });
        Assert.IsType<Xunit.Sdk.TrueException>(Record.Exception(() => AssertClose("dense attention", ReadExpected(dir, "logits"), dense.Logits(ReadIds(dir)))));
    }

    /// <summary>Formula control: flipping the Gated DeltaNet output gate from sigmoid to SiLU must move the logits past the tolerance.</summary>
    [Fact]
    public void NegativeControl_OutputGateFormulaIsExercised()
    {
        string dir = Path.Combine(Root, "tiny");
        using Qwen4ReferenceModel flipped = Qwen4ReferenceModel.Load(Path.Combine(dir, "model"), c => c with { OutputGateSilu = true });
        Assert.IsType<Xunit.Sdk.TrueException>(Record.Exception(() => AssertClose("flipped gate", ReadExpected(dir, "logits"), flipped.Logits(ReadIds(dir)))));
    }

    /// <summary>Formula control: removing the n-gram embedding from the reference must move the logits past the tolerance, so the
    /// PLE block is exercised by the PLE fixture.</summary>
    [Fact]
    public void NegativeControl_PleBlockIsExercised()
    {
        string dir = Path.Combine(Root, "tiny_ple");
        using Qwen4ReferenceModel withoutPle = Qwen4ReferenceModel.Load(Path.Combine(dir, "model"), c => c with { PleLayers = [] });
        Assert.IsType<Xunit.Sdk.TrueException>(Record.Exception(() => AssertClose("without PLE", ReadExpected(dir, "logits"), withoutPle.Logits(ReadIds(dir)))));
    }

    // --- helpers -----------------------------------------------------------------------------------------------------

    private static int[] ReadIds(string dir) =>
        ReadMeta(dir).GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();

    private static JsonElement ReadMeta(string dir)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "meta.json")));
        return doc.RootElement.Clone();
    }

    private static JsonElement ReadConfigText(string modelDir)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        return doc.RootElement.GetProperty("text_config").Clone();
    }

    private static float[] ReadExpected(string dir, string name)
    {
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(dir, "expected.safetensors"));
        return expected.ReadF32(name, out _);
    }

    private static SafeTensorFile FindPleShard(string modelDir)
    {
        string index = File.ReadAllText(Path.Combine(modelDir, "model.safetensors.index.json"));
        using JsonDocument doc = JsonDocument.Parse(index);
        string key = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers";
        string file = doc.RootElement.GetProperty("weight_map").GetProperty(key).GetString()!;
        return SafeTensorFile.Open(Path.Combine(modelDir, file));
    }

    private const ulong Gamma = 0x9E3779B97F4A7C15UL, M1 = 0xBF58476D1CE4E5B9UL, M2 = 0x94D049BB133111EBUL;

    private static ulong Splitmix64(ulong value)
    {
        unchecked
        {
            value += Gamma;
            value = (value ^ (value >> 30)) * M1;
            value = (value ^ (value >> 27)) * M2;
            return value ^ (value >> 31);
        }
    }

    /// <summary>Multipliers as <c>_build_layer_multipliers</c> computes them (PRIME_1 = 10007).</summary>
    private static long[] ReferenceMultipliers(ulong unigramVocab, int ngramSize, int ple, long seed)
    {
        ulong maxLong = (ulong)long.MaxValue / unigramVocab;
        ulong halfBound = Math.Max(1UL, maxLong / 2);
        ulong baseSeed = unchecked((ulong)seed + 10007UL * (ulong)ple);
        long[] result = new long[ngramSize];
        for (int i = 0; i < ngramSize; i++)
        {
            ulong value = unchecked(baseSeed + Gamma * (ulong)(i + 1));
            result[i] = (long)(2 * (Splitmix64(value) % halfBound) + 1);
        }
        return result;
    }

    private static long NthPrimeAfter(long start, int count)
    {
        long p = start;
        for (int i = 0; i < count; i++)
        {
            p++;
            while (!IsPrime(p)) p++;
        }
        return p;
    }

    private static bool IsPrime(long v)
    {
        if (v < 2) return false;
        if (v % 2 == 0) return v == 2;
        for (long d = 3; d * d <= v; d += 2)
            if (v % d == 0) return false;
        return true;
    }

    private static void AssertClose(string what, float[] want, float[] got)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        int at = -1;
        for (int i = 0; i < got.Length; i++)
        {
            float diff = MathF.Abs(want[i] - got[i]);
            if (diff > worst) { worst = diff; at = i; }
        }
        Assert.True(worst <= Tolerance, $"{what}: max |Δ| = {worst} at {at} (want {(at >= 0 ? want[at] : 0)}, got {(at >= 0 ? got[at] : 0)})");
    }
}
