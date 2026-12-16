using System.Reflection;
using System.Text.Json.Nodes;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests;

/// <summary>The Qwen3-VL decoder's fit route (Duo Intent, plan phase B8) on the CPU: a BF16 checkpoint in several shards re-quantized through the
/// GGUF cache, against the same checkpoint loaded as stored; the LoRA overlay on a quantized base against a hand merge into the rounded base; a
/// two-stage layer split against one backend; and an accounting of what the device route keeps on the host.</summary>
/// <remarks>The quantization bounds are measured on these random tiny models (numbers in the test output) with headroom, not derived; random
/// weights are no evidence for how a quant behaves on the released 32B checkpoint.</remarks>
public sealed unsafe class Qwen3VlQuantizedLoadTests(ITestOutputHelper output) : IDisposable
{
    private const string Text = "model.language_model";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "qwen3vl-quant-" + Guid.NewGuid().ToString("N"));
    private readonly List<Tensor> _owned = [];
    private readonly CpuBackend _backend = new();

    /// <summary>Q8_0 on the B4 fixture (rows of 64 to 128: only the 32-wide blocks fit), with its image and video rows.</summary>
    [Fact]
    public void Q8_0_OnTheFixture_StaysCloseToTheBf16Load()
    {
        (string dir, Qwen3VlConfig config) = WriteFixtureBf16();
        using SafeTensorsLoader expected = new();
        expected.Load(Path.Combine(FixtureDir, "expected.safetensors"));
        string cache = Path.Combine(_root, "q8.gguf");
        using Qwen3VlTextDecoder reference = Qwen3VlTextDecoder.Open(dir, config, _backend);
        using Qwen3VlTextDecoder q8 = Qwen3VlTextDecoder.Open(dir, config, _backend,
            options: new Qwen3VlTextLoadOptions { ProjectionPrecision = DType.Q8_0, QuantCachePath = cache });
        AssertCacheHolds(cache, DType.Q8_0, projections: 6 * 7, head: false);

        int[] ids = Ints(expected, "input_ids");
        (float[] wantLogits, float[] wantRows, float[] wantDecode) = Run(reference, ids, FixtureVisuals(expected, config));
        (float[] logits, float[] rows, float[] decode) = Run(q8, ids, FixtureVisuals(expected, config));
        Measure("fixture Q8_0 prefill logits", wantLogits, logits, 3e-2);
        Measure("fixture Q8_0 layer-4 rows", wantRows, rows, 3e-2);
        Measure("fixture Q8_0 decode logits", wantDecode, decode, 3e-2);
    }

    /// <summary>ComfyUI's INT8 layout (per-row scales, ConvRot where the width allows it) on the embedding, the projections and the head: the CPU
    /// widens it, so what is left against the load as stored is the quantization itself.</summary>
    [Fact]
    public void Int8Tensorwise_OnTheFixture_StaysCloseToTheLoadAsStored()
    {
        using SafeTensorsLoader stored = new(), expected = new();
        stored.Load(Path.Combine(FixtureDir, "model.safetensors"));
        expected.Load(Path.Combine(FixtureDir, "expected.safetensors"));
        Qwen3VlConfig config = Qwen3VlConfig.FromFile(Path.Combine(FixtureDir, "config.json"));
        Dictionary<string, Tensor> int8 = stored.GetAllTensors();
        int packed = PackInt8(int8, groupSize: 64);
        using Qwen3VlTextDecoder reference = Qwen3VlTextDecoder.FromWeights(stored.GetAllTensors(), config, _backend);
        using Qwen3VlTextDecoder quantized = Qwen3VlTextDecoder.FromWeights(int8, config, _backend);
        int[] ids = Ints(expected, "input_ids");
        (float[] wantLogits, _, float[] wantDecode) = Run(reference, ids, FixtureVisuals(expected, config));
        (float[] logits, _, float[] decode) = Run(quantized, ids, FixtureVisuals(expected, config));
        Assert.True(packed > 7 * config.Text.NumLayers, $"only {packed} weights were quantized");
        Measure("fixture int8_tensorwise prefill logits", wantLogits, logits, 5e-2);
        Measure("fixture int8_tensorwise decode logits", wantDecode, decode, 5e-2);
    }

    /// <summary>The magic prompt's real setup, a LoRA over ComfyUI's INT8 encoder: against the widened INT8 weights with each delta merged by hand,
    /// on the CPU.</summary>
    [Fact]
    public void AdapterOnAnInt8Base_MatchesAHandMergeIntoTheWidenedBase()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 43);
        using ShardSet source = LoadAll(dir);
        Dictionary<string, Tensor> int8 = source.Names.ToDictionary(name => name, source.GetTensor, StringComparer.Ordinal);
        PackInt8(int8, groupSize: 256);
        Qwen3VlTextAdapter adapter = ProjectionAdapter(config, 47), factors = ProjectionAdapter(config, 47);
        Dictionary<string, Tensor> merged = new(StringComparer.Ordinal);
        foreach ((string name, Tensor tensor) in int8)
        {
            float[] w = Track(ProjectionOps.EnsureF32(tensor)).AsReadOnlySpan<float>().ToArray();
            if (factors.Deltas.FirstOrDefault(d => FullKey(d.Key) == name).Value is LowRankAdjunctTerm { Down: Tensor down, Up: Tensor up } delta)
            {
                ReadOnlySpan<float> a = down.AsReadOnlySpan<float>(), b = up.AsReadOnlySpan<float>();
                (int outF, int inF, int rank) = ((int)tensor.Shape[0], (int)tensor.Shape[1], (int)down.Shape[0]);
                for (int o = 0; o < outF; o++)
                    for (int i = 0; i < inF; i++)
                        for (int k = 0; k < rank; k++) w[o * inF + i] += delta.Scale * b[o * rank + k] * a[k * inF + i];
            }
            merged[name] = tensor.Shape.Rank == 2 ? Owned(w, (int)tensor.Shape[0], (int)tensor.Shape[1]) : Track(tensor.CastTo(DType.F32));
        }
        int[] prompt = [3, 7, 99, 450, 12, 300, 7, 41];
        using Qwen3VlTextDecoder withAdapter = Qwen3VlTextDecoder.FromWeights(int8, config, _backend, adapter: adapter);
        using Qwen3VlTextDecoder reference = Qwen3VlTextDecoder.FromWeights(merged, config, _backend);
        using Qwen3VlTextDecoder plain = Qwen3VlTextDecoder.FromWeights(int8, config, _backend);
        (float[] wantLogits, _, float[] wantDecode) = Run(reference, prompt, []);
        (float[] logits, _, float[] decode) = Run(withAdapter, prompt, []);
        Measure("INT8 + adapter vs hand merge, prefill logits", wantLogits, logits, 1e-5);
        Measure("INT8 + adapter vs hand merge, decode logits", wantDecode, decode, 1e-5);
        double effect = RelRms(Run(plain, prompt, []).Logits, logits);
        output.WriteLine($"the adapter moves the logits by {effect:E2}");
        Assert.True(effect > 1e-2, "the adapter changed nothing");
        foreach (LowRankAdjunctTerm term in factors.Deltas.Values)
        {
            term.Down.Dispose();
            term.Up?.Dispose();
        }
    }

    public static TheoryData<string, double> Quants => new()
    {
        { "Q8_0", 2e-2 }, { "Q6_K", 4e-2 }, { "Q5_K", 8e-2 }, { "Q4_K", 1.6e-1 },
    };

    /// <summary>Each block type on a wider tiny model (rows of 256 and 512, so the K-quants fit): prefill logits and the layer-3 rows against the
    /// BF16 load, and how many of 16 greedy steps pick the same token.</summary>
    [Theory]
    [MemberData(nameof(Quants))]
    public void BlockTypes_OnAWiderModel_StayCloseToTheBf16Load(string quant, double bound)
    {
        DType type = GgufQuantCache.ResolveQuant(quant)!.Value;
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 11);
        string cache = Path.Combine(_root, quant + ".gguf");
        using Qwen3VlTextDecoder reference = Qwen3VlTextDecoder.Open(dir, config, _backend);
        using Qwen3VlTextDecoder quantized = Qwen3VlTextDecoder.Open(dir, config, _backend,
            options: new Qwen3VlTextLoadOptions { ProjectionPrecision = type, HeadPrecision = type, QuantCachePath = cache });
        AssertCacheHolds(cache, type, projections: config.Text.NumLayers * 7, head: true);

        int[] prompt = [.. Enumerable.Range(0, 24).Select(i => (i * 37 + 5) % 500)];
        (float[] wantLogits, float[] wantRows, _) = Run(reference, prompt, []);
        (float[] logits, float[] rows, _) = Run(quantized, prompt, []);
        Measure($"wide {quant} prefill logits", wantLogits, logits, bound);
        Measure($"wide {quant} layer-3 rows", wantRows, rows, bound);
        int same = GreedyAgreement(reference, quantized, prompt, 16);
        output.WriteLine($"wide {quant}: {same}/16 greedy steps pick the BF16 load's token");
        Assert.True(same >= 15, $"wide {quant}: only {same}/16 greedy steps agree with the BF16 load");
    }

    /// <summary>The overlay (vocabulary cut, two replaced rows, rank-3 LoRA on q, k, v, o of every layer and on the head) on a Q4_K base, against
    /// the cache's own rounded weights widened to F32 with each delta merged by hand: the adjunct survives the packed load and adds what a merge
    /// adds. On the CPU the packed weights are widened, so this checks load order and the adjunct, not a packed GEMM with an adjunct.</summary>
    [Fact]
    public void AdapterOnAQuantizedBase_MatchesAHandMergeIntoTheRoundedBase()
    {
        const int Rank = 3, Cut = 500;
        const float Scale = 2f;
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 23);
        string cache = Path.Combine(_root, "q4k-adapter.gguf");
        int hidden = config.Text.HiddenSize;
        Random random = new(29);
        Dictionary<string, (float[] A, float[] B, int Out, int In)> factors = [];
        using (ShardSet shapes = LoadAll(dir))
        {
            foreach (string key in Enumerable.Range(0, config.Text.NumLayers)
                .SelectMany(l => new[] { "q", "k", "v", "o" }.Select(p => $"layers.{l}.self_attn.{p}_proj.weight")).Append(Qwen3VlTextAdapter.LmHeadKey))
            {
                Tensor w = shapes.GetTensor(FullKey(key));
                int outF = key == Qwen3VlTextAdapter.LmHeadKey ? Cut : (int)w.Shape[0], inF = (int)w.Shape[1];
                factors[key] = (RandomArray(random, Rank * inF, 0.1f), RandomArray(random, outF * Rank, 0.1f), outF, inF);
            }
        }
        int[] replacedIds = [7, 450];
        float[] replacedRows = RandomArray(random, 2 * hidden, 0.5f);
        Qwen3VlTextAdapter Adapter() => new()
        {
            VocabSize = Cut, ReplacedTokenIds = replacedIds, ReplacedTokenRows = replacedRows,
            Deltas = factors.ToDictionary(kv => kv.Key, kv => new LowRankAdjunctTerm
            {
                Down = Owned(kv.Value.A, Rank, kv.Value.In, track: false), Up = Owned(kv.Value.B, kv.Value.Out, Rank, track: false), Scale = Scale,
            }),
        };
        using Qwen3VlTextDecoder withAdapter = Qwen3VlTextDecoder.Open(dir, config, _backend, Adapter(),
            new Qwen3VlTextLoadOptions { ProjectionPrecision = DType.Q4_K, HeadPrecision = DType.Q4_K, QuantCachePath = cache });

        // The reference: the cache's rounded weights widened to F32, the stored BF16 rest, each delta merged and the rows written by hand.
        Dictionary<string, Tensor> merged = new(StringComparer.Ordinal);
        using ShardSet source = LoadAll(dir);
        using GgufLoader rounded = new();
        rounded.Load(cache);
        Dictionary<string, Tensor> packed = GgufQuantizer.ReadBack(rounded, name => source.GetTensor(name).Shape);
        foreach (string name in source.Names)
        {
            Tensor f32 = packed.TryGetValue(name, out Tensor? q) ? Track(GgufDequantizer.Dequantize(q, DType.F32)) : Track(source.GetTensor(name).CastTo(DType.F32));
            merged[name] = f32;
        }
        foreach ((string key, (float[] a, float[] b, int outF, int inF)) in factors)
        {
            float[] w = merged[FullKey(key)].AsReadOnlySpan<float>()[..(outF * inF)].ToArray();
            for (int o = 0; o < outF; o++)
                for (int i = 0; i < inF; i++)
                {
                    float delta = 0;
                    for (int r = 0; r < Rank; r++) delta += b[o * Rank + r] * a[r * inF + i];
                    w[o * inF + i] += Scale * delta;
                }
            merged[FullKey(key)] = Owned(w, outF, inF);
        }
        float[] embed = merged[$"{Text}.embed_tokens.weight"].AsReadOnlySpan<float>()[..(Cut * hidden)].ToArray();
        for (int r = 0; r < replacedIds.Length; r++)
            for (int i = 0; i < hidden; i++)
                embed[replacedIds[r] * hidden + i] = Core.Numerics.BFloat16Bits.ToFloat(Core.Numerics.BFloat16Bits.FromFloat(replacedRows[r * hidden + i]));
        merged[$"{Text}.embed_tokens.weight"] = Owned(embed, Cut, hidden);
        Qwen3VlConfig cut = config with { Text = config.Text with { VocabSize = Cut } };
        using Qwen3VlTextDecoder reference = Qwen3VlTextDecoder.FromWeights(merged, cut, _backend);

        int[] prompt = [3, 7, 99, 450, 12, 300, 7, 41];
        (float[] wantLogits, float[] wantRows, float[] wantDecode) = Run(reference, prompt, []);
        (float[] logits, float[] rows, float[] decode) = Run(withAdapter, prompt, []);
        Assert.Equal(Cut, logits.Length);
        Measure("Q4_K + adapter vs hand merge, prefill logits", wantLogits, logits, 1e-5);
        Measure("Q4_K + adapter vs hand merge, layer-3 rows", wantRows, rows, 1e-5);
        Measure("Q4_K + adapter vs hand merge, decode logits", wantDecode, decode, 1e-5);
        using Qwen3VlTextDecoder plain = Qwen3VlTextDecoder.Open(dir, config, _backend,
            options: new Qwen3VlTextLoadOptions { ProjectionPrecision = DType.Q4_K, HeadPrecision = DType.Q4_K, QuantCachePath = cache });
        Assert.True(RelRms(Run(plain, prompt, []).Logits[..Cut], logits) > 1e-3, "the adapter changed nothing");
    }

    /// <summary>The fixture split over two CPU backends at layer 2, so the third deepstack addend lands on the second stage: the logits, the captured
    /// rows and a decode step equal the one-backend run exactly.</summary>
    [Fact]
    public void TwoCpuStages_EqualOneBackend()
    {
        using SafeTensorsLoader weights = new(), expected = new();
        weights.Load(Path.Combine(FixtureDir, "model.safetensors"));
        expected.Load(Path.Combine(FixtureDir, "expected.safetensors"));
        Qwen3VlConfig config = Qwen3VlConfig.FromFile(Path.Combine(FixtureDir, "config.json"));
        using CpuBackend second = new();
        LlmPlacement split = new([new LlmStage(_backend, 0, 2), new LlmStage(second, 2, config.Text.NumLayers)]);
        using Qwen3VlTextDecoder one = Qwen3VlTextDecoder.FromWeights(weights.GetAllTensors(), config, _backend);
        using Qwen3VlTextDecoder two = Qwen3VlTextDecoder.FromWeights(weights.GetAllTensors(), config, _backend,
            options: new Qwen3VlTextLoadOptions { Placement = split });
        Assert.Same(split, two.Placement);
        int[] ids = Ints(expected, "input_ids");
        (float[] wantLogits, float[] wantRows, float[] wantDecode) = Run(one, ids, FixtureVisuals(expected, config));
        (float[] logits, float[] rows, float[] decode) = Run(two, ids, FixtureVisuals(expected, config));
        Assert.Equal(wantLogits, logits);
        Assert.Equal(wantRows, rows);
        Assert.Equal(wantDecode, decode);
    }

    /// <summary>What the device route holds on the host, on a 4-shard wide model at Q8_0 with a backend stub that keeps Q8_0 packed: every projection
    /// and the head stay views of the mapped cache (no BF16 or F32 copy of a projection), and the owned bytes among the model's weights are the
    /// norms and the fused gate/up and q/k/v concatenations <see cref="GenericTransformer"/> makes at the packed size. The conversion itself holds at most
    /// <see cref="GgufQuantCache.ParallelProduceAhead"/> tensors in F32 at a time (by construction of the cache writer, not measured here).</summary>
    [Fact]
    public void DeviceRoute_KeepsProjectionsMappedAndPacked()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 31, shards: 4);
        Assert.Equal(4, Directory.GetFiles(dir, "*.safetensors").Length);
        IBackend device = DenseTextWeightPolicyTests.PackingBackend.Create(DType.Q8_0);
        using Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.Open(dir, config, device,
            options: new Qwen3VlTextLoadOptions { ProjectionPrecision = DType.Q8_0, HeadPrecision = DType.Q8_0, QuantCachePath = Path.Combine(_root, "dev.gguf") });

        TransformerConfig text = config.Text;
        long projectionBf16 = 2L * text.NumLayers * ((long)text.HiddenSize * text.HeadDim * (2L * text.NumHeads + 2L * text.NumKvHeads)
            + 3L * text.HiddenSize * text.IntermediateSize) + 2L * text.VocabSize * text.HiddenSize;
        long owned = 0, fused = 0, mappedPacked = 0;
        foreach (Tensor t in decoder.Model.EnumerateWeights(includeRedundantSplits: true).Distinct(ReferenceEqualityComparer.Instance).Cast<Tensor>())
        {
            long bytes = Tensor.ComputeByteSize(t.Shape, t.DType);
            if (!t.OwnsMemory)
            {
                Assert.Equal(DType.Q8_0, t.DType);   // only the cache's packed tensors are borrowed
                mappedPacked += bytes;
                continue;
            }
            owned += bytes;
            if (t.DType == DType.Q8_0) fused += bytes;   // a concatenation of packed rows
            else Assert.True(t.DType == DType.F32 && (t.Shape.Rank == 1 || t.Shape[0] == text.VocabSize),
                $"an owned {t.DType} {t.Shape} tensor that is neither a norm nor the embedding");
        }
        // The embedding is not among the enumerated weights: it is a host gather table, F32 by construction (4 bytes per value).
        output.WriteLine($"BF16 projections+head {projectionBf16 >> 10} KiB; mapped packed {mappedPacked >> 10} KiB; owned {owned >> 10} KiB "
            + $"(fused packed concatenations {fused >> 10} KiB, norms {(owned - fused) >> 10} KiB); host embedding F32 "
            + $"{(4L * text.VocabSize * text.HiddenSize) >> 10} KiB");
        Assert.True(mappedPacked > 0);
        long q8Bytes = DType.Q8_0.ComputeByteCount(projectionBf16 / 2);
        Assert.True(fused <= q8Bytes, "the fused copies exceed one packed copy of the projections");
        Assert.Equal(DType.Q8_0.ComputeByteCount(projectionBf16 / 2), mappedPacked);   // every projection and the head, once, packed
        Assert.True(owned - fused < 64 * 1024, "more than the norms is held as F32");
    }

    /// <summary>After the staged preload of the packed-cache route over two device stubs (the first holds its whole slice, the second 200 kB: the head
    /// and the norms), the cache's tensors whose file ranges are advised away are exactly, by name: the head, every projection of layers 0 and 1 (resident,
    /// or a split original a fused copy replaced), and the q, k, v, gate and up originals of layers 2 and 3 (replaced by fused copies that stream). The
    /// o and down projections of layers 2 and 3 stream from the cache and keep their pages. Every mapped weight still reads the bytes it read before
    /// (on Linux after a real drop), and <c>vram.dropResidentFilePages=false</c> advises nothing away.</summary>
    [Fact]
    public void StagedPreload_AdvisesAwayTheCachePagesOfResidentAndReplacedWeightsOnly()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 59);
        string cache = Path.Combine(_root, "pages.gguf");
        IBackend first = ResidentStub.Create(1L << 40), second = ResidentStub.Create((2L << 30) + 200_000);
        LlmPlacement Split() => new([new LlmStage(first, 0, 2), new LlmStage(second, 2, config.Text.NumLayers)]);
        Qwen3VlTextLoadOptions load = new() { ProjectionPrecision = DType.Q8_0, HeadPrecision = DType.Q8_0, QuantCachePath = cache, Placement = Split() };
        List<MappedFileRange> recorded = [];
        void Record(IReadOnlyList<MappedFileRange> ranges)
        {
            lock (recorded) recorded.AddRange(ranges.Where(r => r.Mapping.FilePath == cache));
        }

        StagedWeightPreload.ReleaseObserver += Record;
        try
        {
            using (KnobProfile.Create("pages-off").With(EngineKnobs.DropResidentFilePages, (bool?)false).Push())
            using (Qwen3VlTextDecoder off = Qwen3VlTextDecoder.Open(dir, config, first, options: load))
                off.PreloadWeights(first);
            Assert.Empty(recorded);

            using Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.Open(dir, config, first, options: load with { Placement = Split() });
            Tensor[] mapped = [.. decoder.Model.EnumerateWeights(includeRedundantSplits: true).Distinct(ReferenceEqualityComparer.Instance).Cast<Tensor>()
                .Where(t => !t.OwnsMemory)];
            List<byte[]> before = [.. mapped.Select(Bytes)];
            decoder.PreloadWeights(first);

            HashSet<string> expected = new(StringComparer.Ordinal) { "lm_head.weight" };
            for (int l = 0; l < config.Text.NumLayers; l++)
            {
                string[] advised = l < 2 ? ["q", "k", "v", "o", "gate", "up", "down"] : ["q", "k", "v", "gate", "up"];
                foreach (string p in advised)
                    expected.Add($"{Text}.layers.{l}.{(p is "gate" or "up" or "down" ? "mlp" : "self_attn")}.{p}_proj.weight");
            }
            using GgufLoader file = new();
            file.Load(cache);
            List<string> advisedNames = [], keptNames = [];
            foreach (GgufTensorDescriptor d in file.Descriptors.Values)
            {
                long start = d.AbsoluteOffset, end = start + d.DType.ComputeByteCount(d.Shape.ElementCount);
                bool covered = recorded.Any(r => r.Offset <= start && end <= r.Offset + r.Length);
                bool touched = recorded.Any(r => r.Offset < end && start < r.Offset + r.Length);
                Assert.True(covered || !touched, $"'{d.Name}' is advised away in part");
                (covered ? advisedNames : keptNames).Add(d.Name);
            }
            output.WriteLine($"advised away {advisedNames.Count}, kept {keptNames.Count}: {string.Join(", ", keptNames)}");
            Assert.Equal(expected.Order(StringComparer.Ordinal), advisedNames.Order(StringComparer.Ordinal));
            Assert.Equal(4, keptNames.Count);
            for (int i = 0; i < mapped.Length; i++) Assert.Equal(before[i], Bytes(mapped[i]));
        }
        finally
        {
            StagedWeightPreload.ReleaseObserver -= Record;
        }
    }

    /// <summary>Advising the pages away is best effort: a backend whose residency query throws leaves the preload done and the load intact.</summary>
    [Fact]
    public void StagedPreload_WhenAdvisingFails_StillLoads()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 67);
        IBackend first = ResidentStub.Create(1L << 40, throwOnResidency: true), second = ResidentStub.Create(1L << 40, throwOnResidency: true);
        using Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.Open(dir, config, first, options: new Qwen3VlTextLoadOptions
        {
            ProjectionPrecision = DType.Q8_0, HeadPrecision = DType.Q8_0, QuantCachePath = Path.Combine(_root, "throwing.gguf"),
            Placement = new LlmPlacement([new LlmStage(first, 0, 2), new LlmStage(second, 2, config.Text.NumLayers)]),
        });
        decoder.PreloadWeights(first);
        Assert.True(((ResidentStub)(object)first).PreloadedCount > 0 && ((ResidentStub)(object)second).PreloadedCount > 0);
    }

    /// <summary>An F32 checkpoint the CPU decoder borrows as stored: its logits are the same after every mapped weight's file pages were advised away (on
    /// Linux the pages leave and fault back from the file; elsewhere the advice is a no-op and this holds trivially).</summary>
    [Fact]
    public void Logits_AreUnchangedAfterTheMappedPagesAreDropped()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 61, storeAs: DType.F32);
        using Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.Open(dir, config, _backend);
        int[] prompt = [3, 7, 99, 450, 12];
        float[] want = Run(decoder, prompt, []).Logits;
        IReadOnlyList<MappedFileRange> ranges = MappedFilePages.Of(decoder.Model.EnumerateWeights(includeRedundantSplits: true));
        Assert.NotEmpty(ranges);
        long dropped = MappedFilePages.Drop(ranges);
        output.WriteLine($"{ranges.Sum(r => r.Length)} B mapped in {ranges.Count} ranges; {dropped} B dropped");
        Assert.Equal(want, Run(decoder, prompt, []).Logits);
    }

    private static byte[] Bytes(Tensor t) => new ReadOnlySpan<byte>(t.DataPointer, (int)t.DType.ComputeByteCount(t.ElementCount)).ToArray();

    /// <summary>A device that keeps Q8_0 packed, reports <c>free</c> bytes and records what a preload made resident (each weight costs its size); it can
    /// throw on every residency query.</summary>
    public class ResidentStub : DispatchProxy
    {
        private readonly HashSet<Tensor> _resident = new(ReferenceEqualityComparer.Instance);
        private long _free;
        private bool _throwOnResidency;

        public int PreloadedCount => _resident.Count;

        protected override object? Invoke(MethodInfo? method, object?[]? args) => method?.Name switch
        {
            "SupportsResidentQuant" when args?[0] is DType dtype => dtype == DType.Q8_0,
            "SupportsResidentQuant" when args?[0] is Tensor t => t.DType == DType.Q8_0,
            "get_Capabilities" => new BackendCapabilities { Name = "resident-stub", SupportsF16 = true, SupportsBF16 = true },
            "FreeMemoryBytes" => _free,
            "PreloadWeights" => Preload((IEnumerable<Tensor>)args![0]!),
            "IsWeightResident" when _throwOnResidency => throw new InvalidOperationException("The stub refuses residency queries."),
            "IsWeightResident" => _resident.Contains((Tensor)args![0]!),
            _ => throw new NotSupportedException($"The resident stub has no {method?.Name}."),
        };

        private object? Preload(IEnumerable<Tensor> weights)
        {
            foreach (Tensor t in weights) _resident.Add(t);
            return null;
        }

        public static IBackend Create(long free, bool throwOnResidency = false)
        {
            IBackend backend = Create<IBackend, ResidentStub>();
            ((ResidentStub)(object)backend)._free = free;
            ((ResidentStub)(object)backend)._throwOnResidency = throwOnResidency;
            return backend;
        }
    }

    /// <summary>The packed route on CUDA, with weight casts cached and not (the released-weight jobs turn them off): the wide model at Q8_0 and Q4_K (projections and head packed on the device, the rank-3 LoRA on q, k, v, o and
    /// the head carried as adjuncts, vocabulary cut and replaced rows) against the CPU load of the same cache (widened to F32), then the same load
    /// split over two backends on device 0 against one. Prefill logits, captured rows and a decode step (the fused quantized head GEMV) are reported;
    /// the 1e-2 bound is a sanity bound for F16 dequant plus TF32 on a random tiny model, set before any GPU run (the run records the figures).</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_PackedBaseWithAdapter_TracksTheCpuLoad()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 37);
        int[] prompt = [3, 7, 99, 450, 12, 300, 7, 41, 5, 17, 260, 480];
        foreach ((DType type, bool cacheCasts) in new[] { (DType.Q8_0, true), (DType.Q8_0, false), (DType.Q4_K, true), (DType.Q4_K, false) })
        {
            Qwen3VlTextLoadOptions load = new() { ProjectionPrecision = type, HeadPrecision = type, QuantCachePath = Path.Combine(_root, $"cuda-{type.Name}.gguf") };
            using Qwen3VlTextDecoder cpu = Qwen3VlTextDecoder.Open(dir, config, _backend, RandomAdapter(config, 41), load);
            (float[] wantLogits, float[] wantRows, float[] wantDecode) = Run(cpu, prompt, []);

            // Casts off is what the released-weight jobs run: every prefill GEMM dequantizes the packed weight transiently.
            using IBackend cuda = GpuDevices.OpenCuda();
            cuda.CacheWeightCasts = cacheCasts;
            (float[] Logits, float[] Rows, float[] Decode) single;
            using (Qwen3VlTextDecoder device = Qwen3VlTextDecoder.Open(dir, config, cuda, RandomAdapter(config, 41), load))
            {
                Assert.True(device.Model.EnumerateWeights(includeRedundantSplits: true).Any(t => t.DType == type), $"no {type.Name} weight stayed packed");
                device.PreloadWeights(cuda);
                single = Run(device, prompt, [], cuda);
            }
            Measure($"CUDA {type.Name} casts {(cacheCasts ? "cached" : "transient")}+adapter prefill logits vs CPU", wantLogits, single.Logits, 1e-2, requireDifference: false);
            Measure($"CUDA {type.Name} casts {(cacheCasts ? "cached" : "transient")}+adapter layer-2 rows vs CPU", wantRows, single.Rows, 1e-2, requireDifference: false);
            Measure($"CUDA {type.Name} casts {(cacheCasts ? "cached" : "transient")}+adapter decode logits vs CPU", wantDecode, single.Decode, 1e-2, requireDifference: false);

            using IBackend cuda2 = GpuDevices.OpenCuda();
            cuda2.CacheWeightCasts = cacheCasts;
            Qwen3VlTextLoadOptions split = load with { Placement = new LlmPlacement([new LlmStage(cuda, 0, 2), new LlmStage(cuda2, 2, config.Text.NumLayers)]) };
            using Qwen3VlTextDecoder staged = Qwen3VlTextDecoder.Open(dir, config, cuda, RandomAdapter(config, 41), split);
            staged.PreloadWeights(cuda);
            (float[] logits, float[] rows, float[] decode) = Run(staged, prompt, [], cuda);
            Measure($"CUDA {type.Name} casts {(cacheCasts ? "cached" : "transient")}+adapter two stages vs one, prefill logits", single.Logits, logits, 1e-5, requireDifference: false);
            Measure($"CUDA {type.Name} casts {(cacheCasts ? "cached" : "transient")}+adapter two stages vs one, rows", single.Rows, rows, 1e-5, requireDifference: false);
            Measure($"CUDA {type.Name} casts {(cacheCasts ? "cached" : "transient")}+adapter two stages vs one, decode logits", single.Decode, decode, 1e-5, requireDifference: false);
        }
    }

    /// <summary>A packed INT8 Qwen3-VL with a LoRA adjunct on all four projections of all four layers decodes like the CPU when both sides decode
    /// the same token. Dropping the k or the v adjunct from the whole run (prefill and decode) moves the decode output by more than the bound, so an adjunct lost everywhere is noticed. A loss at the decode step alone is not measured here.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_DecodeWithAdapterOnAllProjections_AgreesWithTheCpuForOneForcedToken()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 43);
        using ShardSet source = LoadAll(dir);
        Dictionary<string, Tensor> int8 = source.Names.ToDictionary(name => name, source.GetTensor, StringComparer.Ordinal);
        PackInt8(int8, groupSize: 256);
        int[] prompt = [3, 7, 99, 450, 12, 300, 7, 41, 5, 17, 260, 480];
        using IBackend cuda = GpuDevices.OpenCuda();
        foreach ((string only, bool preload) in new[] { ("all four, all layers, preloaded", true), ("all four, all layers, not preloaded", false) })
        {
            Qwen3VlTextAdapter Make() => new Qwen3VlTextAdapter
            {
                Deltas = RandomAdapter(config, 47).Deltas
                    .Where(d => d.Key != Qwen3VlTextAdapter.LmHeadKey)
                    .ToDictionary(d => d.Key, d => d.Value, StringComparer.Ordinal),
            };
            using Qwen3VlTextDecoder cpu = Qwen3VlTextDecoder.FromWeights(int8, config, _backend, adapter: Make());
            using Qwen3VlTextDecoder device = Qwen3VlTextDecoder.FromWeights(int8, config, cuda, adapter: Make());
            if (preload) device.PreloadWeights(cuda);
            // Both sides decode the CPU's argmax. Run() picks each side's own argmax; a flipped argmax gives a decode step for a different
            // token on the two sides, which reads as uncorrelated logits (the false alarm this test replaces).
            (float[] wantLogits, _, _) = Run(cpu, prompt, []);
            (float[] logits, _, _) = Run(device, prompt, [], cuda);
            int token = ArgMax(wantLogits), deviceToken = ArgMax(logits);
            float[] wantDecode = ForcedDecode(cpu, prompt, _backend, token), decode = ForcedDecode(device, prompt, cuda, token);
            output.WriteLine($"adapter on {only}: prefill relRMS {RelRms(wantLogits, logits):E3}, argmax cpu {token} cuda {deviceToken}, "
                + $"forced decode relRMS {RelRms(wantDecode, decode):E3}");
            Assert.True(RelRms(wantDecode, decode) < 3e-2, $"{only}: decode relRMS {RelRms(wantDecode, decode):E3} against the CPU");
            // The dropped decoder lacks the k (or v) adjunct in prefill and decode alike: this shows a loss everywhere is noticed, not a loss at the decode step alone.
            foreach (string kind in new[] { ".k_proj.", ".v_proj." })
            {
                Qwen3VlTextAdapter Without() => new Qwen3VlTextAdapter
                {
                    Deltas = RandomAdapter(config, 47).Deltas
                        .Where(d => d.Key != Qwen3VlTextAdapter.LmHeadKey && !d.Key.Contains(kind, StringComparison.Ordinal))
                        .ToDictionary(d => d.Key, d => d.Value, StringComparer.Ordinal),
                };
                using Qwen3VlTextDecoder dropped = Qwen3VlTextDecoder.FromWeights(int8, config, cuda, adapter: Without());
                if (preload) dropped.PreloadWeights(cuda);
                float[] droppedDecode = ForcedDecode(dropped, prompt, cuda, token);
                double moved = RelRms(decode, droppedDecode);
                output.WriteLine($"{only}: dropping {kind.Trim('.')} moves the decode by relRMS {moved:E3}");
                Assert.True(moved > 3e-2, $"{only}: dropping {kind.Trim('.')} moves the decode by only {moved:E3}, within the bound");
            }
        }
    }


    /// <summary>Packs the embedding, the projections and the head as ComfyUI's INT8 layout does, with ConvRot where the width divides by
    /// <paramref name="groupSize"/>; returns how many.</summary>
    private int PackInt8(Dictionary<string, Tensor> weights, int groupSize)
    {
        int packed = 0;
        foreach (string key in weights.Keys.Where(k => k == "lm_head.weight" || k.EndsWith("_proj.weight", StringComparison.Ordinal) || k.EndsWith("embed_tokens.weight", StringComparison.Ordinal)).ToArray())
        {
            using Tensor values = weights[key].CastTo(DType.F32);
            int group = values.Shape[1] % groupSize == 0 ? groupSize : 0;
            (Tensor weight, Tensor scale) = Int8ConvRotCodec.QuantizeFromF32(values, group);
            weight.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = scale, ConvRotGroupSize = group };
            _owned.AddRange([weight, scale]);
            weights[key] = weight;
            packed++;
        }
        return packed;
    }

    /// <summary><see cref="RandomAdapter"/>'s deltas on the projections alone: the whole vocabulary, no replaced rows and no head.</summary>
    private Qwen3VlTextAdapter ProjectionAdapter(Qwen3VlConfig config, int seed) => new()
    {
        Deltas = RandomAdapter(config, seed).Deltas.Where(d => d.Key != Qwen3VlTextAdapter.LmHeadKey).ToDictionary(StringComparer.Ordinal),
    };

    /// <summary>A LoRA adjunct on a dense F32 projection on CUDA, one row (the decode step) and twelve rows (prefill), at rank 3 (the magic prompt's)
    /// and rank 4, against the CPU, at one row and at twelve. The bound is the TF32 GEMM's own rounding (the device runs TF32 by default); the
    /// measured values are about 1e-7.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_AdjunctOnADenseProjection_MatchesTheCpuForDecodeAndPrefill()
    {
        const int In = 256, Out = 64;
        using IBackend cuda = GpuDevices.OpenCuda();
        foreach (int rank in new[] { 3, 4 })
        {
            foreach (int rows in new[] { 1, 12 })
            {
                Random random = new(rank * 100 + rows);
                Tensor weight = RandomTensor(random, Out, In, 0.0625f);
                Tensor down = RandomTensor(random, rank, In, 0.1f), up = RandomTensor(random, Out, rank, 0.1f);
                Tensor input = RandomTensor(random, rows, In, 1f);
                using Tensor withAdjunct = weight.WithLowRankAdjunct(new LowRankAdjunct { Terms = [new LowRankAdjunctTerm { Down = down, Up = up, Scale = 2f }] });
                float[] want = RunLinear(_backend, withAdjunct, input, rows, Out);
                float[] got = RunLinear(cuda, withAdjunct, input, rows, Out);
                double error = RelRms(want, got);
                output.WriteLine($"CUDA F32 adjunct rank {rank}, {rows} row(s): relRMS {error:E3} against the CPU");
                Assert.True(error < 1e-2, $"rank {rank}, {rows} row(s): relRMS {error:E3} against the CPU");
            }
        }
    }

    /// <summary>The projection with its adjunct on <paramref name="backend"/>, copied back to the host.</summary>
    private float[] RunLinear(IBackend backend, Tensor weight, Tensor input, int rows, int outFeatures)
    {
        Tensor result = Track(new Tensor(new TensorShape(rows, outFeatures), DType.F32));
        backend.Linear(result, input, weight, null);
        return result.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>A rank-3 LoRA on q, k, v, o of every layer and on the head, a cut to 500 tokens and two replaced rows, from <paramref name="seed"/>.</summary>
    private Qwen3VlTextAdapter RandomAdapter(Qwen3VlConfig config, int seed)
    {
        const int Rank = 3, Cut = 500;
        TransformerConfig text = config.Text;
        Random random = new(seed);
        Dictionary<string, LowRankAdjunctTerm> deltas = new(StringComparer.Ordinal);
        for (int l = 0; l < text.NumLayers; l++)
        {
            foreach ((string p, int outF, int inF) in new[] { ("q", text.NumHeads * text.HeadDim, text.HiddenSize), ("k", text.NumKvHeads * text.HeadDim, text.HiddenSize),
                ("v", text.NumKvHeads * text.HeadDim, text.HiddenSize), ("o", text.HiddenSize, text.NumHeads * text.HeadDim) })
            {
                deltas[$"layers.{l}.self_attn.{p}_proj.weight"] = new LowRankAdjunctTerm
                {
                    Down = Owned(RandomArray(random, Rank * inF, 0.1f), Rank, inF, track: false),
                    Up = Owned(RandomArray(random, outF * Rank, 0.1f), outF, Rank, track: false), Scale = 2f,
                };
            }
        }
        deltas[Qwen3VlTextAdapter.LmHeadKey] = new LowRankAdjunctTerm
        {
            Down = Owned(RandomArray(random, Rank * text.HiddenSize, 0.1f), Rank, text.HiddenSize, track: false),
            Up = Owned(RandomArray(random, Cut * Rank, 0.1f), Cut, Rank, track: false), Scale = 2f,
        };
        return new Qwen3VlTextAdapter
        {
            VocabSize = Cut, ReplacedTokenIds = [7, 450], ReplacedTokenRows = RandomArray(random, 2 * text.HiddenSize, 0.5f), Deltas = deltas,
        };
    }

    /// <summary>A checkpoint already quantized (an FP8 projection with a per-row scale) is refused by the conversion, which would otherwise widen
    /// it and re-encode it without its scale. The as-stored load widens it with its scale.</summary>
    [Fact]
    public void PreQuantizedCheckpoint_IsRefusedByTheConversionAndWidenedByTheLoad()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 43, fp8Projection: $"{Text}.layers.1.mlp.up_proj.weight");
        NotSupportedException converted = Assert.Throws<NotSupportedException>(() => Qwen3VlTextDecoder.Open(dir, config, _backend,
            options: new Qwen3VlTextLoadOptions { ProjectionPrecision = DType.Q8_0, QuantCachePath = Path.Combine(_root, "fp8.gguf") }));
        Assert.Contains("layers.1.mlp.up_proj.weight", converted.Message);
        Assert.Contains("Fp8Channel", converted.Message);
        Assert.False(File.Exists(Path.Combine(_root, "fp8.gguf")));
        using CheckpointSource source = CheckpointSource.OpenShards(Directory.GetFiles(dir, "*.safetensors"));
        Tensor widened = source.Weights[$"{Text}.layers.1.mlp.up_proj.weight"];
        Assert.Equal(DType.BF16, widened.DType);
        // e4m3 code 0x40 is 2, so every weight is 2 times its row's scale of 0.01, rounded to BF16 on each step.
        Assert.All(widened.AsReadOnlySpan<ushort>().ToArray(), bits => Assert.Equal(0.02f, BFloat16Bits.ToFloat(bits), 3));
        using Qwen3VlTextDecoder stored = Qwen3VlTextDecoder.Open(dir, config, _backend);
    }

    /// <summary>A second open with the same cache path maps the file it finds (not rewritten, same logits); another block type on that path
    /// rebuilds it rather than reading the old one as the new type.</summary>
    [Fact]
    public void Cache_IsReusedAndRebuiltForAnotherPrecision()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 47);
        string cache = Path.Combine(_root, "reuse.gguf");
        int[] prompt = [5, 9, 300, 41, 7];
        Qwen3VlTextLoadOptions q8 = new() { ProjectionPrecision = DType.Q8_0, QuantCachePath = cache };
        float[] first;
        using (Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.Open(dir, config, _backend, options: q8)) first = Run(decoder, prompt, []).Logits;
        DateTime written = File.GetLastWriteTimeUtc(cache);
        using (Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.Open(dir, config, _backend, options: q8))
            Assert.Equal(first, Run(decoder, prompt, []).Logits);
        Assert.Equal(written, File.GetLastWriteTimeUtc(cache));
        using (Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.Open(dir, config, _backend, options: q8 with { ProjectionPrecision = DType.Q4_K }))
            Assert.NotEqual(first, Run(decoder, prompt, []).Logits);
        AssertCacheHolds(cache, DType.Q4_K, projections: config.Text.NumLayers * 7, head: false);
    }

    /// <summary>Without <see cref="Qwen3VlTextLoadOptions.QuantCachePath"/>, a folder that cannot hold the cache (a Hugging Face snapshot counts as
    /// read-only) is refused with a message naming the option, rather than spilling the cache into the home directory.</summary>
    [Fact]
    public void DefaultCache_InAFolderItCannotWrite_IsRefused()
    {
        (string dir, Qwen3VlConfig config) = WriteWideBf16(seed: 53);
        string snapshot = Path.Combine(_root, "hub", "snapshots", "abc123");
        Directory.CreateDirectory(Path.GetDirectoryName(snapshot)!);
        Directory.Move(dir, snapshot);
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => Qwen3VlTextDecoder.Open(snapshot, config, _backend,
            options: new Qwen3VlTextLoadOptions { ProjectionPrecision = DType.Q8_0 }));
        Assert.Contains("QuantCachePath", error.Message);
    }

    /// <summary>A one-stage placement naming a backend other than the decoder's is refused: the session would run on one and the weights would be
    /// placed for the other.</summary>
    [Fact]
    public void SingleStagePlacementOnAnotherBackend_IsRefused()
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(FixtureDir, "model.safetensors"));
        Qwen3VlConfig config = Qwen3VlConfig.FromFile(Path.Combine(FixtureDir, "config.json"));
        using CpuBackend other = new();
        Assert.Throws<ArgumentException>(() => Qwen3VlTextDecoder.FromWeights(weights.GetAllTensors(), config, _backend,
            options: new Qwen3VlTextLoadOptions { Placement = LlmPlacement.Single(other, config.Text.NumLayers) }));
        using Qwen3VlTextDecoder same = Qwen3VlTextDecoder.FromWeights(weights.GetAllTensors(), config, _backend,
            options: new Qwen3VlTextLoadOptions { Placement = LlmPlacement.Single(_backend, config.Text.NumLayers) });
        Assert.Null(same.Placement);
    }

    public void Dispose()
    {
        foreach (Tensor t in _owned) t.Dispose();
        _backend.Dispose();
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static string FixtureDir => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl");

    /// <summary>The B4 fixture's weights stored BF16 in three shards.</summary>
    private (string Dir, Qwen3VlConfig Config) WriteFixtureBf16()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(FixtureDir, "model.safetensors"));
        string dir = Path.Combine(_root, "fixture-bf16");
        WriteShards(dir, loader.GetAllTensors(), 3);
        return (dir, Qwen3VlConfig.FromFile(Path.Combine(FixtureDir, "config.json")));
    }

    /// <summary>A random 4-layer Qwen3-VL text model with hidden 256, MLP 512, 8 heads of 32 (2 KV heads) and 512 tokens, stored BF16.</summary>
    private (string Dir, Qwen3VlConfig Config) WriteWideBf16(int seed, int shards = 2, string? fp8Projection = null, DType? storeAs = null)
    {
        string dir = Path.Combine(_root, $"wide-{seed}-{shards}");
        Directory.CreateDirectory(dir);
        JsonObject json = JsonNode.Parse(File.ReadAllText(Path.Combine(FixtureDir, "config.json")))!.AsObject();
        JsonNode text = json["text_config"]!;
        text["hidden_size"] = 256;
        text["intermediate_size"] = 512;
        text["num_attention_heads"] = 8;
        text["num_key_value_heads"] = 2;
        text["head_dim"] = 32;
        text["num_hidden_layers"] = 4;
        text["vocab_size"] = 512;
        string configPath = Path.Combine(dir, "config.json");
        File.WriteAllText(configPath, json.ToJsonString());
        Qwen3VlConfig config = Qwen3VlConfig.FromFile(configPath);
        Random random = new(seed);
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
        {
            [$"{Text}.embed_tokens.weight"] = RandomTensor(random, 512, 256, 1f),
            [$"{Text}.norm.weight"] = NormTensor(random, 256),
            ["lm_head.weight"] = RandomTensor(random, 512, 256, 0.1f),
        };
        for (int l = 0; l < 4; l++)
        {
            string p = $"{Text}.layers.{l}";
            w[$"{p}.input_layernorm.weight"] = NormTensor(random, 256);
            w[$"{p}.post_attention_layernorm.weight"] = NormTensor(random, 256);
            w[$"{p}.self_attn.q_norm.weight"] = NormTensor(random, 32);
            w[$"{p}.self_attn.k_norm.weight"] = NormTensor(random, 32);
            w[$"{p}.self_attn.q_proj.weight"] = RandomTensor(random, 256, 256, 0.0625f);
            w[$"{p}.self_attn.k_proj.weight"] = RandomTensor(random, 64, 256, 0.0625f);
            w[$"{p}.self_attn.v_proj.weight"] = RandomTensor(random, 64, 256, 0.0625f);
            w[$"{p}.self_attn.o_proj.weight"] = RandomTensor(random, 256, 256, 0.0625f);
            w[$"{p}.mlp.gate_proj.weight"] = RandomTensor(random, 512, 256, 0.0625f);
            w[$"{p}.mlp.up_proj.weight"] = RandomTensor(random, 512, 256, 0.0625f);
            w[$"{p}.mlp.down_proj.weight"] = RandomTensor(random, 256, 512, 0.044f);
        }
        if (fp8Projection is not null)
        {
            // A compressed-tensors FP8 weight with a per-row scale, in a shard of its own.
            Tensor plain = w[fp8Projection];
            w.Remove(fp8Projection);
            Tensor fp8 = Track(new Tensor(plain.Shape, DType.F8E4M3));
            fp8.AsSpan<byte>().Fill(0x40);
            Tensor scale = Track(new Tensor(new TensorShape(plain.Shape[0], 1), DType.F32));
            scale.AsSpan<float>().Fill(0.01f);
            SafeTensorsWriter.Save(Path.Combine(dir, "model-fp8.safetensors"),
                new Dictionary<string, Tensor> { [fp8Projection] = fp8, [fp8Projection + "_scale"] = scale });
        }
        WriteShards(dir, w, shards, storeAs);
        return (dir, config);
    }

    /// <summary>Writes <paramref name="weights"/> as <paramref name="storeAs"/> (BF16 by default) safetensors, split by name order into
    /// <paramref name="count"/> files.</summary>
    private void WriteShards(string dir, IReadOnlyDictionary<string, Tensor> weights, int count, DType? storeAs = null)
    {
        Directory.CreateDirectory(dir);
        string[] names = [.. weights.Keys.Order(StringComparer.Ordinal)];
        int per = (names.Length + count - 1) / count;
        for (int s = 0; s < count; s++)
        {
            Dictionary<string, Tensor> shard = new(StringComparer.Ordinal);
            foreach (string name in names.Skip(s * per).Take(per))
                shard[name] = Track(weights[name].DType == (storeAs ?? DType.BF16) ? weights[name].Reshape(weights[name].Shape)
                    : weights[name].CastTo(storeAs ?? DType.BF16));
            SafeTensorsWriter.Save(Path.Combine(dir, $"model-{s + 1:D5}-of-{count:D5}.safetensors"), shard);
        }
    }

    private static ShardSet LoadAll(string dir) => new(Directory.GetFiles(dir, "*.safetensors"));

    /// <summary>Every shard of a test checkpoint, read by tensor name.</summary>
    private sealed class ShardSet : IDisposable
    {
        private readonly List<SafeTensorsLoader> _loaders = [];
        private readonly Dictionary<string, SafeTensorsLoader> _byName = new(StringComparer.Ordinal);

        public ShardSet(IEnumerable<string> files)
        {
            foreach (string file in files)
            {
                SafeTensorsLoader loader = new();
                loader.Load(file);
                _loaders.Add(loader);
                foreach (string name in loader.Descriptors.Keys) _byName[name] = loader;
            }
        }

        public IEnumerable<string> Names => _byName.Keys;

        public Tensor GetTensor(string name) => _byName[name].GetTensor(name);

        public void Dispose()
        {
            foreach (SafeTensorsLoader loader in _loaders) loader.Dispose();
        }
    }

    private static void AssertCacheHolds(string cache, DType type, int projections, bool head)
    {
        using GgufLoader loader = new();
        loader.Load(cache);
        int packed = loader.Descriptors.Values.Count(d => d.DType == type);
        Assert.Equal(projections + (head ? 1 : 0), packed);
    }

    /// <summary>One decode step after <paramref name="ids"/>, for the given token, on the given backend.</summary>
    private static float[] ForcedDecode(Qwen3VlTextDecoder decoder, int[] ids, IBackend backend, int token)
    {
        using Qwen3VlDecodeSession session = new(decoder, backend, new Qwen3VlSessionOptions());
        session.ForwardLogits(ids, []);
        return session.ForwardLogits([token], []);
    }


    /// <summary>Prefill logits and layer-(layers-2) rows over <paramref name="ids"/>, then one greedy decode step's logits.</summary>
    private (float[] Logits, float[] Rows, float[] Decode) Run(Qwen3VlTextDecoder decoder, int[] ids, Qwen3VlVisualFeatures[] visuals,
        IBackend? backend = null)
    {
        int capture = decoder.Config.Text.NumLayers - 2;
        using Qwen3VlDecodeSession session = new(decoder, backend ?? _backend, new Qwen3VlSessionOptions(CaptureHiddenState: capture));
        float[] logits = session.ForwardLogits(ids, visuals);
        float[] rows = session.CapturedHiddenStates(0, ids.Length);
        float[] decode = session.ForwardLogits([ArgMax(logits)], []);
        return (logits, rows, decode);
    }

    private int GreedyAgreement(Qwen3VlTextDecoder reference, Qwen3VlTextDecoder candidate, int[] prompt, int steps)
    {
        using Qwen3VlDecodeSession a = new(reference, _backend), b = new(candidate, _backend);
        float[] la = a.ForwardLogits(prompt, []), lb = b.ForwardLogits(prompt, []);
        int same = 0;
        for (int s = 0; s < steps; s++)
        {
            int ta = ArgMax(la), tb = ArgMax(lb);
            if (ta == tb) same++;
            // Both follow the reference's token, so each step compares one decision on the same history.
            la = a.ForwardLogits([ta], []);
            lb = b.ForwardLogits([ta], []);
        }
        return same;
    }

    private Qwen3VlVisualFeatures[] FixtureVisuals(SafeTensorsLoader expected, Qwen3VlConfig config)
    {
        Tensor image = expected.GetTensor("image_embeds"), video = expected.GetTensor("video_embeds");
        int hidden = config.Text.HiddenSize;
        Tensor[] imageDeep = [.. Enumerable.Range(0, config.DeepstackLayers).Select(k => expected.GetTensor($"image_deepstack_{k}"))];
        Tensor[] videoDeep = [.. Enumerable.Range(0, config.DeepstackLayers).Select(k => expected.GetTensor($"video_deepstack_{k}"))];
        return
        [
            new(image, imageDeep, 2, 3),
            new(Rows(video, 0, 4, hidden), [.. videoDeep.Select(d => Rows(d, 0, 4, hidden))], 2, 2),
            new(Rows(video, 4, 4, hidden), [.. videoDeep.Select(d => Rows(d, 4, 4, hidden))], 2, 2),
        ];
    }

    private static Tensor Rows(Tensor source, int first, int count, int width) =>
        new((float*)source.DataPointer + (long)first * width, new TensorShape(count, width), DType.F32, source.Device);

    private static int[] Ints(SafeTensorsLoader loader, string name)
    {
        Tensor t = loader.GetTensor(name);
        return new ReadOnlySpan<int>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private static string FullKey(string key) => key == Qwen3VlTextAdapter.LmHeadKey ? key : $"{Text}.{key}";

    private Tensor Track(Tensor t)
    {
        _owned.Add(t);
        return t;
    }

    private Tensor Owned(float[] values, int rows, int cols, bool track = true)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F32);
        values.AsSpan().CopyTo(t.AsSpan<float>());
        return track ? Track(t) : t;
    }

    private Tensor RandomTensor(Random random, int rows, int cols, float scale) =>
        Owned(RandomArray(random, rows * cols, scale), rows, cols);

    private Tensor NormTensor(Random random, int n)
    {
        Tensor t = Track(new Tensor(new TensorShape(n), DType.F32));
        Span<float> span = t.AsSpan<float>();
        for (int i = 0; i < n; i++) span[i] = 1f + (float)(random.NextDouble() - 0.5) * 0.2f;
        return t;
    }

    private static float[] RandomArray(Random random, int n, float scale) =>
        [.. Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale)];

    private static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    private static double RelRms(float[] expected, float[] actual)
    {
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = expected[i] - (double)actual[i];
            num += d * d;
            den += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>Reports the relative RMS of <paramref name="actual"/> against <paramref name="expected"/> and holds it under <paramref name="bound"/>;
    /// a bound above 1e-5 is a quantization bound, so the difference must also be non-zero (the conversion happened).</summary>
    private void Measure(string what, float[] expected, float[] actual, double bound, bool requireDifference = true)
    {
        Assert.Equal(expected.Length, actual.Length);
        double rel = RelRms(expected, actual);
        output.WriteLine($"{what}: relRMS {rel:E3} (bound {bound:E1})");
        Assert.True(rel <= bound, $"{what}: relRMS {rel:E3} exceeds {bound:E1}");
        if (requireDifference && bound > 1e-5) Assert.True(rel > 0, $"{what}: identical to the BF16 load, so nothing was quantized");
    }
}
