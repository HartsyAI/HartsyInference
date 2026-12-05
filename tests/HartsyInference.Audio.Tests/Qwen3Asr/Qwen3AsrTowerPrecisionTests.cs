using System.Reflection;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Tests;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Qwen3Asr;

/// <summary>The audio towers in 16-bit and the device footprint, on the tiny random checkpoints against the upstream F32 fixtures
/// (<c>tools/qwen3asr/qwen3_asr_reference.py</c>).</summary>
/// <remarks>The bounds were set before these tests first ran. The CPU widens a 16-bit weight to F32 and keeps F32 activations, so a weight-only run
/// differs from F32 only by the weights' rounding (none for BF16 on these fixtures, whose weights are BF16 values, as
/// <see cref="Qwen3AsrRecognizerTests.Bf16StoredCheckpoint_GivesTheF32Results"/> shows). CUDA multiplies a BF16 weight by an F32 activation as a BF16
/// GEMM (the activation rounded to BF16, F32 accumulation); <see cref="Bf16Gemm"/> emulates that on the CPU by rounding each Linear's input to the
/// weight's dtype, which is an upper bound on that path (CUDA keeps the activation F32 in its decode GEMV).</remarks>
public sealed unsafe class Qwen3AsrTowerPrecisionTests(ITestOutputHelper output)
{
    /// <summary>The F32 tower's own bound against the oracle (the reference tests' tolerance).</summary>
    private const float F32Bound = 2e-5f;

    /// <summary>BF16 matrices with F32 activations: the fixtures' weights are BF16 values, so the F32 bound holds.</summary>
    private const float Bf16WeightBound = 2e-5f;

    /// <summary>F16 matrices with F32 activations: BF16 values are F16 values except below F16's normal range (6.1e-5), where only absolute
    /// errors under 6e-8 arise.</summary>
    private const float F16WeightBound = 1e-4f;

    /// <summary>BF16 matrices with BF16-rounded activations (the emulated CUDA GEMM): a unit roundoff of 2^-9 per operand through the stem,
    /// two layers and the head.</summary>
    private const float Bf16GemmBound = 2e-2f;

    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Asr");

    [Theory]
    [InlineData("F32", false)]
    [InlineData("BF16", false)]
    [InlineData("F16", false)]
    [InlineData("BF16", true)]
    public void Tower_InEachDType_MatchesUpstream(string dtype, bool bf16Gemm)
    {
        DType held = Parse(dtype);
        float bound = bf16Gemm ? Bf16GemmBound : held == DType.F32 ? F32Bound : held == DType.BF16 ? Bf16WeightBound : F16WeightBound;
        using Checkpoint asr = Checkpoint.Open("asr", held);
        using CpuBackend cpu = new();
        IBackend backend = bf16Gemm ? Bf16Gemm(cpu) : cpu;
        Assert.Equal(held, asr.Thinker.Tower.MatrixDType);
        foreach (int frames in (int[])[250, 1737])
        {
            using Tensor rows = asr.Thinker.EncodeAudio(backend, asr.Expected[$"mel_{frames}"], frames, Qwen3AsrAttentionSpan.Full);
            float error = Qwen3AsrReferenceTests.RelativeError(Qwen3AsrReferenceTests.Read(rows), Qwen3AsrReferenceTests.Read(asr.Expected[$"enc_full_{frames}"]));
            output.WriteLine($"{dtype} matrices{(bf16Gemm ? ", BF16 GEMM" : "")}, {frames} frames: relative error {error:E3} (bound {bound:E1})");
            Assert.True(error < bound, $"{dtype} {frames} frames: relative error {error:E3}");
        }
    }

    /// <summary>The aligner with BF16 tower matrices under the emulated BF16 GEMM: its logits stay near the oracle's and every timestamp class is
    /// within one class (80 ms) of the oracle's.</summary>
    [Fact]
    public void Aligner_Bf16TowerUnderABf16Gemm_KeepsEachClassWithinOne()
    {
        using Checkpoint aligner = Checkpoint.Open("aligner", DType.BF16);
        using CpuBackend cpu = new();
        IBackend backend = Bf16Gemm(cpu);
        using Tensor rows = aligner.Thinker.EncodeAudio(backend, aligner.Expected["aligner_mel"], 437, Qwen3AsrAttentionSpan.Full);
        int[] ids = Qwen3AsrReferenceTests.Ints(aligner.Expected["aligner_ids"]);
        float[] logits = aligner.Thinker.Logits(backend, ids, rows);
        float error = Qwen3AsrReferenceTests.RelativeError(logits, Qwen3AsrReferenceTests.Read(aligner.Expected["aligner_logits"]));
        int classes = aligner.Thinker.Config.Text.VocabSize;
        List<int> picked = [];
        for (int t = 0; t < ids.Length; t++)
        {
            if (ids[t] == aligner.Thinker.Config.TimestampTokenId) picked.Add(Qwen3AsrThinker.ArgMax(logits.AsSpan(t * classes, classes)));
        }
        int[] expected = Qwen3AsrReferenceTests.Ints(aligner.Expected["aligner_classes"]);
        int moved = picked.Zip(expected, (a, b) => Math.Abs(a - b)).Max();
        output.WriteLine($"aligner logits relative error {error:E3}; classes [{string.Join(", ", picked)}] against [{string.Join(", ", expected)}], "
            + $"largest move {moved}");
        Assert.Equal(expected.Length, picked.Count);
        Assert.True(moved <= 1, $"a timestamp class moved by {moved}");
    }

    /// <summary>The whole recognition path (tiny recogniser and aligner, no tokenizer) with BF16 towers under the emulated BF16 GEMM against the F32
    /// towers on the CPU: the same words, each start and end within one timestamp class.</summary>
    [Fact]
    public void Transcribe_Bf16TowersUnderABf16Gemm_KeepsTheWordsAndTheirTimesWithinOneClass()
    {
        float[] audio = new float[40_000];
        for (int i = 0; i < audio.Length; i++) audio[i] = (float)(0.2 * Math.Sin(0.05 * i) * Math.Sin(0.0013 * i) + 0.05 * Math.Sin(0.71 * i));
        Qwen3AsrOptions options = new() { MaxNewTokens = 4 };
        using CpuBackend cpu = new();
        Qwen3AsrTranscription reference, reduced;
        using (Qwen3AsrRecognizer f32 = Recognizer(DType.F32))
        {
            reference = f32.Transcribe(cpu, audio, options);
        }
        using (Qwen3AsrRecognizer bf16 = Recognizer(DType.BF16))
        {
            reduced = bf16.Transcribe(Bf16Gemm(cpu), audio, options);
        }
        output.WriteLine($"F32 towers:  '{reference.Text}' {string.Join(' ', reference.Words.Select(w => $"{w.StartSeconds:0.000}-{w.EndSeconds:0.000}"))}");
        output.WriteLine($"BF16 towers: '{reduced.Text}' {string.Join(' ', reduced.Words.Select(w => $"{w.StartSeconds:0.000}-{w.EndSeconds:0.000}"))}");
        Assert.NotEmpty(reference.Words);
        Assert.Equal(reference.Words.Select(w => w.Text), reduced.Words.Select(w => w.Text));
        for (int i = 0; i < reference.Words.Count; i++)
        {
            Assert.True(WordTimeBound.WithinOneClass(reduced.Words[i].StartSeconds, reference.Words[i].StartSeconds), $"word {i} start");
            Assert.True(WordTimeBound.WithinOneClass(reduced.Words[i].EndSeconds, reference.Words[i].EndSeconds), $"word {i} end");
        }
    }

    /// <summary>The bound takes every pair of times exactly one class apart, as the recogniser rounds them (which a bound of 0.080 s on the
    /// double difference refuses for most pairs), and refuses two classes.</summary>
    [Fact]
    public void TheOneClassBound_TakesEveryAdjacentClassPair_AndRefusesTwo()
    {
        Assert.True(2.4 - 2.32 > 0.080, "the double difference of one class can exceed 0.080");
        Assert.True(WordTimeBound.WithinOneClass(2.4, 2.32));
        for (int k = 0; k < 2_250; k++)
        {
            double at = Time(k), next = Time(k + 1), after = Time(k + 2);
            Assert.True(WordTimeBound.WithinOneClass(next, at) && WordTimeBound.WithinOneClass(at, next) && WordTimeBound.WithinOneClass(at, at),
                $"class {k}");
            Assert.False(WordTimeBound.WithinOneClass(after, at) || WordTimeBound.WithinOneClass(at, after), $"classes {k} and {k + 2}");
        }

        // As Qwen3AsrRecognizer turns a class into seconds.
        static double Time(int k) => Math.Round(k * 80 / 1000.0, 3, MidpointRounding.ToEven);
    }

    /// <summary>What a thinker places on its device: the decoder's fused q|k|v and gate|up copies serve every forward, so the split originals they
    /// were made from are left out (they were placed too, holding those projections twice); a release still frees them. The tower's matrices are in
    /// the dtype asked, its convolutions, norms and biases in F32.</summary>
    [Theory]
    [InlineData("asr")]
    [InlineData("aligner")]
    public void ThePlacedWeights_LeaveOutTheDecodersSplitOriginals(string name)
    {
        using Checkpoint model = Checkpoint.Open(name, DType.BF16);
        HashSet<Tensor> placed = new(model.Thinker.EnumerateWeights(), ReferenceEqualityComparer.Instance);
        HashSet<Tensor> freed = new(model.Thinker.EnumerateWeights(includeRedundantSplits: true), ReferenceEqualityComparer.Instance);
        Tensor[] splits = [.. model.Weights.Where(p => IsSplitOriginal(p.Key)).Select(p => p.Value)];
        Assert.Equal(5 * model.Thinker.Config.Text.NumLayers, splits.Length);
        Assert.All(splits, s => Assert.DoesNotContain(s, placed));
        Assert.All(splits, s => Assert.Contains(s, freed));
        Assert.Equal(placed.Count + splits.Length, freed.Count);
        Assert.All(model.Thinker.Tower.EnumerateWeights(), w => Assert.Equal(w.Shape.Rank == 2 ? DType.BF16 : DType.F32, w.DType));
        // The footprint rule the released figures below come from, held to the code on the tiny model (an F32 decoder).
        foreach (bool withSplits in (bool[])[false, true])
        {
            long held = model.Thinker.EnumerateWeights(withSplits).Sum(w => w.DType.ComputeByteCount(w.ElementCount));
            Assert.Equal(Bytes(model.Thinker.Config, DType.BF16, withSplits, decoderBytes: 4), held);
        }
    }

    /// <summary>The released recogniser's and aligner's device bytes from their configs, by the rule the test above holds to the code on the tiny
    /// models: the old placement (F32 tower matrices, split originals placed beside the fused copies) gives the figure the GPU box measured (see
    /// DUO_V1_WEIGHTS.md), and the new one is what remains.</summary>
    [Fact]
    public void TheReleasedFootprint_OfTheOldPlacementIsTheMeasuredOne_AndShrinks()
    {
        Qwen3AsrConfig recognizer = Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "released_recognizer_config.json")));
        Qwen3AsrConfig aligner = Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "released_aligner_config.json")));
        long before = Bytes(recognizer, DType.F32, splits: true) + Bytes(aligner, DType.F32, splits: true);
        long recognizerAfter = Bytes(recognizer, DType.BF16, splits: false), alignerAfter = Bytes(aligner, DType.BF16, splits: false);
        output.WriteLine($"before {before / 1e9:F3} GB; after: recogniser {recognizerAfter / 1e9:F3} GB, aligner {alignerAfter / 1e9:F3} GB, "
            + $"together {(recognizerAfter + alignerAfter) / 1e9:F3} GB; tower matrices alone {(Bytes(recognizer, DType.F32, false) - Bytes(recognizer, DType.BF16, false)) / 1e9:F3} "
            + "GB saved on the recogniser");
        Assert.InRange(before / 1e9, 9.31, 9.35);
        Assert.True(recognizerAfter + alignerAfter < before * 0.62, "the two cuts leave under 62% of the old footprint");
    }

    /// <summary>Device bytes of a thinker on <paramref name="config"/>: the tower's tensors (matrices in <paramref name="tower"/>), the decoder's
    /// projections at <paramref name="decoderBytes"/> per element with their fused copies (and, with <paramref name="splits"/>, the split
    /// originals), F32 norms, and the head at <paramref name="decoderBytes"/>; the embedding is a host table.</summary>
    private static long Bytes(Qwen3AsrConfig config, DType tower, bool splits, int decoderBytes = 2)
    {
        long total = 0;
        using (Qwen3AsrAudioEncoder encoder = new(config.Audio))
        {
            foreach ((string _, long[] shape) in encoder.ExpectedWeights())
            {
                total += shape.Aggregate(1L, (a, b) => a * b) * (shape.Length == 2 ? tower.SizeInBytes : 4);
            }
        }
        TransformerConfig text = config.Text;
        long h = text.HiddenSize, qkv = (long)text.QDim + 2L * text.KvDim, ffn = text.IntermediateSize;
        long projections = (qkv * h) + ((long)text.QDim * h) + (2 * ffn * h) + (ffn * h);
        long perLayer = (projections + (splits ? (qkv * h) + (2 * ffn * h) : 0)) * decoderBytes + ((2 * h) + (2L * text.HeadDim)) * 4;
        return total + (text.NumLayers * perLayer) + (h * 4) + ((long)text.VocabSize * h * decoderBytes);
    }

    private static bool IsSplitOriginal(string key) => key.StartsWith("thinker.model.layers.", StringComparison.Ordinal)
        && (key.EndsWith(".self_attn.q_proj.weight", StringComparison.Ordinal) || key.EndsWith(".self_attn.k_proj.weight", StringComparison.Ordinal)
            || key.EndsWith(".self_attn.v_proj.weight", StringComparison.Ordinal) || key.EndsWith(".mlp.gate_proj.weight", StringComparison.Ordinal)
            || key.EndsWith(".mlp.up_proj.weight", StringComparison.Ordinal));

    private static DType Parse(string dtype) => dtype switch
    {
        "F32" => DType.F32,
        "BF16" => DType.BF16,
        _ => DType.F16,
    };

    /// <summary>A CPU backend whose Linear rounds its input to a 16-bit weight's dtype first, as a CUDA GEMM of an F32 activation by a BF16 or F16
    /// weight does; every other op runs on <paramref name="cpu"/> unchanged.</summary>
    private static IBackend Bf16Gemm(CpuBackend cpu)
    {
        // The emitted forwarder cannot call a hook delegate of this assembly's internal types, so the Linear goes to a proxy instead.
        IBackend rounding = DispatchProxy.Create<IBackend, RoundingLinear>();
        ((RoundingLinear)(object)rounding).Cpu = cpu;
        return ForwardingBackend.Create(cpu, intercept: rounding, intercepted: new HashSet<string>(StringComparer.Ordinal) { "Linear" });
    }

    /// <summary>Takes only Linear: rounds an F32 input to a 16-bit weight's dtype, then runs the CPU's Linear.</summary>
    public class RoundingLinear : DispatchProxy
    {
        internal CpuBackend? Cpu { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name != "Linear" || args is not [Tensor output, Tensor input, Tensor weight, var bias])
            {
                throw new NotSupportedException($"{targetMethod?.Name} is forwarded to the CPU backend.");
            }
            if ((weight.DType != DType.BF16 && weight.DType != DType.F16) || input.DType != DType.F32)
            {
                Cpu!.Linear(output, input, weight, (Tensor?)bias);
                return null;
            }
            using Tensor narrow = input.CastTo(weight.DType);
            using Tensor rounded = narrow.CastTo(DType.F32);
            Cpu!.Linear(output, rounded, weight, (Tensor?)bias);
            return null;
        }
    }

    /// <summary>The tiny recogniser and aligner behind a recogniser with small prompt ids, their towers' matrices in <paramref name="tower"/>.</summary>
    private static Qwen3AsrRecognizer Recognizer(DType tower)
    {
        SafeTensorsLoader asr = new(), aligner = new();
        asr.Load(Path.Combine(Dir, "asr_tiny.safetensors"));
        aligner.Load(Path.Combine(Dir, "aligner_tiny.safetensors"));
        Qwen3AsrThinker recognizer = new(Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "asr_config.json"))));
        recognizer.LoadWeights(asr.GetAllTensors(), towerMatrixDType: tower);
        Qwen3AsrThinker alignerModel = new(Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "aligner_config.json"))));
        alignerModel.LoadWeights(aligner.GetAllTensors(), towerMatrixDType: tower);
        return new Qwen3AsrRecognizer(recognizer, alignerModel, new Prompts(), new Owned(asr, aligner));
    }

    /// <summary>The prompt ids the recogniser tests use (audio start 58, end 59, pad 60, timestamp 61).</summary>
    private sealed class Prompts : IQwen3AsrPrompts
    {
        public int[] StopIds => [];

        public int[] RecognizerPrompt(int audioTokens, string? context, string? forcedLanguage) =>
            [1, 2, 3, 58, .. Enumerable.Repeat(60, audioTokens), 59, 4, 5];

        public int[] AlignerPrompt(int audioTokens, IReadOnlyList<string> words)
        {
            List<int> ids = [58, .. Enumerable.Repeat(60, audioTokens), 59];
            for (int i = 0; i < words.Count; i++) ids.AddRange([10 + i % 5, 61, 61]);
            return [.. ids];
        }

        public string Decode(IReadOnlyList<int> ids) => $"language English{Qwen3AsrText.AsrTextTag}" + string.Join(' ', ids.Select(id => $"w{id}"));
    }

    private sealed class Owned(params IDisposable[] items) : IDisposable
    {
        public void Dispose()
        {
            foreach (IDisposable item in items) item.Dispose();
        }
    }

    /// <summary>A tiny checkpoint loaded with its tower's matrices in a given dtype, with the expected tensors.</summary>
    private sealed class Checkpoint : IDisposable
    {
        private readonly SafeTensorsLoader _weights;
        private readonly SafeTensorsLoader _expected;

        private Checkpoint(SafeTensorsLoader weights, Dictionary<string, Tensor> loaded, SafeTensorsLoader expected, Qwen3AsrThinker thinker)
        {
            _weights = weights;
            _expected = expected;
            Thinker = thinker;
            Weights = loaded;
            Expected = expected.GetAllTensors();
        }

        public Qwen3AsrThinker Thinker { get; }

        public Dictionary<string, Tensor> Weights { get; }

        public Dictionary<string, Tensor> Expected { get; }

        public static Checkpoint Open(string name, DType tower)
        {
            SafeTensorsLoader weights = new();
            weights.Load(Path.Combine(Dir, $"{name}_tiny.safetensors"));
            SafeTensorsLoader expected = new();
            expected.Load(Path.Combine(Dir, "tiny_expected.safetensors"));
            Qwen3AsrThinker thinker = new(Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, $"{name}_config.json"))));
            // One dictionary for the load and the test: each call hands out new tensor objects over the same file.
            Dictionary<string, Tensor> loaded = weights.GetAllTensors();
            thinker.LoadWeights(loaded, towerMatrixDType: tower);
            return new Checkpoint(weights, loaded, expected, thinker);
        }

        public void Dispose()
        {
            Thinker.Dispose();
            _weights.Dispose();
            _expected.Dispose();
        }
    }
}
