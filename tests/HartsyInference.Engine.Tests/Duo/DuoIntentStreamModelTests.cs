using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The Intent protocol on a real (tiny, random) Qwen3-VL decoder with a Duo-shaped adapter: the B4 fixture's layers, a 151,700-row
/// embedding and head cut to 151,681, four replaced token rows and LoRA on q, k, v, o and the head. The rows the stream hands the Realization,
/// gathered one forward at a time with rewinds and fallbacks, must equal the rows of one forward over the stream's final tokens.</summary>
public sealed unsafe class DuoIntentStreamModelTests(ITestOutputHelper output) : IDisposable
{
    private const int BaseVocab = 151_700, Vocab = 151_681, Capture = 4, Rank = 2;
    private static readonly Dictionary<string, int> Specials = new()
    {
        ["<|endoftext|>"] = 151643, ["<|im_start|>"] = 151644, ["<|im_end|>"] = 151645, ["<|vision_start|>"] = 151652, ["<|vision_end|>"] = 151653,
        ["<|video_pad|>"] = 151656, ["<wait>"] = 151676, ["<blank>"] = 151677, ["<chunk_708>"] = 151679, ["<speak>"] = 151680,
    };

    private readonly SafeTensorsLoader _weights = new();
    private readonly CpuBackend _backend = new();
    private readonly List<Tensor> _owned = [];

    /// <summary>The model's own greedy decisions (a random model: mostly invalid replies and wait fallbacks).</summary>
    [Fact]
    public void StreamRows_EqualOneForwardOverTheFinalTokens() => Run(script: null);

    /// <summary>Scripted decisions over the real forwards: speaking, a wait followed by text (kept to the wait, the rest rewound), an empty
    /// reply, an invalid reply and a truncated speech, so every commit rule leaves real KV and rows behind.</summary>
    [Fact]
    public void ScriptedDecisions_LeaveRowsEqualToOneForward()
    {
        int wait = Specials["<wait>"], speak = Specials["<speak>"], eos = Specials["<|im_end|>"];
        Run(script:
        [
            [speak, 'x', eos], [speak, 'H', 'i', eos], [wait, 'a', 'b', eos], [eos], ['Q', eos], [speak, 'z', 'z', 'z', 'z'], [wait, eos],
        ]);
    }

    private void Run(int[][]? script)
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl");
        Qwen3VlConfig tiny = Qwen3VlConfig.FromFile(Path.Combine(dir, "config.json"));
        Qwen3VlConfig config = tiny with { Text = tiny.Text with { VocabSize = BaseVocab }, VideoTokenId = 151656, ImageTokenId = 151655 };
        int hidden = config.Text.HiddenSize;
        _weights.Load(Path.Combine(dir, "model.safetensors"));
        Random random = new(20261204);
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        foreach (string name in _weights.Descriptors.Keys) weights[name] = _weights.GetTensor(name);
        weights["model.language_model.embed_tokens.weight"] = RandomTensor(random, BaseVocab, hidden, 0.5f);
        weights["lm_head.weight"] = RandomTensor(random, BaseVocab, hidden, 0.5f);
        Dictionary<string, LowRankAdjunctTerm> deltas = [];
        for (int layer = 0; layer < config.Text.NumLayers; layer++)
        {
            foreach (string p in new[] { "q", "k", "v", "o" })
            {
                Tensor w = weights[$"model.language_model.layers.{layer}.self_attn.{p}_proj.weight"];
                deltas[$"layers.{layer}.self_attn.{p}_proj.weight"] = Term(random, (int)w.Shape[0], (int)w.Shape[1]);
            }
        }
        deltas[Qwen3VlTextAdapter.LmHeadKey] = Term(random, Vocab, hidden);
        int[] trained = [151676, 151677, 151679, 151680];
        Qwen3VlTextAdapter adapter = new()
        {
            VocabSize = Vocab, ReplacedTokenIds = trained, ReplacedTokenRows = RandomArray(random, trained.Length * hidden, 0.5f), Deltas = deltas,
        };
        using Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.FromWeights(weights, config, _backend, adapter: adapter);

        DuoIntentTokens tokens = new(new DuoIntentTestTokenizer(Specials, new Dictionary<string, int>()));
        const int Inputs = 3;
        DuoIntentVisual[] visuals = [.. Enumerable.Range(0, Inputs).Select(_ => Visual(random, hidden, config.DeepstackLayers))];
        DuoAlignedItem[] items = [new("hi", 100, 300), new("there", 320, 650), new("you", 1500, 1700)];
        string text = "hi there you";
        DuoUserToken[] user = DuoUserSpeech.AlignedTokens(tokens, text, items, 0);
        int[][] bodies = DuoUserSpeech.TokenChunks(user, Inputs);

        using Qwen3VlDuoIntentForward real = new(decoder, _backend, Capture);
        Scripted model = new(real);
        DuoIntentStream stream = new(model, tokens, "<chunk_708>", "A tiny test assistant.", new DuoIntentStreamOptions(MaxNewTokens: 3));
        stream.Begin(new DuoIntentRequest(user, bodies, DuoUserSpeech.BodyTexts(tokens, bodies), visuals), 0);
        List<DuoIntentChunk> chunks = [];
        for (int i = 0; i < (script?.Length ?? 8); i++)
        {
            model.Script = script?[i];
            model.Step = 0;
            if (stream.Next(out _) is not { } chunk) break;
            chunks.Add(chunk);
        }
        if (script is not null) Assert.Contains(chunks, c => c.Speak && c.TokenIds.Length > 1);
        output.WriteLine($"{chunks.Count} chunks, {stream.CachedIds.Count} cached tokens; decisions: "
            + string.Join(" | ", chunks.Select(c => $"{c.GlobalIndex}:{c.DecisionSource}:{c.Text.Length} chars raw {c.RawTokenIds.Length}")));
        Assert.NotEmpty(chunks);

        // The stream's final tokens in one forward, each chunk's video in the order its turn appears (chunks past the input reuse the last
        // speaking chunk's).
        int lastSpeaking = Enumerable.Range(0, Inputs).Last(k => bodies[k].Length > 0);
        List<Qwen3VlVisualFeatures> blocks = [];
        for (int index = 0; index < stream.NextGlobal; index++) blocks.AddRange(visuals[index < Inputs ? index : lastSpeaking].Blocks!);
        using Qwen3VlDecodeSession once = new(decoder, _backend, new Qwen3VlSessionOptions(CaptureHiddenState: Capture, MaxTokens: 1 << 16));
        once.ForwardLogits([.. stream.CachedIds], blocks);
        float[] shared = [.. stream.Prefix.SelectedRows.SelectMany(r => once.CapturedHiddenStates(r, 1))];
        Report("shared rows", shared, stream.SharedRows);
        foreach (DuoIntentChunk chunk in chunks)
        {
            float[] want = [.. chunk.InputRows.SelectMany(r => once.CapturedHiddenStates(r, 1))];
            Report($"chunk {chunk.GlobalIndex} rows ({chunk.TokenIds.Length})", want, chunk.Rows);
        }
    }

    public void Dispose()
    {
        foreach (Tensor t in _owned) t.Dispose();
        _backend.Dispose();
        _weights.Dispose();
    }

    private void Report(string what, float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        Assert.Contains(actual, v => v != 0f);
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = expected[i] - (double)actual[i];
            num += d * d;
            den += (double)expected[i] * expected[i];
        }
        double rel = Math.Sqrt(num / Math.Max(den, 1e-30));
        output.WriteLine($"{what}: relRMS {rel:E3}");
        Assert.True(rel <= 1e-5, $"{what}: relRMS {rel:E3} exceeds 1e-5");
    }

    private DuoIntentVisual Visual(Random random, int hidden, int deepstack)
    {
        Qwen3VlVisualFeatures[] blocks = [.. Enumerable.Range(0, 9).Select(_ => new Qwen3VlVisualFeatures(
            RandomTensor(random, 4, hidden, 1f), [.. Enumerable.Range(0, deepstack).Select(_ => RandomTensor(random, 4, hidden, 0.3f))], 2, 2))];
        return new DuoIntentVisual(9, 4, 4, 2) { Blocks = blocks };
    }

    /// <summary>The real forward with its greedy token replaced by <c>Script[min(Step, end)]</c> when a script is set.</summary>
    private sealed class Scripted(IDuoIntentForward inner) : IDuoIntentForward
    {
        public int[]? Script { get; set; }

        public int Step { get; set; }

        public int HiddenSize => inner.HiddenSize;

        public DuoIntentForwardResult Forward(int[] ids, IReadOnlyList<DuoIntentVisual> visuals, IReadOnlyList<int> selected)
        {
            DuoIntentForwardResult result = inner.Forward(ids, visuals, selected);
            if (Script is null) return result;
            return result with { NextToken = Script[Math.Min(Step++, Script.Length - 1)] };
        }

        public Qwen3VlSessionMark Mark() => inner.Mark();

        public void Rewind(Qwen3VlSessionMark mark) => inner.Rewind(mark);

        public void Reset() => inner.Reset();
    }

    private static LowRankAdjunctTerm Term(Random random, int outF, int inF) => new()
    {
        Down = Fill(new Tensor(new TensorShape(Rank, inF), DType.F32), random, 0.3f),
        Up = Fill(new Tensor(new TensorShape(outF, Rank), DType.F32), random, 0.3f),
        Scale = 2f,
    };

    private Tensor RandomTensor(Random random, int rows, int cols, float scale)
    {
        Tensor t = Fill(new Tensor(new TensorShape(rows, cols), DType.F32), random, scale);
        _owned.Add(t);
        return t;
    }

    private static Tensor Fill(Tensor t, Random random, float scale)
    {
        Span<float> span = t.AsSpan<float>();
        for (int i = 0; i < span.Length; i++) span[i] = (float)(random.NextDouble() * 2 - 1) * scale;
        return t;
    }

    private static float[] RandomArray(Random random, int n, float scale) =>
        [.. Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale)];
}
