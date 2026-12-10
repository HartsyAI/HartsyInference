using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A tiny random Qwen3-VL (dense, untied head, deepstack, interleaved M-RoPE) run through transformers 4.57.1's own
/// <c>Qwen3VLForConditionalGeneration</c> (<c>tests/python-reference/dump_qwen3_vl_tiny.py</c>, torch 2.6.0 CPU F32) must match the
/// engine's chat decoder fed the same vision features. The prompt holds an image and a two-block video; the fixture (1.9 MB) is
/// committed under <c>Fixtures/Qwen3Vl</c>, so this runs everywhere.</summary>
public sealed unsafe class Qwen3VlChatParityTests : IDisposable
{
    private const double Bound = 1e-5;
    private const int Capture = 4;
    private readonly SafeTensorsLoader _weights = new();
    private readonly SafeTensorsLoader _expected = new();
    private readonly Qwen3VlConfig _config;
    private readonly CpuBackend _backend = new();
    private readonly Qwen3VlTextDecoder _decoder;

    public Qwen3VlChatParityTests()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl");
        _config = Qwen3VlConfig.FromFile(Path.Combine(dir, "config.json"));
        _weights.Load(Path.Combine(dir, "model.safetensors"));
        _expected.Load(Path.Combine(dir, "expected.safetensors"));
        Dictionary<string, Tensor> w = new();
        foreach (string name in _weights.Descriptors.Keys) w[name] = _weights.GetTensor(name);
        _decoder = Qwen3VlTextDecoder.FromWeights(w, _config, _backend);
    }

    [Fact]
    public void Positions_MatchGetRopeIndex()
    {
        int[] ids = Ints("input_ids");
        using Qwen3VlDecodeSession session = new(_decoder, _backend);
        int[] positions = session.BuildPositions(ids, Visuals(), 0, out int next, out _);
        Assert.Equal(Ints("positions"), positions);
        Assert.Equal(positions.Max() + 1, next);
    }

    [Fact]
    public void PrefillLogitsAndCapturedState_MatchTransformers()
    {
        int[] ids = Ints("input_ids");
        int vocab = _config.Text.VocabSize;
        using Qwen3VlDecodeSession session = new(_decoder, _backend, new Qwen3VlSessionOptions(CaptureHiddenState: Capture));
        float[] logits = session.Forward(ids, Visuals(), (hidden, t) =>
        {
            using Tensor all = _decoder.Model.ProjectLogits(_backend, hidden, t);
            return all.AsReadOnlySpan<float>()[..(t * vocab)].ToArray();
        });
        AssertClose("prefill logits", Floats("logits"), logits, Bound);
        AssertClose($"hidden_states[{Capture}]", Floats($"hidden_{Capture}"), session.CapturedHiddenStates(0, ids.Length), Bound);
    }

    [Fact]
    public void CaptureIndex_IsTransformersHiddenStatesIndex()
    {
        // hidden_states[2] is decoder layer 1's output with its deepstack addition (transformers adds it in place to the recorded tensor).
        int[] ids = Ints("input_ids");
        using Qwen3VlDecodeSession session = new(_decoder, _backend, new Qwen3VlSessionOptions(CaptureHiddenState: 2));
        session.ForwardLogits(ids, Visuals());
        AssertClose("hidden_states[2]", Floats("hidden_2"), session.CapturedHiddenStates(0, ids.Length), Bound);
    }

    [Fact]
    public void GreedyDecode_MatchesGenerate()
    {
        int[] ids = Ints("input_ids");
        int[] want = Ints("generated");
        float[] stepLogits = Floats("step_logits");
        int vocab = _config.Text.VocabSize;
        using Qwen3VlDecodeSession session = new(_decoder, _backend, new Qwen3VlSessionOptions(InitialCapacity: 8, CaptureHiddenState: Capture));
        float[] logits = session.ForwardLogits(ids, Visuals());
        List<int> got = [];
        for (int step = 0; step < want.Length; step++)
        {
            AssertClose($"step {step} logits", stepLogits.AsSpan(step * vocab, vocab).ToArray(), logits, Bound);
            int token = ArgMax(logits);
            got.Add(token);
            if (step < want.Length - 1) logits = session.ForwardLogits([token], []);
        }
        Assert.Equal(want, got);
        // The decoded stream's captured rows equal a cache-free forward over the same tokens (the cache grew from 8 along the way).
        int stream = ids.Length + want.Length - 1;
        Assert.Equal(stream, session.Length);
        AssertClose("stream hidden_states", Floats($"stream_hidden_{Capture}"), session.CapturedHiddenStates(0, stream), Bound);
    }

    [Fact]
    public void VisionAppendedInALaterSegment_MatchesOneForward()
    {
        // A live session appends vision chunk by chunk: the image in the first segment, both video blocks in the second.
        int[] ids = Ints("input_ids");
        int split = Array.LastIndexOf(ids, _config.ImageTokenId) + 2;
        int vocab = _config.Text.VocabSize;
        Qwen3VlVisualFeatures[] visuals = Visuals();
        using Qwen3VlDecodeSession session = new(_decoder, _backend, new Qwen3VlSessionOptions(InitialCapacity: 4, CaptureHiddenState: Capture));
        Func<Tensor, int, float[]> allLogits = (hidden, t) =>
        {
            using Tensor all = _decoder.Model.ProjectLogits(_backend, hidden, t);
            return all.AsReadOnlySpan<float>()[..(t * vocab)].ToArray();
        };
        float[] first = session.Forward(ids.AsSpan(0, split), [visuals[0]], allLogits);
        float[] second = session.Forward(ids.AsSpan(split), [visuals[1], visuals[2]], allLogits);
        AssertClose("segmented logits", Floats("logits"), [.. first, .. second], Bound);
        AssertClose("segmented hidden_states", Floats($"hidden_{Capture}"), session.CapturedHiddenStates(0, ids.Length), Bound);
    }

    [Fact]
    public void DecodedPlaceholderToken_TakesATextPosition()
    {
        // A sampled <|image_pad|> in a decode step has no vision block: it is a text token at the next position.
        using Qwen3VlDecodeSession session = new(_decoder, _backend);
        session.ForwardLogits(Ints("input_ids"), Visuals());
        int next = session.Position;
        float[] logits = session.ForwardLogits([_config.ImageTokenId], []);
        Assert.Equal(next + 1, session.Position);
        Assert.All(logits, v => Assert.True(float.IsFinite(v)));
    }

    [Theory]
    [InlineData(null, 8, 8, true)]
    [InlineData(278, 8, 2, false)]
    [InlineData(null, 5, 5, true)]
    public void Generator_StopsAtTheTurnEndOrTheLimit(int? stop, int maxTokens, int expectedCount, bool hitLimit)
    {
        // Tokens equal to generate's also show the sampler does not append to the history the decode loop keeps.
        int[] want = Ints("generated");
        Qwen3VlGenerator generator = new(_decoder, new StubTokenizer(stop), _backend);
        Qwen3VlGeneration reply = generator.Generate(Ints("input_ids"), Visuals(), maxTokens);
        Assert.Equal(want[..expectedCount], reply.Tokens);
        Assert.Equal(hitLimit, reply.HitTokenLimit);
    }

    public void Dispose()
    {
        _decoder.Dispose();
        _backend.Dispose();
        _weights.Dispose();
        _expected.Dispose();
    }

    private Qwen3VlVisualFeatures[] Visuals()
    {
        Tensor image = _expected.GetTensor("image_embeds"), video = _expected.GetTensor("video_embeds");
        int hidden = _config.Text.HiddenSize;
        Tensor[] imageDeep = [.. Enumerable.Range(0, _config.DeepstackLayers).Select(k => _expected.GetTensor($"image_deepstack_{k}"))];
        Tensor[] videoDeep = [.. Enumerable.Range(0, _config.DeepstackLayers).Select(k => _expected.GetTensor($"video_deepstack_{k}"))];
        // The video's two temporal blocks are rows [0, 4) and [4, 8) of the tower output.
        return
        [
            new(image, imageDeep, 2, 3),
            new(Rows(video, 0, 4, hidden), [.. videoDeep.Select(d => Rows(d, 0, 4, hidden))], 2, 2),
            new(Rows(video, 4, 4, hidden), [.. videoDeep.Select(d => Rows(d, 4, 4, hidden))], 2, 2),
        ];
    }

    private static Tensor Rows(Tensor source, int first, int count, int width) =>
        new((float*)source.DataPointer + (long)first * width, new TensorShape(count, width), DType.F32, source.Device);

    private int[] Ints(string name)
    {
        Tensor t = _expected.GetTensor(name);
        return new ReadOnlySpan<int>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private float[] Floats(string name)
    {
        Tensor t = _expected.GetTensor(name);
        return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    /// <summary>Numbers for text and one optional stop id; the tiny vocabulary has no real tokenizer.</summary>
    private sealed class StubTokenizer(int? stop) : ILlmTokenizer
    {
        public int[] Encode(string text, bool addSpecial) => throw new NotSupportedException();

        public int[] EncodeOrdinary(string text) => throw new NotSupportedException();

        public string Decode(IReadOnlyList<int> ids) => string.Join(' ', ids);

        public int? SpecialId(string token) => null;

        public int? BosId => null;

        public int? EosId => stop;

        public IReadOnlyList<int> StopIds => stop is int s ? [s] : [];

        public string? BosToken => null;

        public string? EosToken => null;
    }

    private static void AssertClose(string what, float[] expected, float[] actual, double bound)
    {
        Assert.Equal(expected.Length, actual.Length);
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = expected[i] - (double)actual[i];
            num += d * d;
            den += (double)expected[i] * expected[i];
        }
        double rel = Math.Sqrt(num / Math.Max(den, 1e-30));
        Console.WriteLine($"[Qwen3VlChatParity] {what}: relRMS {rel:E3} (bound {bound:E0})");
        Assert.True(rel < bound, $"{what}: relRMS {rel:E3} over {bound:E0}");
    }
}
