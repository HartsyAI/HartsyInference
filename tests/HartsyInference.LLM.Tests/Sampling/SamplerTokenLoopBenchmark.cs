using System.Diagnostics;
using System.Text;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Sampling;

/// <summary>Model-free timing of the per-token work around a decode step at a 248 K vocabulary: each sampler stage, the whole chain, the
/// logits allocation the model side makes, and the streaming parser. Opt in with <c>Category=Slow</c>; it prints and asserts nothing about speed.</summary>
public sealed class SamplerTokenLoopBenchmark(ITestOutputHelper output)
{
    private const int Vocab = 248_000;
    private const int History = 1000;
    private const int Warmup = 20;
    private const int Iterations = 200;

    private static float[] MakeLogits(int seed)
    {
        Random rng = new(seed);
        float[] logits = new float[Vocab];
        for (int i = 0; i < Vocab; i++) logits[i] = (float)(NextGaussian(rng) * 1.6);
        logits[rng.Next(Vocab)] += 14f;
        for (int k = 0; k < 12; k++) logits[rng.Next(Vocab)] += 9f + (float)rng.NextDouble() * 3f;
        for (int k = 0; k < 150; k++) logits[rng.Next(Vocab)] += 5f + (float)rng.NextDouble() * 3f;
        return logits;
    }

    private static double NextGaussian(Random rng) =>
        Math.Sqrt(-2.0 * Math.Log(1.0 - rng.NextDouble())) * Math.Cos(2.0 * Math.PI * rng.NextDouble());

    private static List<int> MakeHistory(int seed)
    {
        Random rng = new(seed);
        List<int> history = new(History);
        for (int i = 0; i < History; i++) history.Add(rng.Next(Vocab));
        return history;
    }

    private double Time(string label, float[] template, float[] work, Action<float[]> body)
    {
        for (int i = 0; i < Warmup; i++) { template.CopyTo(work, 0); body(work); }
        Stopwatch clock = new();
        double copyTicks = 0;
        long total = 0;
        for (int i = 0; i < Iterations; i++)
        {
            long c0 = Stopwatch.GetTimestamp();
            template.CopyTo(work, 0);
            long c1 = Stopwatch.GetTimestamp();
            body(work);
            long c2 = Stopwatch.GetTimestamp();
            copyTicks += c1 - c0;
            total += c2 - c1;
        }
        double ms = total * 1000.0 / Stopwatch.Frequency / Iterations;
        output.WriteLine($"BENCH {label,-34} {ms,8:F3} ms/token");
        _ = copyTicks;
        _ = clock;
        return ms;
    }

    [Fact]
    [Trait("Category", "Slow")]
    public void PerTokenStages()
    {
        float[] template = MakeLogits(1);
        float[] work = new float[Vocab];
        List<int> history = MakeHistory(2);

        output.WriteLine($"BENCH vocab={Vocab} history={History} iterations={Iterations}");
        output.WriteLine($"BENCH {"logit copy (excluded)",-34} {Time("copy", template, work, static _ => { }),8:F3}");
        Time("argmax chain (greedy)", template, work, w => SamplerChain.FromOptions(new SamplingOptions { Greedy = true }).Next(w, history));
        Time("greedy + repetition 1.05", template, work, w => SamplerChain.FromOptions(new SamplingOptions { Greedy = true, RepetitionPenalty = 1.05f }).Next(w, history));

        SamplingOptions thinking = new() { Temperature = 1.0f, TopP = 0.95f, TopK = 20, Seed = 7 };
        SamplingOptions nonThinking = new() { Temperature = 0.7f, TopP = 0.8f, TopK = 20, Seed = 7 };
        SamplingOptions engineDefault = new() { Temperature = 0.7f, TopP = 0.95f, Seed = 7 };
        SamplingOptions engineDefaultRep = engineDefault with { RepetitionPenalty = 1.05f };
        SamplingOptions flatTail = new() { Temperature = 1.0f, TopP = 0.95f, Seed = 7 };
        SamplingOptions flatTailRep = flatTail with { RepetitionPenalty = 1.05f };
        foreach ((string name, SamplingOptions options) in new[]
        {
            ("thinking t1.0 p.95 k20", thinking), ("non-thinking t.7 p.8 k20", nonThinking),
            ("engine default t.7 p.95", engineDefault), ("engine default + rep 1.05", engineDefaultRep),
            ("t1.0 p.95 no top-k", flatTail), ("t1.0 p.95 no top-k + rep", flatTailRep),
        })
        {
            SamplerChain chain = SamplerChain.FromOptions(options);
            Time($"chain {name}", template, work, w => chain.Next(w, history));
        }

        output.WriteLine("BENCH -- single steps on the raw logits --");
        RepetitionPenaltyStep rep = new(1.05f);
        Time("step repetition (1000 history)", template, work, w => rep.Apply(w, history));
        TemperatureStep temp = new(0.7f);
        Time("step temperature", template, work, w => temp.Apply(w, history));
        TopKStep topK = new(20);
        Time("step top-k 20", template, work, w => topK.Apply(w, history));
        TopPStep topP = new(0.95f);
        Time("step top-p .95 (no top-k)", template, work, w => topP.Apply(w, history));
        MinPStep minP = new(0.05f);
        Time("step min-p .05", template, work, w => minP.Apply(w, history));
        float[] probs = new float[Vocab];
        Time("softmax (full, unmasked)", template, work, w => SamplerMath.Softmax(w, probs));

        output.WriteLine("BENCH -- model side and streaming --");
        float[] sink = new float[Vocab];
        Time("model-side logits alloc x2 + copy", template, work, w => { float[] a = new float[Vocab]; w.CopyTo(a, 0); sink = a.AsSpan().ToArray(); });

        Utf8Tokenizer tokenizer = new();
        PassthroughOutputParser parser = new(tokenizer);
        long p0 = Stopwatch.GetTimestamp();
        int pushed = 0;
        for (int i = 0; i < 20_000; i++) { parser.Push(i % 90, static _ => { }); pushed++; }
        double parserMs = (Stopwatch.GetTimestamp() - p0) * 1000.0 / Stopwatch.Frequency / pushed;
        output.WriteLine($"BENCH {"parser push (passthrough)",-34} {parserMs,8:F5} ms/token");
        GC.KeepAlive(sink);
    }

    /// <summary>A tokenizer that reports one printable byte per id, as the byte-level BPE tokenizers do.</summary>
    private sealed class Utf8Tokenizer : ILlmTokenizer
    {
        public int[] Encode(string text, bool addSpecial) => [.. Encoding.UTF8.GetBytes(text).Select(b => (int)b)];
        public int[] EncodeOrdinary(string text) => Encode(text, false);
        public string Decode(IReadOnlyList<int> ids) => string.Concat(ids.Select(i => (char)(32 + i % 90)));
        public byte[]? TokenBytes(int id, bool includeSpecial) => [(byte)(32 + id % 90)];
        public int? SpecialId(string token) => null;
        public int? BosId => null;
        public int? EosId => null;
        public IReadOnlyList<int> StopIds => [];
        public string? BosToken => null;
        public string? EosToken => null;
    }
}
