using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Nanbeige4.3-3B (22 layers run twice) against tests/python-reference/nanbeige_reference.py, the checkpoint's own NanbeigeForCausalLM (modeling_nanbeige.py) run in F32 on the CPU in the hartsy-ref:cpu container. Set NANBEIGE_MODEL to the Hugging Face directory's config.json (the reference output sits in its <c>reference</c> folder) and, for the GGUF checks, NANBEIGE_GGUF to a Nanbeige4.3-3B GGUF file.
/// The reference runs the same prompt ids, so tokenization is checked separately (HF tokenizer.json against the GGUF tokenizer in the engine, see the docs entry).</summary>
public sealed unsafe class NanbeigeParityTests
{
    private const string ModelVar = "NANBEIGE_MODEL";
    private const string GgufVar = "NANBEIGE_GGUF";

    // Measured on the CPU runs of 2026-12-16 (docs/Checklists/PARITY_VERIFICATION.md): safetensors logits within 5e-4 and log-probabilities within 1.1e-5 of the F32 reference; Q8_0 log-probabilities within 7.3e-2 (quantization error).
    private const float HfLogitTolerance = 1e-3f;
    private const float HfLogProbTolerance = 5e-5f;
    private const float GgufLogProbTolerance = 0.1f;

    private readonly ITestOutputHelper _output;

    public NanbeigeParityTests(ITestOutputHelper output) => _output = output;

    private static string ReferenceDir() => Path.Combine(Path.GetDirectoryName(Environment.GetEnvironmentVariable(ModelVar)!)!, "reference");

    private static JsonDocument Reference() => JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(), "nanbeige_reference.json")));

    private static int[] Ids(JsonElement array) => [.. array.EnumerateArray().Select(static x => x.GetInt32())];

    private static float[] ReadLogits(string file)
    {
        byte[] bytes = File.ReadAllBytes(file);
        float[] values = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float worst = 0f;
        for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        return worst;
    }

    private static int[] TopIds(float[] row, int n) => [.. Enumerable.Range(0, row.Length).OrderByDescending(i => row[i]).Take(n)];

    [RealWeightsFact(ModelVar)]
    [Trait("Category", "Integration")]
    public void SafetensorsLastRowLogits_MatchTheReference()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(ModelVar)!)!;
        using JsonDocument reference = Reference();
        using NanbeigeHfLoader loader = NanbeigeHfLoader.Load(directory, widenToF32: true);
        using GenericTransformer transformer = new(loader.Config);
        transformer.LoadWeights(loader.Weights, "model");
        using CpuBackend backend = new();
        TransformerConfig cfg = loader.Config;
        Assert.Equal(2, cfg.LoopCount);

        foreach (JsonProperty prompt in reference.RootElement.GetProperty("prompts").EnumerateObject())
        {
            int[] ids = Ids(prompt.Value.GetProperty("ids"));
            float[] expected = ReadLogits(Path.Combine(ReferenceDir(), $"{prompt.Name}.logits.bin"));
            Stopwatch clock = Stopwatch.StartNew();
            using Tensor embeds = new(new TensorShape(1, ids.Length, cfg.HiddenSize), DType.F32);
            transformer.EmbedLookup(embeds, ids);
            using FixedKvCache cache = new(cfg.NumLayers * cfg.LoopCount, 1, cfg.NumKvHeads, cfg.HeadDim, ids.Length + 8);
            using Tensor hidden = transformer.ForwardLooped(backend, embeds, ids.Length, 0, cache);
            using Tensor logits = transformer.ProjectLogits(backend, hidden, ids.Length);
            float[] actual = new float[cfg.VocabSize];
            new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(ids.Length - 1) * cfg.VocabSize, actual.Length).CopyTo(actual);

            float diff = MaxDiff(expected, actual);
            _output.WriteLine($"{prompt.Name}: {ids.Length} tokens, {clock.Elapsed.TotalSeconds:F1} s, max |dlogit| {diff:E2}");
            Assert.True(diff <= HfLogitTolerance, $"{prompt.Name}: max logit difference {diff:E3}");
            Assert.Equal(TopIds(expected, 10), TopIds(actual, 10));
        }
    }

    [RealWeightsFact(ModelVar)]
    [Trait("Category", "Integration")]
    public void SafetensorsCachedDecode_MatchesTheReferenceLogProbsOnTheForcedContinuation()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(ModelVar)!)!;
        using JsonDocument reference = Reference();
        using NanbeigeHfLoader loader = NanbeigeHfLoader.Load(directory, widenToF32: true);
        using GenericTransformer transformer = new(loader.Config);
        transformer.LoadWeights(loader.Weights, "model");
        using CpuBackend backend = new();
        TextGenerationPipeline pipeline = new(transformer, new IdTokenizer(loader.Config.VocabSize), backend, new RawCompletionTemplate());
        ForcedContinuationMatches(pipeline, reference.RootElement, HfLogProbTolerance);
    }

    [RealWeightsFact(ModelVar, GgufVar)]
    [Trait("Category", "Integration")]
    public void Gguf_ForcedContinuation_FollowsTheReference()
    {
        using JsonDocument reference = Reference();
        using GgufLanguageModel model = GgufLanguageModel.Load(Environment.GetEnvironmentVariable(GgufVar)!, false, dequantizeToF32: true);
        Assert.Equal(2, model.Transformer.Config.LoopCount);
        using CpuBackend backend = new();
        TextGenerationPipeline pipeline = new(model.Transformer, model.Tokenizer, backend, model.Template);
        ForcedContinuationMatches(pipeline, reference.RootElement, GgufLogProbTolerance);
    }

    private void ForcedContinuationMatches(TextGenerationPipeline pipeline, JsonElement reference, float tolerance)
    {
        List<string> failures = [];
        foreach (JsonProperty prompt in reference.GetProperty("prompts").EnumerateObject())
        {
            int[] ids = Ids(prompt.Value.GetProperty("ids"));
            int[] continuation = Ids(prompt.Value.GetProperty("continuation"));
            JsonElement steps = prompt.Value.GetProperty("steps");
            Stopwatch clock = Stopwatch.StartNew();
            GenerationResult result = pipeline.Generate(new GenerationRequest
            {
                RawTokenIds = ids, MaxTokens = continuation.Length, ForcedTokenIds = continuation, RecordTokenScores = true,
                Sampling = SamplingOptions.Default with { Greedy = true },
            });
            Assert.Equal(continuation, result.TokenIds.ToArray());
            float worst = 0f;
            int topAgree = 0;
            for (int i = 0; i < continuation.Length; i++)
            {
                TokenScore score = result.TokenScores![i];
                worst = Math.Max(worst, Math.Abs(score.LogProb - (float)steps[i].GetProperty("logprob").GetDouble()));
                if (score.TopTokenId == continuation[i]) topAgree++;
            }
            _output.WriteLine($"{prompt.Name}: {ids.Length} prompt tokens, {continuation.Length} forced, {clock.Elapsed.TotalSeconds:F1} s, max |dlogprob| {worst:E2}, engine top-1 = reference token on {topAgree}/{continuation.Length}");
            // Every prompt is run and printed before the test fails, so a failing quantization shows its whole spread.
            if (worst > tolerance) failures.Add($"{prompt.Name}: max log-probability difference {worst:E3}");
            if (topAgree != continuation.Length) failures.Add($"{prompt.Name}: the engine's top token is the reference token on {topAgree} of {continuation.Length} forced steps");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>The prompt ids are given, so the pipeline needs a tokenizer only for its stop ids.</summary>
    private sealed class IdTokenizer(int vocab) : HartsyInference.ModelAssets.Tokenizers.ILlmTokenizer
    {
        public int[] Encode(string text, bool addSpecial) => throw new NotSupportedException();
        public int[] EncodeOrdinary(string text) => throw new NotSupportedException();
        public string Decode(IReadOnlyList<int> ids) => string.Join(",", ids);
        public int? SpecialId(string token) => null;
        public int? BosId => null;
        public int? EosId => vocab - 1;
        public IReadOnlyList<int> StopIds => [];
        public string? BosToken => null;
        public string? EosToken => null;
    }
}
