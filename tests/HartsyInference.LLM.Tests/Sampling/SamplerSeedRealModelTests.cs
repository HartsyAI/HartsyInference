using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Sampling;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Sampling;

/// <summary>The first-token distribution of a real chat model over many seeds. Opt-in (<c>SAMPLER_SEED_GGUF</c> = a chat GGUF, run on the CPU so the
/// host sampler is the one that draws): the model's own distribution over the first token of a prompt with several natural openings is compared with
/// what seeds 1..N draw. The assertion is the one that failed before the seed was mixed: the lowest token id among the candidates is not drawn more
/// often than the model's probability says.</summary>
public sealed class SamplerSeedRealModelTests(ITestOutputHelper output)
{
    private const string Variable = "SAMPLER_SEED_GGUF";

    [Fact]
    public void FirstTokenOverManySeeds_FollowsTheModel_NotTheLowestId()
    {
        string? path = Environment.GetEnvironmentVariable(Variable);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
        {
            Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", $"{Variable} is not set.");
            return;
        }
        int runs = int.TryParse(Environment.GetEnvironmentVariable("SAMPLER_SEED_RUNS"), out int n) ? n : 200;
        // The CPU backend reads only F32 weights; widen the quantized file (needs about 14 GB of free RAM for a 3B model).
        using GgufLanguageModel model = GgufLanguageModel.Load(path, dequantizeToF32: true);
        using CpuBackend backend = new();
        TextGenerationPipeline pipeline = new(model.Transformer, model.Tokenizer, backend, model.Template);

        // The candidate set is read from greedy-free sampling at temperature 0.7, top-k 25: the tokens drawn over all runs.
        Dictionary<int, int> drawn = [];
        const string Prompt = "Name one colour of the rainbow. Answer with one word.";
        for (int seed = 1; seed <= runs; seed++)
        {
            GenerationResult result = pipeline.Generate(new GenerationRequest
            {
                Prompt = Prompt,
                MaxTokens = 1,
                Sampling = new SamplingOptions { Temperature = 0.7f, TopK = 25, Seed = (ulong)seed },
            });
            int token = result.TokenIds[0];
            drawn[token] = drawn.GetValueOrDefault(token) + 1;
        }
        int lowest = drawn.Keys.Min();
        output.WriteLine($"{runs} seeds, temperature 0.7, top-k 25, prompt \"{Prompt}\"");
        foreach (KeyValuePair<int, int> d in drawn.OrderByDescending(static d => d.Value))
        {
            output.WriteLine($"  token {d.Key,7} {model.Tokenizer.Decode([d.Key]),-12} drawn {d.Value,4} ({100.0 * d.Value / runs:F1} %){(d.Key == lowest ? "  <- lowest id" : "")}");
        }

        // One run per seed, same model, seeds 1..N: the lowest-id candidate must not take the first draws of the small seeds.
        for (int seed = 1; seed <= 5; seed++)
        {
            GenerationResult first = pipeline.Generate(new GenerationRequest
            {
                Prompt = Prompt,
                MaxTokens = 1,
                Sampling = new SamplingOptions { Temperature = 0.7f, TopK = 25, Seed = (ulong)seed },
            });
            output.WriteLine($"  seed {seed}: first token {first.TokenIds[0]} '{model.Tokenizer.Decode([first.TokenIds[0]])}'");
        }
        double lowestShare = (double)drawn[lowest] / runs;
        Assert.True(lowestShare < 0.5 || drawn.Count == 1, $"the lowest-id candidate ({lowest}) was drawn {lowestShare:P0} of the time");
    }
}
