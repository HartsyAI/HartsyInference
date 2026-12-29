using System.Diagnostics;
using System.Text;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Decision;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.Tests;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Real-checkpoint runs through <see cref="InferenceEngine.Decisions"/> (the path <c>/v1/systemone</c> takes).
/// <c>HARTSY_DECISION_MODEL</c> names the checkpoint file (Nemotron Decision's <c>model.safetensors</c> next to its <c>config.json</c> and
/// <c>decision.json</c>, or a <c>.gguf</c>), <c>HARTSY_DECISION_DEVICE</c> the backend selector (default <c>cuda:0</c>); <c>HARTSY_DECISION_REQUESTS</c> optionally names a JSON file of requests
/// (a <c>cases</c> array of <c>name</c> and <c>request</c>, or one object with a <c>request</c>), by default the three saved Nemotron requests.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class DecisionServiceDeviceRunTests(ITestOutputHelper output)
{
    private const string ModelVariable = "HARTSY_DECISION_MODEL", DeviceVariable = "HARTSY_DECISION_DEVICE", RequestsVariable = "HARTSY_DECISION_REQUESTS";
    private const string NemotronModel = "NEMOTRON_DECISION_MODEL";

    // One sentence, repeated; the padding word is one token in this tokenizer, which the run checks from the usage it gets back.
    private const string Sentence = "The service is down and all users are affected. ";
    private const string PadWord = " the";
    private const string Question = """{"urgent":{"type":"noul","instructions":"Does the ticket need urgent attention?"}}""";

    private static string Device()
    {
        string device = Environment.GetEnvironmentVariable(DeviceVariable) is { Length: > 0 } named ? named : "cuda:0";
        // The CPU is accepted only when the harness itself is being checked on a tiny release (HARTSY_DECISION_LIMIT names its limit).
        bool checkingTheHarness = device == "cpu" && Environment.GetEnvironmentVariable("HARTSY_DECISION_LIMIT") is { Length: > 0 };
        Assert.True(checkingTheHarness || device.StartsWith("cuda", StringComparison.OrdinalIgnoreCase), $"{DeviceVariable} must name a CUDA device such as cuda:0 (it is '{device}')");
        return device;
    }

    private static ModelSpec Spec() => new() { Requested = "decision", Modality = Modality.Decision, LocalPath = Environment.GetEnvironmentVariable(ModelVariable)! };

    private static string RequestsPath() => Environment.GetEnvironmentVariable(RequestsVariable) is { Length: > 0 } custom
        ? custom
        : Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "nemotron_decision_reference.json");

    /// <summary>Every saved request, one after another on one engine: the first call opens the checkpoint (its time is the open time), the second request onwards is warm.</summary>
    [RealWeightsFact(ModelVariable)]
    public async Task SavedRequests_AreAnsweredOnTheDevice_WithTimesAndProbabilities()
    {
        string device = Device();
        using JsonDocument file = JsonDocument.Parse(File.ReadAllText(RequestsPath()));
        List<(string Name, string Request)> cases = [];
        if (file.RootElement.TryGetProperty("cases", out JsonElement list))
        {
            foreach (JsonElement c in list.EnumerateArray())
            {
                cases.Add((c.GetProperty("name").GetString()!, c.GetProperty("request").GetRawText()));
            }
        }
        else
        {
            cases.Add((Path.GetFileNameWithoutExtension(RequestsPath()), file.RootElement.GetProperty("request").GetRawText()));
        }
        output.WriteLine($"device {device}, model {Environment.GetEnvironmentVariable(ModelVariable)}, {cases.Count} requests from {RequestsPath()}");

        using InferenceEngine engine = new(device);
        for (int i = 0; i < cases.Count; i++)
        {
            Stopwatch clock = Stopwatch.StartNew();
            string response = await engine.Decisions.DecideAsync(Spec(), cases[i].Request);
            output.WriteLine($"{cases[i].Name}: {clock.Elapsed.TotalSeconds:F1} s{(i == 0 ? " (includes opening the checkpoint)" : "")}");
            output.WriteLine($"  answers: {Compact(response)}");
        }
    }

    /// <summary>Run the saved mixed request on real Nemotron weights, then start a free after its first question
    /// on both a warm cache and a reload. Set NEMOTRON_DECISION_MODEL to the checkpoint's model.safetensors.</summary>
    [RealWeightsFact(NemotronModel)]
    public async Task FreeMemoryBetweenQuestions_PreservesNemotronAnswers()
    {
        string file = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "nemotron_decision_reference.json");
        using JsonDocument saved = JsonDocument.Parse(File.ReadAllText(file));
        JsonElement mixed = saved.RootElement.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == "score_mixed");
        string request = mixed.GetProperty("request").GetRawText();
        ModelSpec spec = Spec() with { LocalPath = Environment.GetEnvironmentVariable(NemotronModel)! };
        string device = Device();
        Assert.StartsWith("cuda", device, StringComparison.OrdinalIgnoreCase);
        using InferenceEngine engine = new(device);
        DecisionService service = (DecisionService)engine.Decisions;
        Func<string, IBackend, IDecisionPipeline> open = service.Opener;
        int loads = 0, releases = 0;
        Action? interrupt = null;
        service.Opener = (path, backend) =>
        {
            loads++;
            NemotronDecisionPipeline pipeline = Assert.IsType<NemotronDecisionPipeline>(open(path, backend));
            return new ObservedDecision(pipeline, () => interrupt?.Invoke(), () => releases++);
        };

        Stopwatch clock = Stopwatch.StartNew();
        string baseline = await service.DecideAsync(spec, request);
        using JsonDocument response = JsonDocument.Parse(baseline);
        AssertReference(mixed.GetProperty("answers"), response.RootElement.GetProperty("answers"));
        output.WriteLine($"{device} control {clock.Elapsed.TotalSeconds:F2}s, {engine.Backend.GetDeviceMemoryUsage().Describe()}, {baseline}");
        for (int run = 1; run <= 2; run++)
        {
            Task? free = null;
            interrupt = () =>
            {
                free = DecisionLifecycleTests.StartRelease(engine.FreeMemory);
                Assert.Equal(run - 1, releases);
            };
            clock.Restart();
            string actual = await service.DecideAsync(spec, request);
            TimeSpan elapsed = clock.Elapsed;
            Assert.NotNull(free);
            await free.WaitAsync(TimeSpan.FromMinutes(3));
            Assert.Equal(run, loads);
            Assert.Equal(run, releases);
            Assert.Equal(baseline, actual);
            output.WriteLine($"run {run} {elapsed.TotalSeconds:F2}s, after free {engine.Backend.GetDeviceMemoryUsage().Describe()}, {actual}");
        }
    }

    // Match every scored field with the same CPU-reference tolerance as NemotronDecisionParityTests on CUDA.
    private static void AssertReference(JsonElement expected, JsonElement actual)
    {
        Assert.Equal(expected.ValueKind, actual.ValueKind);
        if (expected.ValueKind == JsonValueKind.Object)
        {
            foreach (JsonProperty field in expected.EnumerateObject())
                AssertReference(field.Value, actual.GetProperty(field.Name));
        }
        else if (expected.ValueKind == JsonValueKind.Number)
        {
            Assert.InRange(Math.Abs(expected.GetDouble() - actual.GetDouble()), 0, 1e-4);
        }
        else
        {
            Assert.Equal(expected.GetString(), actual.GetString());
        }
    }

    private sealed class ObservedDecision(NemotronDecisionPipeline pipeline, Action interrupt, Action released) : IDecisionPipeline
    {
        public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default) =>
            pipeline.Decide(backend, requestJson, cancel, index =>
            {
                if (index == 0) interrupt();
            });

        public void Dispose()
        {
            pipeline.Dispose();
            released();
        }
    }

    /// <summary>The limit of Nemotron Decision's reads: 16,384 tokens, state and one question together. The states are found without a long forward pass: a read past the limit is
    /// refused before any layer runs, with its exact token count in the message, so the count of a state just above the limit is read from the refusal, tuned down one padding
    /// word at a time until it is 16,385, and the two states below it (one and two padding words fewer) are then answered, their counts read from the usage. The answered reads must
    /// stay at or under 16,384, the refused one must name 16,385 (or what the tuning reached; printed). Each read prints its time. Only for a Nemotron Decision checkpoint (the limit is
    /// its own; a Clef request has another shape): a GGUF or any other model returns after saying so.</summary>
    [RealWeightsFact(ModelVariable)]
    public async Task ReadsAtTheLimit_AreAnsweredUpToIt_AndRefusedPastIt()
    {
        string device = Device();
        if (!IsNemotronDecision(Environment.GetEnvironmentVariable(ModelVariable)!))
        {
            output.WriteLine($"SKIPPED: {Environment.GetEnvironmentVariable(ModelVariable)} is not a Nemotron Decision checkpoint; the 16,384-token limit is Nemotron's.");
            return;
        }
        using InferenceEngine engine = new(device);
        long c3000 = await RefusedCount(engine, 3000, 0), c2900 = await RefusedCount(engine, 2900, 0);
        Assert.True(c2900 > Limit, "3000 sentences are not past the limit; the calibration needs a read longer than it");
        double perSentence = (c3000 - c2900) / 100.0;
        output.WriteLine($"device {device}: 3000 sentences read {c3000} tokens, 2900 read {c2900}: {perSentence:F2} tokens per sentence");
        int sentences = 3000 - (int)((c3000 - Limit - 1) / perSentence) + 5;
        long count = await RefusedCount(engine, sentences, 0);
        while (count - (Limit + 1) >= (long)Math.Ceiling(perSentence) + 2)
        {
            sentences--;
            count = await RefusedCount(engine, sentences, 0);
        }
        // One sentence becomes padding words, enough of them to stay above the limit, then padding comes off one word at a time.
        sentences--;
        int pads = (int)Math.Ceiling(perSentence) + 12;
        count = await RefusedCount(engine, sentences, pads);
        while (count > Limit + 1)
        {
            pads--;
            count = await RefusedCount(engine, sentences, pads);
        }
        if (count <= Limit)
        {
            // A padding word read as two tokens stepped over the boundary: the state one word longer is the refused one.
            pads++;
            count = await RefusedCount(engine, sentences, pads);
        }
        output.WriteLine($"refused state: {sentences} sentences + {pads} padding words read {count} tokens");
        Assert.True(count > Limit, $"the tuned state reads {count} tokens, which is not past the limit");
        string refusal = await RefusedText(engine, sentences, pads);
        output.WriteLine($"refusal: {refusal}");

        long worstAnswered = 0;
        foreach (int fewer in new[] { 1, 2, 3 })
        {
            Stopwatch clock = Stopwatch.StartNew();
            string response;
            try
            {
                response = await engine.Decisions.DecideAsync(Spec(), Request(sentences, pads - fewer));
            }
            catch (OutOfVramException ex)
            {
                // A card too small for the activations of a read this long is not an answer to judge: say so and stop.
                output.WriteLine($"SKIPPED: card too small for a read of this length ({ex.Message}). Answered reads before it: {(worstAnswered > 0 ? worstAnswered.ToString() : "none")}; refused read {count} (limit {Limit}).");
                return;
            }
            long used = UsageOf(response);
            worstAnswered = Math.Max(worstAnswered, used);
            output.WriteLine($"{sentences} sentences + {pads - fewer} padding words: answered, usage {used} tokens, {clock.Elapsed.TotalSeconds:F1} s, answers {Compact(response)}");
            Assert.True(used <= Limit, $"a read of {used} tokens was answered; the limit is {Limit}");
        }
        output.WriteLine($"largest answered read {worstAnswered}, refused read {count} (limit {Limit})");
    }

    /// <summary>The limit under test: 16,384 for the real release; <c>HARTSY_DECISION_LIMIT</c> names the tiny release's smaller one when the harness itself is checked on the CPU.</summary>
    private static readonly int Limit = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_DECISION_LIMIT"), out int named) ? named : 16384;

    private static bool IsNemotronDecision(string model)
    {
        string? directory = Path.GetDirectoryName(model);
        if (model.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || directory is null) return false;
        string config = Path.Combine(directory, "config.json");
        return File.Exists(config) && File.ReadAllText(config).Contains("NemotronForDecision", StringComparison.Ordinal);
    }

    /// <summary>The token count a refused request names (the read is refused before any layer runs): "a read of N tokens" from the 16,384 limit, or "N tokens exceed max_input_tokens" from the release's own cap.</summary>
    private async Task<long> RefusedCount(InferenceEngine engine, int sentences, int pads)
    {
        string text = await RefusedText(engine, sentences, pads);
        System.Text.RegularExpressions.Match m = System.Text.RegularExpressions.Regex.Match(text, @"(?:a read of |: )(\d+) tokens");
        Assert.True(m.Success, $"the refusal does not name a count: {text}");
        return long.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
    }

    private async Task<string> RefusedText(InferenceEngine engine, int sentences, int pads)
    {
        try
        {
            string response = await engine.Decisions.DecideAsync(Spec(), Request(sentences, pads));
            throw new Xunit.Sdk.XunitException($"{sentences} sentences + {pads} padding words were answered (usage {UsageOf(response)}), not refused");
        }
        catch (Exception ex) when (ex is NotSupportedException or ArgumentException)
        {
            return ex.Message;
        }
    }

    private static string Request(int sentences, int pads)
    {
        StringBuilder state = new();
        for (int i = 0; i < sentences; i++)
        {
            state.Append(Sentence);
        }
        for (int i = 0; i < pads; i++)
        {
            state.Append(PadWord);
        }
        return "{\"state\":" + JsonSerializer.Serialize(state.ToString()) + ",\"questions\":" + Question + "}";
    }

    private static long UsageOf(string response)
    {
        using JsonDocument doc = JsonDocument.Parse(response);
        return doc.RootElement.GetProperty("usage").GetProperty("input_tokens").GetInt64();
    }

    private static string Compact(string response)
    {
        using JsonDocument doc = JsonDocument.Parse(response);
        return doc.RootElement.TryGetProperty("answers", out JsonElement answers) ? answers.GetRawText() : response;
    }
}
