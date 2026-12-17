using System.Diagnostics;
using System.Text;
using System.Text.Json;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Tests;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Real-checkpoint runs of the decision service on a named device, for a machine that has the weights and the card. Both tests go through <see cref="InferenceEngine.Decisions"/>
/// (the path <c>/v1/systemone</c> takes) and print what they measured; neither asserts a probability, only that a request that must answer does and one that must be refused is refused
/// with its text printed. Environment: <c>HARTSY_DECISION_MODEL</c> names the checkpoint file (Nemotron Decision's <c>model.safetensors</c> next to its <c>config.json</c> and
/// <c>decision.json</c>, or a <c>.gguf</c>), <c>HARTSY_DECISION_DEVICE</c> the backend selector (default <c>cuda:0</c>); <c>HARTSY_DECISION_REQUESTS</c> optionally names a JSON file of requests
/// (a <c>cases</c> array of <c>name</c> and <c>request</c>, or one object with a <c>request</c>), by default the three saved Nemotron requests.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class DecisionServiceDeviceRunTests(ITestOutputHelper output)
{
    private const string ModelVariable = "HARTSY_DECISION_MODEL", DeviceVariable = "HARTSY_DECISION_DEVICE", RequestsVariable = "HARTSY_DECISION_REQUESTS";

    // One sentence, repeated; the padding word is one token in this tokenizer, which the run checks from the usage it gets back.
    private const string Sentence = "The service is down and all users are affected. ";
    private const string PadWord = " the";
    private const string Question = """{"urgent":{"type":"noul","instructions":"Does the ticket need urgent attention?"}}""";

    private static string Device()
    {
        string device = Environment.GetEnvironmentVariable(DeviceVariable) is { Length: > 0 } named ? named : "cuda:0";
        Assert.True(device.StartsWith("cuda", StringComparison.OrdinalIgnoreCase), $"{DeviceVariable} must name a CUDA device such as cuda:0 (it is '{device}')");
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

    /// <summary>A read of 16,383, 16,384 and 16,385 tokens (state and question together, counted from the response's own usage). The first two must answer; the last is the one past the
    /// unscaled positions and must be refused, its exception type and exact text printed. Each read prints its time. The state is one sentence repeated, padded with single-token words
    /// to the exact count; the layout is calibrated on two short reads first.</summary>
    [RealWeightsFact(ModelVariable)]
    public async Task ReadsAtTheLimit_AreAnsweredUpToIt_AndRefusedPastIt()
    {
        string device = Device();
        using InferenceEngine engine = new(device);
        long baseTokens = await TokensOf(engine, 0, 0);
        long perSentence = await TokensOf(engine, 10, 0) - baseTokens;
        long perPad = await TokensOf(engine, 0, 10) - baseTokens;
        output.WriteLine($"device {device}: empty state {baseTokens} tokens, {perSentence / 10.0:F1} per sentence repeat, {perPad / 10.0:F1} per pad word");
        Assert.True(perSentence % 10 == 0 && perPad == 10, "the padding word is not one token here; the exact counts below cannot be built");

        foreach (long target in new long[] { 16383, 16384, 16385 })
        {
            long room = target - baseTokens;
            int sentences = (int)(room / (perSentence / 10));
            int pads = (int)(room - sentences * (perSentence / 10));
            Stopwatch clock = Stopwatch.StartNew();
            try
            {
                string response = await engine.Decisions.DecideAsync(Spec(), Request(sentences, pads));
                long used = UsageOf(response);
                output.WriteLine($"{target} tokens asked ({sentences} sentences + {pads} pad words): answered, usage {used}, {clock.Elapsed.TotalSeconds:F1} s, answers {Compact(response)}");
                Assert.True(target <= 16384, $"a read of {target} tokens should have been refused");
                Assert.Equal(target, used);
            }
            catch (Exception ex) when (target > 16384 && ex is NotSupportedException or ArgumentException)
            {
                output.WriteLine($"{target} tokens asked ({sentences} sentences + {pads} pad words): refused after {clock.Elapsed.TotalSeconds:F1} s with {ex.GetType().Name}: {ex.Message}");
                Assert.Contains(target.ToString(System.Globalization.CultureInfo.InvariantCulture), ex.Message, StringComparison.Ordinal);
            }
        }
    }

    private async Task<long> TokensOf(InferenceEngine engine, int sentences, int pads) =>
        UsageOf(await engine.Decisions.DecideAsync(Spec(), Request(sentences, pads)));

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
