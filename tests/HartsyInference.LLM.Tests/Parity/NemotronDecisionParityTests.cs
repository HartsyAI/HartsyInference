using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Nemotron 3.5 Decision 8B NVFP4 read end to end on the CPU backend against tests/python-reference/nemotron_decision_reference.py, which decodes the same
/// file in torch (F32, CPU) and follows <c>decision_utils.prepare_decisions</c> and <c>Question.answer</c> of the release. The reference is a transcription of
/// the pinned upstream code (transformers 5.23's classes are not installable here), not upstream's own run. Needs the release's model.safetensors next to its
/// config.json, decision.json and tokenizer.json: set NEMOTRON_DECISION_MODEL to the weights file.</summary>
public sealed class NemotronDecisionParityTests
{
    private const string EnvVar = "NEMOTRON_DECISION_MODEL";

    // Measured on the CPU run of 2026-12-15 (see the Nemotron entry of docs/Checklists/PARITY_VERIFICATION.md): probabilities 2.0e-6, logits 7.5e-4; the bounds sit just above.
    private const double ProbabilityTolerance = 1e-5;
    private const double LogitTolerance = 2e-3;

    private readonly ITestOutputHelper _output;

    public NemotronDecisionParityTests(ITestOutputHelper output) => _output = output;

    [RealWeightsFact(EnvVar)]
    [Trait("Category", "Integration")]
    public void Decide_MatchesTheReferenceAnswersOnTheSavedRequests()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(EnvVar)!)!;
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "nemotron_decision_reference.json")));
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(directory, new CheckpointOpenOptions());
        CpuBackend backend = new();
        double worst = 0;
        foreach (JsonElement c in reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            Stopwatch clock = Stopwatch.StartNew();
            string response = pipeline.Decide(backend, c.GetProperty("request").GetRawText());
            using JsonDocument answered = JsonDocument.Parse(response);
            double diff = MaxDifference(c.GetProperty("answers"), answered.RootElement.GetProperty("answers"), name);
            worst = Math.Max(worst, diff);
            _output.WriteLine($"{name}: {clock.Elapsed.TotalSeconds:F1} s, max |dp| {diff:E2}");
            Assert.Equal(c.GetProperty("usage").GetProperty("input_tokens").GetInt64(), answered.RootElement.GetProperty("usage").GetProperty("input_tokens").GetInt64());
            Assert.Equal(0, answered.RootElement.GetProperty("usage").GetProperty("output_tokens").GetInt64());
        }
        _output.WriteLine($"worst |dp| {worst:E2}");
        Assert.True(worst <= ProbabilityTolerance, $"worst probability difference {worst:E3}");
    }

    [RealWeightsFact(EnvVar)]
    [Trait("Category", "Integration")]
    public void Score_MatchesTheReferenceLabelLogitsOnTheSavedIds()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(EnvVar)!)!;
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "nemotron_decision_reference.json")));
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(directory, new CheckpointOpenOptions());
        CpuBackend backend = new();
        double worst = 0;
        foreach (JsonElement c in reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            NemotronDecisionQuestion[] questions = NemotronDecisionRequest.Parse(c.GetProperty("request"), pipeline.Config, out _);
            JsonElement[] saved = [.. c.GetProperty("questions").EnumerateArray()];
            for (int i = 0; i < questions.Length; i++)
            {
                int[] ids = [.. saved[i].GetProperty("ids").EnumerateArray().Select(e => e.GetInt32())];
                float[] expected = [.. saved[i].GetProperty("logits").EnumerateArray().Select(e => e.GetSingle())];
                float[] logits = pipeline.Score(backend, ids, questions[i]);
                Assert.Equal(expected.Length, logits.Length);
                double diff = expected.Zip(logits, (a, b) => Math.Abs(a - b)).Max();
                worst = Math.Max(worst, diff);
                _output.WriteLine($"{c.GetProperty("name").GetString()} / {questions[i].Name}: max |dlogit| {diff:E2}");
            }
        }
        Assert.True(worst <= LogitTolerance, $"worst logit difference {worst:E3}");
    }

    /// <summary>Largest numeric difference between two answer trees; strings, booleans and shapes must be identical.</summary>
    private static double MaxDifference(JsonElement expected, JsonElement actual, string path)
    {
        Assert.True(expected.ValueKind == actual.ValueKind, $"{path}: {expected.ValueKind} vs {actual.ValueKind}");
        switch (expected.ValueKind)
        {
            case JsonValueKind.Object:
                Assert.True(expected.EnumerateObject().Select(p => p.Name).Order().SequenceEqual(actual.EnumerateObject().Select(p => p.Name).Order()), $"{path}: keys differ");
                return expected.EnumerateObject().Select(p => MaxDifference(p.Value, actual.GetProperty(p.Name), path + "." + p.Name)).DefaultIfEmpty(0).Max();
            case JsonValueKind.Array:
                Assert.Equal(expected.GetArrayLength(), actual.GetArrayLength());
                return expected.EnumerateArray().Zip(actual.EnumerateArray(), (a, b) => MaxDifference(a, b, path + "[]")).DefaultIfEmpty(0).Max();
            case JsonValueKind.Number:
                return Math.Abs(expected.GetDouble() - actual.GetDouble());
            case JsonValueKind.String:
                Assert.Equal(expected.GetString(), actual.GetString());
                return 0;
            default:
                Assert.Equal(expected.GetRawText(), actual.GetRawText());
                return 0;
        }
    }
}
