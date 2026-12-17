using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Cuda;
using HartsyInference.LLM.Decision;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Nemotron 3.5 Decision 8B NVFP4 read end to end on the CPU backend against tests/python-reference/nemotron_decision_reference.py, which decodes the same
/// file in torch (F32, CPU) and follows <c>decision_utils.prepare_decisions</c> and <c>Question.answer</c> of the release. The reference is a transcription of
/// the pinned upstream code. Upstream's own <c>NemotronForDecision</c> run (tests/python-reference/nemotron_decision_upstream.py, transformers 5.25.1, bfloat16, on the
/// BF16 release, saved in nemotron_upstream_answers.json) is compared too, as a measured difference: it is another file and another compute path. Needs the release's
/// model.safetensors next to its config.json, decision.json and tokenizer.json: set NEMOTRON_DECISION_MODEL to the weights file.</summary>
[Collection(NemotronRealWeightsCollection.Name)]
public sealed class NemotronDecisionParityTests
{
    private const string EnvVar = "NEMOTRON_DECISION_MODEL";

    // Measured on the CPU run of 2026-12-15 (see the Nemotron entry of docs/Checklists/PARITY_VERIFICATION.md): probabilities 2.0e-6, logits 7.5e-4; the bounds sit just above.
    private const double ProbabilityTolerance = 1e-5;
    private const double LogitTolerance = 2e-3;

    // Measured 2026-12-16: the NVFP4 file against upstream's own run on the BF16 file, worst 3.9e-4 (CPU, F32 compute); the bound sits above it.
    private const double UpstreamTolerance = 1e-3;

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
        double worst = 0, worstUpstream = 0;
        foreach (JsonElement c in reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            Stopwatch clock = Stopwatch.StartNew();
            string response = pipeline.Decide(backend, c.GetProperty("request").GetRawText());
            using JsonDocument answered = JsonDocument.Parse(response);
            double diff = MaxDifference(c.GetProperty("answers"), answered.RootElement.GetProperty("answers"), name);
            worst = Math.Max(worst, diff);
            _output.WriteLine($"{name}: {clock.Elapsed.TotalSeconds:F1} s, max |dp| {diff:E2}");
            using JsonDocument upstream = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "nemotron_upstream_answers.json")));
            double fromUpstream = MaxProbabilityDifference(upstream.RootElement.GetProperty(name).GetProperty("answers"), answered.RootElement.GetProperty("answers"), name);
            worstUpstream = Math.Max(worstUpstream, fromUpstream);
            _output.WriteLine($"{name}: against upstream's own run on the BF16 release, max |dp| {fromUpstream:E2}");
            Assert.Equal(c.GetProperty("usage").GetProperty("input_tokens").GetInt64(), answered.RootElement.GetProperty("usage").GetProperty("input_tokens").GetInt64());
            Assert.Equal(0, answered.RootElement.GetProperty("usage").GetProperty("output_tokens").GetInt64());
        }
        _output.WriteLine($"worst |dp| {worst:E2}");
        Assert.True(worst <= ProbabilityTolerance, $"worst probability difference {worst:E3}");
        Assert.True(worstUpstream <= UpstreamTolerance, $"worst probability difference from upstream's own run {worstUpstream:E3}");
    }

    /// <summary>The same three requests on the first CUDA device, the NVFP4 groups kept packed as <c>DecisionService</c> opens them (<see cref="CheckpointOpenOptions.ForResidentNvfp4"/>),
    /// against the CPU-run reference and upstream's own answers. Measured on an RTX 3060 (SM 8.6) 2026-12-16: 2.4e-5 from the reference.</summary>
    [CudaRealWeightsFact(EnvVar)]
    [Trait("Category", "GpuIntegration")]
    public void Decide_OnCuda_MatchesTheReferenceAnswersOnTheSavedRequests()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(EnvVar)!)!;
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "nemotron_decision_reference.json")));
        using JsonDocument upstream = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "nemotron_upstream_answers.json")));
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(directory, CheckpointOpenOptions.ForResidentNvfp4([backend]));
        double worst = 0, worstUpstream = 0;
        foreach (JsonElement c in reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            Stopwatch clock = Stopwatch.StartNew();
            string response = pipeline.Decide(backend, c.GetProperty("request").GetRawText());
            using JsonDocument answered = JsonDocument.Parse(response);
            double diff = MaxDifference(c.GetProperty("answers"), answered.RootElement.GetProperty("answers"), name);
            double fromUpstream = MaxProbabilityDifference(upstream.RootElement.GetProperty(name).GetProperty("answers"), answered.RootElement.GetProperty("answers"), name);
            worst = Math.Max(worst, diff);
            worstUpstream = Math.Max(worstUpstream, fromUpstream);
            _output.WriteLine($"{name}: {clock.Elapsed.TotalSeconds:F1} s, max |dp| {diff:E2} from the reference, {fromUpstream:E2} from upstream's own run");
        }
        Assert.True(worst <= 1e-4, $"worst probability difference from the CPU reference {worst:E3}");
        Assert.True(worstUpstream <= UpstreamTolerance, $"worst probability difference from upstream's own run {worstUpstream:E3}");
    }

    /// <summary>Largest difference between the probabilities of two answer trees (keys of <c>probabilities</c>, and <c>noul</c> as the pair of its value and one minus it); the best
    /// option (<c>choice</c>) must be the same.</summary>
    private static double MaxProbabilityDifference(JsonElement upstream, JsonElement actual, string path)
    {
        double worst = 0;
        foreach (JsonProperty question in upstream.EnumerateObject())
        {
            JsonElement ours = actual.GetProperty(question.Name);
            string type = question.Value.GetProperty("type").GetString()!;
            if (type == "noul")
            {
                worst = Math.Max(worst, Math.Abs(question.Value.GetProperty("noul").GetDouble() - ours.GetProperty("noul").GetDouble()));
                continue;
            }
            if (type == "choice") Assert.Equal(question.Value.GetProperty("choice").GetString(), ours.GetProperty("choice").GetString());
            foreach (JsonProperty p in question.Value.GetProperty("probabilities").EnumerateObject())
                worst = Math.Max(worst, Math.Abs(p.Value.GetDouble() - ours.GetProperty("probabilities").GetProperty(p.Name).GetDouble()));
        }
        return worst;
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
            SystemOneQuestion[] questions = SystemOneRequest.Parse(c.GetProperty("request"), pipeline.Config.SystemOneLimits, out _);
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
