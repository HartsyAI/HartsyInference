using System.Diagnostics;
using HartsyInference.Core.Exceptions;
using System.Text.Json;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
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

    /// <summary>The attention of the first CUDA device on F32 (the scalar kernel, <c>numerics.sdpaNoF16</c>) and on F16 (the cuDNN unmasked row the model's grant admits), the
    /// three saved requests each, both against the CPU F32 reference: the worst probability difference of each, whether any best option or yes/no decision differs between
    /// them, and what the F16 cast clipped (values past 65504 in Q, K or V, by layer, and the largest magnitude seen). The F16 row must stay within the difference of upstream's own
    /// bfloat16 run from the same reference (3.9e-4, measured 2026-12-16) and change no decision.</summary>
    [CudaRealWeightsFact(EnvVar)]
    [Trait("Category", "GpuIntegration")]
    public void Decide_OnCuda_F16AttentionStaysWithinUpstreamsPrecisionOfTheF32Attention()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(EnvVar)!)!;
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "nemotron_decision_reference.json")));
        Dictionary<string, string> f32Answers = new(), f16Answers = new();
        double worstF32 = 0, worstF16 = 0;
        foreach (bool f16 in new[] { false, true })
        {
            using IDisposable policy = KnobProfile.Create("nemotron-attention-precision").With(EngineKnobs.SdpaNoF16, !f16).Push();
            using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
            using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(directory, CheckpointOpenOptions.ForResidentNvfp4([backend]));
            foreach (JsonElement c in reference.RootElement.GetProperty("cases").EnumerateArray())
            {
                string name = c.GetProperty("name").GetString()!;
                using AttentionEvidenceSession evidence = AttentionEvidence.Begin(400000);
                Stopwatch clock = Stopwatch.StartNew();
                string response = pipeline.Decide(backend, c.GetProperty("request").GetRawText());
                backend.Sync();
                double seconds = clock.Elapsed.TotalSeconds;
                using JsonDocument answered = JsonDocument.Parse(response);
                double diff = MaxDifference(c.GetProperty("answers"), answered.RootElement.GetProperty("answers"), name);
                AttentionEvidenceEvent[] events = evidence.Snapshot();
                string row = events.Where(e => e.Kind == AttentionEvidenceKind.Execution).Select(e => e.Implementation).Distinct().Aggregate("", (a, e) => a + (a.Length > 0 ? ", " : "") + e);
                _output.WriteLine($"{(f16 ? "F16" : "F32")} {name}: {seconds:F1} s, max |dp| {diff:E2} from the CPU reference, rows: {row}");
                foreach (JsonProperty question in c.GetProperty("answers").EnumerateObject())
                    _output.WriteLine($"{(f16 ? "F16" : "F32")} {name}.{question.Name}: |dp| {MaxDifference(question.Value, answered.RootElement.GetProperty("answers").GetProperty(question.Name), question.Name):E2}");
                if (f16)
                {
                    worstF16 = Math.Max(worstF16, diff);
                    f16Answers[name] = response;
                    Assert.Contains("cudnn.bidirectional", row);
                    long clipped = events.Where(e => e.Site?.EndsWith(".saturated", StringComparison.Ordinal) == true).Sum(e => e.Count);
                    long largest = events.Where(e => e.Site?.EndsWith(".absmax", StringComparison.Ordinal) == true).Select(e => e.Count).DefaultIfEmpty(0).Max();
                    _output.WriteLine($"F16 {name}: {clipped} values clipped by the cast, largest |Q|, |K| or |V| {largest}");
                    foreach (IGrouping<int, AttentionEvidenceEvent> layer in events.Where(e => e.Site?.EndsWith(".saturated", StringComparison.Ordinal) == true && e.Count > 0).GroupBy(e => e.Layer))
                        _output.WriteLine($"F16 {name}: layer {layer.Key}: {layer.Sum(e => e.Count)} clipped");
                }
                else
                {
                    worstF32 = Math.Max(worstF32, diff);
                    f32Answers[name] = response;
                    Assert.DoesNotContain("cudnn.bidirectional", row);
                }
            }
        }
        double betweenRows = 0;
        foreach (string name in f32Answers.Keys)
        {
            using JsonDocument a = JsonDocument.Parse(f32Answers[name]);
            using JsonDocument b = JsonDocument.Parse(f16Answers[name]);
            betweenRows = Math.Max(betweenRows, MaxProbabilityDifference(a.RootElement.GetProperty("answers"), b.RootElement.GetProperty("answers"), name));
            AssertSameDecisions(a.RootElement.GetProperty("answers"), b.RootElement.GetProperty("answers"));
        }
        _output.WriteLine($"worst |dp| from the CPU reference: F32 attention {worstF32:E2}, F16 attention {worstF16:E2}; between the two rows {betweenRows:E2}");
        Assert.True(worstF32 <= 1e-4, $"F32 attention: worst probability difference from the CPU reference {worstF32:E3}");
        Assert.True(worstF16 <= UpstreamPrecision, $"F16 attention: worst probability difference from the CPU reference {worstF16:E3}, past upstream's own {UpstreamPrecision:E1}");
    }

    /// <summary>Long reads have no saved reference, so the F32 attention row is the yardstick: the F16 row must give the same decisions and report how far it moves each probability and how many
    /// values the cast clips. NEMOTRON_LONG_REQUESTS is a folder of request files (any length); the test does nothing when it is not set.</summary>
    [CudaRealWeightsFact(EnvVar)]
    [Trait("Category", "GpuIntegration")]
    public void Decide_OnCuda_F16AttentionOnLongReadsKeepsTheDecisionsOfTheF32Attention()
    {
        string? folder = Environment.GetEnvironmentVariable("NEMOTRON_LONG_REQUESTS");
        if (folder is null || !Directory.Exists(folder)) return;
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(EnvVar)!)!;
        // Longest first: the read that most needs the card runs while the pool still holds nothing from shorter ones.
        string[] files = Directory.GetFiles(folder, "*.json").OrderByDescending(static f => new FileInfo(f).Length).ToArray();
        Dictionary<string, string> f32Answers = new();
        foreach (bool f16 in new[] { false, true })
        {
            using IDisposable policy = KnobProfile.Create("nemotron-long-attention").With(EngineKnobs.SdpaNoF16, !f16).Push();
            using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
            using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(directory, CheckpointOpenOptions.ForResidentNvfp4([backend]));
            foreach (string file in files)
            {
                string name = Path.GetFileNameWithoutExtension(file);
                using AttentionEvidenceSession evidence = AttentionEvidence.Begin(400000);
                Stopwatch clock = Stopwatch.StartNew();
                string response;
                try
                {
                    response = pipeline.Decide(backend, File.ReadAllText(file));
                }
                catch (OutOfVramException refusal)
                {
                    // The memory check names the longest read the card's free memory holds; another process may be using the card.
                    _output.WriteLine($"{(f16 ? "F16" : "F32")} {name}: refused before the read: {refusal.Message}");
                    continue;
                }
                backend.Sync();
                double seconds = clock.Elapsed.TotalSeconds;
                AttentionEvidenceEvent[] events = evidence.Snapshot();
                string row = events.Where(e => e.Kind == AttentionEvidenceKind.Execution).Select(e => e.Implementation).Distinct().Aggregate("", (a, e) => a + (a.Length > 0 ? ", " : "") + e);
                if (!f16)
                {
                    f32Answers[name] = response;
                    _output.WriteLine($"F32 {name}: {seconds:F1} s, rows: {row}");
                    continue;
                }
                if (!f32Answers.TryGetValue(name, out string? f32Response)) continue;
                using JsonDocument a = JsonDocument.Parse(f32Response);
                using JsonDocument b = JsonDocument.Parse(response);
                double diff = MaxProbabilityDifference(a.RootElement.GetProperty("answers"), b.RootElement.GetProperty("answers"), name);
                long clipped = events.Where(e => e.Site?.EndsWith(".saturated", StringComparison.Ordinal) == true).Sum(e => e.Count);
                long largest = events.Where(e => e.Site?.EndsWith(".absmax", StringComparison.Ordinal) == true).Select(e => e.Count).DefaultIfEmpty(0).Max();
                _output.WriteLine($"F16 {name}: {seconds:F1} s, rows: {row}; max |dp| from the F32 row {diff:E2}; {clipped} values clipped by the cast, largest |Q|, |K| or |V| {largest}");
                foreach (IGrouping<int, AttentionEvidenceEvent> layer in events.Where(e => e.Site?.EndsWith(".saturated", StringComparison.Ordinal) == true && e.Count > 0).GroupBy(e => e.Layer))
                    _output.WriteLine($"F16 {name}: layer {layer.Key}: {layer.Sum(e => e.Count)} clipped");
                AssertSameDecisions(a.RootElement.GetProperty("answers"), b.RootElement.GetProperty("answers"));
            }
        }
    }

    // Upstream's own bfloat16 run of the BF16 release against this file's CPU F32 reference, measured 2026-12-16: 3.9e-4; the F16 row must not be farther from F32 than that.
    private const double UpstreamPrecision = 4e-4;

    /// <summary>The yes/no value of a <c>noul</c> question is a decision on its side of one half, a <c>choice</c> is its best option.</summary>
    private static void AssertSameDecisions(JsonElement f32, JsonElement f16)
    {
        foreach (JsonProperty question in f32.EnumerateObject())
        {
            JsonElement other = f16.GetProperty(question.Name);
            string type = question.Value.GetProperty("type").GetString()!;
            if (type == "noul") Assert.Equal(question.Value.GetProperty("noul").GetDouble() > 0.5, other.GetProperty("noul").GetDouble() > 0.5);
            else if (type == "choice") Assert.Equal(question.Value.GetProperty("choice").GetString(), other.GetProperty("choice").GetString());
        }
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
