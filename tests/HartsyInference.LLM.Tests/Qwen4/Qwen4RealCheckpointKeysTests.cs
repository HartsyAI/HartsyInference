using System.Text.Json;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Every tensor key of a real Qwen4 checkpoint is either needed by the reference (or a quantized companion of one) or is a known skip
/// (vision tower, MTP drafter, further PLE shards). Reads only config.json and the index; no tensor is loaded. Runs when QWEN4_CHECKPOINT_DIR
/// names a checkpoint folder; the category filter keeps it out of the CPU lane. The classification rules themselves run on every lane in
/// <see cref="Qwen4KeyClassificationTests"/>.</summary>
[Trait("Category", "Integration")]
public sealed class Qwen4RealCheckpointKeysTests
{
    [Fact]
    public void EveryKeyIsNeededOrKnownSkip()
    {
        string? dir = Environment.GetEnvironmentVariable("QWEN4_CHECKPOINT_DIR");
        if (string.IsNullOrEmpty(dir))
        {
            // Without the checkpoint the test is skipped; with HARTSY_REQUIRE_REAL_WEIGHTS=1 a missing checkpoint is a failure.
            if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1")
                Assert.Fail("QWEN4_CHECKPOINT_DIR is not set, and real weights are required.");
            return;
        }

        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "config.json")));
        using JsonDocument index = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "model.safetensors.index.json")));
        List<string> present = index.RootElement.GetProperty("weight_map").EnumerateObject().Select(p => p.Name).ToList();

        Qwen4ReferenceModel.KeyClassification c = Qwen4ReferenceModel.ClassifyKeys(cfg, present);
        HashSet<string> needed = c.Needed.ToHashSet(StringComparer.Ordinal);
        List<string> missing = Qwen4ReferenceModel.RequiredTensorKeys(cfg).Where(k => !needed.Contains(k)).ToList();
        Assert.True(missing.Count == 0, $"{missing.Count} required tensors are absent, first: {(missing.Count > 0 ? missing[0] : "")}");
        Assert.True(c.Unclassified.Count == 0, $"{c.Unclassified.Count} keys are neither needed nor a known skip, first: {(c.Unclassified.Count > 0 ? c.Unclassified[0] : "")}");
    }
}
