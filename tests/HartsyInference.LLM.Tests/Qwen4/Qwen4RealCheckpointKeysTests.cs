using System.Text.Json;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Every tensor key of a real Qwen4 checkpoint is either needed by the reference or is a known skip (vision tower,
/// MTP drafter). Reads only config.json and the index; no tensor is loaded. Runs when QWEN4_CHECKPOINT_DIR names a checkpoint
/// folder; the category filter keeps it out of the CPU lane.</summary>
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
        HashSet<string> present = index.RootElement.GetProperty("weight_map").EnumerateObject().Select(p => p.Name).ToHashSet(StringComparer.Ordinal);

        List<string> missing = Qwen4ReferenceModel.RequiredTensorKeys(cfg).Where(k => !present.Contains(k)).ToList();
        Assert.True(missing.Count == 0, $"{missing.Count} required tensors are absent, first: {(missing.Count > 0 ? missing[0] : "")}");

        HashSet<string> required = Qwen4ReferenceModel.RequiredTensorKeys(cfg).ToHashSet(StringComparer.Ordinal);
        // The n-gram table shards of each PLE layer are read by row; their presence is checked through the required first shard.
        string[] tablePrefixes = cfg.PleLayers.Select(l => $"model.language_model.layers.{l}.ple.ple_embedding.ngram_embedding.shard_").ToArray();
        List<string> unclassified = present
            .Where(k => !required.Contains(k))
            .Where(k => !k.StartsWith("model.visual.", StringComparison.Ordinal))   // vision tower: not built here
            .Where(k => !k.StartsWith("mtp.", StringComparison.Ordinal))             // MTP drafter: skipped by name
            .Where(k => !tablePrefixes.Any(p => k.StartsWith(p, StringComparison.Ordinal)))   // further shards of a PLE table
            .OrderBy(k => k, StringComparer.Ordinal)
            .ToList();
        Assert.True(unclassified.Count == 0, $"{unclassified.Count} keys are neither needed nor a known skip, first: {(unclassified.Count > 0 ? unclassified[0] : "")}");
    }
}
