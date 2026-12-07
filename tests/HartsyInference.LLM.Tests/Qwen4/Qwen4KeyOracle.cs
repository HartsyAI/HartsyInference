using System.Text.RegularExpressions;
using HartsyInference.LLM.Qwen4;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Test-only oracle for a checkpoint's key list. It is not used by the loader: the loader reads every <c>model.language_model.</c> and
/// <c>lm_head</c> key, and this oracle states independently which keys a checkpoint must carry (the trunk's keys, their quantized companions,
/// per-expert routed tensors) and which are known skips (vision tower, MTP drafter, further PLE shards).</summary>
internal static class Qwen4KeyOracle
{
    internal sealed record Classification(IReadOnlyList<string> Needed, IReadOnlyList<(string Key, string Reason)> Skipped, IReadOnlyList<string> Unclassified);

    private static readonly Regex PerExpert = new(
        @"^model\.language_model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight(_scale_inv|_scale|_scale_2)?$",
        RegexOptions.CultureInvariant);

    private static readonly string[] CompanionSuffixes = ["_scale_inv", "_scale", "_scale_2"];

    /// <summary>Classifies <paramref name="present"/> for <paramref name="cfg"/>.</summary>
    internal static Classification Classify(Qwen4Config cfg, IEnumerable<string> present)
    {
        HashSet<string> required = Qwen4ReferenceModel.RequiredTensorKeys(cfg).ToHashSet(StringComparer.Ordinal);
        string[] tablePrefixes = cfg.PleLayers.Select(l => $"model.language_model.layers.{l}.ple.ple_embedding.ngram_embedding.shard_").ToArray();
        List<string> needed = [], unclassified = [];
        List<(string Key, string Reason)> skipped = [];
        foreach (string k in present.OrderBy(k => k, StringComparer.Ordinal))
        {
            if (required.Contains(k) || IsCompanionOf(k, required) || PerExpert.IsMatch(k))
                needed.Add(k);
            else if (k.StartsWith("model.visual.", StringComparison.Ordinal))
                skipped.Add((k, "vision tower: not built in the Qwen4 reference"));
            else if (k.StartsWith("mtp.", StringComparison.Ordinal))
                skipped.Add((k, "MTP drafter: skipped by name (speculative decoding is not built)"));
            else if (tablePrefixes.Any(p => k.StartsWith(p, StringComparison.Ordinal)))
                skipped.Add((k, "further n-gram table shard: read by row through the layer's table"));
            else
                unclassified.Add(k);
        }
        return new Classification(needed, skipped, unclassified);
    }

    private static bool IsCompanionOf(string key, HashSet<string> required)
    {
        foreach (string suffix in CompanionSuffixes)
        {
            if (key.EndsWith(suffix, StringComparison.Ordinal) && required.Contains(key[..^suffix.Length])) return true;
        }
        return false;
    }
}
