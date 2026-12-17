using System.Text.Json;
using HartsyInference.LLM.Models.Dexter1;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Dexter;

/// <summary>The task and time-marker ids of <see cref="DexterPromptTokenizer"/> over the checkpoint's own <c>tokenizer.json</c>, against the
/// ids upstream's tokenizer produced when <c>tools/parity/dump_dexter_trunk_reference.py</c> ran (transformers 5.6.2, 2026-12-16).
///
/// Environment (skipped unless both are set): DEXTER_REAL_PARITY_DIR (the checkpoint folder), DEXTER_REAL_PARITY_REFERENCE (the file the script
/// wrote).</summary>
public sealed class DexterPromptTokenizerRealTests(ITestOutputHelper output)
{
    [DexterRealParityFact]
    [Trait("Category", "RealWeights")]
    public void TaskMarkersAndVisionIdsEqualUpstreams()
    {
        DexterReferenceFile reference = new(Environment.GetEnvironmentVariable("DEXTER_REAL_PARITY_REFERENCE")!);
        DexterPromptTokenizer tokenizer = DexterPromptTokenizer.Open(Environment.GetEnvironmentVariable("DEXTER_REAL_PARITY_DIR")!);
        Assert.Equal(int.Parse(reference.Meta("vision_start_id")), tokenizer.VisionStartId);
        Assert.Equal(int.Parse(reference.Meta("vision_end_id")), tokenizer.VisionEndId);
        string prompt = reference.Meta("prompt");
        Assert.Equal(reference.Ints("prompt_ids"), tokenizer.Task(prompt));
        Assert.Equal(reference.Ints("prompt_ids"), tokenizer.Task(prompt + "\n"));
        Dictionary<string, int[]> markers = JsonSerializer.Deserialize<Dictionary<string, int[]>>(reference.Meta("marker_ids"))!;
        Assert.NotEmpty(markers);
        foreach ((string text, int[] expected) in markers)
        {
            Assert.Equal(expected, tokenizer.Marker(text));
        }
        output.WriteLine($"task '{prompt}' and {markers.Count} time markers equal upstream's ids; " +
            $"vision ids {tokenizer.VisionStartId}, {tokenizer.VisionEndId}");
    }
}
