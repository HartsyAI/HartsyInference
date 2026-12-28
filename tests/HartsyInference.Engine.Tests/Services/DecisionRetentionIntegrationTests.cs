using System.Text.Json;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Tests;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

// The native and mapping counters span the process. Run this fixture in isolation.
[CollectionDefinition(nameof(DecisionMemoryCounters), DisableParallelization = true)]
public sealed class DecisionMemoryCounters;

/// <summary>Use a local tiny Clef-2 directory with its Qwen4 shards and clef2_tiny_answers.json.</summary>
[Collection(nameof(DecisionMemoryCounters))]
[Trait("Category", "Integration")]
public sealed class DecisionRetentionIntegrationTests(ITestOutputHelper output)
{
    [RealWeightsFact("HARTSY_CLEF2_TINY_ANSWERS")]
    public async Task ReopenedDecisionsMatchTheCachedPipelineAndReleaseMappingsAfterSuccessAndRefusal()
    {
        string reference = Environment.GetEnvironmentVariable("HARTSY_CLEF2_TINY_ANSWERS")!;
        string path = Path.GetDirectoryName(Path.GetFullPath(reference))!;
        ModelSpec spec = new() { Requested = "tiny", LocalPath = path, Modality = Modality.Decision };
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllText(reference));
        string[] requests = [.. fixture.RootElement.GetProperty("cases").EnumerateArray().Select(c => c.GetProperty("request").GetRawText())];
        Assert.Equal(3, requests.Length);
        string?[] answers = new string?[requests.Length];
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long mapped = MmapHandle.LiveMappedBytes, native = NativeBuffer.LiveBytes;
        foreach (string retention in new[] { "keep", "unload" })
        {
            using (InferenceEngine engine = new("cpu", new EngineOptions { Memory = new() { Retention = retention } }))
            {
                for (int i = 0; i < requests.Length; i++)
                {
                    if (requests[i].Contains("<|im_end|>", StringComparison.Ordinal))
                    {
                        await Assert.ThrowsAsync<ArgumentException>(() => engine.Decisions.DecideAsync(spec, requests[i]));
                    }
                    else
                    {
                        string result = await engine.Decisions.DecideAsync(spec, requests[i]);
                        if (retention == "keep") answers[i] = result;
                        else Assert.Equal(answers[i], result);
                    }
                    output.WriteLine($"{retention} after case {i}: mapped {MmapHandle.LiveMappedBytes - mapped}, native {NativeBuffer.LiveBytes - native}");
                    if (retention == "keep") Assert.True(MmapHandle.LiveMappedBytes > mapped);
                    else
                    {
                        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
                        Assert.Equal(native, NativeBuffer.LiveBytes);
                    }
                }
            }
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
            Assert.Equal(native, NativeBuffer.LiveBytes);
        }
        Assert.Equal(2, answers.Count(a => !string.IsNullOrEmpty(a)));
    }
}
