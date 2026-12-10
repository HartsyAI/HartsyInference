using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Qwen4;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The Qwen4 Text path's pieces that run on the CPU lane: the split between the trunk and <c>lm_head</c>, and the refusals that
/// keep a checkpoint the host reference cannot run from being loaded.</summary>
public sealed class Qwen4TextModelTests
{
    private static readonly string TinyModel = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny", "model");

    [Fact]
    public void HiddenThenProject_EqualsLogits()
    {
        string dir = Path.GetDirectoryName(TinyModel)!;
        int[] ids = ReadIds(dir);
        using IBackend backend = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(TinyModel, backend);
        float[] logits = model.Logits(ids);
        float[] split = model.Project(model.Hidden(ids), ids.Length);
        Assert.Equal(logits.Length, split.Length);
        for (int i = 0; i < logits.Length; i++) Assert.Equal(logits[i], split[i], 6);
    }

    [Fact]
    public void RequireLoadable_RefusesWeightsAboveTheCap()
    {
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => Qwen4TextModel.RequireLoadable(TinyModel, maxWeightBytes: 1));
        Assert.Contains("holds", ex.Message);
        Assert.Contains("F32", ex.Message);
    }

    [SymbolicLinkFact]
    public void RequireLoadable_SizesLinkedShardsByTheirTargets()
    {
        // Each link reports its own length (a path's worth of bytes); the shards behind them are about 1.1 MB, over a 64 KiB cap.
        string folder = Path.Combine(Path.GetTempPath(), "qwen4-linked-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            File.Copy(Path.Combine(TinyModel, "config.json"), Path.Combine(folder, "config.json"));
            foreach (string shard in Directory.EnumerateFiles(TinyModel, "*.safetensors"))
                File.CreateSymbolicLink(Path.Combine(folder, Path.GetFileName(shard)), shard);

            HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => Qwen4TextModel.RequireLoadable(folder, maxWeightBytes: 64 * 1024));
            Assert.Contains("holds", ex.Message);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public void RequireLoadable_RefusesAMissingTokenizer()
    {
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => Qwen4TextModel.RequireLoadable(TinyModel));
        Assert.Contains("tiktoken.model", ex.Message);
    }

    [Fact]
    [Trait("Category", "Integration")]
    public void RealCheckpoint_IsRefusedByNameBeforeAnyLoad()
    {
        string? dir = Environment.GetEnvironmentVariable("QWEN4_CHECKPOINT_DIR");
        if (string.IsNullOrEmpty(dir)) return;   // Integration lane only; the header-only key check runs its own skip.
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => Qwen4TextModel.RequireLoadable(dir));
        Assert.Contains("holds", ex.Message);
    }

    private static int[] ReadIds(string modelDir)
    {
        using System.Text.Json.JsonDocument doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(modelDir, "meta.json")));
        return doc.RootElement.GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
    }
}
