using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The <c>qwen4exp</c> GGUF behind the shared SSM interface: the next-token logits after a split prompt must equal those of the whole
/// prompt, and a reset must start a new sequence.</summary>
public sealed class Qwen4SsmModelTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Fact]
    public void ForwardLastLogits_SplitPrompt_MatchesTheWholePromptLogits()
    {
        string dir = Path.Combine(Root, "tiny");
        int[] ids = Qwen4EngineParityTests.ReadIds(dir);
        float[] expected = Qwen4EngineParityTests.ReadExpected(dir, "logits");
        using IBackend backend = new CpuBackend();
        using Qwen4SsmModel model = Load(backend, dir);

        int cut = ids.Length / 2;
        model.ForwardLastLogits(backend, ids[..cut]);
        float[] split = model.ForwardLastLogits(backend, ids[cut..]);

        Qwen4EngineParityTests.AssertClose("split prompt logits", LastRow(model.VocabSize, expected, ids.Length), split);
    }

    [Fact]
    public void ForwardLastLogits_EqualsTheLastRowOfTheFullProjection()
    {
        string dir = Path.Combine(Root, "tiny");
        string gguf = Path.Combine(Root, "tiny_gguf", "tiny_qwen4exp_f32.gguf");
        int[] ids = Qwen4EngineParityTests.ReadIds(dir);
        int vocab = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "model", "config.json"))).VocabSize;
        using IBackend backend = new CpuBackend();
        using Qwen4SsmModel ssm = Load(backend, dir);
        using Qwen4Model trunk = LoadTrunk(backend, gguf, vocab);

        float[] logits = ssm.ForwardLastLogits(backend, ids);
        float[] hidden = trunk.Hidden(ids);
        float[] projected = trunk.Project(hidden, ids.Length);
        float[] lastRow = projected.AsSpan((ids.Length - 1) * vocab, vocab).ToArray();

        Assert.Equal(lastRow, logits);
    }

    [Fact]
    public void Load_ACrossCpuStages_MatchesTheSingleBackendLoad()
    {
        string dir = Path.Combine(Root, "tiny");
        string gguf = Path.Combine(Root, "tiny_gguf", "tiny_qwen4exp_f32.gguf");
        int[] ids = Qwen4EngineParityTests.ReadIds(dir);
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "model", "config.json")));
        int split = cfg.NumLayers / 2;
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        using Qwen4SsmModel single = Qwen4SsmModel.Load(gguf, first, cfg.VocabSize);
        using Qwen4SsmModel sharded = Qwen4SsmModel.Load(gguf,
            new LlmPlacement([new LlmStage(first, 0, split), new LlmStage(second, split, cfg.NumLayers)]),
            new Qwen4LoadOptions { ResidentWeights = true }, cfg.VocabSize);

        Qwen4EngineParityTests.AssertClose("split GGUF logits", single.ForwardLastLogits(first, ids), sharded.ForwardLastLogits(second, ids));
    }

    [Fact]
    public void Load_ACrossCpuStages_RefusesASplitWithoutResidentWeights()
    {
        string gguf = Path.Combine(Root, "tiny_gguf", "tiny_qwen4exp_f32.gguf");
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(Root, "tiny", "model", "config.json")));
        int split = cfg.NumLayers / 2;
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => Qwen4SsmModel.Load(gguf,
            new LlmPlacement([new LlmStage(first, 0, split), new LlmStage(second, split, cfg.NumLayers)]), new Qwen4LoadOptions(), cfg.VocabSize));
        Assert.Contains("needs ResidentWeights", ex.Message);
    }

    [Fact]
    public void ResetState_StartsANewSequence()
    {
        string dir = Path.Combine(Root, "tiny");
        int[] ids = Qwen4EngineParityTests.ReadIds(dir);
        float[] expected = Qwen4EngineParityTests.ReadExpected(dir, "logits");
        using IBackend backend = new CpuBackend();
        using Qwen4SsmModel model = Load(backend, dir);

        model.ForwardLastLogits(backend, ids);
        model.ResetState();
        float[] again = model.ForwardLastLogits(backend, ids);

        Qwen4EngineParityTests.AssertClose("logits after reset", LastRow(model.VocabSize, expected, ids.Length), again);
    }

    private static Qwen4SsmModel Load(IBackend backend, string fixtureDir)
    {
        int vocab = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(fixtureDir, "model", "config.json"))).VocabSize;
        return Qwen4SsmModel.Load(Path.Combine(Root, "tiny_gguf", "tiny_qwen4exp_f32.gguf"), backend, vocab);
    }

    private static Qwen4Model LoadTrunk(IBackend backend, string gguf, int vocab)
    {
        using GgufModelLoader.LoadedGgufModel probe = GgufModelLoader.Load(gguf);
        Qwen4Config cfg = Qwen4GgufConfig.Read(probe.Metadata, vocab, Qwen4GgufWeights.PleTableWidth(probe.Weights));
        return Qwen4Model.FromWeights(backend, Qwen4GgufWeights.Load(gguf, cfg));
    }

    private static float[] LastRow(int vocab, float[] logits, int rows) => logits.AsSpan((rows - 1) * vocab, vocab).ToArray();
}
