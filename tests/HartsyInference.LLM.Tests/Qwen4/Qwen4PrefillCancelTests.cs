using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A cancel during a long prefill (<see cref="Qwen4SsmModel.ForwardLastLogits(IBackend, IReadOnlyList{int}, CancellationToken)"/>)
/// stops at the next pass boundary instead of running every pass, and the request after it answers like one on a fresh model.</summary>
public sealed class Qwen4PrefillCancelTests
{
    private const int PassRows = 8, Prompt = 32;

    [Fact]
    public void Cpu_ACancelDuringPass2Of4_StopsThere_AndTheNextRequestAnswersLikeAFreshModel()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel model = Load(cpu);
        using Qwen4SsmModel fresh = Load(cpu);
        int[] prompt = Ids(model.VocabSize);
        using CancellationTokenSource cts = new();
        List<int> started = [];
        model.Trunk.PassHookForTest = (pass, _) =>
        {
            started.Add(pass);
            if (pass == 1) cts.Cancel();
        };
        model.ResetState();
        Assert.ThrowsAny<OperationCanceledException>(() => model.ForwardLastLogits(cpu, prompt, cts.Token));
        Assert.Equal(new[] { 0, 1 }, started);
        model.Trunk.PassHookForTest = null;

        model.ResetState();
        fresh.ResetState();
        Assert.Equal(fresh.ForwardLastLogits(cpu, prompt), model.ForwardLastLogits(cpu, prompt));
    }

    /// <summary>A cancel already set before the prefill runs no pass and keeps the conversation the model holds.</summary>
    [Fact]
    public void Cpu_ACancelBeforeThePrefill_RunsNothing_AndKeepsTheConversation()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel model = Load(cpu);
        int[] prompt = Ids(model.VocabSize);
        Assert.Equal(0, model.ReusePrefix(prompt[..20], 8, "conversation"));
        model.ForwardLastLogits(cpu, prompt[..20]);
        int passes = 0;
        model.Trunk.PassHookForTest = (_, _) => passes++;
        Assert.Throws<OperationCanceledException>(() => model.ForwardLastLogits(cpu, prompt[20..], new CancellationToken(true)));
        model.Trunk.PassHookForTest = null;
        Assert.Equal(0, passes);
        Assert.Equal(20, model.ReusePrefix(prompt, 8, "conversation"));
    }

    private static Qwen4SsmModel Load(IBackend backend)
    {
        int vocab = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple", "model", "config.json"))).VocabSize;
        Qwen4SsmModel model = Qwen4SsmModel.Load(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_gguf", "tiny_ple_qwen4exp_f32.gguf"), backend,
            new Qwen4LoadOptions(), vocab);
        model.Trunk.MaxPassRows = PassRows;
        return model;
    }

    private static int[] Ids(int vocab)
    {
        Random random = new(12);
        return [.. Enumerable.Range(0, Prompt).Select(_ => random.Next(3, vocab))];
    }
}
