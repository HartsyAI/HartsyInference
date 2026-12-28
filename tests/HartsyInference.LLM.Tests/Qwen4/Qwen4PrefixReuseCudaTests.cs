using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Marks and roll-backs on CUDA with the n-gram layer's one-token steps on the device, where its history sits in a device ring that
/// runs ahead of the host table: a mark taken after such a step and a roll-back past more of them give the bits of a fresh state that ran
/// the same passes, through the multi-row pass after the roll-back and the device step after that.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Qwen4PrefixReuseCudaTests
{
    [CudaFact]
    public void Cuda_ContextStorage_CreditsBindingsOnlyForAReusableConversation()
    {
        string dir = Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple", "model");
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "config.json")));
        using IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());
        using Qwen4SsmModel model = Qwen4SsmModel.ForTrunkForTest(Qwen4Model.Load(dir,
            HartsyInference.LLM.Transformer.LlmPlacement.Single(backend, cfg.NumLayers), new Qwen4LoadOptions { ReservedContextTokens = 511 }));
        int[] prompt = [.. Enumerable.Repeat(3, 32)], next = [.. prompt, 4];
        (long required, long cold) = model.ContextStorageBytes(0, cfg.NumLayers, prompt, "chat");
        Assert.Equal(0, cold);
        Assert.Equal(0, model.ReusePrefix(prompt, 8, "chat"));
        model.ForwardLastLogits(backend, prompt);
        (long warmRequired, long warm) = model.ContextStorageBytes(0, cfg.NumLayers, next, "chat");
        Assert.Equal(required, warmRequired);
        Assert.InRange(warm, 1L, required - 1);
        Assert.Equal(0, model.ContextStorageBytes(0, cfg.NumLayers, next, "other").AllocatedBytes);
        Assert.Equal(prompt.Length, model.ReusePrefix(next, 8, "chat"));
    }

    [CudaFact]
    public void Cuda_AMarkAndRollBackAcrossDeviceNgramSteps_EqualAFreshRun()
    {
        string dir = Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple");
        int[] fixture = Qwen4EngineParityTests.ReadIds(dir);
        int[] Ids(int count, int seed) => [.. Enumerable.Range(0, count).Select(i => fixture[(i * 7 + seed) % fixture.Length])];
        using IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), backend);
        int[] prompt = Ids(12, 0), generated = Ids(6, 3), next = Ids(9, 5);
        int after = Ids(1, 11)[0];

        using Qwen4DecodeState reused = model.NewState();
        model.Advance(reused, prompt, null);
        long before = model.DeviceNgramSteps;
        model.Advance(reused, [generated[0]], null);
        Assert.True(model.DeviceNgramSteps > before, "the step did not run the n-gram layer on the device; the case is not exercised");
        using Qwen4Model.StateMark mark = model.Mark(reused);
        foreach (int id in generated[1..]) model.Advance(reused, [id], null);
        Assert.True(model.TryRollBack(reused, mark));
        Assert.Equal(prompt.Length + 1, reused.Length);
        float[] gotRows = model.Advance(reused, next, null);
        float[] gotStep = model.Advance(reused, [after], null);

        using Qwen4DecodeState fresh = model.NewState();
        model.Advance(fresh, prompt, null);
        model.Advance(fresh, [generated[0]], null);
        float[] wantRows = model.Advance(fresh, next, null);
        float[] wantStep = model.Advance(fresh, [after], null);
        Assert.Equal(wantRows, gotRows);
        Assert.Equal(wantStep, gotStep);
    }
}
