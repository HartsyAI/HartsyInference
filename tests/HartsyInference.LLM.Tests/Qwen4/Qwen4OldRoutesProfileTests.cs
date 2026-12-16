using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A Qwen4 model built under the <c>old-routes</c> profile takes the host selection and the host n-gram layer for a step, and its
/// prefill rows on the CPU equal those of a model that turns the same routes off one by one.</summary>
[Collection(Moe.MoeKnobCollection.Name)]
public sealed class Qwen4OldRoutesProfileTests
{
    [Fact]
    public void Cpu_AModelBuiltUnderTheProfile_TakesTheOldRoutes()
    {
        using IBackend cpu = new CpuBackend();
        string root = Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple");
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(root));
        float[] profiled;
        using (KnobProfiles.OldRoutes.Push())
        {
            using Qwen4Model model = Qwen4Model.Load(Path.Combine(root, "model"), cpu, cfg => cfg);
            Assert.True(model.HostSelection);
            Assert.False(model.DeviceNgram);
            profiled = Run(model, ids);
        }
        float[] byHand;
        try
        {
            KnobStore.Set(EngineKnobs.Qwen4DeviceNgramRows, false);
            using Qwen4Model model = Qwen4Model.Load(Path.Combine(root, "model"), cpu, cfg => cfg);
            model.HostSelection = true;
            model.DeviceNgram = false;
            byHand = Run(model, ids);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.Qwen4DeviceNgramRows);
        }
        Assert.Equal(byHand, profiled);
    }

    private static float[] Run(Qwen4Model model, int[] ids)
    {
        using Qwen4DecodeState st = model.NewState();
        List<float> rows = [.. model.Advance(st, ids[..^2], null)];
        rows.AddRange(model.Advance(st, [ids[^2]], null));
        return [.. rows];
    }
}
