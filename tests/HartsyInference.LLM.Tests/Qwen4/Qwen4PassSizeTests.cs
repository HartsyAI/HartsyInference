using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The rows of a many-pass prefill do not depend on the pass size: on the CPU every op is per row or causal over the carried state,
/// so passes of 5, 8 or all rows give the same hidden rows to the bit. That is what lets the device route cut its pass size to free memory
/// and retry an out-of-memory pass as two halves; both are checked here, the retry with an out-of-memory failure injected mid-pass.</summary>
public sealed class Qwen4PassSizeTests
{
    private const long MiB = 1L << 20;

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void Cpu_PassSizes_GiveTheSameRows(string fixture)
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, fixture);
        int[] ids = Ids(model, 70);
        float[] whole = Run(model, ids, int.MaxValue);
        Assert.Equal(whole, Run(model, ids, 8));
        Assert.Equal(whole, Run(model, ids, 5));
    }

    /// <summary>A pass that runs out of device memory in its third layer (the first two already advanced) goes back to the state before it
    /// and runs again as two halves: the rows, and a decode step after them, are those of the pass that did not fail.</summary>
    [Theory]
    [InlineData("tiny_ple", 64, int.MaxValue)]   // the whole call is one pass
    [InlineData("tiny_sparse", 96, 48)]          // the second of two passes fails
    public void Cpu_AnOutOfMemoryPass_RunsAgainAsTwoHalves_WithTheSameRows(string fixture, int length, int passRows)
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, fixture);
        model.MaxPassRows = passRows;
        int[] ids = Ids(model, length + 1);
        (float[] want, float[] wantStep) = Prefill(model, ids);

        int full = Math.Min(length, passRows), seen = 0;
        model.LayerHookForTest = (layer, rows) =>
        {
            if (layer == 2 && rows == full && ++seen == (passRows < length ? 2 : 1)) throw new OutOfVramException(1L << 30, 0, 0);
        };
        (float[] got, float[] gotStep) = Prefill(model, ids);
        model.LayerHookForTest = null;
        Assert.Equal(1, model.RetriedPasses);
        Assert.Equal(want, got);
        Assert.Equal(wantStep, gotStep);
    }

    /// <summary>A pass too short to retry (under <see cref="Qwen4Model.MinRetryRows"/> rows) fails as before, with the state faulted.</summary>
    [Fact]
    public void Cpu_AnOutOfMemoryShortPass_Fails_AndFaultsTheState()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, "tiny_ple");
        int[] ids = Ids(model, Qwen4Model.MinRetryRows - 1);
        model.LayerHookForTest = (layer, _) =>
        {
            if (layer == 2) throw new OutOfVramException(1L << 30, 0, 0);
        };
        using Qwen4DecodeState st = model.NewState();
        Assert.Throws<OutOfVramException>(() => model.Advance(st, ids, null));
        Assert.True(st.Faulted);
        Assert.Equal(0, model.RetriedPasses);
    }

    [Theory]
    [InlineData(0L, 2048)]                              // a device that reports nothing: the full pass
    [InlineData(1600L * MiB, 2048)]                     // room for 2,048 rows of 512 KiB and the headroom
    [InlineData(1000L * MiB, 1280)]                     // (1000 - 256) MiB / 512 KiB = 1,488 rows, cut to whole 256s
    [InlineData(300L * MiB, 256)]                       // under one block of 256 fits: still one block, the retry is the fallback
    public void PassRowsThatFit_TakesTheFullPassWhenItFits_ElseWholeBlocks(long available, int rows) =>
        Assert.Equal(rows, Qwen4Model.PassRowsThatFit(available, 512L << 10, Qwen4Model.DevicePassRows));

    private static Qwen4Model Load(IBackend backend, string fixture)
    {
        Qwen4Model model = Qwen4Model.Load(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, fixture, "model"), backend, cfg => cfg);
        model.HostSelection = false;
        return model;
    }

    private static int[] Ids(Qwen4Model model, int length)
    {
        Random random = new(17);
        return [.. Enumerable.Range(0, length).Select(_ => random.Next(3, model.Config.VocabSize))];
    }

    private static float[] Run(Qwen4Model model, int[] ids, int passRows)
    {
        model.MaxPassRows = passRows;
        using Qwen4DecodeState st = model.NewState();
        return model.Advance(st, ids, null);
    }

    /// <summary>All but the last id as one call, then the last as a decode step.</summary>
    private static (float[] Prefill, float[] Step) Prefill(Qwen4Model model, int[] ids)
    {
        using Qwen4DecodeState st = model.NewState();
        float[] rows = model.Advance(st, ids[..^1], null);
        return (rows, model.Advance(st, [ids[^1]], null));
    }
}
