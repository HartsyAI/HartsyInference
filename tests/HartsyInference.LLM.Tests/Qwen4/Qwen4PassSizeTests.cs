using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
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

    /// <summary>On CUDA, passes of whole 16-row blocks are not bit-identical to one pass: the first run (RTX A6000) expected identity and
    /// found the last bits of F32 rounding moved (0.427675039 against 0.427675068). The bound, set after that run and not yet rerun: every
    /// row within 1e-5 of the largest value, which last-bit rounding through the tiny checkpoints' few layers stays far inside.</summary>
    [Trait("Category", "GpuIntegration")]
    [CudaTheory]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void Cuda_PassSizesOfWholeBlocks_DifferOnlyInRounding(string fixture)
    {
        using IBackend cuda = new CudaBackend(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Load(cuda, fixture);
        int[] ids = Ids(model, 96);
        float[] whole = Run(model, ids, int.MaxValue);
        foreach (int rows in new[] { 48, 32 })
        {
            float[] cut = Run(model, ids, rows);
            float largest = 0, worst = 0;
            for (int i = 0; i < whole.Length; i++)
            {
                largest = MathF.Max(largest, MathF.Abs(whole[i]));
                worst = MathF.Max(worst, MathF.Abs(whole[i] - cut[i]));
            }
            Assert.True(worst <= 1e-5f * largest, $"passes of {rows} rows: {worst} against the largest value {largest}");
        }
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

    /// <summary>A call with M-RoPE positions whose highest position sits in its first half: the retried halves leave the position offset of
    /// the whole call, so the text after it resumes where it does after the pass that did not fail.</summary>
    [Fact]
    public void Cpu_ARetriedPassWithPositions_KeepsTheWholeCallsPositionOffset()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, "tiny_ple");
        int[] ids = Ids(model, 65);
        int[] positions = new int[3 * 64];
        for (int t = 0; t < 64; t++)
        {
            positions[t] = t;
            positions[64 + t] = t < 32 ? t + 100 : t;
            positions[128 + t] = t;
        }
        (float[] want, float[] wantStep, int wantDelta) = PrefillWithPositions(model, ids, positions);
        model.LayerHookForTest = (layer, rows) =>
        {
            if (layer == 2 && rows == 64) throw new OutOfVramException(1L << 30, 0, 0);
        };
        (float[] got, float[] gotStep, int gotDelta) = PrefillWithPositions(model, ids, positions);
        model.LayerHookForTest = null;
        Assert.Equal(1, model.RetriedPasses);
        Assert.Equal(132 - 64, wantDelta);
        Assert.Equal(wantDelta, gotDelta);
        Assert.Equal(want, got);
        Assert.Equal(wantStep, gotStep);
    }

    /// <summary>A placement of CPU stages only takes no pre-pass mark: a pass that fails there fails as before.</summary>
    [Fact]
    public void Cpu_OnlyCpuStages_DoNotRetry()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple", "model"), cpu, cfg => cfg);
        Assert.False(model.RetryOutOfMemoryPasses);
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

    /// <summary>A rollback that itself fails (a device copy after the out-of-memory error) leaves the state faulted, so the next turn replaces
    /// it instead of building on a half-advanced state.</summary>
    [Fact]
    public void Cpu_ARollBackThatThrows_LeavesTheStateFaulted()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, "tiny_ple");
        int[] ids = Ids(model, 64);
        model.LayerHookForTest = (layer, rows) =>
        {
            if (layer == 2 && rows == 64) throw new OutOfVramException(1L << 30, 0, 0);
        };
        model.FailNextRollBackForTest = true;
        using Qwen4DecodeState st = model.NewState();
        Assert.Throws<OutOfVramException>(() => model.Advance(st, ids, null));
        model.LayerHookForTest = null;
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
        model.RetryOutOfMemoryPasses = true;
        return model;
    }

    /// <summary>All but the last id as one call with <paramref name="positions"/>, then the last as a decode step; and the position offset the
    /// call left.</summary>
    private static (float[] Prefill, float[] Step, int Delta) PrefillWithPositions(Qwen4Model model, int[] ids, int[] positions)
    {
        using Qwen4DecodeState st = model.NewState();
        float[] rows = model.Advance(st, ids[..^1], null, positions: positions);
        int delta = st.PositionDelta;
        return (rows, model.Advance(st, [ids[^1]], null), delta);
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
