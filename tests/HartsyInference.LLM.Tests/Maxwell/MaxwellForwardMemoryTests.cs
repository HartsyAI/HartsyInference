using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Maxwell;
using Xunit;

namespace HartsyInference.LLM.Tests.Maxwell;

public sealed class MaxwellForwardMemoryTests
{
    // The tiny fixture has 5 layers, width 32 and 4 streams. Each cache row holds K/V of 32 each and 16 index keys.
    private const long Layers = 5, HostRow = 80, DenseRow = 64;
    // At expansion: managed stream and both layer arrays, native post/comb, sub, residual and output.
    private const long Shared = 4 * 32 + 2 * 32 + 4 + 4 * 4;
    private const long Expansion = Shared + 32 + 2 * 4 * 32;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ColdAndResetReserveOnlyNewStorageThroughTheLastLayer(bool dense)
    {
        using CpuBackend cpu = new();
        using MaxwellModel model = Load(cpu, dense);
        using MaxwellSequenceState state = model.CreateState(32);
        long extra = dense ? DenseRow : 0;
        long bytes = 0;
        long retired = 0;
        Lease? current = null;
        model.ReserveCpuForward = request =>
        {
            bytes = request;
            retired = 0;
            return (current = new Lease(), written => retired += written);
        };
        int calls = 0;
        model.ForwardStream([1, 2, 3], state, (_, _) =>
        {
            Assert.Equal(0, current!.Releases);
            calls++;
            Assert.Equal(calls * 3 * (HostRow + extra) * sizeof(float), retired);
        });
        Assert.Equal(Layers, calls);
        Assert.Equal(3 * ((HostRow + extra) * Layers + Expansion) * sizeof(float), bytes);
        Assert.Equal(1, current!.Releases);
        Assert.Equal(dense ? 3 : 0, state.DenseLength);

        state.Reset();
        model.ForwardStream([1, 2, 3], state);
        Assert.Equal(3 * (extra * Layers + Expansion) * sizeof(float), bytes);
        Assert.Equal(3 * extra * Layers * sizeof(float), retired);
        Assert.Equal(1, current!.Releases);
    }

    [Fact]
    public void DenseAppendOverlapsOneOldPrefixAndReusesTheDoubledHostArrays()
    {
        using CpuBackend cpu = new();
        using MaxwellModel model = Load(cpu);
        using MaxwellSequenceState state = model.CreateState(32);
        model.ForwardStream(new int[12], state);
        // Appending token 13 grows host arrays to 24. The native V concat holds one old prefix plus head-major Q/K/V.
        const long qkv = 64 + 32 + 32;
        const long growth = (12 * HostRow + DenseRow) * Layers;
        Assert.Equal((growth + 12 * 32 + qkv + Shared) * sizeof(float), state.CpuForwardBytes(model.Config, 1));
        model.ForwardStream([1], state);
        Assert.Equal(13, state.DenseLength);
        Assert.Equal(13, state.Dense!.ValuePrefix(4).Shape[2]);
        Assert.Equal((DenseRow * Layers + 13 * 32 + qkv + Shared) * sizeof(float), state.CpuForwardBytes(model.Config, 1));

        state.Truncate(5);
        Assert.Equal(0, state.DenseLength);
        Assert.Equal(Expansion * sizeof(float), state.CpuForwardBytes(model.Config, 1));
    }

    [Fact]
    public void SparseBoundaryKeepsExistingDenseRowsAndClampsArrayGrowthToCapacity()
    {
        using CpuBackend cpu = new();
        using MaxwellModel model = Load(cpu);
        using MaxwellSequenceState state = model.CreateState(25);
        model.ForwardStream(new int[24], state);
        // During the last layer's V resize its 24 old rows overlap, and its index cache has yet to grow.
        const long qkvAndIndex = 64 + 32 + 32 + 32 + 16;
        long bytes = 0;
        model.ReserveCpuForward = requested =>
        {
            bytes = requested;
            return (new Lease(), _ => { });
        };
        model.ForwardStream([1], state);
        Assert.Equal((Layers * HostRow - 16 + 24 * 32 + qkvAndIndex + Shared) * sizeof(float), bytes);
        Assert.Equal(24, state.DenseLength);
        Assert.Equal(24, state.Dense!.KeyPrefix(4).Shape[2]);
        Assert.Equal(25 * 32, state.Reserve(4, 25).Values.Length);
    }

    [Fact]
    public void RefusalLeavesSequenceUntouchedAndLayerFailureReleasesClaim()
    {
        using CpuBackend cpu = new();
        using MaxwellModel model = Load(cpu);
        using MaxwellSequenceState state = model.CreateState(8);
        model.ReserveCpuForward = _ => throw new OutOfMemoryException("Refused before embedding.");
        Assert.Throws<ArgumentOutOfRangeException>(() => model.ForwardStream([-1], state));
        Assert.Throws<OutOfMemoryException>(() => model.ForwardStream([1], state));
        Assert.False(state.Faulted);
        Assert.Equal(0, state.Length);
        Assert.Empty(state.Reserve(0, 0).Keys);

        Lease lease = new();
        model.ReserveCpuForward = _ => (lease, _ => { });
        Assert.Throws<OperationCanceledException>(() =>
            model.ForwardStream([1], state, (_, _) => throw new OperationCanceledException()));
        Assert.True(state.Faulted);
        Assert.Equal(1, lease.Releases);
        state.Reset();
        long partial = 0;
        model.ReserveCpuForward = requested =>
        {
            partial = requested;
            return (new Lease(), _ => { });
        };
        model.ForwardStream([1], state);
        Assert.Equal(((Layers - 1) * HostRow + Layers * DenseRow + Expansion) * sizeof(float), partial);
    }

    private static MaxwellModel Load(CpuBackend cpu, bool dense = true) =>
        MaxwellModel.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Maxwell"), cpu,
            new MaxwellLoadOptions { MaxSequenceTokens = 64, ResidentWeights = false, DeviceDenseAttention = dense });

    private sealed class Lease : IDisposable
    {
        internal int Releases { get; private set; }
        public void Dispose() => Releases++;
    }
}
