using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The room rule of the grouped offload route (<see cref="MoeFeedForward.GroupedOffloadFits"/>) on fake device-memory readings: the
/// copies an earlier call released into a pool that keeps them count as room, so a layer after a cold one takes the route the first did,
/// and the decline the loop runs instead is counted in the offload's stats.</summary>
[Collection(MoeKnobCollection.Name)]
public sealed class MoeGroupedOffloadFitTests
{
    private const long MiB = 1L << 20, GiB = 1L << 30;

    /// <summary>A 4090 stage with 1.6 GB of headroom and a cold layer's 1 GB of misses: before the first call the driver reports it all free;
    /// after it, the released misses sit in the pool. Both readings decide the same.</summary>
    [Fact]
    public void ReleasedCopiesInThePool_CountAsRoom()
    {
        long missing = 1 * GiB;
        DeviceMemoryUsage before = Usage(free: 1600 * MiB, reserved: 200 * MiB, used: 200 * MiB);
        DeviceMemoryUsage after = Usage(free: 600 * MiB, reserved: 1200 * MiB, used: 200 * MiB);
        Assert.True(MoeFeedForward.GroupedOffloadFits(missing, before));
        Assert.Equal(MoeFeedForward.GroupedOffloadFits(missing, before), MoeFeedForward.GroupedOffloadFits(missing, after));
        Assert.Equal(before.AvailableBytes, after.AvailableBytes);
    }

    [Theory]
    [InlineData(100L << 20, 0L, true)]                    // a warm cache's few misses: no reading needed
    [InlineData(1L << 30, 1600L << 20, true)]             // misses plus the 512 MB reserve fit
    [InlineData(1200L << 20, 1600L << 20, false)]         // they do not
    [InlineData(1L << 30, 0L, false)]                     // a device that reports nothing keeps the loop
    public void TheRule(long missing, long free, bool fits) =>
        Assert.Equal(fits, MoeFeedForward.GroupedOffloadFits(missing, Usage(free, reserved: -1, used: -1)));

    [Fact]
    public void AnUnreportedPool_AddsNothing()
    {
        Assert.Equal(0, Usage(free: GiB, reserved: -1, used: -1).PoolIdleBytes);
        Assert.Equal(0, Usage(free: GiB, reserved: 100 * MiB, used: 200 * MiB).PoolIdleBytes);
        // The driver at 0 free while the pool holds the room: the room is the pool's; a device with no total reports nothing.
        Assert.Equal(100 * MiB, Usage(free: 0, reserved: 100 * MiB, used: 0).AvailableBytes);
        Assert.Equal(-1, new DeviceMemoryUsage(0, 0, -1, -1, -1, -1).AvailableBytes);
    }

    [Fact]
    public void ADecline_IsCountedInTheOffloadStats()
    {
        using MoeExpertOffload offload = new(new HostExpertCache(MiB), host: null, new DecayedLfuHysteresisPolicy(0.999, 0.25));
        Assert.Equal(0, offload.Stats.GroupedDeclines);
        offload.RecordGroupedDecline();
        offload.RecordGroupedDecline();
        Assert.Equal(2, offload.Stats.GroupedDeclines);
    }

    [Fact]
    public void BoundedMisses_DeclineGroupedUploadsEvenOnAnIdleDevice()
    {
        using CpuBackend cpu = new();
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, 2, Hidden, Hidden, DType.Q8_0, DType.Q8_0, DType.Q8_0, patterns: Experts, seed: 3);
        using MoeExpertOffload offload = new(new HostExpertCache(MiB),
            new HartsyInference.Core.Backends.Cpu.Moe.PackedExpertHostRunner(Hidden, Hidden, _ => throw new InvalidOperationException()),
            new DecayedLfuHysteresisPolicy(0.999, 0.25));
        MoeFeedForward block = new(layer.Config, Hidden, lowVram: false) { HostExpertMissesOnly = true };
        block.LoadWeights(layer.Weights, Qwen4MoeLayerFixture.Prefix);
        block.AttachOffload(offload, layer: 0);
        IBackend device = Device(cpu, free: 8 * GiB);
        Assert.False(block.CanRunGroupedOffload(device, Tokens, out long missing, out _));
        Assert.Equal(0, missing);
        block.HostExpertMissesOnly = false;
        Assert.True(block.CanRunGroupedOffload(device, Tokens, out _, out _));
    }

    /// <summary>The decision on a real quantized block with an offload attached, against a stand-in device that runs grouped experts and holds
    /// none of the block's experts: with 1 MB free a 40-token batch declines for room and names its miss bytes (the caller counts that);
    /// with the room it takes the route; with the route switched off it declines without naming room, so nothing is counted.</summary>
    [Fact]
    public void TheBlockDecides_FromTheDevicesReading()
    {
        using CpuBackend cpu = new();
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, 2, Hidden, Hidden, DType.Q8_0, DType.Q8_0, DType.Q8_0, patterns: Experts, seed: 3);
        using MoeExpertOffload offload = new(new HostExpertCache(MiB), host: null, new DecayedLfuHysteresisPolicy(0.999, 0.25));
        MoeFeedForward block = new(layer.Config, Hidden, lowVram: false) { FreeUploadBytes = 0 };
        block.LoadWeights(layer.Weights, Qwen4MoeLayerFixture.Prefix);
        block.AttachOffload(offload, layer: 0);
        long expertBytes = 0;
        foreach (Tensor w in block.EnumerateExpertWeights()) expertBytes += Tensor.ComputeByteSize(w.Shape, w.DType);

        Assert.False(block.CanRunGroupedOffload(Device(cpu, free: MiB), Tokens, out long missing, out _));
        Assert.Equal(expertBytes, missing);
        Assert.True(block.CanRunGroupedOffload(Device(cpu, free: 8 * GiB), Tokens, out missing, out _));
        Assert.Equal(0, missing);
        try
        {
            KnobStore.Set(EngineKnobs.MoeGroupedOffload, false);
            Assert.False(block.CanRunGroupedOffload(Device(cpu, free: MiB), Tokens, out missing, out _));
            Assert.Equal(0, missing);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.MoeGroupedOffload);
        }
    }

    /// <summary>The pool's idle bytes count as room only on a block that opts in (Qwen4's): a device whose driver reports 1 MB free while
    /// its pool holds 8 GB idle declines on a block that does not opt in, as every MoE model under offload did before, and runs the grouped
    /// route on one that does.</summary>
    [Fact]
    public void ThePoolsIdleBytes_CountOnlyOnABlockThatOptsIn()
    {
        using CpuBackend cpu = new();
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, 2, Hidden, Hidden, DType.Q8_0, DType.Q8_0, DType.Q8_0, patterns: Experts, seed: 3);
        using MoeExpertOffload offload = new(new HostExpertCache(MiB), host: null, new DecayedLfuHysteresisPolicy(0.999, 0.25));
        MoeFeedForward block = new(layer.Config, Hidden, lowVram: false) { FreeUploadBytes = 0 };
        block.LoadWeights(layer.Weights, Qwen4MoeLayerFixture.Prefix);
        block.AttachOffload(offload, layer: 0);
        IBackend device = Device(cpu, free: MiB, poolIdle: 8 * GiB);
        Assert.False(block.CountPoolIdleAsRoom);
        Assert.False(block.CanRunGroupedOffload(device, Tokens, out long missing, out DeviceMemoryUsage reading));
        Assert.True(missing > 0);
        Assert.Equal(-1, reading.PoolReservedBytes);
        block.CountPoolIdleAsRoom = true;
        Assert.True(block.CanRunGroupedOffload(device, Tokens, out _, out _));
    }

    private const int Hidden = 256, Experts = 8, Tokens = 40;

    /// <summary>The CPU backend as a device that runs grouped expert calls, holds no weight and has <paramref name="free"/> bytes free.</summary>
    private static IBackend Device(IBackend cpu, long free, long poolIdle = -1)
    {
        NoRoomDevice reader = (NoRoomDevice)(object)DispatchProxy.Create<IBackend, NoRoomDevice>();
        reader.Free = free;
        reader.PoolIdle = poolIdle;
        return ForwardingBackend.Create(cpu, intercept: (IBackend)(object)reader, intercepted: new HashSet<string>(StringComparer.Ordinal)
        {
            nameof(IBackend.SupportsMoeExpertsGrouped), nameof(IBackend.IsWeightResident), nameof(IBackend.GetDeviceMemoryUsage),
        });
    }

    /// <summary>A device reading for <see cref="Device"/>.</summary>
    public class NoRoomDevice : DispatchProxy
    {
        public long Free { get; set; }

        public long PoolIdle { get; set; } = -1;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            nameof(IBackend.SupportsMoeExpertsGrouped) => true,
            nameof(IBackend.IsWeightResident) => false,
            nameof(IBackend.GetDeviceMemoryUsage) => new DeviceMemoryUsage(Free, 24 * GiB, PoolIdle, PoolIdle < 0 ? -1 : 0, -1, -1),
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }

    private static DeviceMemoryUsage Usage(long free, long reserved, long used) => new(free, 24 * GiB, reserved, used, -1, -1);
}
