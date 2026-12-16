using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>The host side of a graph arena's release (<see cref="GpuTransferHelper.ForgetGraphArena"/>), over many capture-and-release rounds:
/// an output left bound inside the arena, a Q8_1 sidecar carved from it and the arena's address records all go with it, so the state returns
/// to where it started and a later allocation at one of the arena's addresses is not taken for arena memory.</summary>
/// <remarks>The arena is not CUDA memory here: the state is built directly, its bump allocator hands out addresses inside a fake range, and
/// every sidecar pointer sits inside that range, so no CUDA call is reached.</remarks>
public sealed class GraphArenaReleaseTests
{
    private const nuint Capacity = 0x1000;

    [Fact]
    public void ManyReleasedArenas_LeaveNoBindingsSidecarsOrArenaAddresses()
    {
        GpuTransferHelper.State state = new();
        Tensor outside = new(new TensorShape(8), DType.F32);
        for (int round = 0; round < 64; round++)
        {
            // Two bases in turn, as a pool hands a freed block back: a new arena starts at an address an old one used.
            ulong arena = 0x100000 + (ulong)(round % 2) * 0x10000;
            Activate(state, arena);
            ulong output = GpuTransferHelper.AllocateDeviceFor(state, 64);
            ulong sidecar = GpuTransferHelper.AllocateDeviceFor(state, 96);
            // A buffer an in-place rebind left owned by nothing: teardown would free it individually if the arena did not take it along.
            state.CachedPointers.Add(GpuTransferHelper.AllocateDeviceFor(state, 32));
            state.ArenaActive = false;
            Tensor captured = new(new TensorShape(16), DType.F32);
            state.ActivationCache[captured] = (output, 64);
            state.CachedPointers.Add(output);
            state.SidecarCache[outside] = (sidecar, sidecar + 32, sidecar + 64, 32);
            Assert.Contains(arena, state.ArenaBuffers);

            Assert.True(GpuTransferHelper.ForgetGraphArena(state, arena));

            Assert.False(state.ActivationCache.ContainsKey(captured), $"round {round}: the arena's output stays bound");
            Assert.DoesNotContain(arena, state.ArenaBuffers);
        }
        Assert.Empty(state.ActivationCache);
        Assert.Empty(state.CachedPointers);
        Assert.Empty(state.SidecarCache);
        Assert.Empty(state.ArenaBuffers);
        Assert.Empty(state.LiveArenas);
    }

    [Fact]
    public void ForgettingAnArena_KeepsWhatLiesOutsideIt_AndAnUnknownBaseChangesNothing()
    {
        GpuTransferHelper.State state = new();
        const ulong arena = 0x100000, other = 0x200000;
        Activate(state, other);
        ulong otherBuffer = GpuTransferHelper.AllocateDeviceFor(state, 64);
        state.ArenaActive = false;
        Activate(state, arena);
        ulong inside = GpuTransferHelper.AllocateDeviceFor(state, 64);
        state.ArenaActive = false;
        Tensor kept = new(new TensorShape(16), DType.F32), dropped = new(new TensorShape(16), DType.F32);
        state.ActivationCache[kept] = (otherBuffer, 64);
        state.ActivationCache[dropped] = (inside, 64);

        Assert.False(GpuTransferHelper.ForgetGraphArena(state, 0x300000));
        Assert.Equal(2, state.LiveArenas.Count);

        Assert.True(GpuTransferHelper.ForgetGraphArena(state, arena));
        Assert.True(state.ActivationCache.ContainsKey(kept));
        Assert.False(state.ActivationCache.ContainsKey(dropped));
        Assert.Contains(otherBuffer, state.ArenaBuffers);
        Assert.DoesNotContain(inside, state.ArenaBuffers);
        Assert.Equal(other, Assert.Single(state.LiveArenas).basePtr);
    }

    // A weight cast first cached while a capture ran was carved from the arena. Once the arena goes, the cache must not keep it: a later
    // arena (or any pool buffer) at the same address would otherwise be read through the stale cast, or freed by its release.
    [Fact]
    public void AWeightCastCarvedFromTheArena_GoesWithIt_AndALaterBufferAtItsAddressIsNotTakenForIt()
    {
        GpuTransferHelper.State state = new();
        const ulong arena = 0x100000;
        Tensor weight = new(new TensorShape(16, 16), DType.Q8_0), kept = new(new TensorShape(16, 16), DType.Q8_0);
        Activate(state, arena);
        ulong cast = GpuTransferHelper.AllocateDeviceFor(state, 512);
        state.ArenaActive = false;
        state.WeightCastCache[weight] = new() { [DType.F16] = (cast, 512) };
        state.WeightCastCache[kept] = new() { [DType.F16] = (0x900000, 512) };
        state.CachedPointers.Add(cast);
        state.CachedPointers.Add(0x900000);

        Assert.True(GpuTransferHelper.ForgetGraphArena(state, arena));

        Assert.False(state.WeightCastCache.ContainsKey(weight));
        Assert.DoesNotContain(cast, state.CachedPointers);
        Assert.True(state.WeightCastCache.ContainsKey(kept));
        Assert.Contains(0x900000UL, state.CachedPointers);

        // The pool hands the block back: a new arena at the same base owns the address now, and only it.
        Activate(state, arena);
        Assert.Equal(cast, GpuTransferHelper.AllocateDeviceFor(state, 512));
        state.ArenaActive = false;
        Assert.DoesNotContain(state.WeightCastCache.Values, static byType => byType.Values.Any(static c => c.Buffer == 0x100000));
        Assert.True(GpuTransferHelper.ForgetGraphArena(state, arena));
        Assert.Empty(state.ArenaBuffers);
    }

    private static void Activate(GpuTransferHelper.State state, ulong arena)
    {
        state.LiveArenas.Add((arena, Capacity));
        state.ArenaBase = arena;
        state.ArenaCapacity = Capacity;
        state.ArenaOffset = 0;
        state.ArenaActive = true;
    }
}
