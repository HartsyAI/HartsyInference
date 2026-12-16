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

    private static void Activate(GpuTransferHelper.State state, ulong arena)
    {
        state.LiveArenas.Add((arena, Capacity));
        state.ArenaBase = arena;
        state.ArenaCapacity = Capacity;
        state.ArenaOffset = 0;
        state.ArenaActive = true;
    }
}
