using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>The host-side part of a refused capture's arena release: activations bound into the arena lose their bindings, and nothing else does.</summary>
/// <remarks>The arena itself is CUDA memory and is not allocated here; the state is built directly, and only the bookkeeping is checked.</remarks>
public sealed class StepGraphArenaRefusalTests
{
    [Fact]
    public void UnbindActivationsInArena_UnbindsOnlyTheActivationsInsideTheArena()
    {
        GpuTransferHelper.State state = new();
        const ulong arena = 0x10000;
        const nuint capacity = 0x1000;
        state.LiveArenas.Add((arena, capacity));
        Tensor inside = new(new TensorShape(4), DType.F32);
        Tensor pinnedInside = new(new TensorShape(4), DType.F32);
        Tensor outside = new(new TensorShape(4), DType.F32);
        state.ActivationCache[inside] = (arena + 0x100, 16);
        state.ActivationCache[pinnedInside] = (arena + 0x200, 16);
        state.PinnedActivations.Add(pinnedInside);
        state.ActivationCache[outside] = (arena + (ulong)capacity, 16);
        state.CachedPointers.Add(arena + 0x100);
        state.CachedPointers.Add(arena + 0x200);
        state.CachedPointers.Add(arena + (ulong)capacity);

        GpuTransferHelper.UnbindActivationsInArena(state, arena);

        Assert.False(state.ActivationCache.ContainsKey(inside));
        Assert.False(state.ActivationCache.ContainsKey(pinnedInside));
        Assert.DoesNotContain(pinnedInside, state.PinnedActivations);
        Assert.DoesNotContain(arena + 0x100, state.CachedPointers);
        Assert.DoesNotContain(arena + 0x200, state.CachedPointers);
        Assert.True(state.ActivationCache.ContainsKey(outside));
        Assert.Contains(arena + (ulong)capacity, state.CachedPointers);
        Assert.Single(state.LiveArenas);
    }

    [Fact]
    public void UnbindActivationsInArena_DoesNothingForAZeroOrAnUnknownArena()
    {
        GpuTransferHelper.State state = new();
        state.LiveArenas.Add((0x10000, 0x1000));
        Tensor tensor = new(new TensorShape(4), DType.F32);
        state.ActivationCache[tensor] = (0x20000, 16);

        GpuTransferHelper.UnbindActivationsInArena(state, 0);
        GpuTransferHelper.UnbindActivationsInArena(state, 0x30000);

        Assert.True(state.ActivationCache.ContainsKey(tensor));
    }
}
