using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary><see cref="RecipeBackendFlags.DisableCacheWeightCastsForMarkedFp8"/>: a DiT holding an fp8 weight kept off the native fp8 route
/// (a <c>full_precision_matrix_mult</c> layer) turns the cast cache off on the GPU backends that route fp8 natively, and on no other; the
/// returned handle puts it back, so a model loaded on the same backends afterwards gets the cache main would give it.</summary>
public sealed class MarkedFp8CastCacheTests : IDisposable
{
    private readonly List<Tensor> _owned = [];

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
    }

    [Theory]
    [InlineData(true, true, false)]    // marked weights on a native-fp8 GPU: off while loaded
    [InlineData(true, false, true)]    // marked weights on a GPU without a native fp8 route: untouched
    [InlineData(false, true, true)]    // nothing marked: untouched
    [InlineData(false, false, true)]
    public void OnlyANativeFp8GpuHoldingMarkedWeightsLosesItsCache(bool marked, bool nativeFp8, bool cachedWhileLoaded)
    {
        IBackend gpu = FakeBackend.Create(DeviceKind.Cuda(), nativeFp8, out FakeBackend gpuState);
        RecipeContext context = new() { CheckpointPath = "h3.safetensors", Backend = gpu };

        using (RecipeBackendFlags.DisableCacheWeightCastsForMarkedFp8(context, Weights(marked), "MarkedFp8CastCacheTests"))
        {
            Assert.Equal(cachedWhileLoaded, gpuState.CacheWeightCasts);
        }

        Assert.True(gpuState.CacheWeightCasts);
    }

    [Fact]
    public void ACpuBackendIsSkippedAndEveryNativeGpuInTheContextIsCovered()
    {
        IBackend cpu = FakeBackend.Create(DeviceKind.Cpu, nativeFp8: true, out FakeBackend cpuState);
        IBackend shard = FakeBackend.Create(DeviceKind.Cuda(1), nativeFp8: true, out FakeBackend shardState);
        IBackend encoder = FakeBackend.Create(DeviceKind.Cuda(2), nativeFp8: false, out FakeBackend encoderState);
        RecipeContext context = new() { CheckpointPath = "h3.safetensors", Backend = cpu, DitShardBackend = shard, TextEncoderBackend = encoder };

        using IDisposable restore = RecipeBackendFlags.DisableCacheWeightCastsForMarkedFp8(context, Weights(marked: true), "MarkedFp8CastCacheTests");

        Assert.True(cpuState.CacheWeightCasts);
        Assert.False(shardState.CacheWeightCasts);
        Assert.True(encoderState.CacheWeightCasts);
        Assert.Equal(0, cpuState.Writes);
        Assert.Equal(0, encoderState.Writes);
    }

    /// <summary>The engine keeps its backends across models: H3's fp8 build turns the 4090's cache off while it is loaded, and the next
    /// model, which marks nothing, finds the cache on again, as it would on main.</summary>
    [Fact]
    public void AModelLoadedAfterH3GetsTheCacheBack()
    {
        IBackend gpu = FakeBackend.Create(DeviceKind.Cuda(), nativeFp8: true, out FakeBackend state);
        RecipeContext context = new() { CheckpointPath = "h3.safetensors", Backend = gpu };

        IDisposable h3 = RecipeBackendFlags.DisableCacheWeightCastsForMarkedFp8(context, Weights(marked: true), "H3");
        Assert.False(state.CacheWeightCasts);
        h3.Dispose();
        h3.Dispose();   // a second release changes nothing

        using IDisposable next = RecipeBackendFlags.DisableCacheWeightCastsForMarkedFp8(context with { CheckpointPath = "qwen.safetensors" },
            Weights(marked: false), "Next");
        Assert.True(state.CacheWeightCasts);
        Assert.Equal(2, state.Writes);
    }

    /// <summary>A cache something else already turned off (the fp8 build on a card without native fp8, an nvfp4 DiT) stays off when the
    /// handle is released: it only undoes its own change.</summary>
    [Fact]
    public void ACacheAlreadyOffIsLeftOff()
    {
        IBackend gpu = FakeBackend.Create(DeviceKind.Cuda(), nativeFp8: true, out FakeBackend state);
        state.CacheWeightCasts = false;
        RecipeContext context = new() { CheckpointPath = "h3.safetensors", Backend = gpu };

        RecipeBackendFlags.DisableCacheWeightCastsForMarkedFp8(context, Weights(marked: true), "H3").Dispose();

        Assert.False(state.CacheWeightCasts);
    }

    [Fact]
    public void AMarkedNonFp8WeightDoesNotCount()
    {
        IBackend gpu = FakeBackend.Create(DeviceKind.Cuda(), nativeFp8: true, out FakeBackend state);
        RecipeContext context = new() { CheckpointPath = "h3.safetensors", Backend = gpu };
        Tensor bf16 = Own(new Tensor(new TensorShape(4, 16), DType.BF16) { SkipNativeFp8Gemm = true });

        using IDisposable restore = RecipeBackendFlags.DisableCacheWeightCastsForMarkedFp8(context, [bf16], "H3");

        Assert.True(state.CacheWeightCasts);
    }

    private Tensor[] Weights(bool marked) =>
    [
        Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3)),
        Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3) { SkipNativeFp8Gemm = marked }),
    ];

    private Tensor Own(Tensor tensor)
    {
        _owned.Add(tensor);
        return tensor;
    }

    /// <summary>A backend that answers only which device it is, whether it has a native fp8 GEMM, and its cast-cache setting.</summary>
    public class FakeBackend : DispatchProxy
    {
        private DeviceKind _device;
        private bool _nativeFp8;

        public bool CacheWeightCasts { get; set; } = true;

        public int Writes { get; private set; }

        public static IBackend Create(DeviceKind device, bool nativeFp8, out FakeBackend state)
        {
            IBackend proxy = DispatchProxy.Create<IBackend, FakeBackend>();
            state = (FakeBackend)(object)proxy;
            state._device = device;
            state._nativeFp8 = nativeFp8;
            return proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_" + nameof(IBackend.Device):
                    return _device;
                case "get_" + nameof(IBackend.NativeFp8Gemm):
                    return _nativeFp8;
                case "get_" + nameof(IBackend.CacheWeightCasts):
                    return CacheWeightCasts;
                case "set_" + nameof(IBackend.CacheWeightCasts):
                    CacheWeightCasts = (bool)args![0]!;
                    Writes++;
                    return null;
                default:
                    throw new NotSupportedException(targetMethod?.Name);
            }
        }
    }
}
