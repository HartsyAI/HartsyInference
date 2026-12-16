using System.Reflection;
using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>What <see cref="OobleckVae"/> owns it frees, and what it borrowed from the checkpoint loader it leaves alone.</summary>
public sealed class OobleckVaeLifetimeTests
{
    private static unsafe bool IsAlive(Tensor tensor)
    {
        try
        {
            void* pointer = tensor.DataPointer;
            return pointer != null;
        }
        catch (ObjectDisposedException)
        {
            return false;
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DisposeFreesTheOwnedTensorsAndNeverABorrowedOne(bool bf16)
    {
        DType dtype = bf16 ? DType.BF16 : DType.F32;
        Dictionary<string, Tensor> weights = TinyOobleck.Weights(dtype);
        OobleckVae vae = new(TinyOobleck.Config);
        vae.LoadWeights(weights);

        List<Tensor> inUse = [.. vae.EnumerateWeights()];
        IReadOnlyList<IDisposable> owned = vae.OwnedTensors;
        HashSet<Tensor> borrowed = [.. inUse.Where(t => weights.Values.Any(w => ReferenceEquals(w, t)))];
        Assert.NotEmpty(owned);
        // Fused weights and exponentiated snakes are always new; a bias is borrowed exactly when it was already F32.
        Assert.Equal(dtype == DType.F32 ? weights.Keys.Count(k => k.EndsWith(".bias", StringComparison.Ordinal)) : 0, borrowed.Count);
        Assert.All(owned, t => Assert.True(IsAlive((Tensor)t)));

        vae.Dispose();
        vae.Dispose();

        Assert.All(owned, t => Assert.False(IsAlive((Tensor)t)));
        Assert.All(borrowed, t => Assert.True(IsAlive(t)));
        Assert.Throws<ObjectDisposedException>(() => vae.Decode(new CpuBackend(), TinyOobleck.Latent(4)));
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void ALoadThatFailsPartWayFreesWhatItBuiltAndLeavesTheCheckpointAlone()
    {
        Dictionary<string, Tensor> weights = TinyOobleck.Weights(DType.BF16, omit: "decoder.layers.4.weight_g");
        OobleckVae vae = new(TinyOobleck.Config);

        Assert.Throws<KeyNotFoundException>(() => vae.LoadWeights(weights));

        Assert.True(vae.OwnedTensors.Count > 20, "the decoder built most of its tensors before the missing key");
        Assert.All(vae.OwnedTensors, t => Assert.False(IsAlive((Tensor)t)));
        Assert.All(weights.Values, t => Assert.True(IsAlive(t)));
        Assert.Throws<ObjectDisposedException>(() => vae.Decode(new CpuBackend(), TinyOobleck.Latent(4)));
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void ATiledDecodeStopsOnACancelledTokenBeforeDecodingAnotherTile()
    {
        Dictionary<string, Tensor> weights = TinyOobleck.Weights(DType.F32);
        using OobleckVae vae = new(TinyOobleck.Config);
        vae.LoadWeights(weights);
        using CpuBackend cpu = new();
        using Tensor latent = TinyOobleck.Latent(6);

        using CancellationTokenSource early = new();
        early.Cancel();
        CountingBackend before = CountingBackend.Over(cpu, onFirstCall: null);
        Assert.Throws<OperationCanceledException>(() => vae.DecodeTiled(before.Backend, latent, coreFrames: 2, haloFrames: 1, early.Token));
        Assert.Equal(0, before.Calls);

        using CancellationTokenSource midway = new();
        CountingBackend whole = CountingBackend.Over(cpu, onFirstCall: null);
        using Tensor all = vae.DecodeTiled(whole.Backend, latent, coreFrames: 2, haloFrames: 1);
        int perTile = whole.Calls / 3;
        CountingBackend stopped = CountingBackend.Over(cpu, onFirstCall: midway.Cancel);
        Assert.Throws<OperationCanceledException>(() => vae.DecodeTiled(stopped.Backend, latent, coreFrames: 2, haloFrames: 1, midway.Token));
        Assert.Equal(perTile, stopped.Calls);
        TinyOobleck.DisposeAll(weights);
    }

    /// <summary>Counts ConvTranspose1d calls (two per tile of the tiny decoder) and runs a callback at the first.</summary>
    public class TileCounter : DispatchProxy
    {
        internal CpuBackend? Cpu { get; set; }

        internal Action? OnFirst { get; set; }

        internal int Calls { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (Calls++ == 0) OnFirst?.Invoke();
            return targetMethod!.Invoke(Cpu, args);
        }
    }

    private sealed class CountingBackend
    {
        private readonly TileCounter _counter;

        private CountingBackend(IBackend backend, TileCounter counter)
        {
            Backend = backend;
            _counter = counter;
        }

        internal IBackend Backend { get; }

        internal int Calls => _counter.Calls;

        internal static CountingBackend Over(CpuBackend cpu, Action? onFirstCall)
        {
            IBackend proxy = DispatchProxy.Create<IBackend, TileCounter>();
            TileCounter counter = (TileCounter)(object)proxy;
            counter.Cpu = cpu;
            counter.OnFirst = onFirstCall;
            IBackend forwarder = HartsyInference.Tests.Shared.ForwardingBackend.Create(
                cpu, intercept: proxy, intercepted: new HashSet<string>(StringComparer.Ordinal) { "ConvTranspose1d" });
            return new CountingBackend(forwarder, counter);
        }
    }
}
