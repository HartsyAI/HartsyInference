using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary><see cref="BlockStreamingScope.Open"/> returns no scope when the first uploads fail, so it has to undo what it did itself: the
/// block hook it set on the denoiser, the uploads that did begin, and the pool and pinned host copies a disposed scope releases.</summary>
public sealed class BlockStreamingFailedPrimeTests : IDisposable
{
    private const int Blocks = 6;
    private readonly Tensor[] _weights = Enumerable.Range(0, Blocks).Select(_ => new Tensor(new TensorShape(1), DType.F32)).ToArray();

    public void Dispose()
    {
        foreach (Tensor weight in _weights) weight.Dispose();
    }

    [Fact]
    public void AFailedPrimeClearsTheHookAndEvictsTheUploadsThatBegan()
    {
        IStreamableDenoiser denoiser = DispatchProxy.Create<IStreamableDenoiser, HookedDenoiser>();
        HookedDenoiser hooked = (HookedDenoiser)(object)denoiser;
        hooked.Weights = _weights;
        // The prime uploads blocks 0, 1 and 2; the third upload fails.
        FailingCache cache = new(failOnUpload: 3);
        IBackend backend = DispatchProxy.Create<IBackend, CacheOnlyBackend>();
        ((CacheOnlyBackend)(object)backend).Cache = cache;

        Assert.Throws<InvalidOperationException>(() => BlockStreamingScope.Open(new BlockStreamingOptions
        {
            Backend = backend,
            Denoiser = denoiser,
            ModelName = "failed-prime-test",
            HeadroomBytes = 0,
            Mode = LowVramMode.ForceOn,
        }));

        Assert.Equal(2, cache.Uploads);
        Assert.Equal(cache.Uploads, cache.Evictions);
        // As a disposed scope would: the pool is drained and pinned host copies (vram.streamHostCopyMb) are released.
        Assert.Equal(1, cache.Drains);
        Assert.Equal(1, cache.HostCopyReleases);
        Assert.True(hooked.HookWasSet, "the scope hooked the denoiser before priming");
        Assert.Null(hooked.Hook);
    }

    public class HookedDenoiser : DispatchProxy
    {
        public Tensor[] Weights { get; set; } = [];

        public Action<int>? Hook { get; private set; }

        public bool HookWasSet { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_BlockCount":
                    return Weights.Length;
                case "GetBlock":
                    IStreamingBlock block = DispatchProxy.Create<IStreamingBlock, OneWeightBlock>();
                    ((OneWeightBlock)(object)block).Weight = Weights[(int)args![0]!];
                    return block;
                case "EnumerateSharedWeights":
                    return Array.Empty<Tensor>();
                case "set_BeforeBlockForward":
                    Hook = (Action<int>?)args![0];
                    HookWasSet |= Hook is not null;
                    return null;
                case "get_BeforeBlockForward":
                    return Hook;
                default:
                    return null;
            }
        }
    }

    public class OneWeightBlock : DispatchProxy
    {
        public Tensor? Weight { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_EstimatedWeightBytes" => (long)sizeof(float),
            "EnumerateWeights" => new[] { Weight! },
            _ => null,
        };
    }

    public class CacheOnlyBackend : DispatchProxy
    {
        public IStreamingWeightCache? Cache { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_StreamingCache" => Cache,
            "FreeMemoryBytes" => 0L,
            _ => null,
        };
    }

    /// <summary>An upload cache whose <paramref name="failOnUpload"/>-th upload throws.</summary>
    private sealed class FailingCache(int failOnUpload) : IStreamingWeightCache
    {
        private int _calls;

        public int Uploads { get; private set; }

        public int Evictions { get; private set; }

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            if (++_calls == failOnUpload)
                throw new InvalidOperationException("out of device memory");
            Uploads++;
            return new StreamingUploadToken(1, this);
        }

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights) => Evictions++;

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public int Drains { get; private set; }

        public int HostCopyReleases { get; private set; }

        public void DrainAndReleasePool() => Drains++;

        public void ReleaseHostCopies() => HostCopyReleases++;
    }
}
