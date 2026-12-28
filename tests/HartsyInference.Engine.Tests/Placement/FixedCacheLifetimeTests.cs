using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Exercise the real cache constructor and CPU append path without a checkpoint or accelerator.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class FixedCacheLifetimeTests
{
    [Fact]
    public void BadLaterHeadDimensionDisposesEarlierKeysAndValues()
    {
        TraceFailure<ArgumentOutOfRangeException>(32, failAt: 0, expected: 2,
            () => new FixedKvCache(2, 1, 2, [8, 0], 32));
    }

    [Fact]
    public void FailingValueAllocationDuringGrowthReleasesPartialCopyAndPreservesCommittedRows()
    {
        using CpuBackend backend = new();
        using FixedKvCache cache = new(2, 1, 2, 8, 32);
        Append(cache, backend);
        TraceFailure<OutOfMemoryException>(64, failAt: 4, expected: 3, () => cache.CopyWithCapacity(64));
        Assert.Equal(1, cache.CurrentLength);
        Assert.Equal(3f, cache.KeyPrefix(0).AsReadOnlySpan<float>()[0]);
        Assert.Equal(5f, cache.ValuePrefix(0).AsReadOnlySpan<float>()[0]);
        using FixedKvCache grown = cache.CopyWithCapacity(64);
        Assert.Equal(1, grown.CurrentLength);
        Assert.Equal(5f, grown.ValuePrefix(0).AsReadOnlySpan<float>()[0]);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void InterruptedDeviceAppendReleasesBothPrefixesAndRestartsAtZero(bool warm, bool failValue)
    {
        using CpuBackend backend = new();
        using KvCache cache = new(2, 1, 2, 8);
        using Tensor key = new(new TensorShape(1, 2, 1, 8), DType.F32);
        using Tensor value = new(key.Shape, DType.F32);
        using Tensor failingInput = new(key.Shape, DType.F32);
        key.AsSpan<float>().Fill(3);
        value.AsSpan<float>().Fill(5);

        void Step()
        {
            for (int i = 0; i < 2; i++) cache.AppendStep(backend, i, key, value);
            cache.AdvanceLength(1);
        }

        if (warm) Step();
        TraceFailure<OutOfMemoryException>(warm ? 2 : 1, failAt: 0, expected: failValue ? 4 : 3, () =>
        {
            cache.AppendStep(backend, 0, key, value);
            // The CPU concat touches its output before reading the final input. Inject there
            // to exercise rollback after storage is already live, including a partially grown layer.
            cache.AppendStep(backend, 1, failValue ? key : failingInput, failValue ? failingInput : value);
        }, failingInput);

        Assert.Equal(0, cache.CurrentLength);
        for (int i = 0; i < 2; i++)
        {
            Assert.Throws<InvalidOperationException>(() => cache.KeyPrefix(i));
            Assert.Throws<InvalidOperationException>(() => cache.ValuePrefix(i));
        }
        failingInput.AsSpan<float>().Fill(1);
        Step();
        Assert.Equal(1, cache.CurrentLength);
        Assert.Equal(3f, cache.KeyPrefix(1).AsReadOnlySpan<float>()[0]);
        Assert.Equal(5f, cache.ValuePrefix(1).AsReadOnlySpan<float>()[0]);
    }

    [Theory]
    [InlineData(32)]   // Creating the fallback itself fails before releasing the old cache.
    [InlineData(1024)] // The requested cache fails after the old cache was released.
    public void FailedEmptyReservationLeavesAUsableCacheAndCanRetry(int failedCapacity)
    {
        using CpuBackend backend = new();
        Dictionary<string, Tensor> weights = [];
        try
        {
            TinyQwen35Weights.AddTrunk(weights, "model.layers", "model.norm.weight", 16, 4, seed: 1);
            Qwen35HfConfig config = new()
            {
                HiddenSize = 16, NumLayers = 4, VocabSize = 0, NumHeads = 2, NumKvHeads = 2, HeadDim = 8,
                FullAttentionInterval = 4, LinearConvKernel = 4, LinearKeyHeadDim = 8, LinearValueHeadDim = 8,
                LinearNumKeyHeads = 2, LinearNumValueHeads = 2,
            };
            using Qwen35Model model = Qwen35Model.FromHuggingFace(weights, config, 32, prefix: "model", lmHeadKey: null);
            FixedKvCache original = model.ContextCache;
            Append(original, backend, layer: 3);
            Assert.Throws<InvalidOperationException>(() => model.ReserveContext(40, 0, backend));
            Assert.Same(original, model.ContextCache);
            Assert.Equal(1, original.CurrentLength);

            model.ResetState();
            TraceFailure<OutOfMemoryException>(failedCapacity, failAt: 2, expected: 1,
                () => model.ReserveContext(40, 0, backend));
            Assert.Equal(0, model.ContextCache.CurrentLength);
            Assert.Equal(model.BuiltContext, model.ContextCapacity);
            if (failedCapacity == 32) Assert.Same(original, model.ContextCache);
            else Assert.Throws<ObjectDisposedException>(() => original.Reset());
            model.ResetState();
            model.ReserveContext(8, 0, backend);
            Append(model.ContextCache, backend, layer: 3);
            model.ResetState();
            model.ReserveContext(40, 0, backend);
            Assert.Equal(1024, model.ContextCapacity);
            Append(model.ContextCache, backend, layer: 3);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    private static void Append(FixedKvCache cache, CpuBackend backend, int layer = 0)
    {
        using Tensor key = new(new TensorShape(1, 2, 1, 8), DType.F32);
        using Tensor value = new(key.Shape, DType.F32);
        key.AsSpan<float>().Fill(3);
        value.AsSpan<float>().Fill(5);
        cache.AppendStep(backend, layer, key, value);
        cache.AdvanceLength(1);
    }

    private static void TraceFailure<T>(int capacity, int failAt, int expected, Action action,
        Tensor? failOnRead = null) where T : Exception
    {
        CacheProbe probe = new(capacity, failAt, failOnRead);
        Assert.Null(Tensor.LifetimeProbe);
        Tensor.LifetimeProbe = probe;
        try { Assert.Throws<T>(action); }
        finally { Tensor.LifetimeProbe = null; }
        Assert.Equal(expected, probe.Created.Count);
        Assert.Equal(expected, probe.Disposals);
        Assert.All(probe.Created, t => Assert.Throws<ObjectDisposedException>(() => t.AsSpan<float>().Clear()));
    }

    private sealed class CacheProbe(int capacity, int failAt, Tensor? failOnRead) : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        internal List<Tensor> Created { get; } = [];
        internal int Disposals { get; private set; }

        public override void OnCreated(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId != _thread || tensor.Shape.Rank != 4 || tensor.Shape[2] != capacity) return;
            if (Created.Count + 1 == failAt) throw new OutOfMemoryException("Injected KV allocation failure");
            // The real constructor is lazy. Give its completed descriptors native storage so
            // this test detects accidental reliance on collection even with a live reference.
            tensor.AsSpan<float>().Clear();
            Created.Add(tensor);
        }

        public override void OnMaterializing(Tensor tensor)
        {
            if (ReferenceEquals(tensor, failOnRead)) throw new OutOfMemoryException("Injected KV concat failure");
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (Environment.CurrentManagedThreadId == _thread && Created.Contains(tensor)) Disposals++;
        }
    }
}
