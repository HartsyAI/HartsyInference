using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using HartsyInference.Vision.Segmentation.Sam3;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Checkpoint and widening lifetimes before any SAM 3 inference. Process counters run alone.</summary>
[Collection(HostMemoryCountersCollection.Name)]
public sealed class Sam3WeightOwnershipTests
{
    [Fact]
    public void AliasesAcrossComponentsShareOneCastAndTheLoaderKeepsItsOriginals()
    {
        using Tensor half = new(new TensorShape(2), DType.F16);
        using Tensor full = new(new TensorShape(2), DType.F32);
        half.AsSpan<Half>().Fill((Half)3);
        full.AsSpan<float>().Fill(5);
        Tensor widened;
        using (Sam3WeightAccess casts = new())
        {
            IReadOnlyDictionary<string, Tensor> first = casts.Bind(new Dictionary<string, Tensor> { ["weight"] = half });
            IReadOnlyDictionary<string, Tensor> second = casts.Bind(new Dictionary<string, Tensor> { ["alias"] = half, ["bias"] = full });
            widened = Sam3WeightAccess.Require(first, "weight", 2);
            Assert.Same(widened, Sam3WeightAccess.Require(second, "alias", 2));
            Assert.Same(full, Sam3WeightAccess.Require(second, "bias", 2));
            Assert.Equal(3f, widened.AsReadOnlySpan<float>()[0]);
            Assert.Throws<InvalidDataException>(() => Sam3WeightAccess.Require(second, "alias", 3));
        }
        Assert.Throws<ObjectDisposedException>(() => widened.AsReadOnlySpan<float>().ToArray());
        Assert.Equal((Half)3, half.AsReadOnlySpan<Half>()[0]);
        Assert.Equal(5f, full.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void FailedTextEncoderConstructionReleasesTheAlreadyBoundEmbedding()
    {
        Sam3Config config = new() { TextWidth = 4, TextHeads = 1, TextVocabSize = 2, TextContextLength = 3 };
        using Tensor embedding = new(new TensorShape(2, 4), DType.BF16);
        embedding.AsSpan<ushort>().Clear();
        long before = NativeBuffer.LiveBytes;
        using (Sam3WeightAccess casts = new())
        {
            IReadOnlyDictionary<string, Tensor> group = casts.Bind(new Dictionary<string, Tensor>
            {
                ["encoder.token_embedding.weight"] = embedding,
                ["encoder.positional_embedding"] = embedding,
            });
            Assert.Throws<InvalidDataException>(() => new Sam3TextEncoder(config, group));
            Assert.Equal(before + 8 * sizeof(float), NativeBuffer.LiveBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(16, embedding.OwnedHostBytes);
    }

    [Fact]
    public void PartialSafetensorsCopyRollsBackAndTheSuccessfulCopyOutlivesItsMapping()
    {
        string path = Path.GetTempFileName();
        try
        {
            using Tensor weight = new(new TensorShape(2), DType.F16);
            weight.AsSpan<Half>().Fill((Half)2);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["first"] = weight, ["second"] = weight });
            long mapped = MmapHandle.LiveMappedBytes, native = NativeBuffer.LiveBytes;
            using AnyFormatCheckpointLoader loader = new();
            FailSecondCopy probe = new();
            Assert.Null(Tensor.LifetimeProbe);
            Tensor.LifetimeProbe = probe;
            try
            {
                Assert.Throws<OutOfMemoryException>(() => loader.Load(path));
            }
            finally
            {
                Tensor.LifetimeProbe = null;
            }
            Assert.Equal(2, probe.Released);
            Assert.Equal(native, NativeBuffer.LiveBytes);
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
            Assert.False(loader.WasSafeTensors);
            loader.Load(path);
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
            Dictionary<string, Tensor> copies = loader.GetAllTensors();
            Assert.NotSame(copies["first"], copies["second"]);
            Assert.Equal((Half)2, copies["second"].AsReadOnlySpan<Half>()[0]);
            loader.Dispose();
            Assert.Equal(native, NativeBuffer.LiveBytes);
        }
        finally { File.Delete(path); }
    }

    [RealWeightsFact("HARTSY_SAM3_CHECKPOINT")]
    [Trait("Category", "Integration")]
    public void LocalCheckpointReleasesNativeStorageWithoutAForwardOrCollection()
    {
        long before = NativeBuffer.LiveBytes, mapped = MmapHandle.LiveMappedBytes;
        using (Sam3Pipeline.Load(new Sam3Config(), Environment.GetEnvironmentVariable("HARTSY_SAM3_CHECKPOINT")!))
        {
            Assert.True(NativeBuffer.LiveBytes > before);
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
    }

    private sealed class FailSecondCopy : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private readonly HashSet<Tensor> _owned = new(ReferenceEqualityComparer.Instance);
        private int _materialized;
        internal int Released { get; private set; }

        public override void OnCreated(Tensor tensor)
        {
            if (_thread == Environment.CurrentManagedThreadId) _owned.Add(tensor);
        }

        public override void OnMaterializing(Tensor tensor)
        {
            if (_thread == Environment.CurrentManagedThreadId && _owned.Contains(tensor) && ++_materialized == 2)
                throw new OutOfMemoryException("Injected SAM 3 checkpoint copy failure.");
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (_thread == Environment.CurrentManagedThreadId && _owned.Remove(tensor)) Released++;
        }
    }
}
