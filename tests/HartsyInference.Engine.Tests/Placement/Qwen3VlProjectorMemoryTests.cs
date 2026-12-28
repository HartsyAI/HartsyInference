using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.Engine.Tests.Services;
using HartsyInference.LLM.Multimodal;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Compare the header forecast with native storage in the eager and lazy projector loader.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class Qwen3VlProjectorMemoryTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("hartsy-mmproj-").FullName;
    private string Sidecar => Path.Combine(_root, "mmproj-tiny.gguf");

    public void Dispose() => Directory.Delete(_root, recursive: true);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void HeaderCountsAllOwnedCopiesAndOnlyOverlappingSplitStorage(bool mixed)
    {
        string text = Path.Combine(_root, "text.gguf");
        File.WriteAllBytes(text, []);
        if (mixed) WriteMixed();
        else Qwen4TextPathTests.WriteTinyMmproj(Sidecar, 64);
        HybridMemoryProfile.Projector plan = HybridMemoryProfile.ReadProjector(text, images: false)!.Value;
        Assert.Equal(plan, HybridMemoryProfile.ReadProjector(text, images: true)!.Value);
        Assert.Equal(mixed ? (48 - 12) * sizeof(float) : 0L, plan.Temporary);

        using Allocations tracked = new();
        using Qwen3VlEncoder encoder = Qwen3VlEncoder.Load(Sidecar);
        Assert.Equal(plan.Owned, tracked.Bytes);
        Assert.Equal(plan.Owned + plan.Temporary, tracked.Peak);
        Assert.Equal(plan.Memory.Weights, encoder.DeviceWeights.Sum(static tensor => tensor.OwnedHostBytes));
        if (mixed)
        {
            Assert.Equal(128L * sizeof(float), plan.Owned);
            Assert.All(encoder.DeviceWeights.First().AsSpan<float>().ToArray(), value => Assert.Equal(3f, value));
            float[] starts = [.. encoder.DeviceWeights.Where(static tensor => tensor.ElementCount == 16)
                .Select(static tensor => tensor.AsSpan<float>()[0]).Order()];
            Assert.Equal(new float[] { 0, 16, 32 }, starts);
        }
        encoder.Dispose();
        Assert.Empty(tracked.Live);
    }

    [Theory]
    [InlineData(2)]  // F16 conversion after an F32 copy
    [InlineData(8)]  // third projection slice
    [InlineData(12)] // patch sum after rank-2 ownership transfer
    public void InterruptedLoadReleasesThePartialTowerAndAllowsRetry(int failAt)
    {
        WriteMixed();
        using Allocations tracked = new(failAt);
        OutOfMemoryException error = Assert.Throws<OutOfMemoryException>(() => Qwen3VlEncoder.Load(Sidecar));
        Assert.Equal("Injected sidecar failure", error.Message);
        Assert.Empty(tracked.Live);
        using (Qwen3VlEncoder retry = Qwen3VlEncoder.Load(Sidecar))
            Assert.NotEmpty(retry.DeviceWeights);
        Assert.Empty(tracked.Live);
    }

    [Fact]
    public void FailedQuantizedConversionReleasesOnlyItsDestination()
    {
        using Tensor source = new(new TensorShape(32), DType.Q8_0);
        source.AsSpan<byte>().Clear();
        foreach (DType target in new[] { DType.F32, DType.F16, DType.BF16 })
        {
            using Allocations tracked = new(1);
            OutOfMemoryException error = Assert.Throws<OutOfMemoryException>(() => GgufDequantizer.Dequantize(source, target));
            Assert.Equal("Injected sidecar failure", error.Message);
            Assert.Empty(tracked.Live);
            using (Tensor retry = GgufDequantizer.Dequantize(source, target))
                Assert.Equal(target, retry.DType);
            Assert.Empty(tracked.Live);
        }
    }

    private void WriteMixed()
    {
        using Tensor first = new(new TensorShape(4, 3, 1, 1), DType.F32);
        using Tensor second = new(first.Shape, DType.F16);
        using Tensor qkv = new(new TensorShape(12, 4), DType.F16);
        using Tensor bias = new(new TensorShape(12), DType.F32);
        using Tensor up = new(new TensorShape(8, 4), DType.F32);
        first.AsSpan<float>().Fill(1);
        second.AsSpan<Half>().Fill((Half)2);
        for (int i = 0; i < 48; i++) qkv.AsSpan<Half>()[i] = (Half)i;
        using GgufWriter writer = new(Sidecar);
        writer.SetMetadata("general.architecture", "clip");
        writer.SetMetadata("clip.projector_type", "qwen3vl_merger");
        writer.SetMetadata("clip.vision.embedding_length", 4u);
        writer.SetMetadata("clip.vision.block_count", 1u);
        writer.SetMetadata("clip.vision.attention.head_count", 1u);
        writer.SetMetadata("clip.vision.feed_forward_length", 8u);
        writer.SetMetadata("clip.vision.patch_size", 1u);
        writer.SetMetadata("clip.vision.image_size", 8u);
        writer.AddTensor("v.patch_embd.weight", first);
        writer.AddTensor("v.patch_embd.weight.1", second);
        writer.AddTensor("v.blk.0.attn_qkv.weight", qkv);
        writer.AddTensor("v.blk.0.attn_qkv.bias", bias);
        writer.AddTensor("v.blk.0.ffn_up.weight", up);
        writer.Flush();
    }

    private sealed class Allocations : TensorLifetimeProbe, IDisposable
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private readonly int _failAt;
        private int _allocations;
        internal HashSet<Tensor> Live { get; } = [];
        internal long Bytes => Live.Sum(static tensor => tensor.OwnedHostBytes);
        internal long Peak { get; private set; }

        internal Allocations(int failAt = 0)
        {
            _failAt = failAt;
            Assert.Null(Tensor.LifetimeProbe);
            Tensor.LifetimeProbe = this;
        }

        public override void OnCreated(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId == _thread) Live.Add(tensor);
        }

        public override void OnMaterializing(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId != _thread) return;
            if (++_allocations == _failAt) throw new OutOfMemoryException("Injected sidecar failure");
            Peak = Math.Max(Peak, Bytes + Tensor.ComputeByteSize(tensor.Shape, tensor.DType));
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (Environment.CurrentManagedThreadId == _thread) Live.Remove(tensor);
        }

        public void Dispose() => Tensor.LifetimeProbe = null;
    }
}
