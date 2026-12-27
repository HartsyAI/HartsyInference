using System.Reflection;
using HartsyInference.Audio.Models.Codecs.Mimi;
using HartsyInference.Audio.Models.Kyutai;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.Audio.Tests.Kyutai;

[CollectionDefinition(nameof(KyutaiWeightCounters), DisableParallelization = true)]
public sealed class KyutaiWeightCounters;

[Collection(nameof(KyutaiWeightCounters))]
public sealed class KyutaiWeightTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CancellationBeforeFirstFrameReturnsAnyCrossCache(bool preCancelled)
    {
        using CancellationTokenSource stop = new();
        using IBackend backend = DispatchProxy.Create<IBackend, FrameBackend>();
        FrameBackend proxy = (FrameBackend)backend;
        if (preCancelled) stop.Cancel();
        else proxy.CancelProjection = stop;
        using MoshiTtsGenerator generator = new();
        using Tensor cross = new(new TensorShape(1, 1, MoshiTtsGenerator.Dim), DType.F32);
        using Tensor sum = new(cross.Shape, DType.F32);
        long before = Baseline();
        bool emitted = false;
        OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
            generator.GenerateCore(stop.Token, backend, new KyutaiTextScheduler(), [], cross, sum,
                maxFrames: 2, audioTemp: 0.6f, seed: 42, onValidFrame: _ => emitted = true));
        Assert.Equal(stop.Token, error.CancellationToken);
        Assert.Equal(!preCancelled, proxy.Projected);
        Assert.False(emitted);
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void CrossCallbackSeesCompletedAllocationsAndReleasesThemOnRefusal()
    {
        const int rows = 2, maxFrames = 4;
        const long perRow = 2L * 16 * MoshiTransformer.Dim * sizeof(float);
        using IBackend backend = DispatchProxy.Create<IBackend, FrameBackend>();
        using MoshiTtsGenerator generator = new();
        using Tensor cross = new(new TensorShape(1, rows, MoshiTransformer.Dim), DType.F32);
        using Tensor sum = new(new TensorShape(1, 1, MoshiTransformer.Dim), DType.F32);
        long before = Baseline();
        InvalidOperationException refusal = new("injected refusal");
        Assert.Same(refusal, Assert.Throws<InvalidOperationException>(() =>
            generator.GenerateCore(default, backend, new KyutaiTextScheduler(), [], cross, sum,
                maxFrames: maxFrames, audioTemp: 0.6f, seed: 42,
                onCrossReady: frames =>
                {
                    Assert.Equal(maxFrames, frames);
                    Assert.Equal(before + rows * perRow, NativeBuffer.LiveBytes);
                    throw refusal;
                },
                onSelfReady: _ => Assert.Fail("The first step cannot run after refusal"))));
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void FixedSelfCacheMaterializesOnFirstCpuAppendPerLayer()
    {
        const int rows = 5;
        const long layerBytes = 2L * rows * MoshiTransformer.Dim * sizeof(float);
        using CpuBackend cpu = new();
        using Tensor step = new(new TensorShape(1, MoshiTransformer.Heads, 1, MoshiTransformer.HeadDim), DType.F32);
        step.AsSpan<float>().Clear();
        long before = Baseline();
        using (FixedKvCache cache = new(16, 1, MoshiTransformer.Heads, MoshiTransformer.HeadDim, rows))
        {
            Assert.Equal(before, NativeBuffer.LiveBytes);
            for (int i = 0; i < 16; i++)
            {
                cache.AppendStep(cpu, i, step, step);
                Assert.Equal(before + (i + 1) * layerBytes, NativeBuffer.LiveBytes);
            }
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void FailedStepReleasesConditioningTemporaryWithoutTakingTheFrame()
    {
        using IBackend backend = DispatchProxy.Create<IBackend, FrameBackend>();
        using MoshiTtsGenerator generator = new();
        using Tensor frame = new(new TensorShape(1, 1, MoshiTtsGenerator.Dim), DType.F32);
        using Tensor sum = new(frame.Shape, DType.F32);
        using MoshiTransformer.CrossKvCache cross = new(1, 1);
        using FixedKvCache self = new(numLayers: 1, batch: 1, numKvHeads: 1, headDim: 8, maxSequenceLength: 2);
        long before = Baseline();
        OutOfMemoryException error = Assert.Throws<OutOfMemoryException>(() =>
            generator.StepText(backend, frame, sum, cross, self, 0, out _));
        Assert.Equal("conditioning failed", error.Message);
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(MoshiTtsGenerator.Dim, frame.AsSpan<float>().Length);
        Assert.Equal(MoshiTtsGenerator.Dim, sum.AsSpan<float>().Length);
    }

    [Fact]
    public void FailedSharedProjectionReleasesOutputButKeepsItsInputs()
    {
        using IBackend backend = DispatchProxy.Create<IBackend, FrameBackend>();
        ((FrameBackend)backend).FailProjection = true;
        using Tensor input = new(new TensorShape(1, 1, 2), DType.F32);
        using Tensor weight = new(new TensorShape(2, 2), DType.F32);
        input.AsSpan<float>().Fill(1);
        weight.AsSpan<float>().Fill(2);
        long before = Baseline();
        Assert.Throws<OutOfMemoryException>(() => WhisperOps.ProjectLinear(backend, input, weight, null, 1, 1, 2, 2));
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(1f, input.AsSpan<float>()[0]);
        Assert.Equal(2f, weight.AsSpan<float>()[0]);
    }

    public class FrameBackend : DispatchProxy
    {
        internal CancellationTokenSource? CancelProjection { get; set; }
        internal bool Projected { get; private set; }
        internal bool FailProjection { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "Dispose":
                    return null;
                case "Permute0213":
                    ((Tensor)args![0]!).AsSpan<float>().Clear();
                    return null;
                case "Linear":
                    if (FailProjection)
                    {
                        ((Tensor)args![0]!).AsSpan<float>().Clear();
                        throw new OutOfMemoryException("projection failed");
                    }
                    Projected = true;
                    CancelProjection?.Cancel();
                    return null;
                case "Add":
                    throw new OutOfMemoryException("conditioning failed");
                default:
                    throw new NotSupportedException(targetMethod?.Name);
            }
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SplitsCopyOnlyTheirRowsAndNeverOwnTheSource(bool half)
    {
        using Tensor data = new(new TensorShape(3, 2), DType.F32);
        for (int i = 0; i < 6; i++) data.AsSpan<float>()[i] = i;
        using Tensor packed = data.CastTo(half ? DType.F16 : DType.F32);
        long before = Baseline();
        using (MoshiWeights weights = new())
        {
            Tensor projection = weights.Rows(packed, 1, 2, 2);
            Assert.Equal(new float[] { 2, 3, 4, 5 }, projection.AsReadOnlySpan<float>().ToArray());
            Assert.Equal(before + 4 * sizeof(float), NativeBuffer.LiveBytes);
            Assert.Throws<InvalidDataException>(() => weights.Rows(packed, 1, 2, 3));
            Tensor flattened = weights.Flatten(packed, 6);
            Assert.Equal(5f, flattened.AsReadOnlySpan<float>()[5]);
            Assert.Equal(before + 10 * sizeof(float), NativeBuffer.LiveBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(6 * (half ? 2 : 4), packed.AsReadOnlySpan<byte>().Length);
    }

    [Fact]
    public void InvalidLaterCodebookLeavesOnlyEarlierReconstructedEmbeddingsToRelease()
    {
        const string sem = "quantizer.semantic_residual_vector_quantizer.layers.0.codebook.";
        const string acoustic = "quantizer.acoustic_residual_vector_quantizer.layers.0.codebook.";
        using Tensor sum = new(new TensorShape(2, 2), DType.F16);
        using Tensor usage = new(new TensorShape(2), DType.F16);
        using Tensor shortSum = new(new TensorShape(1, 2), DType.F16);
        using Tensor shortUsage = new(new TensorShape(1), DType.F16);
        sum.AsSpan<Half>().Fill((Half)6);
        usage.AsSpan<Half>().Fill((Half)3);
        Dictionary<string, Tensor> table = new()
        {
            [sem + "embed_sum"] = sum, [sem + "cluster_usage"] = usage,
            [acoustic + "embed_sum"] = shortSum, [acoustic + "cluster_usage"] = shortUsage,
        };
        long before = Baseline();
        Mimi codec = new(new MimiConfig { AcousticCodebooks = 1, CodebookDim = 2 });
        Assert.Throws<InvalidDataException>(() => codec.LoadWeights(table, expectedCodebookSize: 2));
        using (Tensor embedding = Assert.Single(codec.EnumerateWeights(includePartialEncoder: true)))
        {
            Assert.Equal(2f, embedding.AsReadOnlySpan<float>()[0]);
            Assert.Equal(before + 4 * sizeof(float), NativeBuffer.LiveBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal((Half)6, sum.AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)3, usage.AsReadOnlySpan<Half>()[0]);
    }

    private static long Baseline()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        return NativeBuffer.LiveBytes;
    }
}
