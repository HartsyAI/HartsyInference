using System.Reflection;
using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.SpectroStream;

public sealed class SpectroStreamFillFailureTests
{
    [Theory]
    [InlineData(3)] // First transposed tail, after two input histories.
    [InlineData(4)] // First causal history after that tail.
    public void FailedFillReleasesCurrentAndEarlierBuffersAndAllowsRetry(int failAt)
    {
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny, SpectroStreamFixtures.TinyWeights);
        using IBackend backend = DispatchProxy.Create<IBackend, FillProbe>();
        FillProbe probe = (FillProbe)backend;
        probe.FailAt = failAt;

        Assert.Throws<OutOfMemoryException>(() => decoder.CreateStream(backend));
        Assert.Equal(failAt, probe.Buffers.Count);
        Assert.All(probe.Buffers, AssertDisposed);

        probe.Buffers.Clear();
        probe.FailAt = 0;
        using (SpectroStreamDecoderStream stream = decoder.CreateStream(backend))
        {
            Assert.True(probe.Buffers.Count > failAt);
            Assert.All(probe.Buffers, tensor => Assert.Equal(0f, tensor.AsReadOnlySpan<float>()[0]));
        }
        Assert.All(probe.Buffers, AssertDisposed);
    }

    private static void AssertDisposed(Tensor tensor) =>
        Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsReadOnlySpan<float>()[0]; });

    public class FillProbe : DispatchProxy
    {
        internal int FailAt { get; set; }
        internal List<Tensor> Buffers { get; } = [];

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == nameof(IDisposable.Dispose)) return null;
            if (targetMethod?.Name != nameof(IBackend.Fill)) throw new NotSupportedException(targetMethod?.Name);
            Tensor buffer = (Tensor)args![0]!;
            buffer.AsSpan<float>().Fill((float)args[1]!);
            Buffers.Add(buffer);
            if (Buffers.Count == FailAt) throw new OutOfMemoryException("Injected failure after materializing the buffer.");
            return null;
        }
    }
}
