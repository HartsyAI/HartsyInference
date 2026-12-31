using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Single-slot ownership, mismatches and worker failures independent of a checkpoint.</summary>
public sealed class Magi2ReadAheadTests
{
    [Fact]
    public void LimitsOutstandingReadsAndTransfersOwnership()
    {
        using TensorReadAhead<int> reader = new(Read);
        reader.Start(7);
        Assert.Throws<InvalidOperationException>(() => reader.Start(8));
        Assert.Throws<InvalidOperationException>(() => reader.Take(8));
        using Tensor first = reader.Take(7);
        Assert.False(reader.Pending);
        Assert.Throws<InvalidOperationException>(() => reader.Take(7));
        reader.Start(8);
        using Tensor second = reader.Take(8);
        reader.Dispose();
        reader.Dispose();
        Assert.Equal(7, first.AsReadOnlySpan<int>()[0]);
        Assert.Equal(8, second.AsReadOnlySpan<int>()[0]);
        Assert.Throws<ObjectDisposedException>(() => reader.Start(9));
    }

    [Fact]
    public void ReadFailureReturnsToConsumerAndClearsSlot()
    {
        using TensorReadAhead<int> reader = new(key => key == 0 ? throw new EndOfStreamException("short read") : Read(key));
        reader.Start(0);
        Assert.Throws<EndOfStreamException>(() => reader.Take(0));
        reader.Start(1);
        using Tensor recovered = reader.Take(1);
        Assert.Equal(1, recovered.AsReadOnlySpan<int>()[0]);
    }

    [Fact]
    public void DisposingAfterCancellationReleasesUnclaimedProjection()
    {
        using ManualResetEventSlim loaded = new();
        using Tensor unclaimed = Read(42);
        using TensorReadAhead<int> reader = new(_ =>
        {
            loaded.Set();
            return unclaimed;
        });
        reader.Start(42);
        Assert.True(loaded.Wait(TimeSpan.FromSeconds(10)));
        reader.Dispose();
        Assert.Equal(0, unclaimed.OwnedHostBytes);
        Assert.Throws<ObjectDisposedException>(() => reader.Take(42));
    }

    private static Tensor Read(int key)
    {
        Tensor tensor = new(new TensorShape(1), DType.I32);
        tensor.AsSpan<int>()[0] = key;
        return tensor;
    }
}
