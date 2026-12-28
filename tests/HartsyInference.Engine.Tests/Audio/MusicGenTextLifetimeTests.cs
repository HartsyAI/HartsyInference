using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Tests.PlacementChecks;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>MusicGen and AudioGen share the T5 handoff. Simulate promotion before the first failing layer.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class MusicGenTextLifetimeTests
{
    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    public void EncodeOrSyncFailureReleasesOnlyEncoderWeightsAndPreservesFirstError(bool duringEncode, bool failRelease)
    {
        using IBackend backend = DispatchProxy.Create<IBackend, TextBackend>();
        TextBackend probe = (TextBackend)backend;
        using Tensor other = Scalar(), encoder = Scalar();
        probe.Resident.Add(other);
        OutOfMemoryException failure = new("injected T5 failure");
        if (!duringEncode) probe.SyncError = failure;
        if (failRelease) probe.ReleaseError = new InvalidOperationException("injected release failure");
        Tensor? states = null;
        Assert.Same(failure, Assert.Throws<OutOfMemoryException>(() => MusicCatalog.EncodeMusicGenText(backend, [encoder], () =>
        {
            probe.Resident.Add(encoder);
            if (duringEncode) throw failure;
            return states = Scalar();
        })));
        Assert.Equal(duringEncode ? 0 : 1, probe.SyncCount);
        Assert.Equal(1, probe.ReleaseCount);
        Assert.Same(other, Assert.Single(probe.Resident));
        Assert.Equal(1f, encoder.AsReadOnlySpan<float>()[0]);
        if (!duringEncode) AssertDisposed(states!);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StatesPassToDecoderOnlyAfterSuccessfulRelease(bool failRelease)
    {
        using IBackend backend = DispatchProxy.Create<IBackend, TextBackend>();
        TextBackend probe = (TextBackend)backend;
        using Tensor encoder = Scalar(), states = Scalar();
        probe.Resident.Add(encoder);
        Tensor Encode() => MusicCatalog.EncodeMusicGenText(backend, [encoder], () => states);
        if (failRelease)
        {
            probe.ReleaseError = new InvalidOperationException("injected release failure");
            Assert.Same(probe.ReleaseError, Assert.Throws<InvalidOperationException>(() => Encode()));
            AssertDisposed(states);
        }
        else
        {
            Assert.Same(states, Encode());
            Assert.Equal(1f, states.AsReadOnlySpan<float>()[0]);
        }
        Assert.Equal(1, probe.SyncCount);
        Assert.Equal(1, probe.ReleaseCount);
        Assert.Empty(probe.Resident);
    }

    private static Tensor Scalar()
    {
        Tensor tensor = new(new TensorShape(1), DType.F32);
        tensor.AsSpan<float>()[0] = 1f;
        return tensor;
    }

    private static void AssertDisposed(Tensor states) =>
        Assert.Throws<ObjectDisposedException>(() => { _ = states.AsReadOnlySpan<float>()[0]; });

    public class TextBackend : DispatchProxy
    {
        internal HashSet<Tensor> Resident { get; } = [];
        internal int SyncCount { get; private set; }
        internal int ReleaseCount { get; private set; }
        internal Exception? SyncError { get; set; }
        internal Exception? ReleaseError { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case nameof(IBackend.Sync):
                    SyncCount++;
                    Assert.Equal(0, ReleaseCount);
                    if (SyncError is not null) throw SyncError;
                    return null;
                case nameof(IBackend.FreeWeights):
                    ReleaseCount++;
                    Resident.ExceptWith((IEnumerable<Tensor>)args![0]!);
                    if (ReleaseError is not null) throw ReleaseError;
                    return null;
                case nameof(IDisposable.Dispose):
                    return null;
                default:
                    throw new NotSupportedException(targetMethod?.Name);
            }
        }
    }
}
