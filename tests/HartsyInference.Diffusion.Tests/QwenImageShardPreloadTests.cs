using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

[Trait("Category", "SyntheticSmoke")]
public sealed class QwenImageShardPreloadTests
{
    private sealed class Admission(Action release) : IDisposable
    {
        public void Dispose() => release();
    }

    public class Stage : DispatchProxy
    {
        internal HashSet<Tensor> Held { get; } = new(ReferenceEqualityComparer.Instance);
        internal Exception? UploadError { get; set; }
        internal bool CleanupError { get; set; }
        internal int Releases { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case nameof(IBackend.PreloadWeights):
                    Held.UnionWith((IEnumerable<Tensor>)args![0]!);
                    if (UploadError is not null) throw UploadError;
                    return null;
                case nameof(IBackend.FreeWeights):
                    Releases++;
                    Held.ExceptWith((IEnumerable<Tensor>)args![0]!);
                    if (CleanupError) throw new InvalidOperationException("Secondary cleanup failure.");
                    return null;
                case nameof(IBackend.TrimMemoryPool):
                    return null;
                default:
                    throw new InvalidOperationException(targetMethod?.Name);
            }
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PartialUploadRollsBackAllAttemptedRangesBeforeReleasingTheClaim(bool failLast)
    {
        using Tensor shared = new(new TensorShape(1), DType.F32);
        using Tensor first = new(new TensorShape(1), DType.F32);
        using Tensor middle = new(new TensorShape(1), DType.F32);
        using Tensor last = new(new TensorShape(1), DType.F32);
        using Tensor unrelated = new(new TensorShape(1), DType.F32);
        Tensor[] blocks = [first, middle, last];
        IBackend a = DispatchProxy.Create<IBackend, Stage>();
        IBackend b = DispatchProxy.Create<IBackend, Stage>();
        IBackend c = DispatchProxy.Create<IBackend, Stage>();
        Stage primary = (Stage)a, secondary = (Stage)b, final = (Stage)c;
        secondary.Held.Add(unrelated);
        DitShardStage[] stages = [new(a, 0, 1), new(b, 1, 2), new(c, 2, 3)];
        Stage failing = failLast ? final : secondary;
        OutOfVramException original = new("Simulated stage OOM.");
        failing.UploadError = original;
        failing.CleanupError = true;
        List<int> heldWhenReleased = [];
        void Upload() => QwenImagePipeline.PreloadShards(a, stages, () => [shared], (start, end) => blocks[start..end],
            () => new Admission(() => heldWhenReleased.Add(primary.Held.Count + secondary.Held.Count + final.Held.Count)));

        Assert.Same(original, Assert.Throws<OutOfVramException>(Upload));
        Assert.Equal(1, Assert.Single(heldWhenReleased));
        Assert.Same(unrelated, Assert.Single(secondary.Held));
        Assert.Equal(2, primary.Releases);
        Assert.Equal(1, secondary.Releases);
        Assert.Equal(failLast ? 1 : 0, final.Releases);

        failing.UploadError = null;
        failing.CleanupError = false;
        Upload();
        Assert.Equal(5, heldWhenReleased[1]);
        Assert.True(primary.Held.SetEquals([shared, first]));
        Assert.True(secondary.Held.SetEquals([unrelated, middle]));
        Assert.Same(last, Assert.Single(final.Held));
    }

    [Fact]
    public void RefusedAdmissionDoesNotReleaseExistingWeights()
    {
        using Tensor prior = new(new TensorShape(1), DType.F32);
        IBackend backend = DispatchProxy.Create<IBackend, Stage>();
        Stage stage = (Stage)backend;
        stage.Held.Add(prior);
        Assert.Throws<OutOfVramException>(() => QwenImagePipeline.PreloadShards(backend, [new(backend, 0, 1)],
            () => [prior], (_, _) => [], () => throw new OutOfVramException("No room.")));
        Assert.Equal(0, stage.Releases);
        Assert.Same(prior, Assert.Single(stage.Held));
    }
}
