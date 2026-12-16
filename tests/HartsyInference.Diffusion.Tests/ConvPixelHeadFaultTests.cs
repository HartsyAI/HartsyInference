using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Tests.Shared;
using Xunit;
using static HartsyInference.Diffusion.Tests.TinyWanCheckpoint;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The pixel head's last layers are the memory peak of a pixel model, so a caller may catch an out-of-memory there and retry
/// with smaller chunks. Each test fails every allocation, or every backend operation, in turn and checks that nothing stays behind.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class ConvPixelHeadFaultTests
{
    private const int Width = 6, Frames = 3, Height = 2, Columns = 2;

    [Fact]
    public void BuildingTheHeadReleasesEveryCopyOnEveryFault()
    {
        using HeadTensors tensors = new(Width);
        FaultPathLeakTests.SweepEveryEvent(() =>
        {
            using ConvPixelHead head = new(Width, tensors.Build());
        }, minEvents: 10);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void RenderingReleasesEveryTensorOnEveryFailedAllocation(int framesPerChunk)
    {
        using CpuBackend backend = new();
        using HeadTensors tensors = new(Width);
        FaultPathLeakTests.SweepEveryEvent(() =>
        {
            using ConvPixelHead head = new(Width, tensors.Build()) { FramesPerChunk = framesPerChunk };
            using Tensor output = head.Forward(backend, tensors.Hidden, tensors.Embedding, (Frames, Height, Columns));
        }, minEvents: 40);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void RenderingReleasesEveryTensorOnEveryFailedOperation(int framesPerChunk)
    {
        using CpuBackend cpu = new();
        using HeadTensors tensors = new(Width);
        int operations = Run(failAt: 0);
        Assert.True(operations >= 20, $"only {operations} operations were watched");
        for (int n = 1; n <= operations; n++) Run(n);

        int Run(int failAt)
        {
            IBackend proxy = DispatchProxy.Create<IBackend, FailingOperation>();
            FailingOperation watch = (FailingOperation)(object)proxy;
            (watch.Inner, watch.FailAt) = (cpu, failAt);
            IBackend backend = ForwardingBackend.Create(cpu, intercept: proxy, intercepted: FailingOperation.Names);
            using TensorFaultProbe probe = new();
            using (ConvPixelHead head = new(Width, tensors.Build()) { FramesPerChunk = framesPerChunk })
            {
                void Render() => head.Forward(backend, tensors.Hidden, tensors.Embedding, (Frames, Height, Columns)).Dispose();
                if (failAt == 0) Render();
                else Assert.Throws<InjectedTensorFault>(Render);
            }
            Assert.True(probe.Leaks().Count == 0, $"operation {failAt}: {string.Join(Environment.NewLine, probe.Leaks())}");
            return watch.Calls;
        }
    }

    [Fact]
    public void ATransformerReleasesItsTokensWhenTheHeadFails()
    {
        using CpuBackend backend = new();
        using TinyWanCheckpoint checkpoint = new(inChannels: 3, patchHeight: 4, patchWidth: 4, withProjection: false);
        using Tensor frames = IrisZTestData.Random(new Random(11), 1, 3, Frames, 8, 8);
        using Tensor text = IrisZTestData.Random(new Random(12), 5, TextDim);
        FailingHead head = new();
        using WanVideoTransformer transformer = new(ConvPixelHeadTests.PixelConfig) { OutputHead = head };
        transformer.LoadWeights(checkpoint.Weights);
        using TensorFaultProbe probe = new();

        Assert.Throws<InjectedTensorFault>(() => transformer.Forward(backend, frames, text, 300f));

        // The transformer keeps its rotary tables and text projection for the next forward; what it made for the head must be gone.
        Assert.Equal(2, head.Received.Count);
        Assert.All(head.Received, tensor => Assert.Equal(1, probe.Created.Single(record => ReferenceEquals(record.Tensor, tensor)).Disposals));
    }

    private sealed class FailingHead : IDitOutputHead
    {
        public List<Tensor> Received { get; } = [];

        public (int T, int H, int W) Upsample => (1, 4, 4);

        public Tensor Forward(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid)
        {
            Received.AddRange([hidden, timestepEmbedding]);
            throw new InjectedTensorFault("the head");
        }

        public IEnumerable<Tensor> EnumerateWeights() => [];
    }

    /// <summary>Counts the operations named in <see cref="Names"/> and throws in place of one of them.</summary>
    public class FailingOperation : DispatchProxy
    {
        internal static readonly HashSet<string> Names =
        [
            nameof(IBackend.Transpose2D), nameof(IBackend.SliceRows), nameof(IBackend.AccumulateStrided), nameof(IBackend.Silu),
            nameof(IBackend.Permute0213), nameof(IBackend.ConvTranspose2d), nameof(IBackend.BuildPaddedFrames), nameof(IBackend.Conv2D),
            nameof(IBackend.TryConv3DFrameMajor), nameof(IBackend.CopyStrided),
        ];

        internal IBackend? Inner { get; set; }

        internal int FailAt { get; set; }

        internal int Calls { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (++Calls == FailAt) throw new InjectedTensorFault(targetMethod!.Name);
            return targetMethod!.Invoke(Inner, args);
        }
    }

    /// <summary>Random weights and inputs, owned by the test.</summary>
    private sealed class HeadTensors : IDisposable
    {
        private readonly List<Tensor> _all = [];
        private readonly Random _random = new(5);
        private readonly ConvPixelHeadWeights _weights;

        public HeadTensors(int width)
        {
            _weights = new ConvPixelHeadWeights(Make(width, width, 3, 1, 1), Make(width),
                [new(Make(width, width, 2, 2), Make(width), Make(5, width, 3, 3, 3), Make(5)), new(Make(5, 5, 1, 2, 2), null, Make(4, 5, 3, 3, 3), null)],
                Make(3, 4, 3, 1, 1), Make(3));
            Hidden = Make(Frames * Height * Columns, width);
            Embedding = Make(Frames, width);
        }

        public Tensor Hidden { get; }

        public Tensor Embedding { get; }

        public ConvPixelHeadWeights Build() => _weights;

        public void Dispose() => _all.ForEach(tensor => tensor.Dispose());

        private Tensor Make(params long[] dims)
        {
            Tensor tensor = IrisZTestData.Random(_random, dims);
            _all.Add(tensor);
            return tensor;
        }
    }
}
