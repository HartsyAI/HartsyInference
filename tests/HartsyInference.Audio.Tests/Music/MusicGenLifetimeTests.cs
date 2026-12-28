using System.Reflection;
using HartsyInference.Audio.Models.Codecs.EnCodec;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>One tiny decoder block with real CPU operations. Every trial stops before the unloaded codec.</summary>
public sealed class MusicGenLifetimeTests
{
    private sealed class Fixture : IDisposable
    {
        private readonly Tensor _square = new(new TensorShape(8, 8), DType.F32);
        private readonly Tensor _bias = new(new TensorShape(8), DType.F32);
        private readonly Tensor _up = new(new TensorShape(32, 8), DType.F32);
        private readonly Tensor _down = new(new TensorShape(8, 32), DType.F32);
        internal Tensor Embedding { get; } = new(new TensorShape(9, 8), DType.F32);
        internal Tensor Text { get; } = new(new TensorShape(1, 2, 8), DType.F32);
        internal MusicGenPipeline Pipeline { get; }

        internal Fixture()
        {
            MusicGenConfig config = new()
            {
                Hidden = 8, NumLayers = 1, NumHeads = 1, TextDim = 8, NumCodebooks = 1,
                CodebookSize = 8, SpecialToken = 8, DelayPattern = [0], CodecFrameRate = 2,
            };
            MusicGenDecoder decoder = new(config);
            Dictionary<string, Tensor> weights = new()
            {
                ["embed_tokens.0.weight"] = Embedding, ["enc_to_dec_proj.weight"] = _square,
                ["lm_heads.0.weight"] = _square, ["layer_norm.weight"] = _bias, ["layer_norm.bias"] = _bias,
                ["layers.0.fc1.weight"] = _up, ["layers.0.fc2.weight"] = _down,
            };
            foreach (string name in new[] { "self_attn", "encoder_attn", "final" })
            {
                weights[$"layers.0.{name}_layer_norm.weight"] = _bias;
                weights[$"layers.0.{name}_layer_norm.bias"] = _bias;
            }
            foreach (string name in new[] { "self_attn", "encoder_attn" })
                foreach (string projection in new[] { "q", "k", "v", "out" })
                    weights[$"layers.0.{name}.{projection}_proj.weight"] = _square;
            decoder.LoadWeights(weights, "");
            Pipeline = new MusicGenPipeline(config, decoder, new EnCodec(EnCodecConfig.EnCodec32kHz));
        }

        public void Dispose()
        {
            Pipeline.Dispose();
            Text.Dispose();
            Embedding.Dispose();
            _square.Dispose();
            _bias.Dispose();
            _up.Dispose();
            _down.Dispose();
        }
    }

    private sealed class CaptureInvalidatedException : Exception, IGraphCaptureError
    {
        public bool CanRetryEagerly => true;
    }

    /// <summary>Observe the actual cache tensors and simulate a backend that can fail after a partial upload.</summary>
    public class Counter : DispatchProxy
    {
        internal IBackend Cpu = null!;
        internal readonly HashSet<Tensor> Resident = [];
        internal readonly HashSet<Tensor> Buffers = [];
        internal object? Owner;
        internal object? ReadyGraph, ReplayedGraph;
        internal readonly List<object?> ResetOwners = [];
        internal readonly List<int> KvOffsets = [];
        internal bool FailCaptureBody, FailCaptureEnd;
        internal Exception? CaptureFailure;
        private bool _capturing;
        internal int Reads, Captures, Releases;
        internal int Resets => ResetOwners.Count;
        internal bool FailUpload;
        internal Action? OnRead;

        internal static (IBackend Backend, Counter Probe) Over(IBackend cpu)
        {
            IBackend intercept = Create<IBackend, Counter>();
            Counter probe = (Counter)intercept;
            probe.Cpu = cpu;
            IBackend backend = ForwardingBackend.Create(cpu, intercept: intercept, intercepted: new HashSet<string>
            {
                "get_StepGraphSupported", "get_GraphDecodeSupported", "get_StepGraphOwner", "set_StepGraphOwner",
                "get_StepGraphReady", nameof(IBackend.StepGraphBegin), nameof(IBackend.StepGraphEndAndLaunch), nameof(IBackend.StepGraphLaunch),
                nameof(IBackend.StepGraphReset), nameof(IBackend.IsWeightResident), nameof(IBackend.PreloadWeights),
                nameof(IBackend.FreeWeights), nameof(IBackend.ReadResidentInto), nameof(IBackend.KvCacheAppendDev),
            });
            return (backend, probe);
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod!.Name)
            {
                case "get_StepGraphSupported":
                case "get_GraphDecodeSupported": return true;
                case "get_StepGraphOwner": return Owner;
                case "set_StepGraphOwner": Owner = args![0]; break;
                case "get_StepGraphReady": return ReadyGraph is not null;
                case nameof(IBackend.StepGraphBegin): _capturing = true; break;
                case nameof(IBackend.StepGraphEndAndLaunch):
                    Captures++;
                    if (!_capturing) throw new InvalidOperationException("invalid graph");
                    if (FailCaptureEnd) throw new CaptureInvalidatedException();
                    _capturing = false;
                    ReadyGraph = Owner;
                    break;
                case nameof(IBackend.StepGraphLaunch): ReplayedGraph = ReadyGraph; break;
                case nameof(IBackend.StepGraphReset):
                    ResetOwners.Add(Owner);
                    _capturing = false;
                    ReadyGraph = null;
                    break;
                case nameof(IBackend.IsWeightResident): return Resident.Contains((Tensor)args![0]!);
                case nameof(IBackend.PreloadWeights):
                    foreach (Tensor weight in (IEnumerable<Tensor>)args![0]!)
                        if (Resident.Add(weight) && FailUpload) throw new OutOfMemoryException("partial preload");
                    break;
                case nameof(IBackend.FreeWeights):
                    Releases++;
                    Resident.ExceptWith((IEnumerable<Tensor>)args![0]!);
                    break;
                case nameof(IBackend.KvCacheAppendDev):
                case nameof(IBackend.ReadResidentInto):
                    Buffers.Add((Tensor)args![0]!);
                    targetMethod.Invoke(Cpu, args);
                    if (targetMethod.Name == nameof(IBackend.ReadResidentInto))
                    {
                        Reads++;
                        OnRead?.Invoke();
                    }
                    else
                    {
                        KvOffsets.Add((int)args![2]!);
                        if (_capturing && FailCaptureBody && KvOffsets.Count % 2 == 0)
                            throw CaptureFailure ?? new CaptureInvalidatedException();
                    }
                    break;
                default: throw new NotSupportedException(targetMethod.Name);
            }
            return null;
        }
    }

    [Fact]
    public void CaptureDoesNotReplayAnAllocationFailureOrCancellation()
    {
        using IDisposable settings = KnobProfile.Create("musicgen-test").With(EngineKnobs.MusicgenGraphOff, null).Push();
        using CpuBackend cpu = new();
        foreach (Exception error in new Exception[] { new OutOfMemoryException(), new OperationCanceledException(), new NotSupportedException() })
        {
            using Fixture model = new();
            (IBackend backend, Counter probe) = Counter.Over(cpu);
            probe.FailCaptureBody = true;
            probe.CaptureFailure = error;
            Assert.Same(error, Record.Exception(() => model.Pipeline.Synthesize(backend, model.Text,
                seconds: 2.5f, guidance: 1, useSampling: false)));
            Assert.Equal(3, probe.Reads);
            Assert.Equal(new[] { 0, 0, 1, 1, 2, 2, 3, 3 }, probe.KvOffsets);
            Assert.Null(probe.Owner);
            Assert.Equal(1, probe.Resets);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedCaptureRetriesOnlyTheCurrentKvSlotOnce(bool failAtEnd)
    {
        using IDisposable settings = KnobProfile.Create("musicgen-test").With(EngineKnobs.MusicgenGraphOff, null).Push();
        using CpuBackend cpu = new();
        using Fixture model = new();
        using CancellationTokenSource stop = new();
        (IBackend backend, Counter probe) = Counter.Over(cpu);
        probe.FailCaptureBody = !failAtEnd;
        probe.FailCaptureEnd = failAtEnd;

        Assert.Throws<OperationCanceledException>(() => model.Pipeline.Synthesize(backend, model.Text, stop.Token,
            seconds: 2.5f, guidance: 1, useSampling: false, onStep: (done, _) =>
            {
                if (done == 5) stop.Cancel();
            }));

        Assert.Equal(failAtEnd ? 1 : 0, probe.Captures);
        Assert.Equal(5, probe.Reads);
        // One K and one V write per attempt. The eager retry overwrites slot 3, then step 5 writes slot 4.
        Assert.Equal(new[] { 0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4 }, probe.KvOffsets);
        Assert.Null(probe.ReplayedGraph);
        Assert.Null(probe.Owner);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AReadyGraphIsRetiredBeforeClaimingTheSlotEvenForTheSamePipeline(bool sameOwner)
    {
        using IDisposable settings = KnobProfile.Create("musicgen-test").With(EngineKnobs.MusicgenGraphOff, null).Push();
        using CpuBackend cpu = new();
        using Fixture model = new();
        using CancellationTokenSource stop = new();
        (IBackend backend, Counter probe) = Counter.Over(cpu);
        object previous = sameOwner ? model.Pipeline : new object();
        probe.Owner = previous;
        probe.ReadyGraph = new object();

        // Three eager steps, capture, then replay. Stop on the final callback before codec decode.
        Assert.Throws<OperationCanceledException>(() => model.Pipeline.Synthesize(backend, model.Text, stop.Token,
            seconds: 2.5f, guidance: 1, useSampling: false, onStep: (done, _) =>
            {
                if (done == 5) stop.Cancel();
            }));

        Assert.Equal(5, probe.Reads);
        Assert.Equal(1, probe.Captures);
        Assert.Same(model.Pipeline, probe.ReplayedGraph);
        Assert.Collection(probe.ResetOwners, owner => Assert.Same(previous, owner), owner => Assert.Same(model.Pipeline, owner));
        Assert.Null(probe.ReadyGraph);
        Assert.Null(probe.Owner);
    }

    [Theory]
    [InlineData(0)] // No progress callback.
    [InlineData(1)]
    [InlineData(2)] // Final callback cancels before codec decode.
    public void CancellationReleasesGraphAndKvAndAllowsWarmReuse(int cancelAt)
    {
        using IDisposable settings = KnobProfile.Create("musicgen-test").With(EngineKnobs.MusicgenGraphOff, null).Push();
        using CpuBackend cpu = new();
        using Fixture model = new();
        (IBackend backend, Counter probe) = Counter.Over(cpu);
        for (int run = 1; run <= 2; run++)
        {
            using CancellationTokenSource stop = new();
            if (cancelAt == 0) probe.OnRead = stop.Cancel;
            void Report(int done, int total)
            {
                Assert.Equal(2, total);
                if (done == cancelAt) stop.Cancel();
            }
            OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
                model.Pipeline.Synthesize(backend, model.Text, stop.Token, seconds: 1, guidance: run,
                    useSampling: false, onStep: cancelAt == 0 ? null : Report));
            Assert.Equal(stop.Token, error.CancellationToken);
            Assert.Equal(run * Math.Max(1, cancelAt), probe.Reads);
            Assert.Equal(run, probe.Resets);
            Assert.Null(probe.Owner);
            Assert.Equal(3, probe.Buffers.Count); // self K, self V and fixed logits
            foreach (Tensor tensor in probe.Buffers)
                Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsReadOnlySpan<float>().Length; });
            probe.Buffers.Clear();
            Assert.NotEmpty(probe.Resident);
            Assert.Equal(0, probe.Releases);
        }
        model.Pipeline.Dispose();
        model.Pipeline.Dispose();
        Assert.Empty(probe.Resident);
        Assert.Equal(1, probe.Releases);
    }

    [Fact]
    public void CancelledEntryAndPartialPreloadLeaveBorrowedWeightsAlone()
    {
        using IDisposable settings = KnobProfile.Create("musicgen-test").With(EngineKnobs.MusicgenGraphOff, null).Push();
        using CpuBackend cpu = new();
        using Fixture model = new();
        using Tensor unrelated = new(new TensorShape(1), DType.F32);
        (IBackend backend, Counter probe) = Counter.Over(cpu);
        probe.Resident.UnionWith([unrelated, model.Embedding]);
        probe.FailUpload = true;
        Assert.Throws<OperationCanceledException>(() => model.Pipeline.Synthesize(backend, model.Text, new CancellationToken(true)));
        Assert.Equal(0, probe.Resets);
        Assert.Equal(0, probe.Releases);
        Assert.Throws<OutOfMemoryException>(() => model.Pipeline.Synthesize(backend, model.Text, CancellationToken.None));
        Assert.Null(probe.Owner);
        Assert.Equal(1, probe.Resets);
        Assert.Equal(1, probe.Releases);
        Assert.True(probe.Resident.SetEquals([unrelated, model.Embedding]));
        model.Pipeline.Dispose();
        model.Pipeline.Dispose();
        Assert.Equal(1, probe.Releases);
        Assert.Equal(72, model.Embedding.AsReadOnlySpan<float>().Length);
    }
}
