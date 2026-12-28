using System.Reflection;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Tests.SpectroStream;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>Interrupt the tiny CPU session at different points while a frame is being written.</summary>
[Collection(nameof(SpectroStreamCounters))]
public sealed class MagentaRtFrameFailureTests
{
    [Theory]
    [InlineData("encoder", false)]
    [InlineData("cross", false)]
    [InlineData("depth", false)]
    [InlineData("depth", true)]
    public void FailedAppendReleasesTemporariesAndForbidsReplay(string stack, bool prefill)
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        IBackend intercept = DispatchProxy.Create<IBackend, AppendFailure>();
        AppendFailure probe = (AppendFailure)intercept;
        probe.Target = cpu;
        IBackend backend = ForwardingBackend.Create(cpu, intercept: intercept, intercepted: new HashSet<string> { nameof(IBackend.KvCacheAppend) });
        long before = NativeBuffer.LiveBytes;
        using (MagentaRtSession session = new(backend, model, run.Decoder, MagentaTinySessionRun.Options(1)))
        {
            probe.FailOn = stack switch
            {
                "encoder" => session.State.Encoder.ValueBuffer(0),
                "cross" => session.State.Cross.ValueBuffer(0),
                _ => session.State.Depth.ValueBuffer(0),
            };
            float[] audio = new float[session.FrameSamples * session.Channels];
            void Generate() => session.Generate(1, audio);
            void Prefill() => session.PrefillSilence(2);
            Action attempt = prefill ? Prefill : Generate;
            Assert.Same(probe.Failure, Assert.Throws<OutOfMemoryException>(attempt));
            Assert.Equal(0, session.FramesGenerated);
            Assert.Throws<InvalidOperationException>(Generate);
            Assert.Throws<InvalidOperationException>(Prefill);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
        using MagentaRtSession fresh = new(cpu, model, run.Decoder, MagentaTinySessionRun.Options(1));
        fresh.Generate(1, new float[fresh.FrameSamples * fresh.Channels]);
        Assert.Equal(1, fresh.FramesGenerated);
    }

    [Theory]
    [InlineData(nameof(IBackend.RmsNorm), 1)]
    [InlineData(nameof(IBackend.Linear), 2)] // Encoder key, after the style projection.
    [InlineData(nameof(IBackend.RmsNormAdd), 1)] // Attention residual.
    [InlineData(nameof(IBackend.RmsNormAdd), 2)] // Feed-forward residual.
    public void FailedLayerWriteReleasesUnreturnedOutput(string operation, int occurrence)
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        IBackend intercept = DispatchProxy.Create<IBackend, LayerFailure>();
        LayerFailure probe = (LayerFailure)intercept;
        probe.Target = cpu;
        probe.Remaining = occurrence;
        IBackend backend = ForwardingBackend.Create(cpu, intercept: intercept, intercepted: new HashSet<string> { operation });
        long before = NativeBuffer.LiveBytes;
        using (MagentaRtSession session = new(backend, model, run.Decoder, MagentaTinySessionRun.Options(1)))
        {
            float[] audio = new float[session.FrameSamples * session.Channels];
            Assert.Same(probe.Failure, Assert.Throws<OutOfMemoryException>(() => session.Generate(1, audio)));
            Assert.NotNull(probe.Output);
            Assert.Throws<ObjectDisposedException>(() => { _ = probe.Output.AsReadOnlySpan<float>()[0]; });
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void FailedLogitProjectionReleasesThePartialOutputButKeepsTheInput()
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        using Tensor hidden = new(new TensorShape(1, model.Config.Depth.Width), DType.F32);
        hidden.AsSpan<float>()[0] = 2f;
        OutOfMemoryException failure = new("Injected after writing logits.");
        IBackend backend = ForwardingBackend.Create(cpu, (output, _, _, _) =>
        {
            output.AsSpan<float>()[0] = 1f;
            throw failure;
        });
        long before = NativeBuffer.LiveBytes;
        Assert.Same(failure, Assert.Throws<OutOfMemoryException>(() => model.Logits(backend, hidden, codebook: null)));
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(2f, hidden.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void FailedPinRefreshKeepsTheCompletedFrameCountAndUnpinsOnDispose()
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        IBackend backend = MagentaRtSessionPinTests.Probe.Wrap(cpu, DeviceKind.Cuda(), out MagentaRtSessionPinTests.Probe probe);
        using (MagentaRtSession session = new(backend, model, run.Decoder, MagentaTinySessionRun.Options(1)))
        {
            probe.FailCodecPin = true;
            float[] audio = new float[session.FrameSamples * session.Channels];
            Assert.Throws<OutOfMemoryException>(() => session.Generate(1, audio));
            Assert.Equal(1, session.FramesGenerated);
            probe.FailCodecPin = false;
            Assert.Throws<InvalidOperationException>(() => session.Generate(1, audio));
        }
        Assert.Empty(probe.Pinned);
    }

    [Fact]
    public void DisposingAtTheFrameBoundaryDoesNotStartAnotherStep()
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        long before = NativeBuffer.LiveBytes;
        using MagentaRtSession session = new(cpu, model, run.Decoder, MagentaTinySessionRun.Options(1));
        session.FrameStarted = (frame, _) =>
        {
            if (frame == 1) session.Dispose();
        };
        float[] audio = new float[2 * session.FrameSamples * session.Channels];
        Assert.Throws<ObjectDisposedException>(() => session.Generate(2, audio));
        Assert.Equal(1, session.FramesGenerated);
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void BadArgumentsCanBeCorrectedOnTheSameStream()
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        using MagentaRtSession session = new(cpu, model, run.Decoder, MagentaTinySessionRun.Options(1));
        float[] audio = new float[session.FrameSamples * session.Channels];
        Assert.Throws<ArgumentException>(() => session.Generate(1, []));
        Assert.Throws<ArgumentException>(() => session.Generate(1, audio, new int[1]));
        Assert.Throws<ArgumentException>(() => session.Prefill([1]));
        session.PrefillSilence(2);
        session.Generate(1, audio);
        Assert.Equal(1, session.FramesGenerated);
    }

    public class LayerFailure : DispatchProxy
    {
        internal IBackend Target { get; set; } = null!;
        internal int Remaining { get; set; }
        internal Tensor? Output { get; private set; }
        internal OutOfMemoryException Failure { get; } = new("Injected failure after writing a layer output.");

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            object? result = targetMethod!.Invoke(Target, args);
            if (--Remaining != 0) return result;
            Output = (Tensor)args![0]!;
            throw Failure;
        }
    }

    public class AppendFailure : DispatchProxy
    {
        internal IBackend Target { get; set; } = null!;
        internal Tensor? FailOn { get; set; }
        internal OutOfMemoryException Failure { get; } = new("Injected failure after the key write.");

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (ReferenceEquals(args![0], FailOn))
            {
                FailOn = null;
                throw Failure;
            }
            Target.KvCacheAppend((Tensor)args[0]!, (Tensor)args[1]!, (int)args[2]!);
            return null;
        }
    }
}
