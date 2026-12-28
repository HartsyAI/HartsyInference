using System.Reflection;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Tests.SpectroStream;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>Exercise stream ownership with the tiny numeric fixtures and a simulated device residency set.</summary>
[Collection(nameof(SpectroStreamCounters))]
public sealed class MagentaRtSessionPinTests
{
    [Fact]
    public void ConcurrentStreamsProtectTheirOwnWindowsAcrossSweepsAndHostPaging()
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        IBackend backend = Probe.Wrap(cpu, DeviceKind.Cuda(), out Probe probe);
        using MagentaRtSession first = new(backend, model, run.Decoder, MagentaTinySessionRun.Options(1));
        HashSet<Tensor> carry = [.. probe.Filled];
        Assert.NotEmpty(carry);
        foreach (RingKvCache ring in new[] { first.State.Encoder, first.State.Temporal, first.State.Cross, first.State.Depth })
        {
            for (int layer = 0; layer < ring.Layers; layer++)
            {
                carry.Add(ring.KeyBuffer(layer));
                carry.Add(ring.ValueBuffer(layer));
            }
        }
        Assert.True(carry.SetEquals(probe.Pinned));
        probe.Pinned.Clear();
        first.PrefillSilence(2);
        Assert.True(carry.SetEquals(probe.Pinned));

        using (MagentaRtSession second = new(backend, model, run.Decoder, MagentaTinySessionRun.Options(2)))
        {
            Assert.Equal(2 * carry.Count, probe.Pinned.Count);
            probe.Resident.UnionWith(carry);
            backend.FreeActivations();
            Assert.True(carry.SetEquals(probe.Resident));
        }
        Assert.True(carry.SetEquals(probe.Pinned));
        first.Dispose();
        first.Dispose();
        Assert.Empty(probe.Pinned);
        Assert.Equal(2 * carry.Count, probe.Unpins);
    }

    [Fact]
    public void FailedCodecPinUnwindsBothKindsOfBufferAndPreservesAnotherSession()
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        IBackend backend = Probe.Wrap(cpu, DeviceKind.Vulkan(), out Probe probe);
        using MagentaRtSession first = new(backend, model, run.Decoder, MagentaTinySessionRun.Options(1));
        HashSet<Tensor> keep = [.. probe.Pinned];
        probe.Filled.Clear();
        probe.FailCodecPin = true;
        long before = NativeBuffer.LiveBytes;
        Assert.Throws<OutOfMemoryException>(() => new MagentaRtSession(backend, model, run.Decoder, MagentaTinySessionRun.Options(2)));
        Assert.True(probe.Unpins > 1);
        Assert.True(keep.SetEquals(probe.Pinned));
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void CpuNeverPinsStreamBuffers()
    {
        using MagentaTinySessionRun run = new();
        using MagentaDepthformer model = run.Tiny.Model(widen: false);
        using CpuBackend cpu = new();
        IBackend backend = Probe.Wrap(cpu, DeviceKind.Cpu, out Probe probe);
        using (MagentaRtSession session = new(backend, model, run.Decoder, MagentaTinySessionRun.Options(1)))
        {
            Assert.Empty(probe.Pinned);
        }
        Assert.Equal(0, probe.Unpins);
    }

    public class Probe : DispatchProxy
    {
        private DeviceKind _device;
        internal HashSet<Tensor> Pinned { get; } = [];
        internal HashSet<Tensor> Resident { get; } = [];
        internal HashSet<Tensor> Filled { get; } = [];
        internal bool FailCodecPin { get; set; }
        internal int Unpins { get; private set; }

        internal static IBackend Wrap(CpuBackend cpu, DeviceKind device, out Probe probe)
        {
            IBackend intercept = DispatchProxy.Create<IBackend, Probe>();
            probe = (Probe)intercept;
            probe._device = device;
            return ForwardingBackend.Create(cpu, intercept: intercept, intercepted: new HashSet<string>
            {
                "get_Device", nameof(IBackend.Fill), nameof(IBackend.PinActivation),
                nameof(IBackend.UnpinActivation), nameof(IBackend.FreeActivations),
            });
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == "get_Device") return _device;
            if (targetMethod?.Name == nameof(IBackend.FreeActivations))
            {
                Resident.IntersectWith(Pinned);
                return null;
            }
            Tensor tensor = (Tensor)args![0]!;
            switch (targetMethod?.Name)
            {
                case nameof(IBackend.Fill):
                    Filled.Add(tensor);
                    tensor.AsSpan<float>().Fill((float)args[1]!);
                    break;
                case nameof(IBackend.PinActivation):
                    Pinned.Add(tensor);
                    if (FailCodecPin && Filled.Contains(tensor)) throw new OutOfMemoryException("Injected after pinning a history.");
                    break;
                case nameof(IBackend.UnpinActivation):
                    Unpins++;
                    Pinned.Remove(tensor);
                    break;
                default: throw new NotSupportedException(targetMethod?.Name);
            }
            return null;
        }
    }
}
