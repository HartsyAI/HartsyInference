using System.Reflection;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Reduction;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The device n-gram ring and the host catch-up (<c>Qwen4Model.Ngram.cs</c>, <c>Qwen4Model.Prefix.cs</c>) in the CPU lane. The model
/// runs on a CPU backend that reports a CUDA device and serves <see cref="IBackend.NgramGateConvStep"/> with a host transcription of the
/// device kernel's contract (its ops, run for one row as the host layer of a device stage runs them), so <c>PrepareNgramStep</c>, <c>CommitNgramStep</c>, <c>CatchUpNgramHost</c>, the ring refill after a roll-back and
/// the host layer's own steps run the code a GPU runs. The reference is the same placement with <c>DeviceNgram</c> off, whose n-gram layer
/// runs on the host table: the two must give the same bits.</summary>
public sealed class Qwen4NgramRingModelTests
{
    private static readonly string Dir = Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple");

    private static int[] Ids(int count, int seed)
    {
        int[] fixture = Qwen4EngineParityTests.ReadIds(Dir);
        return [.. Enumerable.Range(0, count).Select(i => fixture[(i * 7 + seed) % fixture.Length])];
    }

    // Layers 0 to 2 (the Gated DeltaNet layers and the n-gram layer 2) sit on the stand-in; the one attention layer stays on a plain CPU
    // backend, which keeps host positions: the stand-in has no device attention, only the n-gram step and its position buffer.
    private static Qwen4Model Load(IBackend device, IBackend tail, bool deviceNgram)
    {
        Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"),
            new LlmPlacement([new LlmStage(device, 0, 3), new LlmStage(tail, 3, 4)]), new Qwen4LoadOptions { ResidentWeights = true });
        model.DeviceNgram = deviceNgram;
        return model;
    }

    [Fact]
    public void Steps_RunOnTheDeviceRing_AndGiveTheHostLayersBits()
    {
        using StandIn deviceSide = new(), referenceSide = new();
        using CpuBackend deviceTail = new(), referenceTail = new();
        using Qwen4Model model = Load(deviceSide.Backend, deviceTail, deviceNgram: true);
        using Qwen4Model reference = Load(referenceSide.Backend, referenceTail, deviceNgram: false);
        int[] prompt = Ids(12, 0), steps = Ids(8, 3);
        using Qwen4DecodeState onDevice = model.NewState(), onHost = reference.NewState();
        Assert.Equal(reference.Advance(onHost, prompt, null), model.Advance(onDevice, prompt, null));
        foreach (int id in steps)
        {
            long before = model.DeviceNgramSteps;
            float[] got = model.Advance(onDevice, [id], null);
            Assert.Equal(before + 1, model.DeviceNgramSteps);
            Assert.Equal(reference.Advance(onHost, [id], null), got);
        }
        Assert.Equal(0, reference.DeviceNgramSteps);
        foreach (Qwen4LayerState layer in onDevice.Layers.Where(static l => l.PleGated is not null))
        {
            Assert.NotNull(layer.PleRing);
            Assert.Equal(onDevice.Length, layer.PleRingThrough);
            // The host table was left behind at the prompt: the ring holds the steps.
            Assert.Equal(prompt.Length, layer.PleGated!.Count);
        }
    }

    [Fact]
    public void CatchUp_BringsTheHostTableToTheRing_BeforeAMultiRowPass()
    {
        using StandIn deviceSide = new(), referenceSide = new();
        using CpuBackend deviceTail = new(), referenceTail = new();
        using Qwen4Model model = Load(deviceSide.Backend, deviceTail, deviceNgram: true);
        using Qwen4Model reference = Load(referenceSide.Backend, referenceTail, deviceNgram: false);
        // More steps than the ring has rows (10 here), so the catch-up skips the positions the conv no longer reads.
        int[] prompt = Ids(10, 1), steps = Ids(14, 4), pass = Ids(9, 6);
        using Qwen4DecodeState onDevice = model.NewState(), onHost = reference.NewState();
        model.Advance(onDevice, prompt, null);
        reference.Advance(onHost, prompt, null);
        foreach (int id in steps)
        {
            Assert.Equal(reference.Advance(onHost, [id], null), model.Advance(onDevice, [id], null));
        }
        Assert.True(model.DeviceNgramSteps >= steps.Length);
        foreach (Qwen4LayerState layer in onDevice.Layers.Where(static l => l.PleGated is not null))
        {
            Assert.True(steps.Length > layer.PleRing!.Shape[0], "the steps did not outrun the ring");
            Assert.Equal(prompt.Length, layer.PleGated!.Count);
        }
        // The multi-row pass runs the host layer on a table that is behind the ring: it catches up first.
        Assert.Equal(reference.Advance(onHost, pass, null), model.Advance(onDevice, pass, null));
        foreach (Qwen4LayerState layer in onDevice.Layers.Where(static l => l.PleGated is not null))
        {
            Assert.Equal(onDevice.Length, layer.PleGated!.Count);
            Assert.True(layer.PleGated.First > prompt.Length, "the catch-up did not skip the rows the ring no longer holds");
        }
        // A device step after the host pass refills the ring from the table.
        int next = Ids(1, 9)[0];
        Assert.Equal(reference.Advance(onHost, [next], null), model.Advance(onDevice, [next], null));
    }

    [Fact]
    public void AMarkAndRollBackAcrossDeviceSteps_EqualAFreshRun_BitForBit()
    {
        using StandIn device = new();
        using CpuBackend tail = new();
        using Qwen4Model model = Load(device.Backend, tail, deviceNgram: true);
        int[] prompt = Ids(12, 0), generated = Ids(6, 3), next = Ids(9, 5);
        int after = Ids(1, 11)[0];

        using Qwen4DecodeState reused = model.NewState();
        model.Advance(reused, prompt, null);
        long before = model.DeviceNgramSteps;
        model.Advance(reused, [generated[0]], null);
        Assert.True(model.DeviceNgramSteps > before, "the step did not run the n-gram layer on the device; the case is not exercised");
        using Qwen4Model.StateMark mark = model.Mark(reused);
        foreach (int id in generated[1..]) model.Advance(reused, [id], null);
        Assert.True(model.TryRollBack(reused, mark));
        Assert.Equal(prompt.Length + 1, reused.Length);
        float[] gotRows = model.Advance(reused, next, null);
        float[] gotStep = model.Advance(reused, [after], null);

        using Qwen4DecodeState fresh = model.NewState();
        model.Advance(fresh, prompt, null);
        model.Advance(fresh, [generated[0]], null);
        float[] wantRows = model.Advance(fresh, next, null);
        float[] wantStep = model.Advance(fresh, [after], null);
        Assert.Equal(wantRows, gotRows);
        Assert.Equal(wantStep, gotStep);
    }

    [Fact]
    public void AMark_TakesTheHostTableCaughtUpFromTheRing()
    {
        using StandIn device = new();
        using CpuBackend tail = new();
        using Qwen4Model model = Load(device.Backend, tail, deviceNgram: true);
        int[] prompt = Ids(11, 2), steps = Ids(4, 7);
        using Qwen4DecodeState st = model.NewState();
        model.Advance(st, prompt, null);
        foreach (int id in steps) model.Advance(st, [id], null);
        using Qwen4Model.StateMark mark = model.Mark(st);
        for (int i = 0; i < st.Layers.Length; i++)
        {
            if (st.Layers[i].PleGated is null) continue;
            Assert.Equal(st.Length, mark.Ple[i]!.Count);
            Assert.Equal(st.Layers[i].PleGated!.Count, mark.Ple[i]!.Count);
        }
    }

    [Fact]
    public void Rows_SkipDropsHeldRows_AndCountsThem()
    {
        Qwen4Rows rows = new(width: 3, capacityRows: 4, keepRows: 2);
        rows.AddRows([1, 1, 1, 2, 2, 2, 3, 3, 3]);
        rows.Skip(4);
        Assert.Equal(7, rows.Count);
        Assert.Equal(7, rows.First);
        Assert.Throws<ArgumentOutOfRangeException>(() => rows.Row(6));
        rows.Add([8, 8, 8]);
        Assert.Equal(8, rows.Count);
        Assert.Equal(new float[] { 8, 8, 8 }, rows.Row(7).ToArray());
        Assert.Throws<InvalidOperationException>(() => new Qwen4Rows(3).Skip(1));
    }

    /// <summary>A CPU backend that reports CUDA device 0 and runs <see cref="IBackend.NgramGateConvStep"/> on the host, with a device position
    /// buffer in native memory. Everything else is the CPU backend's.</summary>
    private sealed class StandIn : IDisposable
    {
        private readonly CpuBackend _cpu = new();
        private readonly IBackend _interceptor;

        internal StandIn()
        {
            _interceptor = DispatchProxy.Create<IBackend, Ngram>();
            ((Ngram)(object)_interceptor).Cpu = _cpu;
            Backend = ForwardingBackend.Create(_cpu, intercept: _interceptor, intercepted: new HashSet<string>(StringComparer.Ordinal)
            {
                "get_Device", "get_SupportsNgramGateConvStep", "GetDeviceMemoryUsage", "AllocDevicePos", "WriteDevicePos",
                "FreeDevicePos", "NgramGateConvStep",
            });
        }

        internal IBackend Backend { get; }

        public void Dispose() => _cpu.Dispose();
    }

    /// <summary>The members the stand-in serves itself; the forwarder sends nothing else here.</summary>
    public class Ngram : DispatchProxy
    {
        internal IBackend Cpu { get; set; } = null!;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_Device": return DeviceKind.Cuda(0);
                case "get_SupportsNgramGateConvStep": return true;
                case "GetDeviceMemoryUsage": return new DeviceMemoryUsage(8L << 30, 8L << 30, -1, -1, -1, -1);
                case "AllocDevicePos": return (ulong)Marshal.AllocHGlobal(8);
                case "FreeDevicePos":
                    Marshal.FreeHGlobal((nint)(ulong)args![0]!);
                    return null;
                case "WriteDevicePos":
                    Marshal.WriteInt32((nint)(ulong)args![0]!, 0, (int)args[1]!);
                    Marshal.WriteInt32((nint)(ulong)args[0]!, 4, (int)args[2]!);
                    return null;
                case "NgramGateConvStep":
                    Step((Tensor)args![0]!, (Tensor)args[1]!, (Tensor)args[2]!, (Tensor)args[3]!, (Tensor)args[4]!, (Tensor)args[5]!,
                        (Tensor)args[6]!, (Tensor)args[7]!, (ulong)args[8]!, (int)args[9]!, (int)args[10]!, (int)args[11]!, (float)args[12]!);
                    return null;
                default:
                    throw new NotSupportedException(targetMethod?.Name);
            }
        }

        /// <summary>The contract of <see cref="IBackend.NgramGateConvStep"/> as the ops <c>Qwen4PleLayer.ForwardRows</c> runs for one row, on the
        /// CPU backend: what the host layer of a device stage computes, so the state around the step is what a test compares. The history the
        /// conv reads comes from the ring, and the step's normalized gated row is written to its slot.</summary>
        private void Step(Tensor stream, Tensor key, Tensor value, Tensor normKey, Tensor normQuery, Tensor normConv, Tensor taps,
            Tensor ring, ulong devicePos, int groups, int kernel, int dilation, float eps)
        {
            int position = Marshal.ReadInt32((nint)devicePos, 4);
            int d = (int)value.ElementCount, width = groups * d, rows = (int)ring.Shape[0], reach = (kernel - 1) * dilation;
            TensorShape rows3 = new(1, groups, d), flat = new(1, width), wide = new(1, 1, width);
            using Tensor ones = Filled(1f, d);
            using Tensor keyView = new(rows3, DType.F32);
            key.AsReadOnlySpan<float>().CopyTo(keyView.AsSpan<float>());
            using Tensor keyN = GroupRms(keyView, Folded(normKey), ones, groups, d, eps);
            using Tensor query = GroupRms(stream, Folded(normQuery), ones, groups, d, eps);
            float[] gates = new float[groups];
            using (Tensor dots = new(new TensorShape(groups), DType.F32))
            {
                Cpu.SumProducts(dots, keyN, query, SumProductsSpec.PerRow(width, d, ProductTerms.Dot));
                dots.AsReadOnlySpan<float>().CopyTo(gates);
            }
            float rootD = MathF.Sqrt(d);
            for (int i = 0; i < gates.Length; i++)
            {
                float gate = gates[i] / rootD;
                float mag = MathF.Sqrt(MathF.Max(MathF.Abs(gate), 1e-6f));
                gate = gate > 0 ? mag : gate < 0 ? -mag : 0f;
                gates[i] = 1f / (1f + MathF.Exp(-gate));
            }
            using Tensor gv = new(rows3, DType.F32);
            using (Tensor comb = new(new TensorShape(1, groups, groups), DType.F32))
            using (Tensor sig = new(new TensorShape(1, groups), DType.F32))
            using (Tensor v = new(new TensorShape(1, d), DType.F32))
            {
                comb.AsSpan<float>().Clear();
                gates.CopyTo(sig.AsSpan<float>());
                value.AsReadOnlySpan<float>().CopyTo(v.AsSpan<float>());
                Cpu.HcPostMix(gv, v, stream, sig, comb);
            }
            using Tensor gvn = GroupRms(gv, Folded(normConv), ones, groups, d, eps);
            // The window the conv reads: the rows of the positions before this one, oldest first (zeros before the sequence), then the new row.
            using Tensor window = new(new TensorShape(reach + 1, width), DType.F32);
            Span<float> win = window.AsSpan<float>();
            win.Clear();
            ReadOnlySpan<float> ringData = ring.AsReadOnlySpan<float>();
            for (int r = Math.Max(0, position - reach); r < position; r++)
                ringData.Slice(r % rows * width, width).CopyTo(win.Slice((reach - (position - r)) * width, width));
            gvn.AsReadOnlySpan<float>().CopyTo(win.Slice(reach * width, width));
            Tensor? acc = null;
            for (int j = 0; j < kernel; j++)
            {
                using Tensor tap = new(wide, DType.F32);
                Cpu.SliceRows(tap, window, reach - (kernel - 1 - j) * dilation);
                using Tensor tapWeight = new(new TensorShape(width), DType.F32);
                taps.AsReadOnlySpan<float>().Slice(j * width, width).CopyTo(tapWeight.AsSpan<float>());
                Tensor next = new(wide, DType.F32);
                if (acc is null) Cpu.AffineBroadcastLastDim(next, tap, tapWeight, null);
                else Cpu.GatedResidualLastDim(next, acc, tap, tapWeight);
                acc?.Dispose();
                acc = next;
            }
            using Tensor actWide = new(wide, DType.F32);
            Cpu.Silu(actWide, acc!);
            acc!.Dispose();
            using Tensor act = new(rows3, DType.F32);
            actWide.AsReadOnlySpan<float>().CopyTo(act.AsSpan<float>());
            using Tensor delta = new(rows3, DType.F32);
            Cpu.Add(delta, gv, act);
            using Tensor output = new(rows3, DType.F32);
            Cpu.Add(output, stream, delta);
            output.AsReadOnlySpan<float>().CopyTo(stream.AsSpan<float>());
            gvn.AsReadOnlySpan<float>().CopyTo(ring.AsSpan<float>().Slice(position % rows * width, width));
        }

        private static Tensor Filled(float value, int count)
        {
            Tensor t = new(new TensorShape(count), DType.F32);
            t.AsSpan<float>().Fill(value);
            return t;
        }

        /// <summary>The weight <c>1 + w</c> as the trunk folds it.</summary>
        private static Tensor Folded(Tensor w)
        {
            Tensor t = new(new TensorShape((int)w.ElementCount), DType.F32);
            ReadOnlySpan<float> src = w.AsReadOnlySpan<float>();
            Span<float> dst = t.AsSpan<float>();
            for (int i = 0; i < dst.Length; i++) dst[i] = 1f + src[i];
            return t;
        }

        /// <summary>RMSNorm per group of <paramref name="x"/> (<c>[1, groups, d]</c>, borrowed), then the folded gain over the full width; the
        /// result is <c>[1, 1, groups * d]</c>, as <c>Qwen4PleLayer.GroupRms</c>.</summary>
        private Tensor GroupRms(Tensor x, Tensor folded, Tensor ones, int groups, int d, float eps)
        {
            using (folded)
            {
                using Tensor normed = new(new TensorShape(1, groups, d), DType.F32);
                Cpu.RmsNorm(normed, x, ones, eps);
                Tensor y = new(new TensorShape(1, 1, groups * d), DType.F32);
                normed.AsReadOnlySpan<float>().CopyTo(y.AsSpan<float>());
                Tensor scaled = new(new TensorShape(1, 1, groups * d), DType.F32);
                Cpu.AffineBroadcastLastDim(scaled, y, folded, null);
                y.Dispose();
                return scaled;
            }
        }
    }
}
