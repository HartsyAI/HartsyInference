using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Inkling2;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;
using HartsyInference.Tests.Shared;

namespace HartsyInference.LLM.Tests.Inkling2;

/// <summary>Checks routing, native quantization companions, gate/up row ordering and mixed GGUF expert banks.</summary>
public sealed class Inkling2MoeTests
{
    private const string GateUp = "blk.0.ffn_gate_up_exps";
    private const string Down = "blk.0.ffn_down_exps";
    private const string Router = "blk.0.ffn_gate_inp.weight";
    private const string Native = "model.llm.layers.0.mlp.experts.";

    [Theory]
    [InlineData(1, 1, 32)]
    [InlineData(2, 31, 96)]
    [InlineData(3, 67, 256)]
    [InlineData(1, 2304, 2304)]
    [InlineData(4, 2304, 1152)]
    [InlineData(64, 33, 256)]
    public void DirectIq4NlMatchesDenseCpuBits(int rows, int columns, int width)
    {
        using Tensor input = new(new TensorShape(1, rows, width), DType.F32);
        using Tensor actual = new(new TensorShape(1, rows, columns), DType.F32);
        using Tensor bank = new(new TensorShape(columns + 1, width), DType.IQ4_NL);
        using Tensor weight = bank.SliceRows(1, columns);
        if (!Inkling2Iq4Nl.Supported)
        {
            Assert.Throws<PlatformNotSupportedException>(() => Inkling2Iq4Nl.Project(actual, input, weight));
            return;
        }
        Random random = new(297 + rows);
        Span<byte> packed = weight.AsSpan<byte>();
        random.NextBytes(packed);
        for (int i = 0; i < packed.Length; i += DType.IQ4_NL.BlockByteSize)
            BitConverter.TryWriteBytes(packed[i..], (Half)((random.NextSingle() - 0.5f) * 0.008f));
        // Every code occurs in each half, in opposite orders, at a deliberately unaligned row offset.
        for (int i = 0; i < 16; i++) packed[2 + i] = (byte)(i | ((15 - i) << 4));
        Span<float> x = input.AsSpan<float>();
        for (int i = 0; i < x.Length; i++) x[i] = (random.NextSingle() - 0.5f) * (i % 7 == 0 ? 8192f : 1f);
        using CpuBackend cpu = new();
        using Tensor widened = GgufDequantizer.Dequantize(weight, DType.F32);
        using Tensor expected = new(actual.Shape, DType.F32);
        cpu.Linear(expected, input, widened, null);
        actual.AsSpan<float>().Fill(float.NaN);
        Inkling2Iq4Nl.Project(actual, input, weight);
        Assert.True(actual.AsReadOnlySpan<byte>().SequenceEqual(expected.AsReadOnlySpan<byte>()));
    }

    [Fact]
    public void SelectionBiasChangesPicksOnlyAndEachProjectionUsesItsOwnScale()
    {
        Inkling2Config config = Config(1) with { ExpertCount = 3, ExpertsUsed = 2 };
        using Fixture f = new();
        f.Add(Router, new(3, 1), 0f, 1f, -1f);
        f.Add("blk.0.exp_probs_b.bias", new(3), 0f, -1f, 1f);
        f.Add(GateUp + ".weight", new(3, 2, 1), 1f, 3f, 4f, 7f, -2f, 4f);
        f.Add(GateUp + ".scale", new(3), 0.5f, 1f, 2f);
        f.Add(Down + ".weight", new(3, 1, 1), 2f, 3f, 4f);
        f.Add(Down + ".scale", new(3), 1f, 2f, 0.25f);
        using Inkling2Moe moe = new(0, config, f.Weights);
        using Tensor x = f.Add("input", new(2, 1), 1f, -2f);
        using Tensor actual = moe.Forward(f.Cpu, x);
        for (int r = 0; r < 2; r++)
        {
            double v = x.AsReadOnlySpan<float>()[r];
            double p0 = 0.5, p2 = 1 / (1 + Math.Exp(v));
            double expected = (p0 * 2 * Situ(0.5 * v, 1.5 * v) + p2 * Situ(-4 * v, 8 * v)) * config.RouteScale / (p0 + p2);
            Assert.InRange(Math.Abs(actual.AsReadOnlySpan<float>()[r] - expected), 0, 1e-4);
            using Tensor singleton = x.SliceRows(r, 1);
            using Tensor decoded = moe.Forward(f.Cpu, singleton);
            Assert.Equal(actual.AsReadOnlySpan<float>()[r], decoded.AsReadOnlySpan<float>()[0]);
        }
        Assert.Equal(1f, f.Weights[GateUp + ".weight"].AsReadOnlySpan<float>()[0]);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void NativeBankUnpacksSelectedExpertAndDeinterleavesGateAndUp(bool nvfp4)
    {
        const int d = 64;
        using Fixture f = new();
        f.Add(Router, new(2, d), DType.F32).AsSpan<float>()[d + 32] = 1f;
        string gate = Native + "w13_weight", down = Native + "w2_weight";
        foreach (string name in new[] { gate, down })
        {
            int rows = name == gate ? d * 2 : d;
            int width = nvfp4 ? d / 2 : d;
            Tensor bank = f.Add(name, new(2, rows, width), nvfp4 ? DType.U8 : DType.F8E4M3);
            Span<byte> selected = bank.AsSpan<byte>()[(rows * width)..];
            Tensor scales = f.Add(name + "_scale", new(2, rows, d / (nvfp4 ? 16 : 32)), nvfp4 ? DType.F8E4M3 : DType.U8);
            scales.AsSpan<byte>().Fill(nvfp4 ? (byte)0x38 : (byte)127);
            if (nvfp4)
            {
                f.Add(name + "_amax", new(2), 0f, 1f);
                f.Add(name + "_outer_scale_denominator", new(1), 2f);
            }
            else
                scales.AsSpan<byte>()[(rows * 2)..].Fill(126);
            if (name == gate)
            {
                selected[width / 2] = nvfp4 ? (byte)0x02 : (byte)0x38;
                selected[width + width / 2] = nvfp4 ? (byte)0x04 : (byte)0x40;
            }
            else selected[0] = nvfp4 ? (byte)0x02 : (byte)0x38;
        }
        using Inkling2Moe moe = new(0, Config(d), f.Weights);
        Tensor x = f.Add("input", new(1, d), DType.F32);
        x.AsSpan<float>()[32] = 1f;
        using Tensor actual = moe.Forward(f.Cpu, x);
        Assert.InRange(Math.Abs(actual.AsReadOnlySpan<float>()[0] - 4 * Situ(0.5, 1.0)), 0, 1e-6);
        Assert.True(actual.AsReadOnlySpan<float>()[1..].IndexOfAnyExcept(0f) < 0);
    }

    [Fact]
    public void EveryRegisteredGgufCodecStreamsMixedBanksWithExpertOffsets()
    {
        const int d = 256;
        using Fixture f = new();
        f.Add(Router, new(2, d), DType.F32).AsSpan<float>()[d] = 1f;
        Tensor x = f.Add("input", new(1, d), DType.F32);
        x.AsSpan<float>()[0] = 1f;
        Tensor down = f.Add(Down + ".weight", new(2, d, d), DType.Q8_0);
        Span<byte> row = down.AsSpan<byte>()[(down.AsSpan<byte>().Length / 2)..];
        row[1] = 0x3C;
        row[2] = 1;
        f.Add(GateUp + ".scale", new(2), 0f, 0.25f);
        f.Add(Down + ".scale", new(2), 0f, 0.5f);

        foreach (DType dtype in GgufCodecRegistry.Registered)
        {
            using Tensor packed = new(new TensorShape(2, 2 * d, d), dtype);
            packed.AsSpan<byte>().Clear();
            Span<byte> last = packed.AsSpan<byte>()[(packed.AsSpan<byte>().Length / 2)..];
            last.Fill(0x34);
            last[(last.Length / 2)..].Fill(0x38);
            f.Weights[GateUp + ".weight"] = packed;
            using Tensor expanded = GgufDequantizer.Dequantize(packed, DType.F32);
            ReadOnlySpan<float> dense = expanded.AsReadOnlySpan<float>()[(2 * d * d)..];
            double expected = 4 * Situ(dense[0] * 0.25, dense[d * d] * 0.25);
            using Inkling2Moe moe = new(0, Config(d), f.Weights);
            using Tensor actual = moe.Forward(f.Cpu, x);
            double value = actual.AsReadOnlySpan<float>()[0];
            Assert.True(Math.Abs(value - expected) < 2e-5 * Math.Max(1, Math.Abs(expected)), $"{dtype.Name} produced {value}, expected {expected}");
        }
    }

    [Fact]
    public void PackedExpertViewsAreReusedAndScaledEvenWhenTheKernelHasNoAlpha()
    {
        const int width = 32;
        foreach (DType type in new[] { DType.IQ4_NL, DType.Q8_0 })
        {
            using Fixture f = new();
            f.Add(Router, new(2, width), DType.F32).AsSpan<float>()[width] = 1f;
            foreach (string key in new[] { GateUp, Down })
            {
                int rows = key == GateUp ? width * 2 : width;
                Tensor bank = f.Add(key + ".weight", new(2, rows, width), type);
                Span<byte> selected = bank.AsSpan<byte>()[(bank.AsSpan<byte>().Length / 2)..];
                int stride = selected.Length / rows;
                // One nonzero gate/up pair and one down row. The input and the activated hidden row are one-hot.
                for (int row = 0; row < rows; row += width)
                {
                    Span<byte> bytes = selected.Slice(row * stride, stride);
                    bytes[1] = 0x3C;
                    bytes[2] = type == DType.IQ4_NL ? (byte)0x88 : (byte)1;
                }
                f.Add(key + ".scale", new(2), 0f, key == GateUp ? 0.25f : 0.5f);
            }
            using Inkling2Moe moe = new(0, Config(width), f.Weights);
            Tensor x = f.Add("input", new(1, width), DType.F32);
            x.AsSpan<float>()[0] = 1f;
            using Tensor expected = moe.Forward(f.Cpu, x);
            Assert.True(expected.AsReadOnlySpan<float>()[0] > 0);
            List<Tensor> calls = [];
            IBackend device = ForwardingBackend.Create(f.Cpu, (output, input, weight, bias) =>
            {
                if (!weight.DType.IsQuantized) return false;
                calls.Add(weight);
                Assert.Equal(1f, weight.Fp8ScaleFactor);
                using Tensor decoded = GgufDequantizer.Dequantize(weight, DType.F32);
                f.Cpu.Linear(output, input, decoded, bias);
                return true;
            }, DispatchProxy.Create<IBackend, PackedSupport>(), new HashSet<string> { nameof(IBackend.SupportsResidentQuant) });
            for (int i = 0; i < 2; i++)
            {
                using Tensor actual = moe.Forward(device, x);
                Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), actual.AsReadOnlySpan<float>().ToArray());
            }
            Assert.Equal(4, calls.Count);
            Assert.Equal(new TensorShape(2 * width, width), calls[0].Shape);
            Assert.Equal(new TensorShape(width, width), calls[1].Shape);
            Assert.Same(calls[0], calls[2]);
            Assert.Same(calls[1], calls[3]);
        }
    }

    /// <summary>Advertise quantized projections to a CPU test double that executes the packed-weight path.</summary>
    public class PackedSupport : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            targetMethod?.Name == nameof(IBackend.SupportsResidentQuant) ? true : throw new NotSupportedException();
    }

    [Fact]
    public void DenseAndMxFp8GgufBanksUseSeparateGateAndUpRows()
    {
        const int width = 32;
        foreach (DType type in new[] { DType.F16, DType.BF16, DType.F8E4M3 })
        {
            using Fixture f = new();
            f.Add(Router, new(2, width), DType.F32).AsSpan<float>()[width] = 1f;
            foreach (string key in new[] { GateUp, Down })
            {
                int rows = key == GateUp ? width * 2 : width;
                Tensor bank = f.Add(key + ".weight", new(2, rows, width), type);
                if (type == DType.F8E4M3)
                {
                    Span<byte> selected = bank.AsSpan<byte>()[(rows * width)..];
                    selected[0] = 0x38;
                    if (key == GateUp) selected[width * width] = 0x40;
                    f.Add(key + ".mx_scale", new(2, rows, 1), DType.I8).AsSpan<byte>()[rows..].Fill(126);
                }
                else
                {
                    Span<ushort> selected = bank.AsSpan<ushort>()[(rows * width)..];
                    selected[0] = type == DType.F16 ? (ushort)0x3800 : (ushort)0x3F00;
                    if (key == GateUp) selected[width * width] = type == DType.F16 ? (ushort)0x3C00 : (ushort)0x3F80;
                }
            }
            using Inkling2Moe moe = new(0, Config(width), f.Weights);
            Tensor x = f.Add("input", new(1, width), DType.F32);
            x.AsSpan<float>()[0] = 1f;
            using Tensor actual = moe.Forward(f.Cpu, x);
            Assert.InRange(Math.Abs(actual.AsReadOnlySpan<float>()[0] - 4 * Situ(0.5, 1.0)), 0, 1e-6);
        }
    }

    [Fact]
    public void MissingMxScaleIsRejectedBeforeRouting()
    {
        using Fixture f = new();
        f.Add(Router, new(2, 32), DType.F32);
        f.Add(GateUp + ".weight", new(2, 64, 32), DType.F8E4M3);
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => new Inkling2Moe(0, Config(32), f.Weights));
        Assert.Contains("mx_scale", error.Message);
    }

    [Fact]
    public void NativeLayoutShiftsAttentionQueriesReversesDynamicTapsAndPacksMessages()
    {
        using Fixture f = new();
        f.Add("model.llm.middle_cycle_cross_pass_queries", new(2, 2), 1f, 2f, 7f, 8f);
        f.Add("model.llm.middle_cycle_cross_pass_kv_queries", new(2, 2), 3f, 4f, 5f, 6f);
        f.Add("model.llm.layers.6.attn.k_sconv.static_w", new(3, 2), 1f, 2f, 3f, 4f, 5f, 6f);
        f.Add("model.llm.layers.6.attn.rel_logits_proj.proj", new(2, 3), 1f, 2f, 3f, 4f, 5f, 6f);
        Tensor query = f.Add("model.llm.attn_res.attn_queries.5", new(2), 1f, 2f);
        Tensor gain = f.Add("model.llm.layers.6.controllers.attn.gain_weight", new(2, 1), 1f, 2f);
        Inkling2Config config = Config(2) with { CoreStart = 6, CoreEnd = 7 };
        Dictionary<string, Tensor> mapped = Inkling2HfWeights.Map(f.Weights, f.Owned, config);
        Assert.Same(query, mapped["blk.6.attn_res_query.weight"]);
        Assert.Same(gain, mapped["blk.6.loop_q_ctrl_gain.weight"]);
        Assert.Equal(new float[] { 5, 3, 1, 6, 4, 2 }, mapped["blk.6.attn_k_conv.weight"].AsReadOnlySpan<float>().ToArray());
        Assert.Equal(new float[] { 1, 4, 2, 5, 3, 6 }, mapped["blk.6.attn_rel_bias.weight"].AsReadOnlySpan<float>().ToArray());
        Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, mapped["blk.6.loop_msg_query.weight"].AsReadOnlySpan<float>().ToArray());
    }

    private static Inkling2Config Config(int width) => new()
    {
        HiddenSize = width, ExpertSize = width, ExpertCount = 2, ExpertsUsed = 1, RouteScale = 8f, GateCap = 4f, UpCap = 25f,
    };

    private static double Situ(double gate, double up) => 4 * Math.Tanh(gate / 4) / (1 + Math.Exp(-gate)) * 25 * Math.Tanh(up / 25);

    private sealed class Fixture : IDisposable
    {
        internal CpuBackend Cpu { get; } = new();
        internal HashSet<Tensor> Owned { get; } = [];
        internal Dictionary<string, Tensor> Weights { get; } = [];

        internal Tensor Add(string key, TensorShape shape, DType type)
        {
            Tensor result = new(shape, type);
            Owned.Add(result);
            result.AsSpan<byte>().Clear();
            Weights.Add(key, result);
            return result;
        }

        internal Tensor Add(string key, TensorShape shape, params float[] values)
        {
            Tensor result = Add(key, shape, DType.F32);
            values.CopyTo(result.AsSpan<float>());
            return result;
        }

        public void Dispose()
        {
            foreach (Tensor tensor in Owned) tensor.Dispose();
            Cpu.Dispose();
        }
    }
}
