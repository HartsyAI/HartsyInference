using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Inkling2;

/// <summary>Checks packed GGUF loading, expert slicing and cached inference against identical widened weights.</summary>
public sealed class Inkling2QuantFileTests(ITestOutputHelper log)
{
    private const int Experts = 4, Hidden = 16, Intermediate = 256;

    public static IEnumerable<object[]> Codecs => GgufCodecRegistry.Registered.Select(type => new object[] { type.Name });

    [Theory]
    [MemberData(nameof(Codecs))]
    public void PackedDownBanksMatchF32ThroughPrefillAndDecode(string codec)
    {
        using CpuBackend backend = new();
        (float[] expected, float[] actual, float[] zero) = Compare(backend, GgufCodecRegistry.Registered.Single(type => type.Name == codec));
        Assert.Equal(expected, actual);
        Assert.NotEqual(zero, actual);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void CudaPackedAndMixedDownBanksMatchWidenedLogits()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        List<string> failures = [];
        foreach (DType type in GgufCodecRegistry.Registered) Check(type);
        // Alternating layers exercise resident K blocks and host-expanded Q4_1 in a single recurrent pass.
        Check(DType.Q4_K, DType.Q4_1);
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));

        void Check(DType type, DType? alternate = null)
        {
            (float[] expected, float[] actual, float[] zero) = Compare(cuda, type, alternate);
            string label = alternate is null ? type.Name : $"{type.Name}+{alternate.Value.Name}";
            string route = cuda.SupportsResidentQuant(type) ? "resident" : "host";
            if (alternate is { } second) route += cuda.SupportsResidentQuant(second) ? "+resident" : "+host";
            for (int row = 0; row < 4; row++)
            {
                float peak = 0, signal = 0;
                for (int i = row * 29; i < (row + 1) * 29; i++)
                {
                    peak = Math.Max(peak, Math.Abs(actual[i] - expected[i]));
                    signal = Math.Max(signal, Math.Abs(expected[i] - zero[i]));
                }
                // A drift budget of two half-precision roundings per visit (8 layers + 2 extra passes
                // over 4 layers), capped at a tenth of the measured effect of the expert projections.
                const float Budget = 16 * 2 * (1f / 2048);
                float limit = Math.Min(Budget, signal * 0.1f);
                string evidence = $"{label} {route} row={row} maxAbs={peak:G8} zeroDelta={signal:G8} limit={limit:G8}";
                log.WriteLine(evidence);
                if (!(signal > 1e-5f && float.IsFinite(signal) && peak <= limit)) failures.Add(evidence);
            }
        }
    }

    [Fact]
    public void KBlocksMayNotCrossExpertRowsEvenWhenTheWholeBankIsAligned()
    {
        const int Width = 128;
        Inkling2Config config = new() { HiddenSize = Hidden, ExpertCount = Experts, ExpertSize = Width, ExpertsUsed = 2 };
        using Tensor router = new(new TensorShape(Experts, Hidden), DType.F32);
        using Tensor gate = new(new TensorShape(Experts, 2 * Width, Hidden), DType.F32);
        using Tensor down = new(new TensorShape(Experts, Hidden, Width), DType.Q4_K);
        Dictionary<string, Tensor> weights = new()
        {
            ["blk.0.ffn_gate_inp.weight"] = router, ["blk.0.ffn_gate_up_exps.weight"] = gate,
            ["blk.0.ffn_down_exps.weight"] = down,
        };
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => new Inkling2Moe(0, config, weights));
        Assert.Contains("blk.0.ffn_down_exps.weight", error.Message);
    }

    private static Tensor Packed(DType type)
    {
        Tensor packed = new(new TensorShape(Experts, Hidden, Intermediate), type);
        // Bounded synthetic block bytes keep F16 scales finite even for read-only codecs.
        Span<byte> bytes = packed.AsSpan<byte>();
        Random random = new(2810);
        for (int i = 0; i < bytes.Length; i++) bytes[i] = (byte)random.Next(0x20, 0x30);
        if (type == DType.MXFP4)
            for (int i = 0; i < bytes.Length; i += type.BlockByteSize) bytes[i] = 123;
        return packed;
    }

    private static (float[] Expected, float[] Actual, float[] Zero) Compare(IBackend backend, DType type, DType? alternate = null)
    {
        using Tensor packed = Packed(type);
        using Tensor wide = GgufDequantizer.Dequantize(packed, DType.F32);
        using Tensor? other = alternate is null ? null : Packed(alternate.Value);
        using Tensor? otherWide = other is null ? null : GgufDequantizer.Dequantize(other, DType.F32);
        using Tensor? scales = backend.Device.IsCpu ? null : new(new TensorShape(Experts), DType.F32);
        if (scales is not null)
        {
            // Keep arbitrary block bytes in the tiny model's weight range to avoid saturating the logit cap.
            float peak = 0;
            foreach (float value in wide.AsReadOnlySpan<float>()) peak = Math.Max(peak, Math.Abs(value));
            scales.AsSpan<float>().Fill(MathF.ScaleB(1, -2 - MathF.ILogB(peak)));
        }
        using GgufLoader source = new();
        source.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Inkling2", "tiny.gguf"));
        DirectoryInfo temp = Directory.CreateTempSubdirectory("inkling2-");
        try
        {
            float[] expected = Run(backend, source, Path.Combine(temp.FullName, "wide.gguf"), wide, otherWide, scales);
            float[] actual = Run(backend, source, Path.Combine(temp.FullName, "packed.gguf"), packed, other, scales);
            Assert.Equal(4 * 29, actual.Length);
            Assert.True(actual.All(float.IsFinite));
            // The comparison would also pass if both routes ignored the down projection.
            wide.AsSpan<float>().Clear();
            float[] zero = Run(backend, source, Path.Combine(temp.FullName, "zero.gguf"), wide, null, scales);
            return (expected, actual, zero);
        }
        finally { temp.Delete(recursive: true); }
    }

    private static float[] Run(IBackend backend, GgufLoader source, string path, Tensor down, Tensor? alternate, Tensor? scales)
    {
        using GgufWriter writer = new(path);
        foreach (string key in source.Metadata.Keys)
        {
            Assert.True(source.Metadata.TryGetValue(key, out object? value));
            writer.SetMetadata(key, value!);
        }
        writer.SetMetadata("inkling2_loop.expert_feed_forward_length", (uint)Intermediate);
        int layer = 0;
        foreach ((string name, GgufTensorDescriptor desc) in source.Descriptors)
        {
            if (name.EndsWith(".ffn_down_exps.weight", StringComparison.Ordinal))
            {
                writer.AddTensor(name, alternate is not null && layer++ % 2 == 1 ? alternate : down);
                if (scales is not null) writer.AddTensor(name[..^".weight".Length] + ".scale", scales);
            }
            else if (name.EndsWith(".ffn_gate_up_exps.weight", StringComparison.Ordinal))
                writer.AddTensor(name, new(Experts, 2 * Intermediate, Hidden), DType.F32, () => ExpandGateUp(source, name));
            else
            {
                // The reader exposes GGUF axes and the writer accepts row-major axes.
                TensorShape shape = new(Enumerable.Range(0, desc.Shape.Rank).Reverse().Select(i => desc.Shape[i]).ToArray());
                writer.AddTensor(name, shape, desc.DType, () => source.GetTensor(name));
            }
        }
        writer.Flush();
        using Inkling2LanguageModel model = Inkling2LanguageModel.Load(path, backend);
        using ISequenceState state = model.Transformer.CreateSequenceState(new SequenceStateOptions(4));
        using Tensor prefix = model.Transformer.Prefill(new PrefillChunk(new[] { 1, 8, 15 }, 0), state);
        using Tensor first = model.Transformer.ProjectLogits(prefix, 3);
        using Tensor next = model.Transformer.DecodeBatch([4], [state]);
        using Tensor last = model.Transformer.ProjectLogits(next, 1);
        Assert.Equal(4, state.Length);
        return [.. first.AsReadOnlySpan<float>(), .. last.AsReadOnlySpan<float>()];
    }

    private static Tensor ExpandGateUp(GgufLoader source, string name)
    {
        // Spread each half's eight original rows over block boundaries and the tail of a 256-wide expert.
        ReadOnlySpan<int> positions = [0, 31, 32, 63, 64, 127, 128, 255];
        using Tensor original = source.GetTensor(name);
        Tensor result = new(new TensorShape(Experts, 2 * Intermediate, Hidden), DType.F32);
        Span<float> destination = result.AsSpan<float>();
        destination.Clear();
        for (int half = 0; half < 2 * Experts; half++)
        for (int i = 0; i < positions.Length; i++)
            original.AsReadOnlySpan<float>().Slice((half * positions.Length + i) * Hidden, Hidden)
                .CopyTo(destination[((half * Intermediate + positions[i]) * Hidden)..]);
        return result;
    }
}
