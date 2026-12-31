using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Tests.Inkling2;

/// <summary>Checks packed GGUF loading, expert slicing and cached inference against identical widened weights.</summary>
public sealed class Inkling2QuantFileTests
{
    private const int Experts = 4, Hidden = 16, Intermediate = 256;

    public static IEnumerable<object[]> Codecs => GgufCodecRegistry.Registered.Select(type => new object[] { type.Name });

    [Theory]
    [MemberData(nameof(Codecs))]
    public void PackedDownBanksMatchF32ThroughPrefillAndDecode(string codec)
    {
        DType type = GgufCodecRegistry.Registered.Single(type => type.Name == codec);
        using Tensor packed = new(new TensorShape(Experts, Hidden, Intermediate), type);
        // Bounded synthetic block bytes keep F16 scales finite even for read-only codecs.
        Span<byte> bytes = packed.AsSpan<byte>();
        Random random = new(2810);
        for (int i = 0; i < bytes.Length; i++) bytes[i] = (byte)random.Next(0x20, 0x30);
        if (type == DType.MXFP4)
            for (int i = 0; i < bytes.Length; i += type.BlockByteSize) bytes[i] = 123;
        using Tensor wide = GgufDequantizer.Dequantize(packed, DType.F32);
        using GgufLoader source = new();
        source.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Inkling2", "tiny.gguf"));
        DirectoryInfo temp = Directory.CreateTempSubdirectory("inkling2-");
        try
        {
            float[] expected = Run(source, Path.Combine(temp.FullName, "wide.gguf"), wide);
            float[] actual = Run(source, Path.Combine(temp.FullName, "packed.gguf"), packed);
            Assert.Equal(4 * 29, actual.Length);
            Assert.True(actual.All(float.IsFinite));
            Assert.Equal(expected, actual);
            // The comparison would also pass if both routes ignored the down projection.
            wide.AsSpan<float>().Clear();
            Assert.NotEqual(Run(source, Path.Combine(temp.FullName, "zero.gguf"), wide), actual);
        }
        finally { temp.Delete(recursive: true); }
    }

    private static float[] Run(GgufLoader source, string path, Tensor down)
    {
        using GgufWriter writer = new(path);
        foreach (string key in source.Metadata.Keys)
        {
            Assert.True(source.Metadata.TryGetValue(key, out object? value));
            writer.SetMetadata(key, value!);
        }
        writer.SetMetadata("inkling2_loop.expert_feed_forward_length", (uint)Intermediate);
        foreach ((string name, GgufTensorDescriptor desc) in source.Descriptors)
        {
            if (name.EndsWith(".ffn_down_exps.weight", StringComparison.Ordinal)) writer.AddTensor(name, down);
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
        using CpuBackend backend = new();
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
