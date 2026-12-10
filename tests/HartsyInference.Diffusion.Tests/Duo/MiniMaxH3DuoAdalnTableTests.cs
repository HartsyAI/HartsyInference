using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;
using static HartsyInference.Diffusion.Tests.Duo.MiniMaxH3DuoForwardTests;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>The Duo forwards reading precomputed AdaLN tables in place of the block <c>adaln_proj</c> weights, on the tiny two-block model.
/// An F32 table gives the forward of the <c>adaln_proj</c> linear; a BF16-reference table is the upstream rounding, which the engine's F32 linear
/// does not do, so it is checked bit for bit against an independent rounding of the same values and its distance from the linear is reported.</summary>
public sealed class MiniMaxH3DuoAdalnTableTests(ITestOutputHelper output)
{
    private const int Layers = 2;

    /// <summary>The table holds more times than the forward uses, in another order, so the row lookup is not the identity.</summary>
    private static readonly float[] TableTimes = [0.25f, 0.7f, 1f, 0f];

    private static readonly float[] ForwardTimes = [0f, 0.7f];

    [Fact]
    public void AnF32TableGivesTheForwardOfTheAdalnLinear()
    {
        using MiniMaxH3Transformer linear = Transformer(Layers);
        using MiniMaxH3Transformer tabled = Tabled(DuoAdalnPrecision.F32);

        (float[] expectedVideo, float[] expectedAudio) = Forward(linear);
        (float[] video, float[] audio) = Forward(tabled);

        float diff = Math.Max(MaxAbs(expectedVideo, video), MaxAbs(expectedAudio, audio));
        output.WriteLine($"F32 table vs adaln_proj linear, uncached forward: max |diff| {diff:E3} over {video.Length + audio.Length} outputs (max |output| {MaxAbs(expectedVideo):E3}).");
        Assert.True(diff <= 1e-6f, $"max |diff| {diff}");
        Assert.True(MaxAbs(expectedVideo) > 0.1f, "the output is not trivially small");
    }

    [Fact]
    public void AnF32TableGivesTheCachedForwardOfTheAdalnLinear()
    {
        using MiniMaxH3Transformer linear = Transformer(Layers);
        using MiniMaxH3Transformer tabled = Tabled(DuoAdalnPrecision.F32);

        float[] expected = CachedForward(linear);
        float[] got = CachedForward(tabled);

        float diff = MaxAbs(expected, got);
        output.WriteLine($"F32 table vs adaln_proj linear, cached forward (commit then denoise): max |diff| {diff:E3} over {got.Length} outputs.");
        Assert.True(diff <= 1e-6f, $"max |diff| {diff}");
    }

    /// <summary>The BF16-reference tables from <see cref="DuoAdalnTables.Build"/> and from the file <see cref="DuoRepacker.WriteAdalnTables"/> writes
    /// equal an independent BF16 rounding (round-to-nearest-even of the SiLU input row and of each output) bit for bit, and the two forwards that read
    /// them are bit-identical, with F32 weights and with BF16 weights plus a bias (the released form). The distance to the F32 linear is the rounding
    /// the BF16-reference mode applies (read from upstream code, not compared against an upstream dump), reported here.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ABf16ReferenceTableIsExactFromMemoryAndFromItsFile(bool bf16WithBias)
    {
        string folder = Path.Combine(Path.GetTempPath(), $"duo-adaln-{Guid.NewGuid():N}");
        try
        {
            Action<Dictionary<string, Tensor>>? edit = bf16WithBias ? Bf16WithBias : null;
            Dictionary<string, Tensor> weights = Weights(Layers);
            edit?.Invoke(weights);
            Dictionary<string, Tensor> built;
            Dictionary<string, float[]> reference;
            try
            {
                built = DuoAdalnTables.Build(weights, TableTimes, DuoAdalnPrecision.Bf16Reference);
                reference = IndependentBf16Tables(weights);
                WriteBackbone(Path.Combine(folder, "backbone"), weights);
            }
            finally
            {
                foreach (Tensor tensor in weights.Values) tensor.Dispose();
            }
            string file = Path.Combine(folder, "duo_adaln_tables.safetensors");
            DuoRepacker.WriteAdalnTables(Path.Combine(folder, "backbone"), TableTimes, file, DuoAdalnPrecision.Bf16Reference);
            using CheckpointSource source = CheckpointSource.Open(file);
            foreach ((string key, float[] values) in reference)
            {
                Assert.Equal(Bits(values), Bits(built[key].AsReadOnlySpan<float>().ToArray()));
                Assert.Equal(Bits(values), Bits(source.Weights[key].AsReadOnlySpan<float>().ToArray()));
            }

            using MiniMaxH3Transformer fromMemory = Transformer(Layers, blockAdaln: false, edit);
            fromMemory.UseDuoAdalnTables(built);
            using MiniMaxH3Transformer fromFile = Transformer(Layers, blockAdaln: false, edit);
            fromFile.UseDuoAdalnTables(new Dictionary<string, Tensor>(source.Weights));
            (float[] memoryVideo, float[] memoryAudio) = Forward(fromMemory);
            (float[] fileVideo, float[] fileAudio) = Forward(fromFile);
            Assert.Equal(Bits(memoryVideo), Bits(fileVideo));
            Assert.Equal(Bits(memoryAudio), Bits(fileAudio));

            using MiniMaxH3Transformer linear = Transformer(Layers, edit: edit);
            (float[] linearVideo, _) = Forward(linear);
            output.WriteLine($"BF16 weights with bias: {bf16WithBias}. BF16-reference table vs F32 adaln_proj linear: max |diff| {MaxAbs(linearVideo, memoryVideo):E3}, "
                + $"max |output| {MaxAbs(linearVideo):E3} (the BF16-reference rounding; not a tolerance).");
        }
        finally
        {
            if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public void ATimeOutsideTheTablesIsRefusedBeforeAnyWork()
    {
        using MiniMaxH3Transformer tabled = Tabled(DuoAdalnPrecision.F32);
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(1, VideoRowCount * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));

        // 0.7 plus one ulp is not 0.7: tables are matched by bits, never by nearness.
        float near = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(0.7f) + 1);
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => tabled.ForwardDuo(TestBackends.Cpu, layout,
            DuoAttentionMode.Causal, RefinerGroups(), text, video, audio, [0f, near]));
        Assert.Contains("AdaLN tables", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TablesThatDoNotFitTheModelAreRefusedAndLeftWithTheCaller()
    {
        using MiniMaxH3Transformer transformer = Transformer(Layers, blockAdaln: false);
        Dictionary<string, Tensor> good = BuildTables(DuoAdalnPrecision.F32);
        try
        {
            void Refused(Dictionary<string, Tensor> tables) => Assert.Throws<ArgumentException>(() => transformer.UseDuoAdalnTables(tables));

            Refused(Without(good, "blocks.1.adaln_proj.table"));
            Refused(Without(good, DuoRepacker.AdalnTimesKey));
            Refused(new Dictionary<string, Tensor>(good) { ["blocks.2.adaln_proj.table"] = good["blocks.0.adaln_proj.table"] });
            using Tensor narrow = new(new TensorShape(TableTimes.Length * 3L, 6L * Hidden - 1), DType.F32);
            Refused(new Dictionary<string, Tensor>(good) { ["blocks.0.adaln_proj.table"] = narrow });
            using Tensor repeated = MakeTensor(new TensorShape(TableTimes.Length), [0f, 0.7f, 1f, 0f]);
            Refused(new Dictionary<string, Tensor>(good) { [DuoRepacker.AdalnTimesKey] = repeated });
            // Nothing was kept or disposed by a refusal: the good set is still whole and is accepted once, then a second set is refused.
            transformer.UseDuoAdalnTables(good);
            good = [];
            Assert.Equal(TableTimes, transformer.DuoAdalnTimes.ToArray());
            Dictionary<string, Tensor> second = BuildTables(DuoAdalnPrecision.F32);
            try
            {
                Assert.Throws<InvalidOperationException>(() => transformer.UseDuoAdalnTables(second));
            }
            finally
            {
                foreach (Tensor tensor in second.Values) tensor.Dispose();
            }
        }
        finally
        {
            foreach (Tensor tensor in good.Values) tensor.Dispose();
        }
    }

    private static Dictionary<string, Tensor> Without(Dictionary<string, Tensor> tables, string key)
    {
        Dictionary<string, Tensor> copy = new(tables);
        copy.Remove(key);
        return copy;
    }

    private static MiniMaxH3Transformer Tabled(DuoAdalnPrecision precision)
    {
        MiniMaxH3Transformer transformer = Transformer(Layers, blockAdaln: false);
        transformer.UseDuoAdalnTables(BuildTables(precision));
        return transformer;
    }

    private static Dictionary<string, Tensor> BuildTables(DuoAdalnPrecision precision)
    {
        Dictionary<string, Tensor> weights = Weights(Layers);
        try
        {
            return DuoAdalnTables.Build(weights, TableTimes, precision);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    private static (float[] Video, float[] Audio) Forward(MiniMaxH3Transformer transformer)
    {
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(1, VideoRowCount * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));
        (Tensor v, Tensor? a) = transformer.ForwardDuo(TestBackends.Cpu, layout, DuoAttentionMode.Causal, RefinerGroups(), text, video, audio, ForwardTimes);
        using (v)
        using (a)
        {
            return (v.AsSpan<float>().ToArray(), a!.AsSpan<float>().ToArray());
        }
    }

    /// <summary>Commits shared text and reference rows at the clean time, then denoises four noisy rows against that history.</summary>
    private static float[] CachedForward(MiniMaxH3Transformer transformer)
    {
        IBackend backend = TestBackends.Cpu;
        IReadOnlyList<DuoGroup> refiner = [new DuoGroup(0, 0, DuoGroupKind.Text, DuoModality.None, 0, 2)];
        float[] videoAll = Values(5, 6 * VideoIn);
        using Tensor text = MakeTensor(new TensorShape(2, TextDim), Values(2, 2 * TextDim));
        using DuoStreamCache cache = new(backend, blocks: Layers, width: Inner, capacityRows: 8);
        DuoLayout prefix = CachedLayout(
            [new DuoGroup(0, 0, DuoGroupKind.Shared, DuoModality.None, 0, 2), new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 2, 4)],
            [1, 1, 0, 0], [0, 0, 0, 0], [2, 3], [0, 1], [0, 1], [], 0);
        using (Tensor prefixVideo = MakeTensor(new TensorShape(2, VideoIn), videoAll[..(2 * VideoIn)]))
        {
            (Tensor committed, _) = transformer.ForwardDuoCached(backend, prefix, DuoAttentionMode.Causal, refiner, text, prefixVideo, null, [1f], cache, commit: true);
            committed.Dispose();
        }
        DuoLayout current = CachedLayout([new DuoGroup(0, 0, DuoGroupKind.Noisy, DuoModality.Video, 0, 4)],
            [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3], [], [], [0], 4);
        using Tensor currentVideo = MakeTensor(new TensorShape(4, VideoIn), videoAll[(2 * VideoIn)..]);
        (Tensor denoised, _) = transformer.ForwardDuoCached(backend, current, DuoAttentionMode.Causal, [], null, currentVideo, null, [1f, 0.7f], cache, commit: false);
        using (denoised)
        {
            return denoised.AsSpan<float>().ToArray();
        }
    }

    /// <summary>Upstream's numerics written out directly: the time embedding as the repack computes it (its F32 time embedder), then SiLU
    /// rounded to BF16, the product with each weight row summed in double, rounded to F32 and then to BF16, laid out at row
    /// <c>time * 3 + modality</c>.</summary>
    private static Dictionary<string, float[]> IndependentBf16Tables(Dictionary<string, Tensor> weights)
    {
        float[] embeddings = DuoAdalnTables.TimeEmbeddings(TableTimes, weights["time_embedder.proj_in.weight"], null,
            weights["time_embedder.proj_out.weight"], null);
        Dictionary<string, float[]> tables = [];
        for (int block = 0; block < Layers; block++)
        {
            float[] w = AsF32(weights[$"blocks.{block}.adaln_proj.linear.weight"]);
            float[]? bias = weights.TryGetValue($"blocks.{block}.adaln_proj.linear.bias", out Tensor? b) ? AsF32(b) : null;
            int outDim = w.Length / TimeEmbedDim;
            float[] table = new float[TableTimes.Length * outDim];
            for (int t = 0; t < TableTimes.Length; t++)
            {
                float[] silu = new float[TimeEmbedDim];
                for (int k = 0; k < TimeEmbedDim; k++)
                {
                    float x = embeddings[t * TimeEmbedDim + k];
                    silu[k] = RoundBf16(x / (1f + MathF.Exp(-x)));
                }
                for (int n = 0; n < outDim; n++)
                {
                    double sum = bias?[n] ?? 0;
                    for (int k = 0; k < TimeEmbedDim; k++) sum += (double)silu[k] * w[n * TimeEmbedDim + k];
                    // Output n of time t sits at row t * 3 + n / (6 * hidden), column n % (6 * hidden): the same row-major place.
                    table[t * outDim + n] = RoundBf16((float)sum);
                }
            }
            tables[$"blocks.{block}.adaln_proj.table"] = table;
        }
        return tables;
    }

    /// <summary>Round to nearest even at BF16, kept in F32 (finite inputs only).</summary>
    private static float RoundBf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
        return BitConverter.UInt32BitsToSingle(rounded);
    }

    private static void WriteBackbone(string folder, Dictionary<string, Tensor> weights)
    {
        Directory.CreateDirectory(folder);
        List<SafeTensorsStreamWriter.Entry> entries = [];
        foreach ((string key, Tensor tensor) in weights.Where(w => w.Key.StartsWith("time_embedder.", StringComparison.Ordinal) || w.Key.Contains(".adaln_proj.", StringComparison.Ordinal)))
        {
            entries.Add(new SafeTensorsStreamWriter.Entry(key, tensor.DType, tensor.Shape, () => (tensor, false)));
        }
        SafeTensorsStreamWriter.Write(Path.Combine(folder, "model.safetensors"), entries);
    }

    /// <summary>The released form of the block <c>adaln_proj</c>: BF16 weights (the tiny values rounded to nearest even, so the cast is exact) and
    /// an F32 bias.</summary>
    private static void Bf16WithBias(Dictionary<string, Tensor> weights)
    {
        for (int block = 0; block < Layers; block++)
        {
            string key = $"blocks.{block}.adaln_proj.linear.weight";
            Tensor f32 = weights[key];
            float[] rounded = f32.AsReadOnlySpan<float>().ToArray().Select(RoundBf16).ToArray();
            using Tensor exact = MakeTensor(f32.Shape, rounded);
            weights[key] = exact.CastTo(DType.BF16);
            f32.Dispose();
            weights[$"blocks.{block}.adaln_proj.linear.bias"] = MakeTensor(new TensorShape(f32.Shape[0]), Values(300 + block, (int)f32.Shape[0], 0.3f));
        }
    }

    private static float[] AsF32(Tensor tensor) => tensor.DType == DType.BF16
        ? tensor.AsReadOnlySpan<ushort>().ToArray().Select(b => BitConverter.UInt32BitsToSingle((uint)b << 16)).ToArray()
        : tensor.AsReadOnlySpan<float>().ToArray();

    private static int[] Bits(float[] values) => values.Select(BitConverter.SingleToInt32Bits).ToArray();

    private static float MaxAbs(float[] values) => values.Max(MathF.Abs);

    private static float MaxAbs(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        float max = 0f;
        for (int i = 0; i < expected.Length; i++) max = MathF.Max(max, MathF.Abs(expected[i] - actual[i]));
        return max;
    }
}
