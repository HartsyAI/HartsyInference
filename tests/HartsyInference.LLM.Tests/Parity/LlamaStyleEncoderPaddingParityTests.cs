using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>The padding rows of a right-padded prompt against a tiny random transformers <c>Qwen3Model</c>
/// (<c>tests/python-reference/dump_llama_padding_tiny.py</c>), for both rotary conventions of <see cref="TextEncoderPadding"/>.</summary>
/// <remarks>The transformer that reads these features attends to every row without a text mask, so a padding row at the
/// wrong position is as wrong as a real token at the wrong position. Four prompts of 12 tokens, valid 5, 1, 11 and 12. Only
/// 5 and 11 tell the conventions apart: with one real token every padding row attends it with weight 1 whatever its
/// position, and with 12 there is no padding.</remarks>
public sealed unsafe class LlamaStyleEncoderPaddingParityTests
{
    private const int Hidden = 32, Layers = 3, QueryHeads = 4, KvHeads = 2, HeadDim = 8, Intermediate = 48, Vocab = 64;
    private const int SeqLen = 12, Cases = 4;
    private const float RowRelativeRmsGate = 1e-5f;
    private static readonly int[] Taps = [1, 2];
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "LlamaPadding");

    [Theory]
    [InlineData("sequential")]
    [InlineData("mask_derived")]
    public void EveryRowMatchesTransformers(string convention)
    {
        using Fixture fixture = new();
        using CpuBackend backend = new();
        for (int c = 0; c < Cases; c++)
        {
            (int[] ids, int valid) = fixture.Case(c);
            float[] want = fixture.Expected(c, convention);
            using Tensor got = fixture.Encoder.EncodeMultiLayer(backend, [ids], Taps, interleavedLayout: false, Layout(convention, valid));
            float[] actual = got.AsSpan<float>().ToArray();
            Assert.Equal(want.Length, actual.Length);
            for (int row = 0; row < SeqLen; row++)
            {
                float relative = RelativeRms(Row(actual, row), Row(want, row));
                Assert.True(relative <= RowRelativeRmsGate,
                    $"{convention}, valid {valid}, row {row}: relative RMS {relative} against transformers (gate {RowRelativeRmsGate}).");
            }
        }
    }

    /// <summary>The fixture must tell the conventions apart, or the test above would pass with the wrong one.</summary>
    [Fact]
    public void TheConventionsAgreeOnRealTokensAndDifferOnPaddingRows()
    {
        using Fixture fixture = new();
        using CpuBackend backend = new();
        (int[] ids, int valid) = fixture.Case(0);
        using Tensor sequential = fixture.Encoder.EncodeMultiLayer(backend, [ids], Taps, false, TextEncoderPadding.SequentialPositions(valid));
        using Tensor derived = fixture.Encoder.EncodeMultiLayer(backend, [ids], Taps, false, TextEncoderPadding.MaskDerivedPositions(valid));
        float[] a = sequential.AsSpan<float>().ToArray();
        float[] b = derived.AsSpan<float>().ToArray();
        for (int row = 0; row < valid; row++)
            Assert.True(RelativeRms(Row(a, row), Row(b, row)) <= RowRelativeRmsGate, $"real row {row} moved with the padding position");
        // Row valid + 1 onward: position 1 is no padding row's own index there (valid is 5).
        for (int row = valid + 1; row < SeqLen; row++)
        {
            Assert.True(RelativeRms(Row(a, row), Row(b, row)) > 1e-2f, $"padding row {row} is the same under both conventions");
            Assert.True(RelativeRms(Row(a, row), Row(fixture.Expected(0, "mask_derived"), row)) > 1e-2f,
                $"sequential padding row {row} also matches the mask-derived reference");
        }
        // Mask-derived padding rows share one position, one token and one key set, so they are one vector.
        for (int row = valid + 1; row < SeqLen; row++)
            Assert.True(RelativeRms(Row(b, row), Row(b, valid)) <= RowRelativeRmsGate, $"mask-derived padding row {row} differs from row {valid}");
    }

    [Fact]
    public void OwnIndexIsNotARotaryPosition()
    {
        Assert.Equal(7, TextEncoderPadding.SequentialPositions(3).PositionOf(7));
        Assert.Equal(1, TextEncoderPadding.MaskDerivedPositions(3).PositionOf(7));
        Assert.Equal(2, TextEncoderPadding.MaskDerivedPositions(3).PositionOf(2));
        using Fixture fixture = new();
        using CpuBackend backend = new();
        (int[] ids, _) = fixture.Case(0);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            fixture.Encoder.EncodeMultiLayer(backend, [ids], Taps, false, new TextEncoderPadding(3, -2));
        });
    }

    /// <summary>A prompt that fills its length is the unpadded encode under either convention.</summary>
    [Fact]
    public void AFullLengthPromptIsTheUnpaddedEncode()
    {
        using Fixture fixture = new();
        using CpuBackend backend = new();
        (int[] ids, int valid) = fixture.Case(3);
        Assert.Equal(SeqLen, valid);
        Assert.Equal(fixture.Expected(3, "sequential"), fixture.Expected(3, "mask_derived"));
        using Tensor unpadded = fixture.Encoder.EncodeMultiLayer(backend, [ids], Taps);
        float[] actual = unpadded.AsSpan<float>().ToArray();
        float[] want = fixture.Expected(3, "sequential");
        for (int row = 0; row < SeqLen; row++)
            Assert.True(RelativeRms(Row(actual, row), Row(want, row)) <= RowRelativeRmsGate, $"row {row} of the unpadded encode");
    }

    private static TextEncoderPadding Layout(string convention, int valid) => convention == "sequential"
        ? TextEncoderPadding.SequentialPositions(valid) : TextEncoderPadding.MaskDerivedPositions(valid);

    private static float[] Row(float[] values, int row)
    {
        int width = Taps.Length * Hidden;
        return values.AsSpan(row * width, width).ToArray();
    }

    private static float RelativeRms(float[] actual, float[] expected)
    {
        double error = 0, scale = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            error += d * d;
            scale += (double)expected[i] * expected[i];
        }
        return (float)Math.Sqrt(error / scale);
    }


    /// <summary>The padded M-RoPE entry (<see cref="LlamaStyleEncoder.EncodeEmbedsMrope"/> with a <see cref="TextEncoderPadding"/>, what
    /// LongCat-Image's edit prompt takes) against the padded plain path whose rows are checked against transformers above: with an M-RoPE
    /// table whose three axes all count the token index (a text-only prompt), the two entries are one computation.</summary>
    [Fact]
    public void PaddedMropeEntryEqualsThePaddedPlainPathForATextOnlyPrompt()
    {
        using Fixture fixture = new();
        using CpuBackend backend = new();
        const int half = HeadDim / 2;
        float[] cos = new float[SeqLen * half], sin = new float[SeqLen * half];
        for (int s = 0; s < SeqLen; s++)
        {
            for (int j = 0; j < half; j++)
            {
                double angle = s * Math.Pow(1_000_000.0, -2.0 * j / HeadDim);
                cos[s * half + j] = (float)Math.Cos(angle);
                sin[s * half + j] = (float)Math.Sin(angle);
            }
        }
        for (int c = 0; c < Cases; c++)
        {
            (int[] ids, int valid) = fixture.Case(c);
            using Tensor plain = fixture.Encoder.EncodeMultiLayer(backend, [ids], [Layers], interleavedLayout: false,
                TextEncoderPadding.MaskDerivedPositions(valid), normalizeFinalOutput: true);
            using Tensor embeds = fixture.Encoder.LookupEmbeddings(ids);
            using Tensor mrope = fixture.Encoder.EncodeEmbedsMrope(backend, embeds, cos, sin, padding: TextEncoderPadding.MaskDerivedPositions(valid));

            float relative = RelativeRms(mrope.AsSpan<float>().ToArray(), plain.AsSpan<float>().ToArray());
            Assert.True(relative <= RowRelativeRmsGate, $"valid {valid}: padded M-RoPE entry is {relative} from the padded plain path.");
        }
    }
    /// <summary>The tiny Qwen3 encoder and the reference outputs; owns the loaders its weights point into.</summary>
    private sealed class Fixture : IDisposable
    {
        private readonly SafeTensorsLoader _weights = new();
        private readonly SafeTensorsLoader _expected = new();

        public Fixture()
        {
            _weights.Load(Path.Combine(Dir, "weights.safetensors"));
            _expected.Load(Path.Combine(Dir, "expected.safetensors"));
            Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
            foreach (string name in _weights.Descriptors.Keys)
                weights[name] = _weights.GetTensor(name);
            Encoder = new LlamaStyleEncoder(new LlamaStyleEncoderConfig
            {
                HiddenSize = Hidden,
                NumLayers = Layers,
                NumQueryHeads = QueryHeads,
                NumKvHeads = KvHeads,
                HeadDim = HeadDim,
                IntermediateSize = Intermediate,
                VocabSize = Vocab,
                MaxPositionEmbeddings = 64,
                RopeTheta = 1_000_000f,
                RmsNormEps = 1e-6f,
                QkHeadNorm = true,
                AttentionBias = false,
            });
            Encoder.LoadWeights(weights);
        }

        public LlamaStyleEncoder Encoder { get; }

        public (int[] Ids, int ValidLength) Case(int index)
        {
            Tensor ids = _expected.GetTensor($"case{index}.input_ids");
            Tensor valid = _expected.GetTensor($"case{index}.valid_length");
            return (new ReadOnlySpan<int>((void*)ids.DataPointer, (int)ids.ElementCount).ToArray(), *(int*)valid.DataPointer);
        }

        public float[] Expected(int index, string convention)
        {
            Tensor want = _expected.GetTensor($"case{index}.{convention}");
            return new ReadOnlySpan<float>((void*)want.DataPointer, (int)want.ElementCount).ToArray();
        }

        public void Dispose()
        {
            Encoder.Dispose();
            _weights.Dispose();
            _expected.Dispose();
        }
    }
}
