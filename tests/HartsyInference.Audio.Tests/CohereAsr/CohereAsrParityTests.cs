using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>Cohere Transcribe 2 against the official transformers code, stage by stage, on the repo's own test clips. The reference is
/// <c>tests/python-reference/cohere-asr/official_ref.py</c>: the unchanged <c>cohere_asr_v2</c> modeling, configuration, feature-extraction and processing files
/// of transformers @ 1d95f4f (run in float32 on the CPU, dither off), which writes per clip the padded log-mel features and their attention mask, the output of the
/// encoder taps, the encoder output, and the decoder's logits for the whole teacher-forced sequence. Each stage here starts from the reference's saved input for
/// that stage, so an error is attributed to the stage that made it, and the decoder is fed the reference's tokens so both sides see the same history. A dump that
/// is missing fails the test; the bounds sit just above what each backend measured (see <see cref="Bounds"/>).
///
/// <para>The folders come from <c>HARTSY_COHERE_ASR_DIR</c> (the model: config, weights, tokenizer, <c>tests/audio</c>) and
/// <c>HARTSY_COHERE_ASR_REF_DIR</c> (the dumps), and for the nano model the <c>_NANO</c> pair.</para></summary>
public sealed class CohereAsrParityTests(ITestOutputHelper output)
{
    /// <summary>Test clip file (also the dump's name) and language.</summary>
    public static readonly (string Wav, string Language)[] Clips =
    [
        ("ar_eg-1672__row_000408", "ar"),
        ("en_us-1671__row_000110", "en"),
        ("ja_jp-1744__row_000641", "ja"),
    ];

    /// <summary>What a backend may differ from the reference by, as relative L2 error per stage (<c>|ours - theirs| / |theirs|</c>).</summary>
    private sealed record Bounds(float Features, float EncoderLayers, float EncoderOut, float DecoderLogits, float WordTimestampHead, float WordBoundaryHead);

    // Measured 2026-12-16 against the official dumps (see the PR text); a change that moves one of these must say why.
    private static readonly Bounds CpuNano = new(6e-6f, 1.5e-5f, 9e-6f, 1e-6f, 6e-7f, 6e-7f);
    private static readonly Bounds CudaNano = new(6e-6f, 5e-3f, 3e-3f, 1e-6f, 6e-7f, 1.5e-4f);
    // The same nano run with the cuDNN convolution knobs off (HARTSY_COHERE_ASR_EXACT_CONV=1): the conformer convolutions then stop using TF32 and the encoder
    // lands where the CPU does (layers 1.2e-5, output 7.9e-6, measured 2026-12-16 on the RTX 3060); the wide CudaNano/CudaFull bounds are the default cuDNN arithmetic.
    // The boundary head was not measured with exact convolutions, so it keeps the default bound.
    private static readonly Bounds CudaNanoExactConv = new(6e-6f, 1.5e-5f, 1e-5f, 1e-6f, 6e-7f, 1.5e-4f);
    private static readonly Bounds CudaFull = new(6e-6f, 1.3e-2f, 1.7e-2f, 1e-6f, 6e-7f, 1.5e-4f);

    [RealWeightsFact("HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_NANO_REF_DIR")]
    public void Nano_EveryStage_MatchesUpstream_OnCpu()
    {
        using CpuBackend backend = new();
        RunStages(backend, "HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_NANO_REF_DIR", CpuNano);
    }

    [CudaRealWeightsFact("HARTSY_COHERE_ASR_DIR", "HARTSY_COHERE_ASR_REF_DIR")]
    public void Full_EveryStage_MatchesUpstream_OnCuda()
    {
        using ExactConvolutions conv = new();
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        RunStages(backend, "HARTSY_COHERE_ASR_DIR", "HARTSY_COHERE_ASR_REF_DIR", CudaFull);
    }

    [CudaRealWeightsFact("HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_NANO_REF_DIR")]
    public void Nano_EveryStage_MatchesUpstream_OnCuda()
    {
        using ExactConvolutions conv = new();
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        RunStages(backend, "HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_NANO_REF_DIR", ExactConvolutions.Requested ? CudaNanoExactConv : CudaNano);
    }

    /// <summary>With <c>HARTSY_COHERE_ASR_EXACT_CONV=1</c>, turns the cuDNN convolution routes off (they run F32 convolutions through TF32 tensor cores) so the
    /// stages measure the encoder with exact convolutions; set before the backend is made, restored on dispose.</summary>
    private sealed class ExactConvolutions : IDisposable
    {
        public static bool Requested => Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_EXACT_CONV") == "1";

        private readonly bool _on = Requested;

        public ExactConvolutions()
        {
            if (!_on) return;
            KnobStore.Set(EngineKnobs.AudioConvCudnn, false);
            KnobStore.Set(EngineKnobs.ConvCudnn, false);
            KnobStore.Set(EngineKnobs.ConvCudnnF32, false);
        }

        public void Dispose()
        {
            if (!_on) return;
            KnobStore.Clear(EngineKnobs.AudioConvCudnn);
            KnobStore.Clear(EngineKnobs.ConvCudnn);
            KnobStore.Clear(EngineKnobs.ConvCudnnF32);
        }
    }

    private void RunStages(IBackend backend, string modelVariable, string referenceVariable, Bounds bounds)
    {
        string model = Environment.GetEnvironmentVariable(modelVariable)!;
        string reference = Environment.GetEnvironmentVariable(referenceVariable)!;
        using CohereAsrModel asr = CohereAsrModel.Load(model);
        // The stages run under the same exact-float32 setting Transcribe uses (HARTSY_COHERE_ASR_TF32=1 measures the engine-wide TF32 GEMMs instead).
        using ExactGemmScope exact = new(backend, Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_TF32") != "1");
        asr.PreloadWeights(backend);
        foreach ((string wav, string language) in Clips)
        {
            string name = wav[..wav.IndexOf('-')];
            string dump = Path.Combine(reference, wav + ".safetensors");
            Assert.True(File.Exists(dump), $"{name}: the official-reference dump '{dump}' is missing (make it with tests/python-reference/cohere-asr/official_ref.py)");
            using SafeTensorsLoader loader = new();
            loader.Load(dump);
            Dictionary<string, Tensor> expected = loader.GetAllTensors();

            // The reference pads the clip to a multiple and masks the padding: only the valid frames are compared and fed on.
            int valid = (int)Floats(expected["attention_mask"]).Sum();
            int melBins = asr.Config.MelBins;
            float[] expectedMel = Floats(expected["mel"])[..(valid * melBins)];

            float[] samples = ReadWav16k(Path.Combine(model, "tests", "audio", wav + ".wav"));
            // The reference ran with the dither off (the processor's default is 1e-5, seeded by the clip length: that path is checked against torch in CohereAsrFrontEndTests),
            // so the comparison runs the same front end with the dither off too.
            using Tensor features = new CohereAsrFeatureExtractor(asr.Config with { Dither = 0f }).Compute(samples);
            Assert.Equal(valid, (int)features.Shape[0]);
            Check(name, "features", Floats(features), expectedMel, bounds.Features);
            output.WriteLine($"{name} features: max abs {MaxAbsError(Floats(features), expectedMel):E3}");

            // Every later stage starts from the reference's own features, not ours.
            using Tensor referenceMel = new(new TensorShape(valid, melBins), DType.F32);
            expectedMel.CopyTo(referenceMel.AsSpan<float>());
            Dictionary<int, float[]> taps = [];
            HashSet<int> wanted = [CohereAsrEncoder.SubsamplerTap, .. expected.Keys.Where(static k => k.StartsWith("layer", StringComparison.Ordinal))
                .Select(static k => int.Parse(k.AsSpan(5)))];
            using Tensor encoded = asr.Encoder.Forward(backend, referenceMel, (layer, tensor) => taps[layer] = Floats(tensor), wanted);
            Assert.True(wanted.Count >= 3, $"{name}: the dump holds too few encoder taps ({wanted.Count})");
            foreach (int layer in wanted.Order())
            {
                string key = layer == CohereAsrEncoder.SubsamplerTap ? "subsample" : $"layer{layer}";
                Check(name, $"encoder {key}", taps[layer], Rows(expected[key], taps[layer].Length), bounds.EncoderLayers);
            }
            Check(name, "encoder output", Floats(encoded), Rows(expected["encoder_out"], Floats(encoded).Length), bounds.EncoderOut);

            // The alignment heads read the reference's own layer outputs (the dump holds the layers it tapped), so only the heads' error shows.
            if (asr.AlignmentHead is { } head)
            {
                int ctcLayer = asr.Config.WordTimestampLayer;
                int boundaryLayer = asr.Config.WordBoundaryLayer;
                Assert.True(expected.ContainsKey($"layer{ctcLayer}") && expected.ContainsKey($"layer{boundaryLayer}") && expected.ContainsKey("ctc_logits")
                    && expected.ContainsKey("boundary_logits"), $"{name}: the dump holds no alignment head outputs (layers {ctcLayer} and {boundaryLayer}, ctc_logits, boundary_logits)");
                using (Tensor states = Matrix(expected[$"layer{ctcLayer}"]))
                {
                    float[] ours = head.CtcLogProbabilities(backend, states);
                    Check(name, "word timestamp head", ours, LogSoftmaxRows(Floats(expected["ctc_logits"]), asr.Config.AlignmentVocabSize), bounds.WordTimestampHead);
                }
                using (Tensor states = Matrix(expected[$"layer{boundaryLayer}"]))
                {
                    float[] ours = head.BoundaryScores(backend, states, referenceMel);
                    Assert.Equal(valid * 2, ours.Length);
                    Check(name, "word boundary head", ours, Rows(expected["boundary_logits"], valid * 2), bounds.WordBoundaryHead);
                }
            }

            // The decoder reads the reference's encoder output and its tokens, so only its own error shows. logits[i] is the output after ids[i].
            using Tensor referenceEncoded = Matrix(expected["encoder_out"]);
            long[] ids = Longs(expected["ids"]);
            int promptLength = (int)Longs(expected["prompt_len"])[0];
            int[] prompt = [.. ids.Take(promptLength).Select(static v => (int)v)];
            Assert.Equal(asr.Tokenizer.Prompt(language, verbatim: true), prompt);

            float[] allLogits = Floats(expected["logits"]);
            int vocab = asr.Config.VocabSize;
            int steps = allLogits.Length / vocab;
            using CohereAsrDecoder.State state = asr.Decoder.Start(backend, referenceEncoded);
            float worst = 0f;
            int argmaxMisses = 0;
            for (int position = promptLength - 1; position < steps; position++)
            {
                using Tensor logits = position == promptLength - 1
                    ? asr.Decoder.Step(backend, prompt, state)
                    : asr.Decoder.Step(backend, [(int)ids[position]], state);
                float[] actual = Floats(logits);
                float[] truth = allLogits[(position * vocab)..((position + 1) * vocab)];
                worst = MathF.Max(worst, RelativeError(actual, truth));
                if (ArgMax(actual) != ArgMax(truth))
                {
                    argmaxMisses++;
                }
            }
            output.WriteLine($"{name} decoder: worst relative logits error {worst:E3} over {steps - promptLength + 1} positions, {argmaxMisses} argmax misses");
            Assert.True(worst <= bounds.DecoderLogits, $"{name}: decoder logits relative error {worst:E3} is over {bounds.DecoderLogits:E1}");
            Assert.Equal(0, argmaxMisses);

            // Greedy decoding from our own encoder output reproduces the reference's tokens.
            List<int> generated = asr.Decode(backend, encoded, prompt);
            int[] expectedTokens = [.. ids.Skip(promptLength).Select(static v => (int)v)];
            if (expectedTokens.Length > 0 && expectedTokens[^1] == asr.Config.EosTokenId)
            {
                expectedTokens = expectedTokens[..^1];
            }
            output.WriteLine($"{name} greedy: {generated.Count} tokens, reference {expectedTokens.Length}; \"{asr.Tokenizer.Decode(generated)}\"");
            Assert.Equal(expectedTokens, generated);
        }
    }

    /// <summary>Prints one stage's relative error and fails it when it is over its bound.</summary>
    private float Check(string clip, string stage, float[] actual, float[] expected, float bound)
    {
        float error = RelativeError(actual, expected);
        output.WriteLine($"{clip} {stage}: relative {error:E3}");
        Assert.True(error <= bound, $"{clip} {stage}: relative error {error:E3} is over {bound:E1}");
        return error;
    }

    /// <summary>The first <paramref name="count"/> values of a dump: the reference's padded rows beyond the valid ones are not compared.</summary>
    private static float[] Rows(Tensor tensor, int count) => Floats(tensor)[..count];

    private static float[] ReadWav16k(string path)
    {
        using FileStream stream = File.OpenRead(path);
        using BinaryReader reader = new(stream);
        reader.ReadBytes(12);
        int sampleRate = 0, channels = 0, bits = 0;
        while (stream.Position + 8 <= stream.Length)
        {
            string id = new(reader.ReadChars(4));
            int size = reader.ReadInt32();
            if (id == "fmt ")
            {
                reader.ReadInt16();
                channels = reader.ReadInt16();
                sampleRate = reader.ReadInt32();
                reader.ReadInt32();
                reader.ReadInt16();
                bits = reader.ReadInt16();
                reader.ReadBytes(size - 16);
            }
            else if (id == "data")
            {
                Assert.Equal(16_000, sampleRate);
                Assert.Equal(1, channels);
                Assert.Equal(16, bits);
                float[] samples = new float[size / 2];
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = reader.ReadInt16() / 32768f;
                }
                return samples;
            }
            else
            {
                reader.ReadBytes(size);
            }
        }
        throw new InvalidDataException($"{path} has no data chunk.");
    }

    private static float[] LogSoftmaxRows(float[] logits, int columns)
    {
        float[] result = new float[logits.Length];
        for (int row = 0; row < logits.Length / columns; row++)
        {
            double max = double.NegativeInfinity;
            for (int c = 0; c < columns; c++)
            {
                max = Math.Max(max, logits[row * columns + c]);
            }
            double sum = 0;
            for (int c = 0; c < columns; c++)
            {
                sum += Math.Exp(logits[row * columns + c] - max);
            }
            double log = max + Math.Log(sum);
            for (int c = 0; c < columns; c++)
            {
                result[row * columns + c] = (float)(logits[row * columns + c] - log);
            }
        }
        return result;
    }

    private static float[] Floats(Tensor tensor)
    {
        if (tensor.DType == DType.F32)
        {
            return tensor.AsReadOnlySpan<float>().ToArray();
        }
        using Tensor f32 = tensor.CastTo(DType.F32);
        return f32.AsReadOnlySpan<float>().ToArray();
    }

    private static long[] Longs(Tensor tensor) => tensor.AsReadOnlySpan<long>().ToArray();

    /// <summary>A rank-3 <c>[1, rows, columns]</c> dump as the rank-2 <c>[rows, columns]</c> the stages take, in its own storage.</summary>
    private static Tensor Matrix(Tensor tensor)
    {
        long rows = tensor.Shape[tensor.Shape.Rank - 2];
        long columns = tensor.Shape[tensor.Shape.Rank - 1];
        Tensor copy = new(new TensorShape(rows, columns), DType.F32);
        tensor.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
        return copy;
    }

    private static float RelativeError(float[] actual, float[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double difference = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            difference += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return (float)(Math.Sqrt(difference) / Math.Max(Math.Sqrt(norm), 1e-12));
    }

    private static float MaxAbsError(float[] actual, float[] expected)
    {
        float worst = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = MathF.Max(worst, MathF.Abs(actual[i] - expected[i]));
        }
        return worst;
    }

    private static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best])
            {
                best = i;
            }
        }
        return best;
    }
}
