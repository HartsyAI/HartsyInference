using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Cuda;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>Cohere Transcribe 2 against the upstream modeling code, stage by stage, on the repo's own test clips. The reference is
/// <c>tests/python-reference/cohere-asr/ref_dump.py</c>, the HF <c>cohere_asr_v2</c> modules (transformers 1d95f4f) transcribed to plain torch, run in
/// float32 with the extractor's dither on; it writes the front end's features, the output of five encoder taps, and the decoder's logits for the
/// whole teacher-forced sequence. Each stage here starts from the reference's saved input for that stage, so an error is attributed to the stage that
/// made it, and the decoder is fed the reference's tokens so both sides see the same history.
///
/// <para>The folders come from <c>HARTSY_COHERE_ASR_DIR</c> (the model: config, weights, tokenizer, <c>tests/audio</c>) and
/// <c>HARTSY_COHERE_ASR_REF_DIR</c> (the dumps), and for the nano model the <c>_NANO</c> pair.</para></summary>
public sealed class CohereAsrParityTests(ITestOutputHelper output)
{
    /// <summary>Test clip name, file, language.</summary>
    public static readonly (string Name, string Wav, string Language)[] Clips =
    [
        ("ar1", "ar_eg-1672__row_000408", "ar"),
        ("en1", "en_us-1671__row_000110", "en"),
        ("ja1", "ja_jp-1744__row_000641", "ja"),
        ("de2", "de_de-1919__row_000298", "de"),
    ];

    [RealWeightsFact("HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_NANO_REF_DIR")]
    public void Nano_EveryStage_MatchesUpstream_OnCpu()
    {
        using CpuBackend backend = new();
        RunStages(backend, "HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_NANO_REF_DIR");
    }

    [CudaRealWeightsFact("HARTSY_COHERE_ASR_DIR", "HARTSY_COHERE_ASR_REF_DIR")]
    public void Full_EveryStage_MatchesUpstream_OnCuda()
    {
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        RunStages(backend, "HARTSY_COHERE_ASR_DIR", "HARTSY_COHERE_ASR_REF_DIR");
    }

    [CudaRealWeightsFact("HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_NANO_REF_DIR")]
    public void Nano_EveryStage_MatchesUpstream_OnCuda()
    {
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        RunStages(backend, "HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_NANO_REF_DIR");
    }

    private void RunStages(IBackend backend, string modelVariable, string referenceVariable)
    {
        string model = Environment.GetEnvironmentVariable(modelVariable)!;
        string reference = Environment.GetEnvironmentVariable(referenceVariable)!;
        using CohereAsrModel asr = CohereAsrModel.Load(model);
        // The stages run under the same exact-float32 setting Transcribe uses (HARTSY_COHERE_ASR_TF32=1 measures the engine-wide TF32 GEMMs instead).
        using ExactGemmScope exact = new(backend, Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_TF32") != "1");
        asr.PreloadWeights(backend);
        foreach ((string name, string wav, string language) in Clips)
        {
            string dump = Path.Combine(reference, name + ".safetensors");
            Assert.True(File.Exists(dump), $"{name}: the official-reference dump '{dump}' is missing (make it with tests/python-reference/cohere-asr/official_ref.py)");
            using SafeTensorsLoader loader = new();
            loader.Load(dump);
            Dictionary<string, Tensor> expected = loader.GetAllTensors();

            float[] samples = ReadWav16k(Path.Combine(model, "tests", "audio", wav + ".wav"));
            using Tensor features = asr.Features.Compute(samples);
            float[] expectedMel = Floats(expected["mel"]);
            float melError = RelativeError(Floats(features), expectedMel);
            float melWorst = MaxAbsError(Floats(features), expectedMel);
            output.WriteLine($"{name} features: relative {melError:E3}, max abs {melWorst:E3}");

            // Every later stage starts from the reference's own features, not ours.
            using Tensor referenceMel = Matrix(expected["mel"]);
            Dictionary<int, float[]> taps = [];
            HashSet<int> wanted = [CohereAsrEncoder.SubsamplerTap, 0, 8, 24, asr.Config.EncoderLayers - 1];
            wanted.RemoveWhere(layer => layer >= asr.Config.EncoderLayers);
            using Tensor encoded = asr.Encoder.Forward(backend, referenceMel, (layer, tensor) => taps[layer] = Floats(tensor), wanted);
            foreach (int layer in wanted.Order())
            {
                string key = layer == CohereAsrEncoder.SubsamplerTap ? "subsample" : $"layer{layer}";
                if (!expected.TryGetValue(key, out Tensor? truth))
                {
                    continue;
                }
                output.WriteLine($"{name} encoder {key}: relative {RelativeError(taps[layer], Floats(truth)):E3}");
            }
            float encoderError = RelativeError(Floats(encoded), Floats(expected["encoder_out"]));
            output.WriteLine($"{name} encoder output: relative {encoderError:E3}");

            // The alignment heads read the reference's own layer outputs (the dump holds the two layers it tapped), so only the heads' error shows.
            if (asr.AlignmentHead is { } head)
            {
                int ctcLayer = asr.Config.WordTimestampLayer;
                if (expected.TryGetValue($"layer{ctcLayer}", out Tensor? ctcStates) && expected.ContainsKey("ctc_logits"))
                {
                    using Tensor states = Matrix(ctcStates);
                    float[] ours = head.CtcLogProbabilities(backend, states);
                    float[] truth = LogSoftmaxRows(Floats(expected["ctc_logits"]), asr.Config.AlignmentVocabSize);
                    output.WriteLine($"{name} word timestamp head: relative {RelativeError(ours, truth):E3}");
                }
                int boundaryLayer = asr.Config.WordBoundaryLayer;
                if (expected.TryGetValue($"layer{boundaryLayer}", out Tensor? boundaryStates) && expected.ContainsKey("boundary_logits"))
                {
                    using Tensor states = Matrix(boundaryStates);
                    float[] ours = head.BoundaryScores(backend, states, referenceMel);
                    output.WriteLine($"{name} word boundary head: relative {RelativeError(ours, Floats(expected["boundary_logits"])):E3}");
                }
            }

            // The decoder reads the reference's encoder output, so only its own error shows.
            using Tensor referenceEncoded = Matrix(expected["encoder_out"]);
            long[] ids = Longs(expected["ids"]);
            int promptLength = (int)Longs(expected["prompt_len"])[0];
            int[] prompt = [.. ids.Take(promptLength).Select(static v => (int)v)];
            int[] expectedPrompt = asr.Tokenizer.Prompt(language, verbatim: true);
            Assert.Equal(expectedPrompt, prompt);

            float[] promptLogits = Floats(expected["prompt_logits"]);
            float[] stepLogits = Floats(expected["final_step_logits"]);
            int vocab = asr.Config.VocabSize;
            using CohereAsrDecoder.State state = asr.Decoder.Start(backend, referenceEncoded);
            float worst = 0f;
            int argmaxMisses = 0;
            int steps = stepLogits.Length / vocab;
            for (int position = promptLength - 1; position < steps; position++)
            {
                using Tensor logits = position == promptLength - 1
                    ? asr.Decoder.Step(backend, prompt, state)
                    : asr.Decoder.Step(backend, [(int)ids[position]], state);
                float[] actual = Floats(logits);
                float[] truth = position == promptLength - 1
                    ? promptLogits[((promptLength - 1) * vocab)..(promptLength * vocab)]
                    : stepLogits[(position * vocab)..((position + 1) * vocab)];
                worst = MathF.Max(worst, RelativeError(actual, truth));
                if (ArgMax(actual) != ArgMax(truth))
                {
                    argmaxMisses++;
                }
            }
            output.WriteLine($"{name} decoder: worst relative logits error {worst:E3} over {steps - promptLength + 1} positions, {argmaxMisses} argmax misses");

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
