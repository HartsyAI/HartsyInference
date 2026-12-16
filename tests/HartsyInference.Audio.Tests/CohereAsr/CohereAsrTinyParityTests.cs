using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>The Cohere Transcribe encoder and decoder against the upstream modules on a tiny random checkpoint (3 encoder layers of width 64, 2
/// decoder layers of width 32, BF16 like the real file), so CI checks every stage without the 4 GB weights. The checkpoint and the expected tensors
/// are written by <c>tests/python-reference/cohere-asr/make_tiny.py</c>; the reference modules are the ones that reproduce the released model's
/// transcripts (see <see cref="CohereAsrParityTests"/>), run in float32 on the BF16-rounded weights (torch 2.6, CPU).
///
/// <para>Each stage starts from the reference's own input for that stage: the encoder from the saved mel, the decoder from the saved encoder
/// output and the saved token ids, fed the way generation feeds them (the prompt in one step, then one token at a time with a key/value cache).</para></summary>
public sealed class CohereAsrTinyParityTests(ITestOutputHelper output)
{
    private static string Folder => Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "tiny");

    private static Dictionary<string, Tensor> Expected(out SafeTensorsLoader loader)
    {
        loader = new SafeTensorsLoader();
        loader.Load(Path.Combine(Folder, "expected.safetensors"));
        return loader.GetAllTensors();
    }

    [Fact]
    public void Encoder_EveryTap_MatchesUpstream()
    {
        CohereAsrConfig config = CohereAsrConfig.FromFolder(Folder);
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(Folder, "model.safetensors"));
        using CohereAsrEncoder encoder = new(config, weights.GetAllTensors());
        Dictionary<string, Tensor> expected = Expected(out SafeTensorsLoader keep);
        using (keep)
        {
            using CpuBackend backend = new();
            using Tensor mel = Matrix(expected["mel"]);
            Dictionary<int, float[]> taps = [];
            HashSet<int> wanted = [CohereAsrEncoder.SubsamplerTap, 0, config.EncoderLayers - 1];
            using Tensor encoded = encoder.Forward(backend, mel, (layer, tensor) => taps[layer] = tensor.AsReadOnlySpan<float>().ToArray(), wanted);

            AssertClose("subsample", taps[CohereAsrEncoder.SubsamplerTap], expected["subsample"], 3e-6);
            AssertClose("layer0", taps[0], expected["layer0"], 3e-6);
            AssertClose($"layer{config.EncoderLayers - 1}", taps[config.EncoderLayers - 1], expected[$"layer{config.EncoderLayers - 1}"], 3e-6);
            AssertClose("encoder_out", encoded.AsReadOnlySpan<float>().ToArray(), expected["encoder_out"], 3e-6);
        }
    }

    [Fact]
    public void Decoder_CachedSteps_MatchUpstreamTeacherForcedLogits()
    {
        CohereAsrConfig config = CohereAsrConfig.FromFolder(Folder);
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(Folder, "model.safetensors"));
        using CohereAsrDecoder decoder = new(config, weights.GetAllTensors());
        Dictionary<string, Tensor> expected = Expected(out SafeTensorsLoader keep);
        using (keep)
        {
            using CpuBackend backend = new();
            using Tensor encoded = Matrix(expected["encoder_out"]);
            long[] ids = expected["ids"].AsReadOnlySpan<long>().ToArray();
            int promptLength = (int)expected["prompt_len"].AsReadOnlySpan<long>()[0];
            float[] logits = expected["logits"].AsReadOnlySpan<float>().ToArray();
            int vocab = config.VocabSize;

            using CohereAsrDecoder.State state = decoder.Start(backend, encoded);
            float worst = 0f;
            for (int position = promptLength - 1; position < ids.Length; position++)
            {
                using Tensor step = position == promptLength - 1
                    ? decoder.Step(backend, [.. ids.Take(promptLength).Select(static v => (int)v)], state)
                    : decoder.Step(backend, [(int)ids[position]], state);
                float[] actual = step.AsReadOnlySpan<float>().ToArray();
                float[] truth = logits[(position * vocab)..((position + 1) * vocab)];
                float error = RelativeError(actual, truth);
                worst = MathF.Max(worst, error);
                Assert.Equal(ArgMax(truth), ArgMax(actual));
            }
            output.WriteLine($"decoder: worst relative logits error {worst:E3}");
            Assert.True(worst <= 3e-6f, $"decoder logits: {worst}");
        }
    }

    [Fact]
    public void Encoder_RefusesACheckpointMissingATensor()
    {
        CohereAsrConfig config = CohereAsrConfig.FromFolder(Folder);
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(Folder, "model.safetensors"));
        Dictionary<string, Tensor> all = new(weights.GetAllTensors());
        all.Remove("encoder.layers.1.self_attn.q_norm.weight");
        Exception error = Assert.ThrowsAny<Exception>(() => new CohereAsrEncoder(config, all));
        Assert.Contains("encoder.layers.1.self_attn.q_norm.weight", error.Message);
    }

    private static Tensor Matrix(Tensor tensor)
    {
        long rows = tensor.Shape[tensor.Shape.Rank - 2];
        long columns = tensor.Shape[tensor.Shape.Rank - 1];
        Tensor copy = new(new TensorShape(rows, columns), DType.F32);
        tensor.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
        return copy;
    }

    private void AssertClose(string stage, float[] actual, Tensor expected, double bound)
    {
        float error = RelativeError(actual, expected.AsReadOnlySpan<float>().ToArray());
        output.WriteLine($"{stage}: relative error {error:E3}");
        Assert.True(error <= bound, $"{stage}: relative error {error} exceeds {bound}");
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
