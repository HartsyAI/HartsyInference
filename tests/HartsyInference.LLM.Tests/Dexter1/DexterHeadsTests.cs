using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The heads on random weights against a double-precision calculation written straight from the definition: state projection, status and gesture
/// projections, and the pointer head's normalised, key-and-query scores.</summary>
public sealed class DexterHeadsTests
{
    private const int Hidden = 4;
    private const int Attn = 2;
    private const int Rows = 6;

    private readonly DexterConfig _config = DexterPrefixLayoutTests.Tiny;
    private readonly Dictionary<string, float[]> _values = [];

    private DexterHeads Build()
    {
        Random random = new(7);
        Dictionary<string, Tensor> tensors = [];
        void Add(string key, params long[] shape)
        {
            long count = shape.Aggregate(1L, (a, b) => a * b);
            float[] data = new float[count];
            for (int i = 0; i < count; i++)
            {
                data[i] = (float)((random.NextDouble() * 2) - 1);
            }
            Tensor tensor = new(new TensorShape(shape), DType.F32);
            data.CopyTo(tensor.AsSpan<float>());
            tensors[key] = tensor;
            _values[key] = data;
        }
        Add("model.state_proj.weight", Hidden, 5);
        Add("model.state_proj.bias", Hidden);
        Add("model.head_tokens.weight", 4, Hidden);
        Add("model.task_status_head.projection.weight", 3, 2 * Hidden);
        Add("model.task_status_head.projection.bias", 3);
        Add("model.step_expert.projection.weight", 7, 2 * Hidden);
        Add("model.step_expert.projection.bias", 7);
        Add("model.pointer_head.query.weight", Attn, 2 * Hidden);
        Add("model.pointer_head.query.bias", Attn);
        Add("model.pointer_head.key.weight", Attn, Hidden + 2);
        Add("model.pointer_head.key.bias", Attn);
        Add("model.pointer_head.prompt_query.weight", Attn, Hidden);
        Add("model.pointer_head.prompt_query.bias", Attn);
        return new DexterHeads(_config, Hidden, tensors);
    }

    private static double[] LayerNorm(double[] row)
    {
        double mean = row.Average();
        double variance = row.Select(v => (v - mean) * (v - mean)).Average();
        return row.Select(v => (v - mean) / Math.Sqrt(variance + 1e-5)).ToArray();
    }

    private double[] Affine(string name, double[] input)
    {
        float[] w = _values[$"{name}.weight"], b = _values[$"{name}.bias"];
        double[] output = new double[b.Length];
        for (int o = 0; o < output.Length; o++)
        {
            output[o] = b[o];
            for (int i = 0; i < input.Length; i++)
            {
                output[o] += w[(o * input.Length) + i] * input[i];
            }
        }
        return output;
    }

    private static float[] RandomHidden(int length)
    {
        Random random = new(11);
        return Enumerable.Range(0, length * Hidden).Select(_ => (float)((random.NextDouble() * 4) - 2)).ToArray();
    }

    [Fact]
    public void TheStateProjectionIsTheLinearMapPlusBias()
    {
        DexterHeads heads = Build();
        float[] rows = [0.5f, -1f, 1f, -1f, 0f, 2f, 0.25f, -0.5f, 1f, 1f];

        float[] projected = heads.ProjectState(rows);

        for (int r = 0; r < 2; r++)
        {
            double[] expected = Affine("model.state_proj", rows[(r * 5)..((r * 5) + 5)].Select(v => (double)v).ToArray());
            for (int h = 0; h < Hidden; h++)
            {
                Assert.Equal(expected[h], projected[(r * Hidden) + h], 4);
            }
        }
        Assert.Throws<ArgumentException>(() => heads.ProjectState(new float[7]));
    }

    [Fact]
    public void TheHeadTokensAreTheCheckpointsRows()
    {
        DexterHeads heads = Build();

        Assert.Equal(_values["model.head_tokens.weight"], heads.HeadTokens.ToArray());
    }

    [Fact]
    public void StatusGestureAndPointerMatchTheDefinitionInDoublePrecision()
    {
        DexterHeads heads = Build();
        DexterPrefixLayout layout = DexterPrefixLayoutTests.DefaultLayout();
        float[] hidden = RandomHidden(layout.Length);
        double[] H(int slot) => hidden[(slot * Hidden)..((slot + 1) * Hidden)].Select(v => (double)v).ToArray();
        double[] Join(int first, int count) => Enumerable.Range(first, count).SelectMany(H).ToArray();

        DexterHeadReadout readout = heads.Read(hidden, layout);

        // Status reads the first two head rows (slots 20, 21); the step expert and the pointer both read the last two (22, 23).
        double[] status = Affine("model.task_status_head.projection", Join(20, 2));
        double top = status.Max(), sum = status.Sum(v => Math.Exp(v - top));
        for (int c = 0; c < 3; c++)
        {
            Assert.Equal(Math.Exp(status[c] - top) / sum, readout.StatusProbabilities[c], 4);
        }
        double[] gesture = Affine("model.step_expert.projection", Join(22, 2));
        for (int g = 0; g < 7; g++)
        {
            Assert.Equal(gesture[g], readout.GestureLogits[g], 4);
        }

        double[] pointerQuery = Affine("model.pointer_head.query", LayerNorm(Join(22, 2)));
        double[][] promptQueries = Enumerable.Range(0, layout.PromptLength).Select(p => Affine("model.pointer_head.prompt_query", LayerNorm(H(p)))).ToArray();
        int[] patches = Enumerable.Range(0, layout.Length).Where(layout.IsPatch).ToArray();
        float[] scores = new float[patches.Length];
        for (int i = 0; i < patches.Length; i++)
        {
            double[] keyInput = [.. LayerNorm(H(patches[i])), layout.ImageCentres[2 * patches[i]], layout.ImageCentres[(2 * patches[i]) + 1]];
            double[] key = Affine("model.pointer_head.key", keyInput);
            double[] logits = new[] { pointerQuery }.Concat(promptQueries).Select(q => q.Zip(key, (a, b) => a * b).Sum() / Math.Sqrt(Attn)).ToArray();
            double max = logits.Max();
            scores[i] = (float)(max + Math.Log(logits.Sum(v => Math.Exp(v - max))));
        }
        float[] centres = patches.SelectMany(p => new[] { layout.ImageCentres[2 * p], layout.ImageCentres[(2 * p) + 1] }).ToArray();
        float[] sizes = patches.SelectMany(p => new[] { layout.ImageSizes[2 * p], layout.ImageSizes[(2 * p) + 1] }).ToArray();
        bool[] crop = patches.Select(p => layout.Segments[p] == DexterSegment.Fovea).ToArray();
        (float x, float y) = DexterPointerDecoder.Decode(scores, centres, sizes, crop);

        Assert.Equal(x, readout.PointerX, 3);
        Assert.Equal(y, readout.PointerY, 3);
    }

    [Fact]
    public void ALayoutWithTheWrongHiddenSizeOrMissingWeightsIsRefused()
    {
        DexterHeads heads = Build();
        DexterPrefixLayout layout = DexterPrefixLayoutTests.DefaultLayout();

        Assert.Throws<ArgumentException>(() => heads.Read(new float[Hidden], layout));
        Assert.Throws<InvalidDataException>(() => new DexterHeads(_config, Hidden, new Dictionary<string, Tensor>()));
    }
}
