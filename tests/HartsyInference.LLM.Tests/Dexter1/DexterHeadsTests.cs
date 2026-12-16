using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The heads on random weights, run on the backend, against a double-precision calculation written straight from the definition: state
/// projection, status and gesture projections, and the pointer head's normalised, key-and-query patch scores.</summary>
public sealed class DexterHeadsTests : IDisposable
{
    private const int Hidden = 4;
    private const int Attn = 2;
    private const int Rows = 6;

    private readonly DexterConfig _config = DexterPrefixLayoutTests.Tiny;
    private readonly Dictionary<string, float[]> _values = [];
    private readonly List<Tensor> _tensors = [];
    private readonly CpuBackend _backend = new();

    public void Dispose()
    {
        foreach (Tensor tensor in _tensors)
        {
            tensor.Dispose();
        }
        _backend.Dispose();
    }

    private DexterHeads Build() => new(_config, Hidden, Weights());

    private Dictionary<string, Tensor> Weights()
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
            _tensors.Add(tensor);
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
        return tensors;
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

    private static Tensor AsTensor(float[] values, int rows)
    {
        Tensor tensor = new(new TensorShape(rows, values.Length / rows), DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    [Fact]
    public void TheStateProjectionIsTheLinearMapPlusBias()
    {
        using DexterHeads heads = Build();
        float[] rows = [0.5f, -1f, 1f, -1f, 0f, 2f, 0.25f, -0.5f, 1f, 1f];

        using Tensor projectedTensor = heads.ProjectState(_backend, rows);
        float[] projected = projectedTensor.AsReadOnlySpan<float>().ToArray();

        for (int r = 0; r < 2; r++)
        {
            double[] expected = Affine("model.state_proj", rows[(r * 5)..((r * 5) + 5)].Select(v => (double)v).ToArray());
            for (int h = 0; h < Hidden; h++)
            {
                Assert.Equal(expected[h], projected[(r * Hidden) + h], 4);
            }
        }
        Assert.Throws<ArgumentException>(() => heads.ProjectState(_backend, new float[7]));
    }

    [Fact]
    public void TheHeadTokensAreTheCheckpointsRows()
    {
        using DexterHeads heads = Build();

        Assert.Equal(_values["model.head_tokens.weight"], heads.HeadTokens.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void StatusGestureAndPatchScoresMatchTheDefinitionInDoublePrecision()
    {
        using DexterHeads heads = Build();
        DexterPrefixLayout layout = DexterPrefixLayoutTests.DefaultLayout();
        float[] hidden = RandomHidden(layout.Length);
        using Tensor hiddenTensor = AsTensor(hidden, layout.Length);
        double[] H(int slot) => hidden[(slot * Hidden)..((slot + 1) * Hidden)].Select(v => (double)v).ToArray();
        double[] Join(int first, int count) => Enumerable.Range(first, count).SelectMany(H).ToArray();

        DexterHeadReadout readout = heads.Read(_backend, hiddenTensor, layout);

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
        double[][] promptQueries = Enumerable.Range(0, layout.PromptLength)
            .Select(p => Affine("model.pointer_head.prompt_query", LayerNorm(H(p)))).ToArray();
        int[] patches = Enumerable.Range(0, layout.Length).Where(layout.IsPatch).ToArray();
        DexterHeads.PatchScores scored = heads.Score(_backend, hiddenTensor, layout, layout.Length - 2, 2);
        Assert.Equal(patches.Length, scored.Scores.Length);
        for (int i = 0; i < patches.Length; i++)
        {
            double[] keyInput = [.. LayerNorm(H(patches[i])), layout.ImageCentres[2 * patches[i]], layout.ImageCentres[(2 * patches[i]) + 1]];
            double[] key = Affine("model.pointer_head.key", keyInput);
            double[] logits = new[] { pointerQuery }.Concat(promptQueries).Select(q => q.Zip(key, (a, b) => a * b).Sum() / Math.Sqrt(Attn)).ToArray();
            double max = logits.Max();
            Assert.Equal(max + Math.Log(logits.Sum(v => Math.Exp(v - max))), scored.Scores[i], 4);
            Assert.Equal(layout.ImageCentres[2 * patches[i]], scored.Centres[2 * i]);
            Assert.Equal(layout.Segments[patches[i]] == DexterSegment.Fovea, scored.Crop[i]);
        }
        Assert.InRange(readout.PointerX, 0f, 1f);
        Assert.InRange(readout.PointerY, 0f, 1f);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(10)]
    [InlineData(20)]
    [InlineData(22)]
    [InlineData(23)]
    public void ANanInAnyRowTheHeadsReadIsRefusedAsAScoreThatIsNotFinite(int slot)
    {
        using DexterHeads heads = Build();
        DexterPrefixLayout layout = DexterPrefixLayoutTests.DefaultLayout();
        float[] hidden = RandomHidden(layout.Length);
        hidden[(slot * Hidden) + 1] = float.NaN;
        using Tensor hiddenTensor = AsTensor(hidden, layout.Length);

        Assert.Throws<InvalidDataException>(() => heads.Read(_backend, hiddenTensor, layout));
    }

    [Fact]
    public void AMissingWeightRefusesTheConstructionByNameAndLeavesTheCallersTensorsUsable()
    {
        Dictionary<string, Tensor> weights = Weights();
        foreach (string key in weights.Keys.Where(k => k.StartsWith("model.state_proj", StringComparison.Ordinal)).ToArray())
        {
            Tensor narrow = weights[key].CastTo(DType.BF16);
            _tensors.Add(narrow);
            weights[key] = narrow;
        }
        weights.Remove("model.pointer_head.prompt_query.bias");

        InvalidDataException refused = Assert.Throws<InvalidDataException>(() => new DexterHeads(_config, Hidden, weights));

        Assert.Contains("prompt_query.bias", refused.Message, StringComparison.Ordinal);
        foreach (Tensor tensor in weights.Values)
        {
            Assert.True(tensor.AsReadOnlySpan<byte>().Length > 0);
        }
    }

    [Fact]
    public void ALayoutWithTheWrongHiddenSizeOrMissingWeightsIsRefused()
    {
        using DexterHeads heads = Build();
        DexterPrefixLayout layout = DexterPrefixLayoutTests.DefaultLayout();
        using Tensor small = AsTensor(new float[Hidden], 1);

        Assert.Throws<ArgumentException>(() => heads.Read(_backend, small, layout));
        Assert.Throws<InvalidDataException>(() => new DexterHeads(_config, Hidden, new Dictionary<string, Tensor>()));
    }
}
