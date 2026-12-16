using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The learned parts around the language trunk: the state projection, the head tokens, the status head, the step expert and the
/// pointer head. Everything runs on the host in F32; these are small next to the trunk.</summary>
public sealed class DexterHeads
{
    private const float NormEps = 1e-5f;
    private const int StatusClasses = 3;
    private const int GestureClasses = 7;

    private readonly DexterConfig _config;
    private readonly int _hidden;
    private readonly float[] _stateWeight, _stateBias, _headTokens;
    private readonly float[] _statusWeight, _statusBias, _gestureWeight, _gestureBias;
    private readonly float[] _queryWeight, _queryBias, _keyWeight, _keyBias, _promptWeight, _promptBias;

    /// <summary>Builds the heads from the checkpoint's tensors (keys <c>model.state_proj.*</c>, <c>model.head_tokens.weight</c>,
    /// <c>model.pointer_head.*</c>, <c>model.task_status_head.projection.*</c>, <c>model.step_expert.projection.*</c>).</summary>
    public DexterHeads(DexterConfig config, int hiddenSize, IReadOnlyDictionary<string, Tensor> weights)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        ArgumentNullException.ThrowIfNull(weights);
        _hidden = hiddenSize;
        DexterHeadTokens tokens = config.HeadTokens;
        int action = tokens.ActionCount * hiddenSize, status = tokens.StatusCount * hiddenSize, attn = config.PointerHiddenSize;
        _stateWeight = Take(weights, "model.state_proj.weight", hiddenSize, DexterConfig.ActionDim);
        _stateBias = Take(weights, "model.state_proj.bias", hiddenSize);
        _headTokens = Take(weights, "model.head_tokens.weight", tokens.Total, hiddenSize);
        _statusWeight = Take(weights, "model.task_status_head.projection.weight", StatusClasses, status);
        _statusBias = Take(weights, "model.task_status_head.projection.bias", StatusClasses);
        _gestureWeight = Take(weights, "model.step_expert.projection.weight", GestureClasses, action);
        _gestureBias = Take(weights, "model.step_expert.projection.bias", GestureClasses);
        _queryWeight = Take(weights, "model.pointer_head.query.weight", attn, action);
        _queryBias = Take(weights, "model.pointer_head.query.bias", attn);
        _keyWeight = Take(weights, "model.pointer_head.key.weight", attn, hiddenSize + 2);
        _keyBias = Take(weights, "model.pointer_head.key.bias", attn);
        _promptWeight = Take(weights, "model.pointer_head.prompt_query.weight", attn, hiddenSize);
        _promptBias = Take(weights, "model.pointer_head.prompt_query.bias", attn);
    }

    /// <summary>The state projection of <paramref name="encodedRows"/> (<c>[rows, 5]</c>, see <see cref="DexterActionCoordinates.EncodeState"/>):
    /// <c>[rows, hidden]</c>.</summary>
    public float[] ProjectState(ReadOnlySpan<float> encodedRows)
    {
        if (encodedRows.Length == 0 || encodedRows.Length % DexterConfig.ActionDim != 0)
        {
            throw new ArgumentException($"State rows are {DexterConfig.ActionDim} values each.", nameof(encodedRows));
        }
        int rows = encodedRows.Length / DexterConfig.ActionDim;
        float[] projected = HostMath.Linear(encodedRows, _stateWeight, rows, DexterConfig.ActionDim, _hidden);
        AddBias(projected, _stateBias, rows);
        return projected;
    }

    /// <summary>The learned head tokens, <c>[tokens, hidden]</c>.</summary>
    public ReadOnlySpan<float> HeadTokens => _headTokens;

    /// <summary>Reads the pointer, the status and the gesture scores from the final hidden states of the prefix.</summary>
    /// <param name="hidden"><c>[layout.Length, hidden]</c>, after the trunk's final norm.</param>
    public DexterHeadReadout Read(ReadOnlySpan<float> hidden, DexterPrefixLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        int length = layout.Length;
        DexterHeadTokens tokens = _config.HeadTokens;
        if (hidden.Length != (long)length * _hidden)
        {
            throw new ArgumentException($"Hidden states must be [{length}, {_hidden}].", nameof(hidden));
        }
        if (length < tokens.Total || layout.PromptLength < 1)
        {
            throw new ArgumentException("The layout lacks its head tokens or its prompt.", nameof(layout));
        }
        float[] statusLogits = Project(Rows(hidden, length - tokens.StatusFromEnd, tokens.StatusCount), _statusWeight, _statusBias, StatusClasses);
        float[] gesture = Project(Rows(hidden, length - tokens.IntentFromEnd, tokens.ActionCount), _gestureWeight, _gestureBias, GestureClasses);
        float[] pointerVector = Rows(hidden, length - tokens.PointerFromEnd, tokens.ActionCount);
        float[] scores = PatchScores(hidden, layout, pointerVector, out int[] patches);
        int n = patches.Length;
        float[] centres = new float[2 * n], sizes = new float[2 * n];
        bool[] crop = new bool[n];
        for (int i = 0; i < n; i++)
        {
            centres[2 * i] = layout.ImageCentres[2 * patches[i]];
            centres[(2 * i) + 1] = layout.ImageCentres[(2 * patches[i]) + 1];
            sizes[2 * i] = layout.ImageSizes[2 * patches[i]];
            sizes[(2 * i) + 1] = layout.ImageSizes[(2 * patches[i]) + 1];
            crop[i] = layout.Segments[patches[i]] == DexterSegment.Fovea;
        }
        (float x, float y) = DexterPointerDecoder.Decode(scores, centres, sizes, crop);
        return new DexterHeadReadout(Math.Clamp(x, 0f, 1f), Math.Clamp(y, 0f, 1f), Softmax(statusLogits), gesture);
    }

    private float[] PatchScores(ReadOnlySpan<float> hidden, DexterPrefixLayout layout, float[] pointerVector, out int[] patches)
    {
        int attn = _config.PointerHiddenSize;
        List<int> found = [];
        for (int i = 0; i < layout.Length; i++)
        {
            if (layout.IsPatch(i))
            {
                found.Add(i);
            }
        }
        patches = [.. found];
        int n = patches.Length, prompt = layout.PromptLength;
        float[] keyInput = new float[n * (_hidden + 2)];
        for (int i = 0; i < n; i++)
        {
            Span<float> row = keyInput.AsSpan(i * (_hidden + 2), _hidden + 2);
            NormalizeRow(hidden.Slice(patches[i] * _hidden, _hidden), row);
            row[_hidden] = layout.ImageCentres[2 * patches[i]];
            row[_hidden + 1] = layout.ImageCentres[(2 * patches[i]) + 1];
        }
        float[] key = HostMath.Linear(keyInput, _keyWeight, n, _hidden + 2, attn);
        AddBias(key, _keyBias, n);
        float[] promptInput = new float[prompt * _hidden];
        for (int i = 0; i < prompt; i++)
        {
            NormalizeRow(hidden.Slice(i * _hidden, _hidden), promptInput.AsSpan(i * _hidden, _hidden));
        }
        float[] queries = new float[(1 + prompt) * attn];
        float[] promptQueries = HostMath.Linear(promptInput, _promptWeight, prompt, _hidden, attn);
        AddBias(promptQueries, _promptBias, prompt);
        float[] normalizedPointer = new float[pointerVector.Length];
        NormalizeRow(pointerVector, normalizedPointer);
        float[] pointerQuery = HostMath.Linear(normalizedPointer, _queryWeight, 1, pointerVector.Length, attn);
        AddBias(pointerQuery, _queryBias, 1);
        pointerQuery.CopyTo(queries, 0);
        promptQueries.CopyTo(queries, attn);
        float[] products = HostMath.Linear(queries, key, 1 + prompt, attn, n);
        float scale = MathF.Sqrt(attn);
        float[] scores = new float[n];
        for (int l = 0; l < n; l++)
        {
            double top = double.NegativeInfinity;
            for (int q = 0; q <= prompt; q++)
            {
                top = Math.Max(top, products[(q * n) + l] / scale);
            }
            double sum = 0;
            for (int q = 0; q <= prompt; q++)
            {
                sum += Math.Exp((products[(q * n) + l] / scale) - top);
            }
            scores[l] = (float)(top + Math.Log(sum));
        }
        return scores;
    }

    private float[] Rows(ReadOnlySpan<float> hidden, int first, int count) => hidden.Slice(first * _hidden, count * _hidden).ToArray();

    private static float[] Project(float[] input, float[] weight, float[] bias, int classes)
    {
        float[] output = HostMath.Linear(input, weight, 1, input.Length, classes);
        AddBias(output, bias, 1);
        return output;
    }

    private static void AddBias(float[] values, float[] bias, int rows)
    {
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < bias.Length; c++)
            {
                values[(r * bias.Length) + c] += bias[c];
            }
        }
    }

    /// <summary>LayerNorm without scale or bias over one row.</summary>
    private static void NormalizeRow(ReadOnlySpan<float> row, Span<float> destination)
    {
        double mean = 0;
        for (int i = 0; i < row.Length; i++)
        {
            mean += row[i];
        }
        mean /= row.Length;
        double variance = 0;
        for (int i = 0; i < row.Length; i++)
        {
            double d = row[i] - mean;
            variance += d * d;
        }
        float inverse = (float)(1.0 / Math.Sqrt((variance / row.Length) + NormEps));
        for (int i = 0; i < row.Length; i++)
        {
            destination[i] = (float)(row[i] - mean) * inverse;
        }
    }

    private static float[] Softmax(float[] logits)
    {
        double top = logits.Max(), sum = 0;
        float[] result = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            sum += Math.Exp(logits[i] - top);
        }
        for (int i = 0; i < logits.Length; i++)
        {
            result[i] = (float)(Math.Exp(logits[i] - top) / sum);
        }
        return result;
    }

    private static float[] Take(IReadOnlyDictionary<string, Tensor> weights, string key, params long[] shape)
    {
        if (!weights.TryGetValue(key, out Tensor? tensor))
        {
            throw new InvalidDataException($"The Dexter checkpoint has no '{key}'.");
        }
        long expected = 1;
        foreach (long dim in shape)
        {
            expected *= dim;
        }
        bool sameShape = tensor.Shape.Rank == shape.Length;
        for (int i = 0; sameShape && i < shape.Length; i++)
        {
            sameShape = tensor.Shape[i] == shape[i];
        }
        if (!sameShape)
        {
            throw new InvalidDataException($"'{key}' is {tensor.Shape}, expected [{string.Join(", ", shape)}].");
        }
        if (tensor.DType == DType.F32)
        {
            return tensor.AsSpan<float>().ToArray();
        }
        using Tensor converted = tensor.CastTo(DType.F32);
        return converted.AsSpan<float>().ToArray();
    }
}
