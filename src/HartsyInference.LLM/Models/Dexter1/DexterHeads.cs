using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Grounding;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The learned parts around the language trunk: the state projection, the head tokens, the status head, the step expert and the
/// pointer head. The trunk's hidden states stay on the backend: the rows a head reads are gathered there, normalised and projected there, and
/// only the patch scores, the gesture and status logits come back to the host.</summary>
public sealed class DexterHeads : IDisposable
{
    private const float NormEps = 1e-5f;
    private const int StatusClasses = 3;
    private const int GestureClasses = 7;

    private readonly DexterConfig _config;
    private readonly int _hidden;
    private readonly List<Tensor> _owned = [];
    private readonly Tensor _stateWeight, _stateBias, _headTokens, _statusWeight, _statusBias, _gestureWeight, _gestureBias;
    private readonly Tensor _queryWeight, _queryBias, _keyWeight, _keyBias, _keyPositionWeight, _promptWeight, _promptBias;
    private int _disposed;

    /// <summary>Builds the heads from the checkpoint's tensors (keys <c>model.state_proj.*</c>, <c>model.head_tokens.weight</c>,
    /// <c>model.pointer_head.*</c>, <c>model.task_status_head.projection.*</c>, <c>model.step_expert.projection.*</c>). A tensor that is not F32
    /// is converted once; the key projection's two position columns are split off once.</summary>
    public DexterHeads(DexterConfig config, int hiddenSize, IReadOnlyDictionary<string, Tensor> weights)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        ArgumentNullException.ThrowIfNull(weights);
        if (hiddenSize < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        }
        _hidden = hiddenSize;
        try
        {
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
            _keyBias = Take(weights, "model.pointer_head.key.bias", attn);
            _promptWeight = Take(weights, "model.pointer_head.prompt_query.weight", attn, hiddenSize);
            _promptBias = Take(weights, "model.pointer_head.prompt_query.bias", attn);
            Tensor key = Take(weights, "model.pointer_head.key.weight", attn, hiddenSize + 2);
            (_keyWeight, _keyPositionWeight) = SplitKey(key, attn, hiddenSize);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Every weight tensor the heads run on, for a backend to keep resident.</summary>
    public IReadOnlyList<Tensor> Weights =>
    [
        _stateWeight, _stateBias, _statusWeight, _statusBias, _gestureWeight, _gestureBias, _queryWeight, _queryBias,
        _keyWeight, _keyBias, _keyPositionWeight, _promptWeight, _promptBias,
    ];

    /// <summary>The learned head tokens, <c>[tokens, hidden]</c> F32.</summary>
    public Tensor HeadTokens => _headTokens;

    /// <summary>The state projection of <paramref name="encodedRows"/> (<c>[rows, 5]</c>, see <see cref="DexterActionCoordinates.EncodeState"/>):
    /// <c>[rows, hidden]</c>, owned by the caller.</summary>
    public Tensor ProjectState(IBackend backend, ReadOnlySpan<float> encodedRows)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (encodedRows.Length == 0 || encodedRows.Length % DexterConfig.ActionDim != 0)
        {
            throw new ArgumentException($"State rows are {DexterConfig.ActionDim} values each.", nameof(encodedRows));
        }
        int rows = encodedRows.Length / DexterConfig.ActionDim;
        using Tensor input = new(new TensorShape(rows, DexterConfig.ActionDim), DType.F32);
        encodedRows.CopyTo(input.AsSpan<float>());
        Tensor output = new(new TensorShape(rows, _hidden), DType.F32);
        backend.Linear(output, input, _stateWeight, _stateBias);
        return output;
    }

    /// <summary>Reads the pointer, the status and the gesture scores from the final hidden states of the prefix.</summary>
    /// <param name="hidden"><c>[layout.Length, hidden]</c> F32 (or with a leading 1), after the trunk's final norm.</param>
    /// <exception cref="InvalidDataException">A score the heads produced is not finite.</exception>
    public DexterHeadReadout Read(IBackend backend, Tensor hidden, DexterPrefixLayout layout)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(hidden);
        ArgumentNullException.ThrowIfNull(layout);
        int length = layout.Length;
        DexterHeadTokens tokens = _config.HeadTokens;
        if (hidden.DType != DType.F32 || hidden.ElementCount != (long)length * _hidden)
        {
            throw new ArgumentException($"Hidden states must be F32 [{length}, {_hidden}].", nameof(hidden));
        }
        if (length < tokens.Total || layout.PromptLength < 1)
        {
            throw new ArgumentException("The layout lacks its head tokens or its prompt.", nameof(layout));
        }
        float[] statusLogits = Project(backend, hidden, length - tokens.StatusFromEnd, tokens.StatusCount, _statusWeight, _statusBias, StatusClasses);
        float[] gesture = Project(backend, hidden, length - tokens.IntentFromEnd, tokens.ActionCount, _gestureWeight, _gestureBias, GestureClasses);
        RequireFinite(statusLogits, "status");
        RequireFinite(gesture, "gesture");
        PatchScores patches = Score(backend, hidden, layout, length - tokens.PointerFromEnd, tokens.ActionCount);
        (float x, float y) = PatchPointerDecoder.Decode(patches.Scores, patches.Centres, patches.Sizes, patches.Crop);
        if (!float.IsFinite(x) || !float.IsFinite(y))
        {
            throw new InvalidDataException("The pointer head produced a pointer that is not finite.");
        }
        float[] status = new float[StatusClasses];
        SoftmaxOfThree(statusLogits, status);
        return new DexterHeadReadout(Math.Clamp(x, 0f, 1f), Math.Clamp(y, 0f, 1f), status, gesture);
    }

    /// <summary>One score per patch of the frame and the crop, with the patches' geometry, as the pointer head rates them.</summary>
    internal readonly record struct PatchScores(float[] Scores, float[] Centres, float[] Sizes, bool[] Crop);

    /// <summary>The pointer head's score of every patch: the log-sum-exp over the pointer query and each prompt token's query of their scaled dot
    /// product with the patch's key.</summary>
    internal PatchScores Score(IBackend backend, Tensor hidden, DexterPrefixLayout layout, int pointerFirst, int pointerRows)
    {
        // Pointer coordinates use F32 heads and need the precision of the upstream F32 reference.
        using ExactGemmScope exact = new(backend);
        int attn = _config.PointerHiddenSize, length = layout.Length, prompt = layout.PromptLength;
        int[] patches = [.. Enumerable.Range(0, length).Where(layout.IsPatch)];
        int n = patches.Length;
        using Tensor normalised = new(hidden.Shape, DType.F32);
        backend.LayerNormNoAffine(normalised, hidden, NormEps);
        using Tensor keyInput = GatherRows(backend, normalised, patches);
        using Tensor keys = new(new TensorShape(n, attn), DType.F32);
        backend.Linear(keys, keyInput, _keyWeight, _keyBias);
        using Tensor promptInput = GatherRows(backend, normalised, [.. Enumerable.Range(0, prompt)]);
        using Tensor promptQueries = new(new TensorShape(prompt, attn), DType.F32);
        backend.Linear(promptQueries, promptInput, _promptWeight, _promptBias);
        using Tensor pointerQuery = PointerQuery(backend, hidden, pointerFirst, pointerRows);

        float[] products = new float[(1 + prompt) * n];
        float[] positionTerms = new float[(1 + prompt) * 2];
        try
        {
            Products(backend, pointerQuery, keys, 1, n, products.AsSpan(0, n), positionTerms.AsSpan(0, 2));
            Products(backend, promptQueries, keys, prompt, n, products.AsSpan(n), positionTerms.AsSpan(2));
        }
        finally
        {
            backend.FreeWeights([keys]);
        }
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
        // The key's two position columns are a linear term: query . (cx * Wx + cy * Wy) = cx * (query . Wx) + cy * (query . Wy).
        for (int q = 0; q <= prompt; q++)
        {
            for (int i = 0; i < n; i++)
            {
                products[(q * n) + i] += (centres[2 * i] * positionTerms[2 * q]) + (centres[(2 * i) + 1] * positionTerms[(2 * q) + 1]);
            }
        }
        RequireFinite(products, "pointer");
        RequireFinite(positionTerms, "pointer");
        float[] scores = new float[n];
        LogSumExp.OverRows(products, 1 + prompt, n, MathF.Sqrt(attn), scores);
        return new PatchScores(scores, centres, sizes, crop);
    }

    /// <summary>The pointer head's own query: the head rows side by side, normalised as one row, then projected.</summary>
    private Tensor PointerQuery(IBackend backend, Tensor hidden, int first, int rows)
    {
        int attn = _config.PointerHiddenSize;
        using Tensor gathered = GatherRows(backend, hidden, [.. Enumerable.Range(first, rows)]);
        using Tensor flat = gathered.IntoShape(new TensorShape(1, rows * _hidden));
        using Tensor normalised = new(flat.Shape, DType.F32);
        backend.LayerNormNoAffine(normalised, flat, NormEps);
        Tensor query = new(new TensorShape(1, attn), DType.F32);
        backend.Linear(query, normalised, _queryWeight, _queryBias);
        return query;
    }

    /// <summary>Scores of each query row against each key row (<paramref name="products"/>, <c>[rows, n]</c>) and each query's two position
    /// terms (<paramref name="positionTerms"/>, <c>[rows, 2]</c>), on the backend; the host gets the two small results.</summary>
    private void Products(IBackend backend, Tensor queries, Tensor keys, int rows, int n, Span<float> products, Span<float> positionTerms)
    {
        using Tensor scored = new(new TensorShape(rows, n), DType.F32);
        backend.Linear(scored, queries, keys, null);
        using Tensor terms = new(new TensorShape(rows, 2), DType.F32);
        backend.Linear(terms, queries, _keyPositionWeight, null);
        backend.Sync();
        scored.AsReadOnlySpan<float>().CopyTo(products);
        terms.AsReadOnlySpan<float>().CopyTo(positionTerms);
    }

    private float[] Project(IBackend backend, Tensor hidden, int first, int rows, Tensor weight, Tensor bias, int classes)
    {
        using Tensor gathered = GatherRows(backend, hidden, [.. Enumerable.Range(first, rows)]);
        using Tensor flat = gathered.IntoShape(new TensorShape(1, rows * _hidden));
        using Tensor output = new(new TensorShape(1, classes), DType.F32);
        backend.Linear(output, flat, weight, bias);
        backend.Sync();
        return output.AsReadOnlySpan<float>().ToArray();
    }

    private Tensor GatherRows(IBackend backend, Tensor source, int[] rows)
    {
        Tensor output = new(new TensorShape(rows.Length, source.Shape[source.Shape.Rank - 1]), DType.F32);
        backend.GatherRows(output, source, rows);
        return output;
    }

    private static void RequireFinite(float[] values, string what)
    {
        foreach (float value in values)
        {
            if (!float.IsFinite(value))
            {
                throw new InvalidDataException($"The {what} head produced a score that is not finite.");
            }
        }
    }

    private static void SoftmaxOfThree(float[] logits, float[] probabilities)
    {
        double top = Math.Max(logits[0], Math.Max(logits[1], logits[2])), sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            sum += Math.Exp(logits[i] - top);
        }
        for (int i = 0; i < logits.Length; i++)
        {
            probabilities[i] = (float)(Math.Exp(logits[i] - top) / sum);
        }
    }

    /// <summary>Splits the key projection <c>[attn, hidden + 2]</c> into its hidden part <c>[attn, hidden]</c> and its position part
    /// <c>[2, attn]</c>.</summary>
    private (Tensor Hidden, Tensor Position) SplitKey(Tensor key, int attn, int hidden)
    {
        ReadOnlySpan<float> source = key.AsReadOnlySpan<float>();
        Tensor hiddenPart = new(new TensorShape(attn, hidden), DType.F32);
        Tensor positionPart = new(new TensorShape(2, attn), DType.F32);
        _owned.Add(hiddenPart);
        _owned.Add(positionPart);
        Span<float> hiddenValues = hiddenPart.AsSpan<float>(), positionValues = positionPart.AsSpan<float>();
        for (int a = 0; a < attn; a++)
        {
            source.Slice(a * (hidden + 2), hidden).CopyTo(hiddenValues.Slice(a * hidden, hidden));
            positionValues[a] = source[(a * (hidden + 2)) + hidden];
            positionValues[attn + a] = source[(a * (hidden + 2)) + hidden + 1];
        }
        return (hiddenPart, positionPart);
    }

    /// <summary>Releases the F32 copies and splits this made of the checkpoint tensors.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        foreach (Tensor tensor in _owned)
        {
            tensor.Dispose();
        }
        _owned.Clear();
    }

    private Tensor Take(IReadOnlyDictionary<string, Tensor> weights, string key, params long[] shape)
    {
        if (!weights.TryGetValue(key, out Tensor? tensor))
        {
            throw new InvalidDataException($"The Dexter checkpoint has no '{key}'.");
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
            return tensor;
        }
        Tensor converted = tensor.CastTo(DType.F32);
        _owned.Add(converted);
        return converted;
    }
}
