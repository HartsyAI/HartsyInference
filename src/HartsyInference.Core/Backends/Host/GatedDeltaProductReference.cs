using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Host;

/// <summary>Host oracle for the gated DeltaProduct recurrence used by hybrid decoder mixers.</summary>
public static class GatedDeltaProductReference
{
    /// <summary>Updates the carried F32 state and reads it after each token's final delta update.</summary>
    /// <remarks>Query layout is [tokens, queryHeads, keySize]. Key and value add an update axis after heads.
    /// State is [valueHeads, valueSize, keySize]. Log decay is [tokens, valueHeads] and beta uses
    /// [tokens, valueHeads, updates]. Output is [tokens, valueHeads, valueSize], before normalization and gating.</remarks>
    public static void Apply(Tensor output, Tensor state, Tensor query, Tensor key, Tensor value, Tensor logDecay, Tensor beta)
        => Apply(output, state, query, key, value, logDecay, beta, []);

    /// <summary>Also captures the F32 state after each token except the final token when storage is supplied.</summary>
    internal static void Apply(Tensor output, Tensor state, Tensor query, Tensor key, Tensor value, Tensor logDecay, Tensor beta,
        Span<float> prefixStates)
    {
        RequireHostF32(query);
        RequireHostF32(key);
        RequireHostF32(value);
        if (query.Shape.Rank != 3 || key.Shape.Rank != 4 || value.Shape.Rank != 4)
            throw new ArgumentException("DeltaProduct requires rank-3 queries and rank-4 keys and values.");

        int tokens = checked((int)query.Shape[0]);
        int queryHeads = checked((int)query.Shape[1]);
        int keySize = checked((int)query.Shape[2]);
        int updates = checked((int)key.Shape[2]);
        int valueHeads = checked((int)value.Shape[1]);
        int valueSize = checked((int)value.Shape[3]);
        if (tokens <= 0 || queryHeads <= 0 || keySize <= 0 || updates <= 0 || valueHeads <= 0 || valueSize <= 0
            || valueHeads % queryHeads != 0)
        {
            throw new ArgumentException("DeltaProduct requires positive dimensions and evenly grouped value heads.");
        }
        RequireShape(key, new TensorShape(tokens, queryHeads, updates, keySize));
        RequireShape(value, new TensorShape(tokens, valueHeads, updates, valueSize));
        RequireShape(logDecay, new TensorShape(tokens, valueHeads));
        RequireShape(beta, new TensorShape(tokens, valueHeads, updates));
        RequireShape(state, new TensorShape(valueHeads, valueSize, keySize));
        RequireShape(output, new TensorShape(tokens, valueHeads, valueSize));

        using Tensor scratch = new(new TensorShape(keySize), DType.F32);
        Span<float> norm = scratch.AsSpan<float>();
        Span<float> s = state.AsSpan<float>(), y = output.AsSpan<float>();
        ReadOnlySpan<float> q = query.AsReadOnlySpan<float>(), k = key.AsReadOnlySpan<float>(), v = value.AsReadOnlySpan<float>();
        ReadOnlySpan<float> decay = logDecay.AsReadOnlySpan<float>(), strength = beta.AsReadOnlySpan<float>();
        if (!prefixStates.IsEmpty && prefixStates.Length != checked((tokens - 1) * s.Length))
            throw new ArgumentException("DeltaProduct needs one state row per intermediate token.", nameof(prefixStates));
        int repeat = valueHeads / queryHeads;
        float queryScale = 1f / MathF.Sqrt(keySize);
        for (int t = 0; t < tokens; t++)
        {
            for (int h = 0; h < valueHeads; h++)
            {
                int queryRow = t * queryHeads + h / repeat;
                int valueRow = t * valueHeads + h;
                Span<float> stateHead = s.Slice(h * valueSize * keySize, valueSize * keySize);
                float retain = MathF.Exp(decay[valueRow]);
                for (int i = 0; i < stateHead.Length; i++)
                    stateHead[i] *= retain;

                for (int step = 0; step < updates; step++)
                {
                    ReadOnlySpan<float> keyRow = k.Slice((queryRow * updates + step) * keySize, keySize);
                    Normalize(keyRow, norm, 1f);
                    float gain = strength[valueRow * updates + step];
                    int valueOffset = (valueRow * updates + step) * valueSize;
                    for (int j = 0; j < valueSize; j++)
                    {
                        Span<float> row = stateHead.Slice(j * keySize, keySize);
                        float delta = (v[valueOffset + j] - Dot(row, norm)) * gain;
                        for (int p = 0; p < keySize; p++)
                            row[p] += delta * norm[p];
                    }
                }

                Normalize(q.Slice(queryRow * keySize, keySize), norm, queryScale);
                for (int j = 0; j < valueSize; j++)
                    y[valueRow * valueSize + j] = Dot(stateHead.Slice(j * keySize, keySize), norm);
            }
            if (!prefixStates.IsEmpty && t < tokens - 1)
                s.CopyTo(prefixStates.Slice(t * s.Length, s.Length));
        }
    }

    private static void Normalize(ReadOnlySpan<float> source, Span<float> target, float scale)
    {
        float factor = scale / MathF.Sqrt(Dot(source, source) + 1e-6f);
        for (int i = 0; i < source.Length; i++)
            target[i] = source[i] * factor;
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0f;
        for (int i = 0; i < a.Length; i++)
            sum += a[i] * b[i];
        return sum;
    }

    private static void RequireShape(Tensor tensor, TensorShape shape)
    {
        RequireHostF32(tensor);
        if (tensor.Shape != shape)
            throw new ArgumentException($"DeltaProduct expected shape {shape}, got {tensor.Shape}.");
    }

    private static void RequireHostF32(Tensor tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (tensor.Device != DeviceKind.Cpu || tensor.DType != DType.F32)
            throw new ArgumentException("DeltaProduct host reference requires CPU F32 tensors.");
    }
}
