using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Layers.Attention;

/// <summary>Attention probabilities weighted by key distance after the softmax, without renormalising, applied to the values of
/// a <see cref="RingKvCache"/> window instead: for one query row, <c>Σ_j w(d_j)·p_j·v_j = Σ_j p_j·(w(d_j)·v_j)</c>, so
/// attention over the values with row <c>j</c> scaled by <c>w(d_j)</c> is exact on every backend's existing kernels. The weight
/// of a sink column does not matter: a sink has no value.</summary>
/// <remarks>The gates for every possible newest slot are built once, <c>[capacity, kvHeads · capacity]</c>; a step reads its row
/// through the <see cref="GroupScaleSpec.GateOffset"/>, so no gate is computed per step. A GPU backend that copies host
/// tensors per call still copies this table each step; that is the backend's caching, not a per-step rebuild.</remarks>
public sealed class DistanceWeightedValues : IDisposable
{
    private readonly int _kvHeads;
    private readonly int _capacity;
    private readonly Tensor _gates;

    /// <summary>Builds the gate table for a window of <paramref name="capacity"/> slots and <paramref name="kvHeads"/> heads.</summary>
    /// <param name="kvHeads">Key/value heads of the window.</param>
    /// <param name="capacity">Slots of the window (<see cref="RingKvCache.Capacity"/>).</param>
    /// <param name="weight">The weight of a key <c>d</c> steps before the query, for <c>d</c> in <c>0 … capacity − 1</c>.</param>
    public DistanceWeightedValues(int kvHeads, int capacity, Func<int, float> weight)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentNullException.ThrowIfNull(weight);
        _kvHeads = kvHeads;
        _capacity = capacity;
        float[] byDistance = new float[capacity];
        for (int d = 0; d < capacity; d++) byDistance[d] = weight(d);
        _gates = new Tensor(new TensorShape(capacity, kvHeads * capacity), DType.F32);
        Span<float> gates = _gates.AsSpan<float>();
        for (int newest = 0; newest < capacity; newest++)
        {
            for (int h = 0; h < kvHeads; h++)
            {
                for (int slot = 0; slot < capacity; slot++)
                    gates[(newest * kvHeads * capacity) + (h * capacity) + slot] = byDistance[(newest - slot + capacity) % capacity];
            }
        }
    }

    /// <summary>The keep probability of distance-aware dropout at evaluation, <c>1 − max(0, rate − alpha^distance)</c>: 1 for
    /// near keys, falling to <c>1 − rate</c> as <c>alpha^distance</c> decays. Computed in single precision.</summary>
    public static float KeepProbability(float rate, float alpha, int distance)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(distance);
        return 1f - MathF.Max(0f, rate - MathF.Pow(alpha, distance));
    }

    /// <summary>Writes <paramref name="values"/> <c>[1, kvHeads, capacity, D]</c> to <paramref name="output"/> with each row
    /// scaled by the weight of its distance from <paramref name="newestSlot"/>, the slot the current step wrote.</summary>
    public void Apply(IBackend backend, Tensor values, int newestSlot, Tensor output)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfNegative(newestSlot);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(newestSlot, _capacity);
        if (values.Shape.Rank != 4 || values.Shape[0] != 1 || values.Shape[1] != _kvHeads || values.Shape[2] != _capacity)
            throw new ArgumentException($"Expected values [1, {_kvHeads}, {_capacity}, D]; got {values.Shape}.", nameof(values));
        GroupScaleSpec spec = new(0, 1, (long)newestSlot * _kvHeads * _capacity, GateFunction.Identity, false);
        backend.GroupScale(output, values, _gates, in spec);
    }

    /// <summary>Frees the gate table.</summary>
    public void Dispose() => _gates.Dispose();
}
