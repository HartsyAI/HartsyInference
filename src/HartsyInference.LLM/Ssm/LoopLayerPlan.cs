namespace HartsyInference.LLM.Ssm;

/// <summary>The layer order of a checkpoint that runs one block of its layers more than once: <c>[0, start)</c>, <c>[start, end)</c> repeated
/// <see cref="Count"/> times, <c>[end, layers)</c>. Every execution slot owns its own attention cache and recurrent state; the weights are shared between visits.</summary>
public sealed class LoopLayerPlan
{
    /// <summary>Validates the interval and builds the order.</summary>
    /// <exception cref="InvalidDataException">The interval is empty or outside the checkpoint, or the count is below one.</exception>
    public LoopLayerPlan(int start, int end, int count, int physicalLayers)
    {
        if (!(0 <= start && start < end && end <= physicalLayers && count >= 1))
        {
            throw new InvalidDataException($"Invalid Loop interval [{start}, {end}) x {count} over {physicalLayers} layers.");
        }
        Start = start;
        End = end;
        Count = count;
        PhysicalLayers = physicalLayers;
        List<int> order = [];
        for (int p = 0; p < start; p++) order.Add(p);
        for (int c = 0; c < count; c++)
            for (int p = start; p < end; p++) order.Add(p);
        for (int p = end; p < physicalLayers; p++) order.Add(p);
        Order = order;
    }

    /// <summary>First physical layer of the repeated block.</summary>
    public int Start { get; }

    /// <summary>One past the last physical layer of the repeated block.</summary>
    public int End { get; }

    /// <summary>Visits to the repeated block.</summary>
    public int Count { get; }

    /// <summary>Physical layers in the checkpoint.</summary>
    public int PhysicalLayers { get; }

    /// <summary>The physical layer each execution slot runs, in order.</summary>
    public IReadOnlyList<int> Order { get; }

    /// <summary>Execution slots.</summary>
    public int Slots => Order.Count;

    /// <summary>True when the slot starts a visit to the repeated block.</summary>
    public bool StartsVisit(int slot) => Order[slot] == Start;

    /// <summary>The slot that first runs physical layer <paramref name="physical"/>.</summary>
    public int FirstSlot(int physical)
    {
        for (int s = 0; s < Order.Count; s++)
        {
            if (Order[s] == physical) return s;
        }
        throw new ArgumentOutOfRangeException(nameof(physical), physical, "No slot runs this layer.");
    }
}
