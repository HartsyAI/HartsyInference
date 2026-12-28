using System.Globalization;

namespace HartsyInference.Engine.Placement;

/// <summary>One stage of a <see cref="SplitPlan"/>: the layers it runs, what they need on its device, and what that device can give them.</summary>
/// <param name="Device">The device key of the stage.</param>
/// <param name="StartLayer">First layer (inclusive).</param>
/// <param name="EndLayer">End layer (exclusive).</param>
/// <param name="RequiredBytes">The stage's layer weights plus the runtime bytes charged per layer, plus the head on the last stage.</param>
/// <param name="BudgetBytes">The device's free memory less the reserve; negative never, zero when the device has nothing to give.</param>
internal sealed record SplitStage(string Device, int StartLayer, int EndLayer, long RequiredBytes, long BudgetBytes)
{
    /// <summary>Whether the stage's requirement is within its budget.</summary>
    public bool Fits => RequiredBytes <= BudgetBytes;
}

/// <summary>A layer split with the fit check done: every stage's requirement against its device, and a reason when one does not fit.</summary>
internal sealed record SplitPlan(IReadOnlyList<SplitStage> Stages, bool Feasible, string Reason);

/// <summary>Splits a layered model's layers over devices by the bytes each layer needs, not by a layer count or an average: a model whose layers differ (Ergo's first layer is 1.4 GB and every other
/// 9.7 GB, its head is another 4 GB) cannot be planned from a mean. The plan always carries the fit check, so an explicit ratio can never place a stage on a device that cannot hold it.</summary>
internal static class ByteWeightedSplitPlanner
{
    /// <summary>Plans <paramref name="layerBytes"/> over <paramref name="devices"/>.</summary>
    /// <param name="devices">One device key per stage, in layer order.</param>
    /// <param name="freeBytes">Each device's free memory, parallel to <paramref name="devices"/>.</param>
    /// <param name="layerBytes">The weight bytes of each layer, in order.</param>
    /// <param name="headBytes">What only the last stage holds: the output head and final norm.</param>
    /// <param name="reserveBytes">Kept free on every device for workspace and the context's activations.</param>
    /// <param name="runtimeBytesPerLayer">Charged to every layer on top of its weights: the KV cache of the admitted context for that layer.</param>
    /// <param name="ratios">An explicit split (tensor-split style) in place of the byte-balanced one; it is still checked for fit.</param>
    /// <param name="retention">Additional shrink-copy bytes by stage beyond the prefill reserve.</param>
    public static SplitPlan Plan(IReadOnlyList<string> devices, IReadOnlyList<long> freeBytes, IReadOnlyList<long> layerBytes, long headBytes, long reserveBytes,
        long runtimeBytesPerLayer = 0, IReadOnlyList<float>? ratios = null, StageRetention retention = default)
    {
        ArgumentNullException.ThrowIfNull(devices);
        ArgumentNullException.ThrowIfNull(freeBytes);
        ArgumentNullException.ThrowIfNull(layerBytes);
        if (devices.Count == 0) throw new ArgumentException("At least one device is required.", nameof(devices));
        if (freeBytes.Count != devices.Count) throw new ArgumentException($"{freeBytes.Count} free-memory figures for {devices.Count} devices.", nameof(freeBytes));
        if (layerBytes.Count < devices.Count) throw new ArgumentException($"Cannot split {layerBytes.Count} layers over {devices.Count} devices.", nameof(layerBytes));
        if (ratios is not null && ratios.Count != devices.Count) throw new ArgumentException($"{ratios.Count} ratios for {devices.Count} devices.", nameof(ratios));

        int stages = devices.Count, layers = layerBytes.Count;
        long[] prefix = new long[layers + 1];
        for (int i = 0; i < layers; i++) prefix[i + 1] = checked(prefix[i] + layerBytes[i] + runtimeBytesPerLayer);
        long[] budget = new long[stages];
        for (int s = 0; s < stages; s++) budget[s] = Math.Max(0, freeBytes[s] - reserveBytes - (s == stages - 1 ? headBytes : 0));

        int[] cuts = ratios is null ? BalanceByBytes(prefix, budget, stages, layers, retention)
            : CutsByRatio(prefix, ratios, stages, layers);
        List<SplitStage> plan = new(stages);
        for (int s = 0; s < stages; s++)
        {
            long required = checked(retention.Interval(prefix, cuts[s], cuts[s + 1]) + (s == stages - 1 ? headBytes : 0));
            // The budget already took the head off the last stage; the requirement here is weights only, so compare like with like.
            long weightsBudget = Math.Max(0, freeBytes[s] - reserveBytes);
            plan.Add(new SplitStage(devices[s], cuts[s], cuts[s + 1], required, weightsBudget));
        }
        SplitStage? worst = plan.Where(static s => !s.Fits).OrderByDescending(static s => s.RequiredBytes - s.BudgetBytes).FirstOrDefault();
        return worst is null
            ? new SplitPlan(plan, true, $"fits: {Describe(plan)}")
            : new SplitPlan(plan, false, $"{worst.Device} would hold layers [{worst.StartLayer}, {worst.EndLayer}) and needs {Gib(worst.RequiredBytes)} GiB, "
                + $"but has {Gib(worst.BudgetBytes)} GiB after its {Gib(reserveBytes)} GiB reserve ({Describe(plan)})");
    }

    /// <summary>The cut points <c>[0, c1, …, layers]</c> that minimize the largest share of any stage's budget it uses (a stage with no budget is never chosen when another cut exists).</summary>
    private static int[] BalanceByBytes(long[] prefix, long[] budget, int stages, int layers, StageRetention retention)
    {
        const double Infinity = double.PositiveInfinity;
        double Cost(int stage, int from, int to)
        {
            long need = retention.Interval(prefix, from, to);
            return budget[stage] <= 0 ? Infinity : (double)need / budget[stage];
        }
        double[,] best = new double[stages + 1, layers + 1];
        int[,] at = new int[stages + 1, layers + 1];
        for (int s = 0; s <= stages; s++) for (int j = 0; j <= layers; j++) best[s, j] = Infinity;
        best[0, 0] = 0;
        for (int s = 1; s <= stages; s++)
        {
            for (int j = s; j <= layers - (stages - s); j++)
            {
                for (int k = s - 1; k < j; k++)
                {
                    if (double.IsInfinity(best[s - 1, k])) continue;
                    double c = Math.Max(best[s - 1, k], Cost(s - 1, k, j));
                    if (c < best[s, j]) { best[s, j] = c; at[s, j] = k; }
                }
            }
        }
        if (double.IsInfinity(best[stages, layers]))
        {
            // No device has a budget: split evenly by bytes so the plan still reports each stage's shortfall.
            return CutsByRatio(prefix, Enumerable.Repeat(1f, stages).ToArray(), stages, layers);
        }
        int[] cuts = new int[stages + 1];
        cuts[stages] = layers;
        for (int s = stages, j = layers; s >= 1; s--) { j = at[s, j]; cuts[s - 1] = j; }
        return cuts;
    }

    /// <summary>Cut points whose cumulative bytes are nearest each stage's cumulative share of <paramref name="ratios"/>, every stage keeping at least one layer.</summary>
    private static int[] CutsByRatio(long[] prefix, IReadOnlyList<float> ratios, int stages, int layers)
    {
        double total = ratios.Sum(static r => Math.Max(0, (double)r));
        if (total <= 0) { total = stages; ratios = Enumerable.Repeat(1f, stages).ToArray(); }
        int[] cuts = new int[stages + 1];
        cuts[stages] = layers;
        double cumulative = 0;
        for (int s = 1; s < stages; s++)
        {
            cumulative += Math.Max(0, ratios[s - 1]) / total;
            double target = cumulative * prefix[layers];
            int bestCut = cuts[s - 1] + 1;
            double bestGap = double.MaxValue;
            for (int c = cuts[s - 1] + 1; c <= layers - (stages - s); c++)
            {
                double gap = Math.Abs(prefix[c] - target);
                if (gap < bestGap) { bestGap = gap; bestCut = c; }
            }
            cuts[s] = bestCut;
        }
        return cuts;
    }

    private static string Gib(long bytes) => (bytes / (double)(1L << 30)).ToString("F1", CultureInfo.InvariantCulture);

    private static string Describe(IReadOnlyList<SplitStage> plan) =>
        string.Join(", ", plan.Select(static s => $"{s.Device}[{s.StartLayer},{s.EndLayer}) {Gib(s.RequiredBytes)}/{Gib(s.BudgetBytes)} GiB"));
}
