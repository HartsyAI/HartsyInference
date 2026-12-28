namespace HartsyInference.Engine.Placement;

/// <summary>Simultaneous private allocations when a resident hybrid model and its Vulkan heap
/// use the same RAM. The Vulkan heap limit still applies independently. File pages are separate.</summary>
internal readonly record struct SharedHybridPeak(long Total, long Additional, string Phase)
{
    /// <summary>The vision tower runs before the old cache is reset. Growth copies both caches
    /// after prompt scratch is gone. Only live buffers can be credited against a fresh free reading.</summary>
    internal static SharedHybridPeak Project(HybridMemoryProfile model, long hostWeights, long scratch,
        long initial, long copyPeak, long liveHost, long liveDevice, bool nextF16, bool populated, bool cold,
        long casts, long castsHeld, long workspace)
    {
        checked
        {
            long row = model.HostKvPerToken + model.AttentionKvPerToken;
            if (nextF16) row /= 2;
            long prior = liveHost + liveDevice;
            // The fixed cache owns host tensors. The transfer cache uses distinct device buffers.
            long prefill = initial * row + 2 * scratch + workspace;
            long growth = copyPeak * row;
            long vision = model.TowerWorkspace > 0 ? prior + model.TowerWorkspace : 0;
            long peak = Math.Max(vision, Math.Max(prefill, growth));
            string phase = vision > Math.Max(prefill, growth) ? "vision"
                : growth > prefill ? "KV growth" : "prefill";
            long weights = hostWeights + model.DeviceWeights + model.Experts + model.Recurrent + model.TowerDevice;
            long total = weights + casts + peak;
            long additional = cold ? total : model.TowerDevice + (populated ? 0 : model.Recurrent)
                + Math.Max(0, casts - castsHeld) + Math.Max(0, peak - prior);
            return new SharedHybridPeak(total, additional, phase);
        }
    }
}
