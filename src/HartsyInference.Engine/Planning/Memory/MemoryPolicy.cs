using System.Globalization;
using System.Text.Json.Serialization;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Resource restrictions for admission. Unset values inherit from the enclosing policy.</summary>
[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
public sealed record MemoryPolicy
{
    /// <summary>Placement mode for the model.</summary>
    public string? Mode { get; init; }

    /// <summary>Allowed GPU selectors in preference order.</summary>
    public IReadOnlyList<string>? Devices { get; init; }

    /// <summary>Preferred device within the permitted set.</summary>
    public string? PrimaryDevice { get; init; }

    /// <summary>Whether a request may use multiple GPUs.</summary>
    public string? MultiGpu { get; init; }

    /// <summary>Distribution strategy for supported models.</summary>
    public string? SplitMode { get; init; }

    /// <summary>Relative stage weights in device order.</summary>
    public IReadOnlyList<float>? SplitRatios { get; init; }

    /// <summary>Whether weights can be kept in host memory for GPU execution.</summary>
    public string? CpuOffload { get; init; }

    /// <summary>Whether offloaded operations may execute on the CPU.</summary>
    public string? CpuCompute { get; init; }

    /// <summary>Whether Auto may switch to CPU-only execution.</summary>
    public string? CpuFallback { get; init; }

    /// <summary>Whether the working set may depend on repeated reads from storage.</summary>
    public string? StorageOffload { get; init; }

    /// <summary>Free bytes to leave on each device.</summary>
    public string? VramReserve { get; init; }

    /// <summary>Free host bytes to leave after admission.</summary>
    public string? RamReserve { get; init; }

    /// <summary>Maximum device allocation per GPU.</summary>
    public string? VramLimit { get; init; }

    /// <summary>Maximum host allocation.</summary>
    public string? RamLimit { get; init; }

    /// <summary>Maximum page-locked memory.</summary>
    public string? PinnedRamLimit { get; init; }

    /// <summary>Maximum expert cache per device.</summary>
    public string? ExpertCacheVram { get; init; }

    /// <summary>Maximum RAM for cached expert copies.</summary>
    public string? ExpertCacheRam { get; init; }

    /// <summary>Prefetch preference.</summary>
    public string? Prefetch { get; init; }

    /// <summary>Automatic eviction, retention or unload.</summary>
    public string? Retention { get; init; }

    /// <summary>Whether to consider alternative execution routes.</summary>
    public bool? AllowFallback { get; init; }

    /// <summary>Resolved VramReserve in bytes.</summary>
    internal long? VramReserveBytes => ParseSize(VramReserve);

    /// <summary>Resolved RamReserve in bytes.</summary>
    internal long? RamReserveBytes => ParseSize(RamReserve);

    /// <summary>Resolved VramLimit in bytes.</summary>
    internal long? VramLimitBytes => ParseSize(VramLimit);

    /// <summary>Execution must stay within the planned device budget, including requested headroom.</summary>
    internal bool ConstrainsVram => VramLimitBytes.HasValue || VramReserveBytes > 0;

    /// <summary>Resolved RamLimit in bytes.</summary>
    internal long? RamLimitBytes => ParseSize(RamLimit);

    /// <summary>Resolved PinnedRamLimit in bytes.</summary>
    internal long? PinnedRamLimitBytes => ParseSize(PinnedRamLimit);

    /// <summary>Resolved ExpertCacheVram in bytes.</summary>
    internal long? ExpertCacheVramBytes => ParseSize(ExpertCacheVram);

    /// <summary>Resolved ExpertCacheRam in bytes.</summary>
    internal long? ExpertCacheRamBytes => ParseSize(ExpertCacheRam);

    /// <summary>Whether CpuOffload is permitted.</summary>
    internal bool AllowsCpuOffload => CpuOffload != "off";

    /// <summary>Whether CpuCompute is permitted.</summary>
    internal bool AllowsCpuCompute => CpuCompute != "off";

    /// <summary>Whether CpuFallback is permitted.</summary>
    internal bool AllowsCpuFallback => CpuFallback != "off" && AllowFallback != false;

    /// <summary>Whether StorageOffload is permitted.</summary>
    internal bool AllowsStorage => StorageOffload != "off";

    /// <summary>Whether MultiGpu is permitted.</summary>
    internal bool AllowsMultiGpu => MultiGpu != "off";

    /// <summary>Validate startup policy and capture the configured units and device order for reporting.</summary>
    public MemoryPolicy Snapshot()
    {
        MemoryPolicy copy = this with
        {
            Devices = Devices is null ? null : Array.AsReadOnly(Devices.ToArray()),
            SplitRatios = SplitRatios is null ? null : Array.AsReadOnly(SplitRatios.ToArray()),
        };
        _ = Resolve(copy, null);
        return copy;
    }

    /// <summary>Combines hard limits without allowing a request to broaden its server's permissions.</summary>
    internal static MemoryPolicy Resolve(MemoryPolicy? server, MemoryPolicy? request)
    {
        MemoryPolicy s = server ?? new();
        MemoryPolicy r = request ?? new();
        string[]? allowed = Normalize(s.Devices);
        string[]? devices = Normalize(r.Devices) ?? allowed;
        if (allowed is not null && devices!.Except(allowed).Any())
            throw new ArgumentException("Requested GPU outside the server's allowed devices.");
        string? configured = s.PrimaryDevice is null ? null : Device(s.PrimaryDevice);
        if (s.SplitRatios is not null) configured ??= allowed?.FirstOrDefault();
        string? primary = r.PrimaryDevice is null ? configured : Device(r.PrimaryDevice);
        if (configured is not null && configured != primary)
            throw new ArgumentException($"The server requires {configured} as the primary device.");
        if (primary is not null && devices is not null && !devices.Contains(primary))
            throw new ArgumentException("The primary device must be in the allowed device list.");

        IReadOnlyList<float>? ratios = r.SplitRatios ?? s.SplitRatios;
        if (ratios is not null)
        {
            if (devices is null || ratios.Count < 2 || ratios.Count != devices.Length
                || ratios.Any(static value => !float.IsFinite(value) || value <= 0))
                throw new ArgumentException("Split ratios need one positive finite weight for each of at least two devices.");
            primary ??= devices[0];
            // The executor puts the primary stage first. Move the weight together with the selector.
            (devices, ratios) = OrderStages(devices, ratios, primary);
            if (s.SplitRatios is not null)
            {
                if (allowed is null || allowed.Length != s.SplitRatios.Count || !allowed.Contains(primary))
                    throw new ArgumentException("Server split ratios require one weight per allowed device.");
                (string[] order, float[] weights) = OrderStages(allowed, s.SplitRatios, primary);
                if (!devices.SequenceEqual(order) || !ratios.SequenceEqual(weights))
                    throw new ArgumentException("The requested device order or split ratios conflict with the server split.");
            }
        }
        MemoryPolicy result = new()
        {
            Devices = devices is null ? null : Array.AsReadOnly(devices),
            PrimaryDevice = primary,
            SplitRatios = ratios is null ? null : Array.AsReadOnly(ratios.ToArray()),
            Mode = FixedChoice(nameof(Mode), s.Mode, r.Mode, "gpu", "split", "offload"),
            SplitMode = FixedChoice(nameof(SplitMode), s.SplitMode, r.SplitMode, "layer", "tensor", "expert", "component"),
            Retention = FixedChoice(nameof(Retention), s.Retention, r.Retention, "keep", "unload"),
            MultiGpu = Switch(nameof(MultiGpu), s.MultiGpu, r.MultiGpu),
            CpuOffload = Switch(nameof(CpuOffload), s.CpuOffload, r.CpuOffload),
            CpuCompute = Switch(nameof(CpuCompute), s.CpuCompute, r.CpuCompute),
            CpuFallback = Switch(nameof(CpuFallback), s.CpuFallback, r.CpuFallback),
            StorageOffload = Switch(nameof(StorageOffload), s.StorageOffload, r.StorageOffload),
            Prefetch = Switch(nameof(Prefetch), s.Prefetch, r.Prefetch),
            VramReserve = Bound(s.VramReserve, r.VramReserve, reserve: true),
            RamReserve = Bound(s.RamReserve, r.RamReserve, reserve: true),
            VramLimit = Bound(s.VramLimit, r.VramLimit),
            RamLimit = Bound(s.RamLimit, r.RamLimit),
            PinnedRamLimit = Bound(s.PinnedRamLimit, r.PinnedRamLimit),
            ExpertCacheVram = Bound(s.ExpertCacheVram, r.ExpertCacheVram),
            ExpertCacheRam = Bound(s.ExpertCacheRam, r.ExpertCacheRam),
            AllowFallback = s.AllowFallback is false ? false : r.AllowFallback ?? s.AllowFallback,
        };
        bool split = ratios is not null || result.SplitMode is not null;
        if (split && result.Mode is "gpu" or "offload")
            throw new ArgumentException($"A split conflicts with the requested {result.Mode} placement.");
        if (ratios is not null && result.SplitMode is not (null or "layer"))
            throw new ArgumentException("Split ratios require layer placement.");
        if (!result.AllowsMultiGpu && (split || result.Mode == "split"))
            throw new ArgumentException("A split conflicts with multi-GPU disabled.");
        if (!result.AllowsCpuOffload && result.Mode == "offload")
            throw new ArgumentException("Expert offload conflicts with CPU offload disabled.");
        return result;
    }

    /// <summary>Converts a binary size or an unsuffixed byte count to bytes.</summary>
    internal static long? ParseSize(string? input)
    {
        if (input is null || input.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase)) return null;
        string value = input.Trim().ToLowerInvariant();
        int power = value.EndsWith("gib", StringComparison.Ordinal) ? 3 : value.EndsWith("mib", StringComparison.Ordinal) ? 2
            : value.EndsWith("kib", StringComparison.Ordinal) ? 1 : 0;
        if (power > 0) value = value[..^3].TrimEnd();
        if (!decimal.TryParse(value, NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out decimal count)
            || count > long.MaxValue / (decimal)(1L << (10 * power)))
            throw new ArgumentException($"Invalid memory size '{input}'. Use bytes, KiB, MiB or GiB.");
        decimal bytes = count * (1L << (10 * power));
        if (bytes != decimal.Truncate(bytes)) throw new ArgumentException("Memory size must resolve to whole bytes.");
        return (long)bytes;
    }

    private static string? Bound(string? server, string? request, bool reserve = false)
    {
        long? a = ParseSize(server), b = ParseSize(request);
        long? result = a is null || b is null ? a ?? b : reserve ? Math.Max(a.Value, b.Value) : Math.Min(a.Value, b.Value);
        return result?.ToString(CultureInfo.InvariantCulture);
    }

    private static string? Choice(string? input, params string[] values)
    {
        string? value = input?.Trim().ToLowerInvariant();
        if (value is null or "auto") return null;
        return values.Contains(value) ? value : throw new ArgumentException($"Unknown memory option '{input}'.");
    }

    private static (string[] Devices, float[] Ratios) OrderStages(
        string[] devices, IReadOnlyList<float> ratios, string primary)
    {
        int first = Array.IndexOf(devices, primary);
        string[] order = (string[])devices.Clone();
        float[] weights = ratios.ToArray();
        if (first > 0)
        {
            Array.Copy(order, 0, order, 1, first);
            Array.Copy(weights, 0, weights, 1, first);
            order[0] = primary;
            weights[0] = ratios[first];
        }
        return (order, weights);
    }

    private static string? FixedChoice(string name, string? server, string? request, params string[] values)
    {
        string? configured = Choice(server, values), requested = Choice(request, values);
        if (configured is not null && requested is not null && configured != requested)
            throw new ArgumentException($"The server requires {name} to be '{configured}'.");
        return requested ?? configured;
    }

    private static string? Switch(string name, string? server, string? request)
    {
        string? a = Choice(server, "on", "off"), b = Choice(request, "on", "off");
        if (a == "off" && b == "on") throw new ArgumentException($"{name} is disabled on the server.");
        return b ?? a;
    }

    private static string Device(string key)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(key);
        string[] parts = key.Trim().ToLowerInvariant().Split(':');
        if (parts.Length != 2 || parts[0] is not ("cuda" or "vulkan")
            || !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int ordinal))
            throw new ArgumentException($"Invalid GPU '{key}'. Expected cuda:N or vulkan:N.");
        return $"{parts[0]}:{ordinal}";
    }

    private static string[]? Normalize(IReadOnlyList<string>? keys)
    {
        if (keys is null) return null;
        string[] result = keys.Select(Device).ToArray();
        if (result.Length == 0 || result.Distinct().Count() != result.Length)
            throw new ArgumentException("Provide a nonempty list of distinct GPUs.");
        return result;
    }
}
