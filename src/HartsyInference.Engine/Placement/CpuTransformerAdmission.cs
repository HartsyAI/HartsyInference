using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Placement;

/// <summary>CPU transformer weights, fixed cache and prompt work share physical memory.
/// Only owned allocations require Windows commit. The retained GGUF mapping does not.</summary>
internal static class CpuTransformerAdmission
{
    internal static bool Supports(string architecture, string path, TextRequest? request) =>
        CpuTransformerProfile.Handles(architecture) && (request is null || TextService.LastImage(request) is null)
        && TextService.FindMmproj(path) is null;

    /// <summary>Check forced settings even on legacy routes that retain the previous host guard.</summary>
    internal static void Validate(MemoryPolicy policy, TextPlacementMode mode, bool profiled)
    {
        if (!policy.AllowsCpuCompute)
            throw new ArgumentException("CPU execution is disabled.");
        if (mode != TextPlacementMode.Auto || policy.SplitMode is not null || policy.SplitRatios is not null)
            throw new NotSupportedException("A CPU GGUF cannot execute forced GPU, split or expert-offload placement.");
        if (!profiled && (policy.RamLimitBytes.HasValue || policy.RamReserveBytes.HasValue))
            throw new NotSupportedException("This CPU GGUF loader cannot verify a RAM budget for this architecture or sidecar.");
    }

    internal static TextPlacement Plan(CpuTransformerProfile weights, TransformerContext context, MemoryPolicy policy,
        long? host, long? commit, int? prompt, int? reply, string? fallback, long retentionCopyBytes = 0)
    {
        long run = checked(context.KvPerRow * context.PlannedRows + Math.Max(context.PlannedPrefill, retentionCopyBytes));
        long execution = checked(weights.Execution + run);
        string phase = weights.Conversion > execution ? "conversion"
            : retentionCopyBytes > context.PlannedPrefill ? "prefix retention" : "prefill";
        long owned = checked(Math.Max(weights.Conversion, execution) + (policy.RamReserveBytes ?? (512L << 20)));
        long needed = checked(owned + weights.Mapped);
        long? room = host is long available ? Math.Min(available, policy.RamLimitBytes ?? long.MaxValue) : null;
        string? refusal = Check(phase, needed, owned, host, commit);
        if (policy.RamLimitBytes is long cap && needed > cap)
        {
            string limit = $"CPU {phase} needs {Size(needed)} of host RAM. The RAM limit is {Size(cap)}. Raise it by {Size(needed - cap)}.";
            refusal = refusal is null ? limit : $"{limit} {refusal}";
        }
        string reason = refusal ?? $"CPU {phase} fits with F32 weights. {Size(needed)} of {Size(room!.Value)} available.";
        if (fallback is not null && refusal is null) reason = $"Using slower CPU execution. {reason} GPU placement failed. {fallback}";
        return new TextPlacement(TextPlacementMode.Cpu, refusal is null, ["cpu"], 0, needed, room ?? 0, reason)
        {
            CpuTransformer = weights, Transformer = context, AutoFallbackReason = fallback,
            ContextTokens = context.PlannedRows, AssumedContext = !prompt.HasValue, PromptTokens = prompt, MaxNewTokens = reply,
            HostRequiredBytes = needed, HostAvailableBytes = room, HostPeakPhase = phase, TelemetryMissing = host is null,
            CommitBytes = owned, CommitAvailableBytes = commit,
        };
    }

    /// <summary>The old cache and all mapped or converted weights already reduce free RAM. Charge them once against the cap.</summary>
    internal static TextPlacement Forecast(TextPlacement loaded, TextRequest request, int prompt, int configured,
        long? host, long? commit, long retained, bool assumed, int headroom = 0, long maxBytes = long.MaxValue)
    {
        TransformerContext context = loaded.Transformer!.Value;
        CpuTransformerProfile weights = loaded.CpuTransformer!.Value;
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        int rows = assumed ? context.PlannedRows : TransformerContext.Capacity(request, prompt, context.Limit, configured);
        long scratch = assumed ? context.PlannedPrefill : checked(context.PrefillPerToken * Math.Max(1, prompt));
        long retention = context.RetentionCopyBytes(request, rows, prompt, headroom, maxBytes, retained);
        string phase = retention > scratch ? "prefix retention" : "prefill";
        long incremental = checked(rows * context.KvPerRow + Math.Max(scratch, retention));
        long needed = checked(incremental + (policy.RamReserveBytes ?? (512L << 20)));
        long resident = checked(weights.Execution + weights.Mapped + retained);
        long total = checked(resident + needed);
        string? refusal = policy.RamLimitBytes is long cap && total > cap
            ? $"CPU {phase} needs {Size(total)} including resident weights and retained KV. Raise the RAM limit by {Size(total - cap)}."
            : Check(phase, needed, incremental, host, commit);
        return loaded with
        {
            Feasible = refusal is null, Reason = refusal ?? $"Already loaded on CPU. The {phase} phase and {rows:N0} KV rows fit.",
            RequiredBytes = needed, AvailableBytes = host ?? 0, HostRequiredBytes = needed, HostAvailableBytes = host,
            CommitBytes = incremental, CommitAvailableBytes = commit, HostPeakPhase = phase, TelemetryMissing = host is null,
            ContextTokens = rows, AssumedContext = assumed, PromptTokens = assumed ? null : prompt,
            MaxNewTokens = assumed ? null : request.ForcedTokenIds?.Count ?? request.MaxTokens,
        };
    }

    private static string? Check(string phase, long needed, long owned, long? host, long? commit)
    {
        if (host is not long room) return "Free host RAM is unknown. Cannot verify CPU admission.";
        if (needed > room) return $"CPU {phase} needs {Size(needed)} of host RAM. {Size(room)} available. Free {Size(needed - room)}.";
        if (commit is long available && owned > available)
            return $"CPU {phase} needs {Size(owned)} of commit. {Size(available)} available. Free {Size(owned - available)}.";
        return null;
    }

    private static string Size(long bytes) => bytes >= 1L << 30 ? $"{bytes / (double)(1L << 30):N2} GiB"
        : bytes >= 1L << 20 ? $"{bytes / 1048576.0:N2} MiB" : $"{bytes:N0} B";
}
