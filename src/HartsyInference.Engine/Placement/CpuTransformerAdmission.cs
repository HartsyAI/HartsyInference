using System.Runtime.CompilerServices;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Placement;

/// <summary>CPU transformer weights, fixed cache and prompt work share physical memory.
/// Only owned allocations require Windows commit. The retained GGUF mapping does not.</summary>
internal static class CpuTransformerAdmission
{
    internal static bool Supports(string architecture, string path, TextRequest? request)
    {
        if (!CpuTransformerProfile.Handles(architecture)) return false;
        bool image = request is not null && TextService.LastImage(request) is not null;
        string? sidecar = TextService.FindMmproj(path);
        return architecture == "muse-glimmer" ? !image || sidecar is not null : !image && sidecar is null;
    }

    internal readonly record struct VisionDemand(int PromptTokens, int CacheRows, long Workspace);

    internal static VisionDemand MeasureVision(MuseGlimmerVisionEncoder encoder, ImageData image,
        TextRequest request, ILlmTokenizer tokenizer, IChatTemplate template, long limit)
    {
        (int tokens, long workspace) = encoder.CpuImageWorkspace(image.Width, image.Height);
        (int[] pre, int[] post) = MultimodalGenerator.BuildMusePrompt(template, tokenizer, TextService.VisionQuestion(request),
            directAnswer: request.EnableThinking == false);
        int prompt = checked(pre.Length + tokens + post.Length);
        // Image generation uses its own fresh cache and never uses prefix-retention hints.
        int rows = TransformerContext.Capacity(request with { ForcedTokenIds = null, PrefixCacheCapacityHint = null },
            prompt, limit, EngineKnobs.TextContextTokens.Value);
        return new VisionDemand(prompt, rows, workspace);
    }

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
        long? host, long? commit, int? prompt, int? reply, string? fallback, long retentionCopyBytes = 0, TextRequest? request = null,
        VisionDemand? vision = null)
    {
        if (weights.Looped)
        {
            // LoopedStackModel keeps its original embeds until ForwardLooped returns. During the
            // second visit, the first result is also live. Store this cost for later warm requests.
            long carry = (long)weights.HiddenSize * sizeof(float);
            context = context with
            {
                PrefillPerToken = checked(context.PrefillPerToken + carry),
                PlannedPrefill = checked(context.PlannedPrefill + carry * Math.Max(1, prompt ?? context.PlannedRows)),
            };
        }
        (long work, string phase) = ExecutionPeak(weights, context, request ?? new TextRequest
        {
            Messages = [], MaxTokens = reply ?? TextRequest.DefaultMaxTokens,
        }, context.PlannedPrefill, retentionCopyBytes, prompt, vision);
        long run = checked(context.KvPerRow * context.PlannedRows + work);
        long execution = checked(weights.Execution + run);
        if (weights.Conversion > execution) phase = "conversion";
        long owned = checked(Math.Max(weights.Conversion, execution) + (policy.RamReserveBytes ?? (512L << 20)));
        long needed = checked(owned + weights.Mapped + weights.SidecarMapped);
        long? room = host is long available ? Math.Min(available, policy.RamLimitBytes ?? long.MaxValue) : null;
        string? refusal = Check(phase, needed, owned, host, commit, policy.RamLimitBytes);
        long avoided = 0;
        if (refusal is not null && host.HasValue && weights.ProjectionCopyBytes > 0)
        {
            // Both conversion and execution hold the same optional copies. Dropping them leaves
            // the peak phase unchanged. All source weights, KV rows and scratch still count.
            avoided = weights.ProjectionCopyBytes;
            weights = weights with
            {
                Conversion = checked(weights.Conversion - avoided),
                Execution = checked(weights.Execution - avoided),
                ProjectionCopyBytes = 0,
            };
            owned = checked(owned - avoided);
            needed = checked(needed - avoided);
            refusal = Check(phase, needed, owned, host, commit, policy.RamLimitBytes);
        }
        string reason = refusal ?? $"The CPU {phase} phase fits with {(weights.MappedQ4K ? "mapped Q4_K weights" : "F32 weights")}. {Size(needed)} of {Size(room!.Value)} available.";
        if (avoided > 0)
            reason += refusal is null ? ProjectionWarning(avoided) : $" This already excludes {Size(avoided)} of optional projection copies.";
        if (fallback is not null)
            reason = refusal is null ? $"Using slower CPU execution. {reason} GPU placement failed. {fallback}"
                : $"{refusal} GPU placement failed. {fallback}";
        return new TextPlacement(TextPlacementMode.Cpu, refusal is null, ["cpu"], 0, needed, room ?? 0, reason)
        {
            CpuTransformer = weights, Transformer = context, AutoFallbackReason = fallback,
            ProjectionCopyBytesAvoided = avoided,
            ContextTokens = context.PlannedRows, AssumedContext = !prompt.HasValue, PromptTokens = prompt, MaxNewTokens = reply,
            HostRequiredBytes = needed, HostAvailableBytes = room, HostPeakPhase = phase, TelemetryMissing = host is null,
            CommitBytes = owned, CommitAvailableBytes = commit,
        };
    }

    private static string ProjectionWarning(long avoided) =>
        $" Separate F32 projections save {Size(avoided)} of host RAM and may run slower.";

    /// <summary>The old cache and all mapped or converted weights already reduce free RAM. Charge them once against the cap.</summary>
    internal static TextPlacement Forecast(TextPlacement loaded, TextRequest request, int prompt, int configured,
        long? host, long? commit, long retained, bool assumed, int headroom = 0, long maxBytes = long.MaxValue,
        VisionDemand? vision = null)
    {
        TransformerContext context = loaded.Transformer!.Value;
        CpuTransformerProfile weights = loaded.CpuTransformer!.Value;
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        int rows = vision?.CacheRows ?? (assumed ? context.PlannedRows : TransformerContext.Capacity(request, prompt, context.Limit, configured));
        long scratch = assumed ? context.PlannedPrefill : checked(context.PrefillPerToken * Math.Max(1, prompt));
        long retention = vision is null ? context.RetentionCopyBytes(request, rows, prompt, headroom, maxBytes, retained) : 0;
        (long work, string phase) = ExecutionPeak(weights, context, request, scratch, retention, assumed ? null : prompt, vision);
        long incremental = checked(rows * context.KvPerRow + work);
        // A request may be the first image on a warm text slot. Its mapped sidecar pages can still be cold.
        long sidecar = vision is not null ? weights.SidecarMapped : 0;
        long needed = checked(incremental + sidecar + (policy.RamReserveBytes ?? (512L << 20)));
        long resident = checked(weights.Execution + weights.Mapped + weights.SidecarMapped - sidecar + retained);
        string? refusal = Check(phase, needed, incremental, host, commit, policy.RamLimitBytes, resident);
        return loaded with
        {
            Feasible = refusal is null,
            Reason = refusal ?? $"Already loaded on CPU. The {phase} phase and {rows:N0} KV rows fit."
                + (loaded.SkipProjectionFusion ? ProjectionWarning(loaded.ProjectionCopyBytesAvoided) : string.Empty),
            RequiredBytes = needed, AvailableBytes = host ?? 0, HostRequiredBytes = needed, HostAvailableBytes = host,
            CommitBytes = incremental, CommitAvailableBytes = commit, HostPeakPhase = phase, TelemetryMissing = host is null,
            ContextTokens = rows, AssumedContext = assumed, PromptTokens = assumed ? null : prompt,
            MaxNewTokens = assumed ? null : request.ForcedTokenIds?.Count ?? request.MaxTokens,
        };
    }

    /// <summary>Prefill releases its layer scratch before projecting the last hidden row. Sampler arrays
    /// persist into subsequent decode steps. Teacher forcing reads raw logits without sampling.</summary>
    private static (long Bytes, string Phase) ExecutionPeak(CpuTransformerProfile weights, TransformerContext context,
        TextRequest request, long prefill, long retention, int? prompt, VisionDemand? vision)
    {
        request = TextSamplingDefaults.WithDefaultThinking(request, weights.Architecture);
        bool forced = request.ForcedTokenIds is not null;
        int count = request.ForcedTokenIds?.Count ?? request.MaxTokens;
        long output = (long)count * sizeof(int);
        if (forced || request.ReturnTokenScores)
            output += ((long)count + (forced ? 0 : 1)) * Unsafe.SizeOf<TokenScore>();
        SamplingOptions options = vision is null ? TextService.BuildSampling(request, weights.Architecture) : TextService.VisionSampling(request);
        long sampler = forced ? 0 : SamplerChain.NumericWorkspaceBytes(options, weights.VocabSize);
        bool speculative = vision is null && !weights.Looped && !forced && !request.ReturnTokenScores && options.Greedy
            && (request.SpeculativeDecode ?? EngineKnobs.SpecDecode.Value);
        int rows = speculative ? TextGenerationPipeline.MaximumVerificationRows(count) : 1;
        long vocab = (long)weights.VocabSize * sizeof(float);
        // Sampled scores keep their raw logit row from the first projection through decode.
        if (!forced && request.ReturnTokenScores) sampler = checked(sampler + vocab);
        long logits = checked(((long)weights.HiddenSize * sizeof(float) + vocab) * rows + sampler);
        (long bytes, string phase) = (prefill, "prefill");
        long routed = weights.RoutedPeakBytes(Math.Max(1, prompt ?? context.PlannedRows));
        if (routed > bytes) (bytes, phase) = (routed, "MoE prefill");
        if (logits > bytes) (bytes, phase) = (logits, "logits and sampling");
        long decode = checked(sampler + Math.Max(context.PrefillPerToken * rows, weights.RoutedPeakBytes(rows)));
        if (count > 0 && decode > bytes) (bytes, phase) = (decode, "decode");
        long scores = forced || request.ReturnTokenScores ? (long)count * Unsafe.SizeOf<TokenLogProb>() : 0;
        if (scores > bytes) (bytes, phase) = (scores, "score conversion");
        if (request.PrefixCacheKey is { Length: > 0 })
            retention = checked(retention + ((long)(prompt ?? context.PlannedRows) + count) * sizeof(int));
        if (retention > 0 && checked(retention + sampler) > bytes)
            (bytes, phase) = (retention + sampler, "prefix retention");
        if (vision is { } image)
        {
            // The preprocessed pixels and projected image remain referenced while text is generated.
            bytes = checked(bytes + image.Workspace);
            phase = "vision and text";
        }
        return (checked(bytes + output + weights.PackedWorkspace), phase);
    }

    /// <summary>The policy limits the total footprint. Live readings already exclude resident allocations.
    /// Report every shortfall so raising a cap alone never implies the machine has enough memory.</summary>
    private static string? Check(string phase, long needed, long owned, long? host, long? commit, long? limit, long resident = 0)
    {
        long total = checked(needed + resident);
        if (host >= needed && (limit is null || total <= limit) && (commit is null || owned <= commit)) return null;

        string amount = resident == 0 ? "of host RAM" : "of additional host RAM";
        string reason = $"The CPU {phase} phase needs {Size(needed)} {amount}.";
        if (limit is long cap && total > cap)
        {
            if (resident != 0) reason += $" Including resident weights and retained KV, the total is {Size(total)}.";
            reason += $" The RAM limit is {Size(cap)}. Raise it by {Size(total - cap)}.";
        }
        if (host is not long room) reason += " Free host RAM is unknown. Cannot verify CPU admission.";
        else if (needed > room) reason += $" {Size(room)} available. Free {Size(needed - room)} of RAM.";
        if (commit is long available && owned > available)
            reason += $" This phase needs {Size(owned)} of commit. {Size(available)} available. Free {Size(owned - available)} of commit.";
        return reason;
    }

    private static string Size(long bytes) => bytes >= 1L << 30 ? $"{bytes / (double)(1L << 30):N2} GiB"
        : bytes >= 1L << 20 ? $"{bytes / 1048576.0:N2} MiB" : $"{bytes:N0} B";
}
