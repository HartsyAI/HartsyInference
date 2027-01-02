using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Requests;

/// <summary>Native chat/completion request. Carries the conversation, sampling knobs, tool definitions, and the decode hints the local backend honors. Per-request knobs (temperature/topP/seed/maxTokens) live here; nullable knobs fall back to the model/engine default when unset.</summary>
public sealed record TextRequest
{
    /// <summary>Only deployment and previews without a text request omit generation work.
    /// An empty message list can still carry a system prompt and the default reply budget.</summary>
    internal bool IsLoadOnly { get; init; }

    /// <summary>Engine-only placement evidence. Never carries the prompt or a checkpoint handle.</summary>
    internal IReadOnlyList<Placement.TextPlacementCandidate> AutoCandidates { get; init; } = [];

    /// <summary>Reason an automatically selected backend was rejected. Only the engine supplies this.</summary>
    internal string? AutoFallbackReason { get; init; }

    /// <summary>Why the CPU alternative failed during this request's Auto selection.</summary>
    internal string? CpuRejection { get; init; }

    /// <summary>Request restrictions within the engine memory policy.</summary>
    public Planning.Memory.MemoryPolicy? Memory { get; init; }

    /// <summary>The conversation so far, oldest first.</summary>
    public required IReadOnlyList<TextMessage> Messages { get; init; }

    /// <summary>Pre-tokenized prompt ids, fed to the model as given: no chat template, no tokenizer and no output parser. Wins over
    /// <see cref="Messages"/>, which is then not read. Null (the default) renders <see cref="Messages"/> as usual.</summary>
    public IReadOnlyList<int>? RawTokenIds { get; init; }

    /// <summary>Teacher forcing, for numerics checks: the completion is exactly these token ids, whatever the model would pick, and
    /// <see cref="TextResult.TokenScores"/> reports each one's log-probability. Decodes eagerly on the single-request route; refused on
    /// the tensor-parallel, state-space and vision routes. Null samples normally.</summary>
    public IReadOnlyList<int>? ForcedTokenIds { get; init; }

    /// <summary>Report each completion token's log-probability and the top token's in <see cref="TextResult.TokenScores"/>. Decodes
    /// eagerly on the single-request route, so a scored run measures the plain prefill and decode kernels.</summary>
    public bool ReturnTokenScores { get; init; }

    /// <summary>System prompt applied ahead of <see cref="Messages"/>; null/empty for none.</summary>
    public string? SystemPrompt { get; init; }

    /// <summary>Sampling temperature; &lt;= 0 selects greedy decoding. Null takes the model's recommended value for the request's thinking mode
    /// (<see cref="Services.TextSamplingDefaults"/>), else 0.7.</summary>
    public double? Temperature { get; init; }

    /// <summary>Nucleus (top-P) cutoff. Null takes the model's recommended value for the request's thinking mode, else 0.95.</summary>
    public double? TopP { get; init; }

    /// <summary>Top-K cutoff; null uses the model's recommended value, else the filter is off.</summary>
    public int? TopK { get; init; }

    /// <summary>Min-P cutoff; null uses the model's recommended value, else the filter is off.</summary>
    public double? MinP { get; init; }

    /// <summary>Repetition penalty; null uses the model's recommended value, else no penalty.</summary>
    public double? RepetitionPenalty { get; init; }

    /// <summary>llama.cpp's presence penalty: subtracted once from the logit of every token already generated within
    /// <see cref="PenaltyLastN"/>. Null or 0 is off. Must be finite.</summary>
    public double? PresencePenalty { get; init; }

    /// <summary>llama.cpp's frequency penalty: subtracted from a token's logit once for each time it was generated within
    /// <see cref="PenaltyLastN"/>. Null or 0 is off. Must be finite.</summary>
    public double? FrequencyPenalty { get; init; }

    /// <summary>How many of the most recent generated tokens the repetition, presence and frequency penalties look at. Null or negative
    /// takes every generated token; 0 turns all three off.</summary>
    public int? PenaltyLastN { get; init; }

    /// <summary>Stop strings: generation ends when any of them appears in the answer, and the answer is cut before it. Reasoning and
    /// tool-call text are not searched. Empty strings are ignored.</summary>
    public IReadOnlyList<string>? StopSequences { get; init; }

    /// <summary>Maximum tokens to generate. A request that never set it reads <see cref="DefaultMaxTokens"/>; a model whose replies are long by nature
    /// (an image-to-SVG page) fills in its own limit then, see <see cref="HasMaxTokens"/>.</summary>
    public int MaxTokens { get => _maxTokens ?? DefaultMaxTokens; init => _maxTokens = value; }

    /// <summary>The limit a request that sets no <see cref="MaxTokens"/> gets.</summary>
    public const int DefaultMaxTokens = 4096;

    /// <summary>True when the caller set <see cref="MaxTokens"/>, so an engine default for the model must not override it.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    internal bool HasMaxTokens => _maxTokens is not null;

    private int? _maxTokens;

    /// <summary>Sampling seed; negative means a random seed per request.</summary>
    public long Seed { get; init; } = -1;

    /// <summary>Force greedy decoding regardless of temperature.</summary>
    public bool Greedy { get; init; }

    /// <summary>Sets the model's chat-template <c>enable_thinking</c> variable (Qwen3-family reasoning-block toggle); null leaves it undefined so the template falls back to its own default. Ignored by templates without a thinking slot.</summary>
    public bool? EnableThinking { get; init; }

    /// <summary>The tenant this request runs under, for per-tenant state such as the prefix cache. Null takes the current caller's identity (<see cref="TenantContext"/>),
    /// else <see cref="TenantContext.Local"/>. The API never sets this from client input.</summary>
    public string? TenantId { get; init; }

    /// <summary>Reasoning effort in [1, 100] for a template that takes one (DeepSeek-V4.1 thinking mode); null uses the template's default (75). Templates without an effort slot ignore it.</summary>
    public int? ReasoningEffort { get; init; }

    /// <summary>Inkling 2's native effort in [0, 0.99]. Takes precedence over <see cref="ReasoningEffort"/>. Thinking-off selects zero.</summary>
    public double? InklingReasoningEffort { get; init; }

    /// <summary>Passes of the recurrent block for a looped (latent-recurrent) model such as NVIDIA Nemotron Dory: 1 for the lowest latency, up to the
    /// loaded model's maximum (4 by default) for the highest accuracy, all from the same weights. Null takes the checkpoint's default; models without a
    /// recurrent block ignore it. A conversation's cached prefix is reused only by requests with the same loop count.</summary>
    public int? Loops { get; init; }

    /// <summary>The caller's own user identifier (OpenAI's <c>user</c>), carried on the request; the engine does not use it yet. It does not choose the tenant: the tenant comes from the API key, so a client cannot claim another tenant's cache.</summary>
    public string? User { get; init; }

    /// <summary>Queue priority when the server is busy: a higher priority is admitted first, and equal priorities keep arrival order. Null is <see cref="RequestPriority.Normal"/>.</summary>
    public RequestPriority? Priority { get; init; }

    /// <summary>Target device key (e.g. "cpu", "cuda:0"); null uses the backend's primary device.</summary>
    /// <remarks>The slot builds its own backend for this key and gates only that ordinal, so an engine built on one card
    /// can serve its LLM on another. On such an engine every generate and stream request must set this, or the model
    /// loads on the engine's own card. <see cref="Services.ITextService.CountTokens"/> takes no device and loads
    /// nothing.</remarks>
    public string? Device { get; init; }

    /// <summary>Tool definitions offered to the model; null/empty disables tool calling.</summary>
    public IReadOnlyList<ToolDefinition>? Tools { get; init; }

    /// <summary>Force the model to call this tool by name; null lets it choose. Must name one of <see cref="Tools"/> (refused before any model work otherwise). The engine states the choice in the system prompt and restricts the call parser to that one tool; grammar forcing is not done, so a model that ignores the instruction can still answer in prose.</summary>
    public string? ForceToolId { get; init; }

    /// <summary>Enable graph-mode decode when supported; null uses the engine default.</summary>
    public bool? GraphDecode { get; init; }

    /// <summary>Enable speculative decode when supported; null uses the engine default.</summary>
    public bool? SpeculativeDecode { get; init; }

    /// <summary>Low-VRAM on-the-fly quant to load weights at (e.g. "q8_0"); null loads at full precision.</summary>
    public string? LowVramQuant { get; init; }

    /// <summary>For a checkpoint folder: a GGUF block type (<c>q8_0</c>, <c>q6_k</c>, <c>q5_k</c>, <c>q4_k</c>, <c>q4_0</c>) its plain
    /// float projections are re-quantized to on load, cached on disk after the first time, so a model too large in BF16 fits a smaller
    /// card. Null or <c>native</c> keeps them as stored. Quantized checkpoints (NF4, FP8, GPTQ) load packed either way. Takes effect at
    /// load, like <see cref="LowVramQuant"/>; served by MOSS-VL today.</summary>
    public string? WeightPrecision { get; init; }

    /// <summary>Where the model is placed when this request loads it: <c>auto</c>, <c>gpu</c>, <c>split</c> or <c>offload</c>.
    /// Null uses the <c>vram.textPlacement</c> setting, which defaults to <c>auto</c>. Applies to a GGUF loaded on a single CUDA
    /// device key; an explicit multi-device key (<c>cuda:0+cuda:1</c>) is a split already. Takes effect at load, like
    /// <see cref="LowVramQuant"/>.</summary>
    public string? Placement { get; init; }

    /// <summary>Free the model's device memory after this request completes; null uses the engine default.</summary>
    public bool? AlwaysFreeMemory { get; init; }

    /// <summary>Per-request VRAM lever overrides; null follows the backend's policy.</summary>
    public VramOverrides? Vram { get; init; }

    /// <summary>Per-request engine settings (profile + individual overrides); null keeps the machine's configuration.</summary>
    public RequestSettings? Settings { get; init; }

    /// <summary>Opt-in prefix-KV reuse key: calls sharing the same non-null key on the same device/model slot reuse
    /// the longest common token-id prefix of their rendered prompts instead of each prefilling from scratch — e.g.
    /// one phone call's conversation across turns. Null (the default) is the original per-call behavior: every
    /// request prefills its whole prompt and the KV cache is discarded when the call returns. A second concurrent
    /// request on a busy key (already mid-generation) runs uncached rather than waiting or corrupting it. See
    /// <see cref="HartsyInference.LLM.Generation.RetainedSequenceStore"/>.</summary>
    public string? PrefixCacheKey { get; init; }

    /// <summary>Sizes a brand-new retained sequence's first KV allocation (tokens) the first time
    /// <see cref="PrefixCacheKey"/> is used; null sizes it to this request's own prompt + <see cref="MaxTokens"/>.
    /// Rarely worth setting: what a request retains is shrunk to its length plus <c>vram.prefixCacheHeadroomTokens</c>
    /// when it ends, and a later request that needs more room grows it by copying the reusable prefix on device, so
    /// the hint no longer has to cover the conversation's growth.</summary>
    public int? PrefixCacheCapacityHint { get; init; }

    /// <summary>Overrides the device backend's <c>CacheWeightCasts</c> (cache a dequantized copy of quantized
    /// weights vs. a transient per-GEMM dequant). Null lets profiled CUDA loaders keep copies when they fit
    /// and otherwise leaves the backend default. Takes effect when
    /// the slot's backend is first created for this device, like <see cref="LowVramQuant"/> — a later request on
    /// an already-loaded slot does not change it without a reload. Measured on Qwen3-4B-Q4_K_M/4090: on costs
    /// ~7.3 GB resident once warm; off costs a ~50 ms fixed dequant tax per prefill call (prompt-length
    /// independent — decode's quantized GEMV path is unaffected either way) but nothing else resident.</summary>
    public bool? CacheWeightCasts { get; init; }

    /// <summary>Overrides whether a single-device load's initial weight upload includes the load-time-fused
    /// Q/K/V and gate/up projections' ORIGINAL split tensors, on top of their fused replacements — see
    /// <see cref="HartsyInference.LLM.Transformer.GenericTransformer.EnumerateWeights"/>'s <c>includeRedundantSplits</c>.
    /// Null includes them initially. Auto may release redundant GPU originals if a later prompt cannot fit.
    /// False excludes the optional copies of fully fused projections. When only Q and K can fuse, the model still
    /// needs the original Q and K matrices for multi-token prefill. Those matrices are included in both modes
    /// and on their owning split stage. An explicit choice takes effect at load time, like
    /// <see cref="CacheWeightCasts"/> — a later request on an already-loaded slot does not change it without a
    /// reload. Only the fully redundant resident originals count toward a warm release. The sharded and
    /// tensor-parallel load paths already exclude those copies by default.</summary>
    public bool? PreloadRedundantWeightSplits { get; init; }

    /// <summary>Frames sampled per second from an attached <see cref="TextMessage.Video"/>; null keeps the model's own setting
    /// (MOSS-VL: 1.0).</summary>
    public double? VideoFps { get; init; }

    /// <summary>The most frames sampled from an attached <see cref="TextMessage.Video"/>; null keeps the model's own setting
    /// (MOSS-VL: 256).</summary>
    public int? VideoMaxFrames { get; init; }
}
