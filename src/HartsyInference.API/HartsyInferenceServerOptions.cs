using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.API;

/// <summary>Configuration for the HartsyInference server. Bound from configuration in <see cref="HartsyInferenceServiceExtensions.AddHartsyInference"/>.</summary>
public sealed class HartsyInferenceServerOptions
{
    /// <summary>Bind the server section. Misspelled memory restrictions must fail before serving requests.</summary>
    internal void BindConfiguration(IConfigurationSection section)
    {
        section.Bind(this);
        if (section.GetSection(nameof(TextStreamingBudget)).GetChildren().Any())
            throw new InvalidOperationException("HartsyInference:TextStreamingBudget requires a single size such as 24GiB.");
        IConfigurationSection memory = section.GetSection(nameof(Memory));
        if (!memory.Exists()) return;
        if (memory.Value is not null || memory[nameof(MemoryPolicy.Devices)] is not null
            || memory[nameof(MemoryPolicy.SplitRatios)] is not null)
            throw new InvalidOperationException("Memory requires an object with devices and split ratios supplied as arrays.");
        // Keep the legacy server section permissive. Only the new policy has a strict schema.
        Memory = memory.Get<MemoryPolicy>(binder => binder.ErrorOnUnknownConfiguration = true);
    }

    /// <summary>Compute backend selector passed straight through to <c>InferenceEngine</c>/<c>BackendFactory</c> — same tokens as the CLI's <c>--backend</c> (<c>auto</c>/<c>cpu</c>/<c>cuda</c>/<c>vulkan</c>). <c>auto</c> picks CUDA when a device is present, else CPU.</summary>
    public string Backend { get; set; } = "auto";

    /// <summary>Deployment-wide memory restrictions inherited by requests on this server.</summary>
    public MemoryPolicy? Memory { get; set; }

    /// <summary>Server-only opt-in host working-memory budget for streamed CPU text models, including headroom.
    /// Set <c>HartsyInference:TextStreamingBudget</c> to a positive size such as <c>24GiB</c>. Omit to leave streaming disabled.</summary>
    public string? TextStreamingBudget { get; set; }

    /// <summary>Explicit PTX/SPIR-V kernel directory override, for hosts that deploy compiled kernels somewhere other than beside the engine assemblies. Applied to <c>BackendFactory.KernelDirOverride</c> at startup; leave null to use the default assembly-relative resolution.</summary>
    public string? KernelDirectory { get; set; }

    /// <summary>Optional single shared API key. When set, requests must present it via <c>Authorization: Bearer</c> or <c>x-api-key</c>. Sugar for the common single-tenant case — folded into <see cref="ApiKeys"/> as an entry named <c>"default"</c> at startup (see <c>AddHartsyInference</c>). Prefer <see cref="ApiKeys"/> directly when multiple callers need distinct identities/rate limits.</summary>
    public string? ApiKey { get; set; }

    /// <summary>Named API keys, each resolving to its own caller identity for usage metering, tracing, and per-key rate limiting. Bindable from configuration as <c>HartsyInference:ApiKeys:0:Key</c> etc. If both this and <see cref="ApiKey"/> are set, both are honored (the legacy key is folded in as one more entry). If neither is set, auth is disabled entirely and every route (except <c>/admin/*</c>-equivalent-sensitive ones like <c>/metrics</c>) is open.</summary>
    public List<ApiKeyOptions> ApiKeys { get; set; } = [];

    /// <summary>Requests-per-minute ceiling applied to a resolved caller identity that doesn't set its own <see cref="ApiKeyOptions.RateLimitPerMinute"/>, and to unauthenticated callers (partitioned by remote IP) when auth is disabled entirely.</summary>
    public int DefaultRateLimitPerMinute { get; set; } = 300;

    /// <summary>Maximum concurrent inference requests for the "fast" modalities (image/text/speech/transcribe/voice-convert/fx/vision/mesh — everything that completes in seconds).</summary>
    public int MaxConcurrency { get; set; } = 1;

    /// <summary>Maximum queued (waiting) "fast" requests before the server returns HTTP 429.</summary>
    public int MaxQueueDepth { get; set; } = 16;

    /// <summary>Maximum concurrent long-running requests (video generation, opening a world session — both can run for minutes). Separate from <see cref="MaxConcurrency"/> so one slow video job can't starve every fast request behind it in the same queue.</summary>
    public int MaxLongRunningConcurrency { get; set; } = 1;

    /// <summary>Maximum queued (waiting) long-running requests before the server returns HTTP 429.</summary>
    public int MaxLongRunningQueueDepth { get; set; } = 4;

    /// <summary>Maximum native-video JSON body size; defaults to 256 MiB to accommodate base64 guide/control clips.</summary>
    public long MaxVideoRequestBodyBytes { get; set; } = 256L * 1024 * 1024;

    /// <summary>Maximum JSON body size of the mesh file routes (<c>/v1/native/mesh/convert</c>, <c>/thumbnail</c>, <c>/operate</c>), which carry a base64 model file; defaults to 256 MiB because a textured result is tens of MB.</summary>
    public long MaxMeshFileRequestBodyBytes { get; set; } = 256L * 1024 * 1024;

    /// <summary>How long an interactive world session may sit with no action/stream activity before the server evicts it and releases its backend resources.</summary>
    public int WorldSessionIdleTimeoutMinutes { get; set; } = 10;

    /// <summary>How long a Duo conversation may sit with no call before the server closes it and frees what it holds on the devices.</summary>
    public int DuoSessionIdleTimeoutMinutes { get; set; } = 10;

    /// <summary>Most Duo conversations open at once. Each holds an Intent and a Realization history on the devices, so the default is one.</summary>
    public int MaxDuoSessions { get; set; } = DefaultMaxDuoSessions;

    /// <summary>The default of <see cref="MaxDuoSessions"/>.</summary>
    public const int DefaultMaxDuoSessions = 1;

    /// <summary>On <c>/v1/native/duo/ws</c>, closed turns (spoken or typed) that may wait for the conversation; more are dropped with a warning.</summary>
    public int DuoLiveMaxPendingTurns { get; set; } = Engine.Features.DuoConversation.DuoLiveOptions.DefaultMaxPendingTurns;

    /// <summary>On <c>/v1/native/duo/ws</c>, seconds of spoken turns that may wait for the conversation; more are dropped with a warning.</summary>
    public double DuoLiveMaxPendingSeconds { get; set; } = Engine.Features.DuoConversation.DuoLiveOptions.DefaultMaxPendingSeconds;

    /// <summary>On <c>/v1/native/duo/ws</c>, how far ahead of real time a client's microphone may run before its audio is dropped.</summary>
    public double DuoLiveMicMarginSeconds { get; set; } = Engine.Features.DuoConversation.DuoLiveOptions.DefaultMicMarginSeconds;

    /// <summary>On <c>/v1/native/duo/ws</c>, seconds a client has after the upgrade to send the open message.</summary>
    public double DuoLiveOpenTimeoutSeconds { get; set; } = 30;

    /// <summary>On <c>/v1/native/duo/ws</c>, dropped turns in a row (none accepted between them) after which the server ends the conversation
    /// (<c>input_flood</c>) and closes.</summary>
    public int DuoLiveDroppedTurnLimit { get; set; } = Engine.Features.DuoConversation.DuoLiveOptions.DefaultDroppedTurnLimit;

    /// <summary>How long a live vision session may go with no frame, prompt or connected stream before the server closes it and frees its
    /// device slot.</summary>
    public int RealtimeSessionIdleTimeoutMinutes { get; set; } = 10;

    /// <summary>On a streamed <c>/v1/chat/completions</c>, seconds the response waits for the engine's first chunk (a model load, a long
    /// prefill) before it
    /// commits to 200 with its first frame. Until then a refusal answers with the status the non-streamed route gives; after it, a
    /// failure is an error frame.
    /// Keep it under the read timeout of any proxy in front of the server. 0 commits at once. The count starts when the request leaves the
    /// inference queue, so time spent queued behind other jobs is not counted.</summary>
    public double ChatStreamCommitSeconds { get; set; } = 30;

    /// <summary><see cref="ChatStreamCommitSeconds"/> as a timer. A value the timer cannot hold, or not a number, never commits early.</summary>
    public TimeSpan ChatStreamCommitDelay
    {
        get
        {
            double seconds = ChatStreamCommitSeconds;
            if (double.IsNaN(seconds) || seconds > int.MaxValue / 1000d) return Timeout.InfiniteTimeSpan;
            return TimeSpan.FromSeconds(Math.Max(0, seconds));
        }
    }

    /// <summary>Model cache directory for HuggingFace downloads (null = default <c>~/.hartsyinference/models</c>).</summary>
    public string? ModelCacheDirectory { get; set; }

    /// <summary>Opens the always-on wake-word listener that voice satellites stream into. Off by default: it binds a second port and holds a detection thread, which a server used only for HTTP inference should not pay for.</summary>
    public bool WakeEnabled { get; set; }

    /// <summary>TCP port satellites connect to when <see cref="WakeEnabled"/>.</summary>
    public int WakePort { get; set; } = 10_800;

    /// <summary>Wake assets directory; defaults to <c>{models}/audio/wake</c>.</summary>
    public string? WakeModelRoot { get; set; }

    /// <summary>Whether a detection also transcribes the command that follows it.</summary>
    public bool WakeTranscribeOnDetection { get; set; } = true;

    /// <summary>Shared secret a satellite must present in its <c>hello</c> frame. Null or empty disables the check (the <see cref="WakeServiceOptions.AuthToken"/> default) — fine on a fully trusted LAN, not once this port is reachable from anywhere less trusted. Set before exposing <see cref="WakePort"/> beyond a trusted LAN.</summary>
    public string? WakeAuthToken { get; set; }

    /// <summary>Exposes this engine's ASR/TTS to Home Assistant over the Wyoming protocol. Off by default: it binds a third port and only matters to a Home Assistant install.</summary>
    public bool WyomingEnabled { get; set; }

    /// <summary>TCP port Home Assistant connects to for Wyoming.</summary>
    public int WyomingPort { get; set; } = 10_600;
}

/// <summary>One entry in <see cref="HartsyInferenceServerOptions.ApiKeys"/> — a secret plus the identity/limits it resolves to.</summary>
public sealed class ApiKeyOptions
{
    /// <summary>The secret value a caller presents via <c>Authorization: Bearer</c> or <c>x-api-key</c>.</summary>
    public string? Key { get; set; }

    /// <summary>Identity label for this key — used as the usage-metering key, the rate-limiter partition key, and the tracing tag on every request this key authenticates. Defaults to <c>"default"</c> when unset, matching the legacy single-<see cref="HartsyInferenceServerOptions.ApiKey"/> fold-in.</summary>
    public string Name { get; set; } = "default";

    /// <summary>Per-key requests-per-minute override. Null falls back to <see cref="HartsyInferenceServerOptions.DefaultRateLimitPerMinute"/>.</summary>
    public int? RateLimitPerMinute { get; set; }
}
