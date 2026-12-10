using System.ComponentModel;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine.Placement;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Infra;

/// <summary>The primary-device option every generation command shares; a command that runs on one device and has no multi-GPU placement derives from
/// this rather than from <see cref="PlacementCliSettings"/>, which adds the placement flags. Apply it with <c>new InferenceEngine(backend, gpu)</c>.</summary>
public class GpuCliSettings : CommandSettings
{
    [CommandOption("--gpu")]
    [Description("Primary CUDA device ordinal (default 0). Fastest-first ordering, not nvidia-smi order.")]
    public int? Gpu { get; init; }
}

/// <summary>Shared multi-GPU placement options mirroring the SwarmUI extension's settings; all numbers are CUDA ordinals (fastest-first — NOT nvidia-smi order).</summary>
public class PlacementCliSettings : GpuCliSettings
{
    [CommandOption("--te-gpu")]
    [Description("Run the text encoders (CLIP/T5/umT5/…) on this CUDA ordinal instead of the primary GPU.")]
    public int? TextEncoderGpu { get; init; }

    [CommandOption("--vae-gpu")]
    [Description("Run the VAE encode/decode on this CUDA ordinal instead of the primary GPU.")]
    public int? VaeGpu { get; init; }

    [CommandOption("--cfg-parallel-gpu")]
    [Description("Run CFG's negative branch on this CUDA ordinal concurrently with the positive branch (weights REPLICATED — a latency win when the denoiser fits on both cards; silently falls back to sequential otherwise — check the [[CfgParallel]] log line). Mutually exclusive with --dit-shard-gpu and --cp-gpu.")]
    public int? CfgParallelGpu { get; init; }

    [CommandOption("--dit-shard-gpu")]
    [Description("Split the denoiser's block loop across the primary GPU and this CUDA ordinal (weights POOLED — a VRAM win for DiTs that don't fit one card, not a latency win). Mutually exclusive with --cfg-parallel-gpu and --cp-gpu.")]
    public int? DitShardGpu { get; init; }

    [CommandOption("--cp-gpu")]
    [Description("Add this CUDA ordinal as an extra context-parallel rank: the denoiser's token sequence is SPLIT across ranks with weights REPLICATED on each (a latency win for large geometries; currently Wan video only — other families reject it at generation time). Repeat for more ranks; the primary GPU is always rank 0, so its own ordinal is dropped with a warning. Mutually exclusive with --cfg-parallel-gpu and --dit-shard-gpu.")]
    public int[]? ContextParallelGpus { get; init; }

    [CommandOption("--lm-shard-gpu")]
    [Description("Split large LMs' layers across the primary GPU and this CUDA ordinal (weights POOLED). Text models layer-split as with --device \"cuda:0+cuda:1\"; big audio LMs (YuE Stage-1) then default to UN-quantized checkpoint precision instead of Q4_K (override with numerics.audioLmQuant=q4k|q8|off). Implied by --dit-shard-gpu, which feeds the same shard list.")]
    public int? LmShardGpu { get; init; }

    [CommandOption("--parallel")]
    [Description("'auto' probes the GPU topology (SM balance, NVLink/P2P, model size when the checkpoint is on disk) and picks a placement per the measured verdicts in docs/PARALLELISM_GUIDE.md — the [[ParallelPlan]] log line states the choice and why. Ignored when any explicit placement flag is passed (explicit always wins).")]
    public string? Parallel { get; init; }

    [CommandOption("--set")]
    [Description("Override an engine setting for this run: --set numerics.sageAttn=0. Repeatable. Beats the machine's configuration. See 'hartsy settings list'.")]
    public string[]? Settings { get; init; }

    [CommandOption("--profile")]
    [Description("Apply a named settings profile before any --set. 'reference' disables every approximation and fast path for parity work; 'default' is a no-op.")]
    public string? Profile { get; init; }

    [CommandOption("--settings-file")]
    [Description("Read engine settings from this file for this run, instead of ~/.config/hartsyinference/settings.json, which every HartsyInference process on the machine shares. 'settings set' writes to it too.")]
    public string? SettingsFile { get; init; }
}

/// <summary>Builds the engine placement from CLI options with the same eager validation the extension does, so a bad ordinal fails at startup rather than mid-generation.</summary>
public static class PlacementCli
{
    /// <summary>Resolves (primary ordinal, EngineOptions) from placement settings; both null when no placement flag was passed.</summary>
    public static (int? Gpu, EngineOptions? Options) Build(PlacementCliSettings settings, string backendSelector,
        HartsyInference.Engine.Modality? modality = null, long modelBytes = 0)
    {
        int primary = settings.Gpu ?? 0;
        bool autoRequested = string.Equals(settings.Parallel, "auto", StringComparison.OrdinalIgnoreCase);
        if (settings.Parallel is not null && !autoRequested)
        {
            throw new ArgumentException($"--parallel only understands 'auto', got '{settings.Parallel}'.");
        }
        string? teSelector = SelectorFor(settings.TextEncoderGpu, primary);
        string? vaeSelector = SelectorFor(settings.VaeGpu, primary);
        string? cfgSelector = SelectorFor(settings.CfgParallelGpu, primary);
        string? ditShardSelector = SelectorFor(settings.DitShardGpu, primary);
        string? lmShardSelector = SelectorFor(settings.LmShardGpu, primary);
        if (ditShardSelector is not null && lmShardSelector is not null && ditShardSelector != lmShardSelector)
        {
            throw new ArgumentException(
                "--dit-shard-gpu and --lm-shard-gpu point at different ordinals — they share one shard device "
                + "list, so pass just --dit-shard-gpu (it implies the LM split) or make them match.");
        }
        string? shardSelector = ditShardSelector ?? lmShardSelector;
        IReadOnlyList<string> cpDevices = ContextParallelDevicesFor(settings.ContextParallelGpus, primary, backendSelector);

        bool anyExplicit = teSelector is not null || vaeSelector is not null || cfgSelector is not null
            || shardSelector is not null || cpDevices.Count > 0;
        if (autoRequested && anyExplicit)
        {
            Logs.Warning("--parallel auto ignored: explicit placement flags were passed and always win.");
        }
        if (!anyExplicit)
        {
            if (autoRequested && modality is HartsyInference.Engine.Modality m)
            {
                // The planner probes fastest-first and builds its own device list; --gpu is not consulted in
                // auto mode (pass explicit flags to pin devices). Suggest() logs the [ParallelPlan] decision.
                HartsyInference.Engine.Placement.ParallelPlan plan = HartsyInference.Engine.Placement.ParallelPlanner.Suggest(
                    new HartsyInference.Engine.Placement.ParallelPlanRequest
                    {
                        Modality = m,
                        ModelBytes = modelBytes,
                        Gpus = HartsyInference.Cuda.CudaTopology.Probe(),
                        Links = HartsyInference.Cuda.CudaTopology.ProbeLinks(),
                    });
                if (!plan.Placement.IsSingle)
                {
                    return (settings.Gpu, new EngineOptions { Placement = plan.Placement });
                }
            }
            return (settings.Gpu, null);
        }

        PlacementConfig placement = new PlacementConfig
        {
            TextEncoderDevice = teSelector,
            VaeDevice = vaeSelector,
            CfgParallelDevice = cfgSelector,
            ShardDevices = shardSelector is not null
                ? new[] { BackendFactory.WithOrdinal(backendSelector, primary), shardSelector } : Array.Empty<string>(),
            EnableDitSharding = ditShardSelector is not null,
            ContextParallelDevices = cpDevices,
        };
        // Fail fast, mirroring the extension: the engine ctor re-validates via PlacementPlanner.ValidatePlacement
        // (which also rejects --cfg-parallel-gpu + --dit-shard-gpu together with an explanatory message).
        foreach (string? selector in new[] { teSelector, vaeSelector, cfgSelector, shardSelector }.Concat(cpDevices))
        {
            if (selector is not null)
            {
                BackendFactory.Validate(selector);
            }
        }
        // Combination errors (--cp-gpu with --cfg-parallel-gpu / --dit-shard-gpu) fail here at startup too,
        // with the planner's explanatory message, instead of after the engine spins up.
        PlacementPlanner.ValidatePlacement(placement);
        return (primary, new EngineOptions { Placement = placement });
    }

    /// <summary>Best-effort model size for the auto planner: the file's length when <paramref name="model"/> is an on-disk path, else 0 (the safe "assume it fits" direction).</summary>
    public static long TryModelBytes(string? model)
    {
        try
        {
            if (!string.IsNullOrWhiteSpace(model) && File.Exists(model))
            {
                return LinkedFileLength.Of(model);
            }
        }
        catch (Exception ex)
        {
            Logs.Debug($"--parallel auto: model size probe failed ({ex.Message}); planning with unknown size.");
        }
        return 0;
    }

    private static string? SelectorFor(int? ordinal, int primary) =>
        ordinal.HasValue && ordinal.Value != primary ? BackendFactory.WithOrdinal("cuda", ordinal.Value) : null;

    /// <summary>Builds <see cref="PlacementConfig.ContextParallelDevices"/> from repeated <c>--cp-gpu</c> values, dropping the primary's own ordinal (or a duplicate) with a warning rather than an error.</summary>
    private static IReadOnlyList<string> ContextParallelDevicesFor(int[]? ordinals, int primary, string backendSelector)
    {
        if (ordinals is not { Length: > 0 })
        {
            return Array.Empty<string>();
        }
        List<string> devices = new(ordinals.Length + 1);
        foreach (int ordinal in ordinals)
        {
            string? selector = SelectorFor(ordinal, primary);
            if (selector is null)
            {
                Logs.Warning($"--cp-gpu {ordinal} is the primary GPU, which is always context-parallel rank 0 — entry dropped.");
                continue;
            }
            if (devices.Contains(selector))
            {
                Logs.Warning($"--cp-gpu {ordinal} was passed more than once — duplicate dropped.");
                continue;
            }
            devices.Add(selector);
        }
        if (devices.Count == 0)
        {
            Logs.Warning("--cp-gpu named no GPU besides the primary — context parallelism disabled.");
            return Array.Empty<string>();
        }
        devices.Insert(0, BackendFactory.WithOrdinal(backendSelector, primary));
        return devices;
    }
}
