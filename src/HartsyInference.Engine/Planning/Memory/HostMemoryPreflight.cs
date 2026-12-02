using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The host-memory check a generation runs before any of its weights load: refuse when the copies it would hold cannot fit
/// the machine, warn when it will page.</summary>
internal static class HostMemoryPreflight
{
    /// <summary>Checks <paramref name="spec"/> against <paramref name="machine"/>; throws when it cannot fit, logs a warning when it is tight.</summary>
    /// <exception cref="HartsyInferenceException">The run's firm host copies exceed the machine's RAM less the reserve.</exception>
    public static void Check(ModelSpec spec, IBackend backend, long deviceBytes, HostMemoryReading machine) =>
        Check(spec, backend.StreamingCache is not null, deviceBytes, backend.SupportsResidentQuant,
            machine.TotalBytes, machine.AvailableBytes, machine.AvailableCommitBytes);

    /// <summary><see cref="Check(ModelSpec, IBackend, long, HostMemoryReading)"/> with the machine's figures given, so a test can judge any machine. Returns
    /// the fit, or null when the model's headers could not be read (the check is then skipped, never the generation).</summary>
    internal static HostMemoryFit? Check(ModelSpec spec, bool backendStreams, long deviceBytes, Func<Core.Tensors.DType, bool> residentQuant,
        long? totalBytes, long? availableBytes, long? availableCommitBytes)
    {
        CheckpointMemoryProfile profile;
        try
        {
            profile = CheckpointMemoryProfile.For(ShardSetSpec(spec));
        }
        catch (Exception unreadable) when (unreadable is not OperationCanceledException)
        {
            Logs.Debug($"[HostMemory] {spec.Requested}: no host-memory check, the headers could not be read: {unreadable.Message}");
            return null;
        }
        HostMemoryFit fit = Assess(profile, backendStreams, deviceBytes, residentQuant, totalBytes, availableBytes, availableCommitBytes);
        switch (fit.Verdict)
        {
            case HostMemoryVerdict.Infeasible:
                throw new HartsyInferenceException($"{spec.Requested}: {fit.Reason}");
            case HostMemoryVerdict.Tight:
                Logs.Warning($"[HostMemory] {spec.Requested}: {fit.Reason}");
                break;
            default:
                Logs.Debug($"[HostMemory] {spec.Requested}: {fit.Reason}");
                break;
        }
        return fit;
    }

    /// <summary><paramref name="spec"/> naming its folder when it names a sharded checkpoint's index file, which the header reader cannot
    /// open, so the check sees every shard.</summary>
    internal static ModelSpec ShardSetSpec(ModelSpec spec) =>
        spec.LocalPath is { } path && path.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase)
            && Path.GetDirectoryName(path) is { Length: > 0 } folder
            ? spec with { LocalPath = folder }
            : spec;

    /// <summary>The host fit of <paramref name="profile"/> on one machine.</summary>
    /// <param name="backendStreams">Whether the backend has a streaming cache; with a model that streams, the window's staging is counted.</param>
    /// <param name="deviceBytes">The device's usable memory, zero for none: what Windows charges the process's commit for at most.</param>
    internal static HostMemoryFit Assess(CheckpointMemoryProfile profile, bool backendStreams, long deviceBytes,
        Func<Core.Tensors.DType, bool> residentQuant, long? totalBytes, long? availableBytes, long? availableCommitBytes)
    {
        ArgumentNullException.ThrowIfNull(profile);
        bool streams = backendStreams && profile.Capabilities.HasFlag(MemoryCapabilities.BlockStreaming);
        HostMemoryEstimate estimate = profile.HostEstimate(streams);
        long deviceCharge = OperatingSystem.IsWindows() && deviceBytes > 0
            ? Math.Min(deviceBytes, profile.Estimate(new MemoryEstimateRequest(1024, 1024), residentQuant).PeakResidentBytes)
            : 0;
        return HostMemoryJudge.Judge(estimate, totalBytes, availableBytes, availableCommitBytes, deviceCharge);
    }
}
