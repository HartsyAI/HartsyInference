using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The host-memory check a generation runs before any of its weights load: refuse a streamed run whose copies cannot fit
/// the machine, warn when it will page.</summary>
internal static class HostMemoryPreflight
{
    /// <summary>Checks <paramref name="spec"/> placed on <paramref name="device"/> against <paramref name="machine"/>: throws when a streamed
    /// run cannot fit and <paramref name="refusalOn"/>, logs a warning when it is tight. Returns the fit, or null when it could not be
    /// worked out (the check is then skipped, never the generation).</summary>
    /// <exception cref="OutOfHostMemoryException">A streamed run's firm host copies exceed the machine's RAM less the reserve.</exception>
    internal static HostMemoryFit? Check(ModelSpec spec, HostMemoryDevice device, HostMemoryReading machine, bool refusalOn,
        MemoryEstimateRequest? request = null) => Check(spec, device, machine, refusalOn, request, out _);

    /// <summary>Pair the host result with the exact same header and sidecar snapshot for device admission.</summary>
    internal static HostMemoryFit? Check(ModelSpec spec, HostMemoryDevice device, HostMemoryReading machine, bool refusalOn,
        MemoryEstimateRequest? request, out CheckpointMemoryProfile? profile)
    {
        HostMemoryFit fit;
        profile = null;
        try
        {
            profile = CheckpointMemoryProfile.For(ShardSetSpec(spec));
            fit = Assess(profile, device, machine, refusalOn, request);
        }
        catch (Exception unreadable) when (unreadable is not (OperationCanceledException or OutOfMemoryException))
        {
            Logs.Debug($"[HostMemory] {spec.Requested}: no host-memory check, the model could not be assessed: {unreadable.Message}");
            return null;
        }
        switch (fit.Verdict)
        {
            case HostMemoryVerdict.Infeasible:
                throw new OutOfHostMemoryException($"{spec.Requested}: {fit.Reason}", fit.Estimate.FirmBytes, fit.TotalBytes ?? 0);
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

    /// <summary>The host fit of <paramref name="profile"/> placed on <paramref name="device"/> on one machine.</summary>
    internal static HostMemoryFit Assess(CheckpointMemoryProfile profile, HostMemoryDevice device, HostMemoryReading machine, bool refusalOn,
        MemoryEstimateRequest? request = null)
    {
        ArgumentNullException.ThrowIfNull(profile);
        MemoryEstimate onDevice = profile.Estimate(request ?? new MemoryEstimateRequest(1024, 1024), device.ResidentQuant, device.Policy);
        bool streamed = Streams(profile, device, onDevice);
        HostMemoryEstimate estimate = profile.HostEstimate(streamed, device.NativeNvfp4, request?.WanExperts, device);
        long workspace = profile.StagesAllWeights ? RecipeDevicePlan.CpuWorkingBytes(onDevice,
            device.Placement ?? Core.Backends.PlacementConfig.Single, profile.Capabilities, device.IsCpu) : 0;
        if (workspace > 0)
        {
            HostMemoryPart[] parts = [.. estimate.Parts.Where(part => !device.IsCpu || part.Name != "runtime"),
                new HostMemoryPart("CPU workspace", workspace, 0)];
            estimate = estimate with
            {
                Parts = parts, CpuWorkspaceBytes = workspace, OwnedBytes = parts.Sum(static part => part.OwnedBytes),
            };
        }
        long deviceCharge = OperatingSystem.IsWindows() && device.UsableBytes > 0
            ? Math.Min(device.UsableBytes, onDevice.PeakResidentBytes)
            : 0;
        return HostMemoryJudge.Judge(estimate, machine.TotalBytes, machine.AvailableBytes, machine.AvailableCommitBytes, deviceCharge,
            streamed, refusalOn, machine.PinnedBytes);
    }

    /// <summary>Whether the placement streams the denoiser: the policy forces it, or the model fits the device only by streaming. A device
    /// whose memory is unknown is taken as resident unless the policy forces streaming.</summary>
    internal static bool Streams(CheckpointMemoryProfile profile, HostMemoryDevice device, MemoryEstimate onDevice)
    {
        // Qwen-Image preloads its shard ranges directly and bypasses the block streaming controller.
        if (device.Placement?.EnableDitSharding == true && profile.FamilyId == "qwen-image") return false;
        bool canStream = device.CanStream && profile.Capabilities.HasFlag(MemoryCapabilities.BlockStreaming);
        if (!canStream || device.Policy.WeightStreaming == LeverState.Off)
            return false;
        if (device.Policy.WeightStreaming == LeverState.On)
            return true;
        Func<MemoryComponent, bool> local = device.Placement is { IsSingle: false } placement && device.Primary is string primary
            ? RecipeDevicePlan.OnPrimary(placement, profile.Capabilities, primary) : static _ => true;
        return device.UsableBytes > 0 && MemoryFitJudge.Judge(onDevice, device.Policy, canStream, device.UsableBytes, device.UsableBytes,
            local).Verdict != MemoryFitVerdict.Resident;
    }
}
