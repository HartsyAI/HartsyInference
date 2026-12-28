using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

/// <summary>Compare one audio job with live host and commit budgets. Only an impossible minimum
/// proves refusal. Mapping residency, waveform buffers and other workspaces can add to the peak.</summary>
internal static class AudioHostPreview
{
    internal static MemoryFit Assess(string family, AudioLoadProfile profile, bool cached, long reclaimable,
        HostMemoryReading machine, VramTier tier, string reason, int? speechFrames = null, long? ramLimit = null,
        string limitName = "CPU audio memory", string device = "cpu")
    {
        long? room = machine.LoadRoom(allowStorage: true);
        long? commit = machine.AvailableCommitBytes;
        long required = profile.RequiredHostBytes(cached);
        (long pending, long pendingCommit) = MemoryReservation.PendingHost();
        AudioMemoryPlan plan = new(device, cached, profile.MappedBytes, profile.MaterializedBytes, profile.DecodeCacheBytes,
            required, room.HasValue ? Math.Max(0, room.Value - pending) : null,
            commit.HasValue ? Math.Max(0, commit.Value - pendingCommit) : null, 0, null, 0, null, 0)
        {
            DevicePeakUnknown = device != "cpu",
            SourceBufferBytes = profile.SourceBufferBytes,
            LoadScratchBytes = cached ? 0 : profile.LoadScratchBytes,
            VoiceBytes = profile.VoiceBytes,
            SpeechFrames = speechFrames,
            ForwardWorkspaceBytes = profile.ForwardWorkspaceBytes,
            ReclaimableHostBytes = reclaimable,
        };
        if (room is null && required > 0) reason += " Available RAM is unknown.";
        MemoryFit fit = new()
        {
            Verdict = MemoryFitVerdict.Unknown,
            EffectiveTier = tier,
            Reason = reason,
            Audio = plan,
            Estimate = plan.DevicePeakUnknown ? null : new MemoryEstimate
            {
                FamilyId = family,
                Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                Phases = [new MemoryPhase(MemoryComponent.Stage, checked(profile.MappedBytes + profile.MaterializedBytes),
                    required - (cached ? 0 : profile.MaterializedBytes), profile.MaterializedBytes, profile.MappedBytes > 0)],
            },
        };
        List<MemoryClaim> claims = [];
        profile.AddHostClaims(claims, cached, room, commit);
        try
        {
            if (ramLimit is long cap)
                CheckLimit(profile, cached, cap, limitName);
            RecipeMemoryAdmission.ValidateClaims(claims, (pending, pendingCommit));
            return fit;
        }
        catch (OutOfHostMemoryException refused)
        {
            long deficit = AudioRuntime.HostDeficit(required, room, commit, (pending, pendingCommit));
            if (ramLimit is null && deficit > 0 && reclaimable >= deficit)
                return fit with { Reason = $"Unloading idle audio models could release up to {MemoryReservation.Size(reclaimable)}. "
                    + "The engine will recheck RAM and commit before loading. " + reason };
            return fit with { Verdict = MemoryFitVerdict.Infeasible, Reason = refused.Message };
        }
    }

    internal static void CheckLimit(AudioLoadProfile profile, bool cached, long limit, string name)
    {
        // A policy limit includes resident weights. Live free room only needs the incremental request.
        long full = checked((cached ? profile.MaterializedBytes : 0) + profile.RequiredHostBytes(cached));
        if (full > limit)
            throw new OutOfHostMemoryException(MemoryReservation.LimitReason(name, full, limit, loadOnly: true),
                full, limit, limit);
    }
}
