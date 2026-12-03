using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The host half of a fit decision: given a host-memory estimate and what the machine has, the verdict.</summary>
/// <remarks><para>Pure, with every machine figure a parameter, so a test can judge any machine.</para>
/// <para>Refuses only against the machine's total RAM, never against what is free at the moment: a free figure moves with every other
/// process, and a system-managed page file grows past the free commit on demand. Only firm copies can refuse (see
/// <see cref="HostMemoryEstimate.FirmBytes"/>); mapped weights are re-read from disk when RAM is short, which slows a run but does not
/// stop it, so they warn with the allowances.</para>
/// <para>Only a streamed placement refuses: a resident one uploads its copies to the device and runs. <c>vram.hostRamRefuse=false</c>
/// turns every refusal into a warning.</para></remarks>
internal static class HostMemoryJudge
{
    /// <summary>RAM left to the operating system and other programs beyond a run's own copies.</summary>
    internal const long ReserveBytes = 4L << 30;

    /// <summary>A total below this is a misread (a zero or a stray cgroup figure), not a machine: it is judged as unknown.</summary>
    internal const long MinimumTotalBytes = 1L << 30;

    /// <summary>What a run whose copies do not fit can do instead, for the refusal and the warning.</summary>
    internal const string WaysOut = "To fit it: use a quantized (NVFP4 or FP8) build of the model; for FLUX.2 9B keep the FP8 text encoder "
        + "(numerics.flux2Qwen8bEncoder=fp8); or set vram.hostRamRefuse=false to run it anyway, paging.";

    /// <summary>Judges <paramref name="estimate"/> against one machine.</summary>
    /// <param name="totalBytes">The machine's RAM (<c>HostMemoryInfo.TotalBytes</c>); null judges nothing.</param>
    /// <param name="availableBytes">RAM free now (<c>HostMemoryInfo.AvailableBytes</c>); null skips the warning it drives.</param>
    /// <param name="availableCommitBytes">Commit grantable without growing the page file (Windows); null skips that warning.</param>
    /// <param name="deviceChargeBytes">Device memory the run will hold, which Windows also charges to the process's commit.</param>
    /// <param name="streamed">Whether the placement streams the denoiser's blocks; only a streamed placement can be refused.</param>
    /// <param name="refusalOn">Whether a shortfall refuses (<c>vram.hostRamRefuse</c>); off, it warns.</param>
    /// <param name="pinnedBytes">Host memory this process already holds page-locked (<c>PinnedHostMemory.Bytes</c>, an offloaded frame cache
    /// of a clip still running): it cannot be paged out, so it is taken off the machine's RAM before the copies are judged.</param>
    public static HostMemoryFit Judge(HostMemoryEstimate estimate, long? totalBytes, long? availableBytes, long? availableCommitBytes,
        long deviceChargeBytes, bool streamed = true, bool refusalOn = true, long pinnedBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(estimate);
        ArgumentOutOfRangeException.ThrowIfNegative(pinnedBytes);
        string need = Describe(estimate);
        if (totalBytes is not long total || total < MinimumTotalBytes)
        {
            return Fit(HostMemoryVerdict.Unknown, estimate, null, $"Host memory is not readable; the run holds about {need}.");
        }
        long capacity = Math.Max(0, total - ReserveBytes - pinnedBytes);
        if (estimate.FirmBytes > capacity)
        {
            string pinned = pinnedBytes > 0 ? $" and {ByteFormat.GbF1(pinnedBytes)} is page-locked by another run" : "";
            string shortfall = $"Needs at least {ByteFormat.GbF1(estimate.FirmBytes)} of host RAM for the weight copies it holds ({need}), "
                + $"and this machine has {ByteFormat.GbF1(total)}, of which {ByteFormat.GbF1(ReserveBytes)} is left to the system{pinned}";
            if (streamed && refusalOn)
            {
                return Fit(HostMemoryVerdict.Infeasible, estimate, total,
                    $"{shortfall}: a streamed run would page for its whole length or fail to commit. {WaysOut}");
            }
            string why = streamed ? "vram.hostRamRefuse is off" : "the placement is resident, so the copies move to the device";
            return Fit(HostMemoryVerdict.Tight, estimate, total, $"{shortfall}. Not refused because {why}; it may page while it loads. {WaysOut}");
        }
        if (availableBytes is long free && estimate.TotalBytes > free)
        {
            return Fit(HostMemoryVerdict.Tight, estimate, total,
                $"Holds about {ByteFormat.GbF1(estimate.TotalBytes)} of host memory ({need}) and {ByteFormat.GbF1(free)} is free now: "
                + "it will page until other programs release memory.");
        }
        long commit = estimate.OwnedBytes + deviceChargeBytes;
        if (availableCommitBytes is long grantable && commit > grantable)
        {
            return Fit(HostMemoryVerdict.Tight, estimate, total,
                $"Commits about {ByteFormat.GbF1(commit)} (its {ByteFormat.GbF1(estimate.OwnedBytes)} of host copies plus "
                + $"{ByteFormat.GbF1(deviceChargeBytes)} of device memory) and the system can grant {ByteFormat.GbF1(grantable)} "
                + "without growing its page file.");
        }
        return Fit(HostMemoryVerdict.Fits, estimate, total,
            $"Holds about {ByteFormat.GbF1(estimate.TotalBytes)} of host memory ({need}) of {ByteFormat.GbF1(total)}.");
    }

    /// <summary>The parts with owned and mapped bytes, largest first, for a message.</summary>
    internal static string Describe(HostMemoryEstimate estimate) =>
        string.Join(", ", estimate.Parts
            .Where(part => part.OwnedBytes + part.MappedBytes > 0)
            .OrderByDescending(part => part.OwnedBytes + part.MappedBytes)
            .Select(part => part.MappedBytes == 0 ? $"{part.Name} {ByteFormat.GbF1(part.OwnedBytes)}"
                : part.OwnedBytes == 0 ? $"{part.Name} {ByteFormat.GbF1(part.MappedBytes)} mapped"
                : $"{part.Name} {ByteFormat.GbF1(part.OwnedBytes)} + {ByteFormat.GbF1(part.MappedBytes)} mapped"));

    private static HostMemoryFit Fit(HostMemoryVerdict verdict, HostMemoryEstimate estimate, long? total, string reason) =>
        new() { Verdict = verdict, Estimate = estimate, TotalBytes = total, Reason = reason };
}
