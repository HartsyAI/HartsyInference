using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The host half of a fit decision: given a host-memory estimate and what the machine has, the verdict.</summary>
/// <remarks><para>Pure, with every machine figure a parameter, so a test can judge any machine.</para>
/// <para>Refuses only against the machine's total RAM, never against what is free at the moment: a free figure moves with every other
/// process, and a system-managed page file grows past the free commit on demand. Only firm copies can refuse (see
/// <see cref="HostMemoryEstimate.FirmBytes"/>); mapped weights are re-read from disk when RAM is short, which slows a run but does not
/// stop it, so they warn with the allowances.</para></remarks>
internal static class HostMemoryJudge
{
    /// <summary>RAM left to the operating system and other programs beyond a run's own copies.</summary>
    internal const long ReserveBytes = 4L << 30;

    /// <summary>Judges <paramref name="estimate"/> against one machine.</summary>
    /// <param name="totalBytes">The machine's RAM (<c>HostMemoryInfo.TotalBytes</c>); null judges nothing.</param>
    /// <param name="availableBytes">RAM free now (<c>HostMemoryInfo.AvailableBytes</c>); null skips the warning it drives.</param>
    /// <param name="availableCommitBytes">Commit grantable without growing the page file (Windows); null skips that warning.</param>
    /// <param name="deviceChargeBytes">Device memory the run will hold, which Windows also charges to the process's commit.</param>
    public static HostMemoryFit Judge(HostMemoryEstimate estimate, long? totalBytes, long? availableBytes, long? availableCommitBytes,
        long deviceChargeBytes)
    {
        ArgumentNullException.ThrowIfNull(estimate);
        string need = Describe(estimate);
        if (totalBytes is not long total)
        {
            return Fit(HostMemoryVerdict.Unknown, estimate, null, $"Host memory is not readable; the run holds about {need}.");
        }
        long capacity = Math.Max(0, total - ReserveBytes);
        if (estimate.FirmBytes > capacity)
        {
            return Fit(HostMemoryVerdict.Infeasible, estimate, total,
                $"Needs at least {ByteFormat.GbF1(estimate.FirmBytes)} of host RAM for the weight copies it holds ({need}), and this machine has "
                + $"{ByteFormat.GbF1(total)}, of which {ByteFormat.GbF1(ReserveBytes)} is left to the system: the run would page for its "
                + "whole length or fail to commit. Use a machine with more RAM.");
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
