using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The device memory of a 3D request, from the peaks recorded for it. A model with no recorded peak has no estimate: the engine claims nothing it did not measure.</summary>
internal static class MeshMemoryProfile
{
    /// <summary>The matting checkpoint's weights (the F32 file the catalog pins). The model stays resident beside the shape model from the first matte until the 3D side is freed; its activations are not recorded. It is added for a request that mattes its image; a model an earlier request left resident is not counted (the estimate does not read engine state).</summary>
    public const long MatterWeightBytes = 884_878_856;

    /// <summary>The recorded whole-card peak of <paramref name="request"/> on <paramref name="id"/> as a one-stage estimate, plus the matting model when the request mattes its image, or null when no peak was recorded.</summary>
    public static MemoryEstimate? Estimate(string id, MeshRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        double? gib = MeshModelProfiles.Find(id)?.PeakGiB?.Invoke(request);
        if (gib is null)
        {
            return null;
        }
        long bytes = (long)(gib.Value * (1L << 30)) + (Mattes(id, request) ? MatterWeightBytes : 0);
        return new MemoryEstimate
        {
            FamilyId = id,
            Phases = [new MemoryPhase(MemoryComponent.Stage, bytes, 0, 0, false)],
            Accuracy = MemoryEstimateAccuracy.Measured,
        };
    }

    /// <summary>Whether the request makes the engine matte its image: TRELLIS.2 and Pixal3D always matte an image without a usable alpha plane, and the models whose input the engine prepares do under <see cref="MeshPreprocess.Auto"/>.</summary>
    internal static bool Mattes(string id, MeshRequest request) =>
        request.Image is { } image && !MeshPreparationService.HasUsableAlpha(image)
        && UsesMatter(id, request);

    private static bool UsesMatter(string id, MeshRequest request) =>
        id == MeshModelIds.Trellis2 || id == MeshModelIds.Pixal3D || MeshModelIds.IsIdol(id)
        || (request.Preprocess == MeshPreprocess.Auto && MeshPreparationService.UsesPreparation(id));

    /// <summary>A generic mesh preview has no pixels. Do not promise a fit if the required
    /// matting model can change that verdict. A native mesh plan has the actual image.</summary>
    internal static MemoryFit WithInputAssumptions(string id, MeshRequest request, MemoryFit fit)
    {
        if (request.Image is not null || !UsesMatter(id, request) || fit.Estimate is not { } estimate) return fit;
        long withMatte = checked(estimate.PeakResidentBytes + MatterWeightBytes);
        if (fit.Verdict == MemoryFitVerdict.Resident && withMatte > fit.CapacityBytes)
            return fit with
            {
                Verdict = MemoryFitVerdict.Unknown,
                Reason = $"The input alpha is unknown. Without matting the recorded peak is {MemoryReservation.Size(estimate.PeakResidentBytes)}."
                    + $" Matting raises it to {MemoryReservation.Size(withMatte)}, above the {MemoryReservation.Size(fit.CapacityBytes)} GPU budget."
                    + " Plan with the input image to check whether matting is needed.",
            };
        return fit with
        {
            Reason = fit.Reason + $" This preview assumes usable alpha. Matting raises the recorded peak to {MemoryReservation.Size(withMatte)}.",
        };
    }

    internal static void ValidatePolicy(MemoryPolicy limits, bool hostLoad = false, bool mappedPhases = false)
    {
        if (limits.Mode is "offload" or "split" || limits.SplitMode is not null || limits.SplitRatios is not null
            || (!hostLoad && (limits.RamLimitBytes.HasValue || limits.RamReserveBytes.HasValue)) || limits.PinnedRamLimitBytes.HasValue
            || (!mappedPhases && !limits.AllowsStorage) || !limits.AllowsCpuOffload || limits.Retention is not null)
            throw new NotSupportedException("The 3D loader supports device limits on models with a recorded peak. It cannot enforce the requested host, split, offload or retention restrictions.");
    }

    /// <summary>Recorded peaks include the desktop. Restore only that baseline to free device room, never to a user cap.</summary>
    internal static MemoryFit BoundedFit(MemoryEstimate estimate, long total, VramTier tier, MemoryPolicy limits, long? room)
    {
        long capacity = Math.Min(Math.Max(0, total - (limits.VramReserveBytes ?? 0)), limits.VramLimitBytes ?? long.MaxValue);
        if (room is long free)
            capacity = free == 0 ? 0 : Math.Min(capacity, free + Math.Min(DesktopBaselineBytes, Math.Max(0, total - free)));
        if (estimate.PeakResidentBytes > capacity)
            return new MemoryFit
            {
                Verdict = MemoryFitVerdict.Infeasible, EffectiveTier = tier, Estimate = estimate, CapacityBytes = capacity,
                DeviceCapacityBytes = room.HasValue || capacity == 0 ? capacity : null,
                Reason = $"The recorded 3D peak needs {ByteFormat.GbF1(estimate.PeakResidentBytes)}. The usable GPU budget is {ByteFormat.GbF1(capacity)}. Increase it by {ByteFormat.GbF1(estimate.PeakResidentBytes - capacity)}.",
            };
        if (!room.HasValue)
            return new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Estimate = estimate, CapacityBytes = capacity,
                Reason = "Cannot check the 3D GPU budget without a free device memory reading.",
            };
        return Judge(estimate, capacity, tier, OperatingSystem.IsWindows(), constrained: true);
    }

    /// <summary>The video memory Windows gives one process before it pages the rest, about 8 GiB (see <c>vram.preloadHeadroomMb</c>).</summary>
    public const long WindowsProcessBudgetBytes = 8L << 30;

    /// <summary>The video memory the desktop and the driver hold on an idle card (1.0 to 1.3 GiB measured on the RTX 3060), taken out of a whole-card peak before it is held against the per-process Windows budget.</summary>
    public const long DesktopBaselineBytes = 1_288_490_189;

    /// <summary>Whether <paramref name="estimate"/> fits a card of <paramref name="totalBytes"/>. The recorded peak is whole-card, so it is held against the whole card, not against the reserve the image path keeps. On Windows a peak past <see cref="WindowsProcessBudgetBytes"/> still fits, with a reason that warns of paging.</summary>
    public static MemoryFit Judge(MemoryEstimate estimate, long totalBytes, VramTier tier) =>
        Judge(estimate, totalBytes, tier, OperatingSystem.IsWindows());

    /// <param name="windows">Whether the paging warning applies; the public overload passes the running OS.</param>
    /// <param name="constrained">When true, the caller checked live room and the requested limits.</param>
    internal static MemoryFit Judge(MemoryEstimate estimate, long totalBytes, VramTier tier, bool windows, bool constrained = false)
    {
        long peak = estimate.PeakResidentBytes;
        bool fits = peak <= totalBytes;
        string paging = windows && fits && peak - DesktopBaselineBytes > WindowsProcessBudgetBytes
            ? $" Less the {ByteFormat.GbF1(DesktopBaselineBytes)} the desktop is assumed to hold, that is past the roughly {ByteFormat.GbF1(WindowsProcessBudgetBytes)} of video memory Windows gives one process, so the driver may page and single steps may slow down by a large factor or stall; close other GPU programs first."
            : "";
        return new MemoryFit
        {
            Verdict = fits ? MemoryFitVerdict.Resident : MemoryFitVerdict.Infeasible,
            Estimate = estimate,
            CapacityBytes = totalBytes,
            DeviceCapacityBytes = totalBytes,
            EffectiveTier = tier,
            Reason = constrained && fits
                ? $"The recorded peak of {ByteFormat.GbF1(peak)} fits the {ByteFormat.GbF1(totalBytes)} GPU budget including the desktop baseline.{paging}"
                : fits
                ? $"The recorded peak, with the matting model when the engine mattes the image, is {ByteFormat.GbF1(peak)} of {ByteFormat.GbF1(totalBytes)} on the card; free memory is not checked, so other programs on the card can still make it fail.{paging}"
                : $"The recorded peak, with the matting model when the engine mattes the image, is {ByteFormat.GbF1(peak)}; this card has {ByteFormat.GbF1(totalBytes)}.",
        };
    }
}
