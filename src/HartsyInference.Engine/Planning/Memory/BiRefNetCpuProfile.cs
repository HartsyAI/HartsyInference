using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Vision.Matting.BiRefNet;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Known private host minima for one standalone BiRefNet matte. Both decoders join
/// features and reference channels into a new tensor before disposing either input.</summary>
internal readonly record struct BiRefNetCpuProfile(BiRefNetHostProfile Weights, int Width, int Height, long Workspace,
    long ExtraLoad, bool Cached, string Phase)
{
    internal static BiRefNetCpuProfile Plan(BiRefNetHostProfile weights, BiRefNetInputSize size, int width, int height,
        bool cached, VisionMode mode = VisionMode.Matting)
    {
        if (mode is not (VisionMode.Matting or VisionMode.BackgroundRemoval))
            throw new NotSupportedException("BiRefNet takes a matting or background removal request.");
        if (width is <= 0 or > VisionRequestValidator.MaxSide || height is <= 0 or > VisionRequestValidator.MaxSide)
            throw new ArgumentException($"BiRefNet image sides must be 1 to {VisionRequestValidator.MaxSide} pixels.");
        checked
        {
            long source = (long)width * height;
            (int w, int h) = size.For(width, height);
            long pixels = (long)w * h;
            // Normalized input, both inputs to Concat and its equally large result.
            long join = pixels * (3 + 2 * weights.JoinedChannels) * sizeof(float);
            long gate = pixels * (3 + weights.GateChannels) * sizeof(float);
            // Postprocess owns the resized byte plane and the F32 matte together. The caller's
            // normalized RGB and logits remain alive until Postprocess returns.
            long output = pixels * 4 * sizeof(float) + source * (1 + sizeof(float));
            // Once Postprocess returns, BackgroundResult owns the float matte, RGB composite
            // and quantized alpha together. MattingResult reuses the caller's RGB instead.
            long composite = mode == VisionMode.BackgroundRemoval ? source * (sizeof(float) + 3 + 1) : 0;
            long workspace = Math.Max(Math.Max(join, gate), Math.Max(output, composite));
            long extra = cached ? 0 : Math.Max(0, weights.LoadPeakBytes - weights.OwnedBytes - workspace);
            string phase = extra > 0 ? "weight conversion" : workspace == gate ? "decoder gate"
                : workspace == join ? "decoder join" : workspace == output ? "matte resize" : "background composite";
            return new(weights, w, h, workspace, extra, cached, phase);
        }
    }

    private PartialHostAdmission Admission()
    {
        HostMemoryEstimate weights = new()
        {
            Declared = false, MappedBytes = Weights.MappedBytes, OwnedBytes = Weights.OwnedBytes,
            StagedBytes = Weights.OwnedBytes,
            Parts = [new("BiRefNet private F32 weights", Weights.OwnedBytes, 0, true),
                new("BiRefNet checkpoint mapping", 0, Weights.MappedBytes)],
        };
        return new PartialHostAdmission("BiRefNet", weights, checked(Workspace + ExtraLoad), $"BiRefNet {Phase} minimum", false);
    }

    private static MemoryPolicy Effective(MemoryPolicy policy) => policy.RamReserveBytes == 0
        ? policy with { RamReserve = null } : policy;

    internal static bool RequiresProfile(MemoryPolicy policy) =>
        RecipeMemoryAdmission.HostBound(Effective(policy)) || policy.PinnedRamLimitBytes.HasValue;

    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy memory, VramTier tier)
    {
        PartialHostAdmission admission = Admission();
        long additional = checked((Cached ? 0 : Weights.OwnedBytes) + admission.WorkspaceBytes);
        string reason = $"BiRefNet CPU {Phase} at {Width}×{Height} requires at least {MemoryReservation.Size(additional)} "
            + "of additional RAM. The full encoder and decoder peaks are unknown.";
        MemoryFit fit = admission.Preview(machine, Effective(memory), tier, Cached, reason);
        return fit with
        {
            Host = fit.Host! with { Estimate = admission.Weights with { CpuWorkspaceBytes = admission.WorkspaceBytes } },
            Estimate = new MemoryEstimate
            {
                FamilyId = "birefnet", Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                Phases = [new MemoryPhase(MemoryComponent.Stage, Weights.OwnedBytes, admission.WorkspaceBytes, 0, false)],
            },
        };
    }

    internal MemoryReservation Reserve(HostMemoryReading machine, MemoryPolicy policy, CancellationToken cancel) =>
        Admission().Reserve(machine, Effective(policy), cancel, Cached)!;

    internal void RecheckForward(MemoryReservation lease, HostMemoryReading machine)
    {
        if (!Cached)
        {
            // The fresh reading reflects live weights. Conversion-only scratch has already died.
            long released = checked(Weights.OwnedBytes + ExtraLoad);
            lease.Materialized("host", released);
            lease.Materialized("commit", released);
        }
        lease.Recheck("host", machine.LoadRoom(allowStorage: true));
        lease.Recheck("commit", machine.AvailableCommitBytes);
    }
}
