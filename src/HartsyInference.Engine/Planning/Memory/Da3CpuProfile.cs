using HartsyInference.Core.Backends.Cpu.Kernels;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One checkpoint and request on the CPU. Does not certify the encoder, allocator or managed cache peak.</summary>
internal readonly record struct Da3CpuProfile(Da3HostProfile Weights, VisionWorkspaceBudget Work, bool Cached)
{
    internal static Da3CpuProfile Plan(Da3HostProfile weights, int width, int height, int views, bool cached,
        (int Width, int Height)? cachedPositionGrid = null)
    {
        if (views < 1 || views > Da3Model.MaxViews)
            throw new ArgumentException($"Depth Anything 3 requires 1 to {Da3Model.MaxViews} views.");
        if (weights.SingleView && views != 1)
            throw new NotSupportedException("Depth Anything 3 mono/metric large runs one image at a time.");
        if (width <= 0 || height <= 0 || (long)width * height > Array.MaxLength / 3)
            throw new ArgumentException("A Depth Anything 3 source image must fit in an RGB24 array.");
        (int w, int h) = new Da3Preprocessor().ComputeSize(width, height);
        int patch = weights.Preset.Backbone.PatchSize;
        if (w % patch != 0 || h % patch != 0)
            throw new ArgumentException($"The image is too narrow after resizing to {w}×{h}. Each side must cover at least one {patch}-pixel patch.");

        checked
        {
            long p = (long)w * h, n = p / (patch * patch);
            long d = weights.Preset.HeadWidth, f = weights.Preset.Features;
            bool native = w == h && n == weights.Preset.Backbone.NumPatches;
            long positions = native ? 0 : (n + 1) * weights.Preset.Backbone.HiddenSize * sizeof(float);
            bool reuse = !native && cached && cachedPositionGrid == (w / patch, h / patch);
            long newPositions = reuse ? 0 : positions;
            // The single-view sky branch retains the depth plane and four taps. Any-view keeps
            // four taps and their normalized copies, the camera token and the 8x auxiliary grid.
            long features = weights.SingleView ? 4 * n * d + p : 8 * n * d + d + n * 64 * f;
            // DptHead.Output keeps pixels, the upsampled half-width plane and 32 output channels.
            // Conv2DKernels tiles the 3x3 convolution for one image at a time. That scratch
            // dies before LeakyRelu allocates another 32 channels for the entire batch.
            long common = newPositions + views * (features + p * (3 + f / 2 + 32)) * sizeof(float);
            long tensors = common + views * 32 * p * sizeof(float);
            long scratch = Conv2DKernels.ScratchBytes(9 * (f / 2), p);
            long decoder = Math.Max(tensors, common + scratch);
            // The final RGB preview coexists with its normalized F32 source, all depths and
            // previews, the single-view validity mask, and the preprocessed batch.
            long output = newPositions + 3 * p * views * sizeof(float) + (long)width * height * (views * (weights.SingleView ? 11 : 7) + 4);
            long required = (cached ? 0 : weights.OwnedBytes) + Math.Max(decoder, output);
            return new Da3CpuProfile(weights, new VisionWorkspaceBudget(views, w, h, tensors, decoder, output, required)
            {
                PositionBytes = positions,
                PositionsReused = reuse,
            }, cached);
        }
    }

    private PartialHostAdmission Admission()
    {
        HostMemoryEstimate estimate = new()
        {
            OwnedBytes = Weights.OwnedBytes,
            StagedBytes = Weights.OwnedBytes,
            MappedBytes = Weights.MappedBytes,
            Declared = false,
            Parts = [new HostMemoryPart("DA3 rotated Q/K weights", Weights.OwnedBytes, 0, true),
                new HostMemoryPart("DA3 checkpoint mapping", 0, Weights.MappedBytes)],
        };
        return new PartialHostAdmission("DA3", estimate, Work.WorkspaceBytes, $"DA3 {Work.Phase} minimum", UnknownDevicePeak: false,
            ReusedWorkspaceBytes: ReusedPositions);
    }

    private long ReusedPositions => Work.PositionsReused ? Work.PositionBytes : 0;

    // A zero reserve imposes no extra constraint. Keep unknown-peak refusals for positive
    // reserves and limits (including a limit of zero).
    private static MemoryPolicy Effective(MemoryPolicy policy) => policy.RamReserveBytes == 0
        ? policy with { RamReserve = null } : policy;

    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy memory, VramTier tier)
    {
        string reason = $"DA3 {Work.Phase} for {Work.Views} view(s) at {Work.ProcessedWidth}×{Work.ProcessedHeight} "
            + $"requires at least {MemoryReservation.Size(Work.RequiredBytes)} of additional RAM. "
            + "Encoder, allocator and managed cache peaks are unknown.";
        MemoryFit fit = Admission().Preview(machine, Effective(memory), tier, Cached, reason);
        return fit with
        {
            Host = fit.Host! with { Vision = Work },
            Estimate = new MemoryEstimate
            {
                FamilyId = Weights.Preset.Name,
                Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                Phases = [new MemoryPhase(MemoryComponent.Stage, Weights.OwnedBytes, Work.WorkspaceBytes + ReusedPositions, 0, false)],
            },
        };
    }

    internal MemoryReservation Reserve(HostMemoryReading machine, MemoryPolicy policy, CancellationToken cancel) =>
        Admission().Reserve(machine, Effective(policy), cancel, Cached)!;

    internal void RecheckForward(MemoryReservation lease, HostMemoryReading machine)
    {
        if (!Cached)
        {
            lease.Materialized("host", Weights.OwnedBytes);
            lease.Materialized("commit", Weights.OwnedBytes);
        }
        lease.Recheck("host", machine.LoadRoom(allowStorage: true));
        lease.Recheck("commit", machine.AvailableCommitBytes);
    }
}
