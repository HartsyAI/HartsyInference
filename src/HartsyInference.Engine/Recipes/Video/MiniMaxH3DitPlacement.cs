using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Where one MiniMax-H3 request runs its DiT: resident, or streamed per call. The decision is
/// <see cref="VramPlanner.PlanPhase"/>'s, the owner every streaming-capable recipe asks, fed with the request's own
/// activation floor (<see cref="FloorBytes"/>, the figure the VRAM pre-flight checks). So a request stays resident
/// exactly when the pre-flight would pass it with the weights resident, streams when only its activations fit, and
/// follows the VRAM policy (<c>--vram-mode</c>) the way the other recipes do.</summary>
internal static class MiniMaxH3DitPlacement
{
    /// <summary>The model name the planner logs.</summary>
    internal const string ModelName = "MiniMax-H3";

    /// <summary>The activation and workspace bytes a forward over <paramref name="seq"/> rows needs at any chunk size, with the
    /// chunk width <see cref="MiniMaxH3ChunkPolicy"/> resolves for <paramref name="freeBytes"/>.</summary>
    internal static long FloorBytes(int seq, MiniMaxH3Config config, long freeBytes, bool sparseAttention, IBackend? backend) =>
        MiniMaxH3ActivationEstimate.EstimateFloorBytes(seq, config, DType.F32,
            MiniMaxH3ChunkPolicy.ScratchRows(seq, config, DType.F32, freeBytes, backend), sparseAttention);

    /// <summary>True when <paramref name="planner"/> places a DiT of <paramref name="weightBytes"/> as streamed beside a
    /// request whose forward needs <paramref name="floorBytes"/>. A DiT already resident stays resident, as the planner keeps it.</summary>
    /// <remarks><c>canStream</c> is true because H3 has a working streamed path, the per-call upload, although it does not
    /// expose <see cref="Core.Memory.Vram.Streaming.IStreamingBlock"/>s: the caller drives it through
    /// <see cref="Video.Pipelines.MiniMaxH3Pipeline.StreamTransformer"/>.</remarks>
    internal static bool Streams(VramPlanner planner, long weightBytes, long floorBytes, bool alreadyResident)
    {
        ArgumentNullException.ThrowIfNull(planner);
        return planner.PlanPhase("denoise", weightBytes, floorBytes, alreadyResident, canStream: true) == PhasePlacement.Streamed;
    }

    /// <summary>The placement for a request of <paramref name="seq"/> rows on a device with <paramref name="freeBytes"/> free
    /// (read after a pool trim, a kept DiT's resident bytes added back): whether it streams, and the floor that decided it.</summary>
    internal static (bool Stream, long FloorBytes) Decide(VramPlanner planner, int seq, MiniMaxH3Config config, long freeBytes,
        bool sparseAttention, long weightBytes, bool alreadyResident, IBackend? backend)
    {
        long floor = FloorBytes(seq, config, freeBytes, sparseAttention, backend);
        return (Streams(planner, weightBytes, floor, alreadyResident), floor);
    }

    /// <summary>True when a resident plan the pre-flight then found short should stream instead: the planner and the check
    /// read free memory at different moments, and with a margin of tens of MB the two readings can disagree. Only in the
    /// automatic policy (a forced policy keeps its answer), only where streaming exists, and not for a DiT a chain holds.</summary>
    internal static bool ShouldStreamAfterShortfall(VramPlanner planner, bool plannedStream, bool residentShortfall, bool alreadyResident)
    {
        ArgumentNullException.ThrowIfNull(planner);
        return residentShortfall && !plannedStream && !alreadyResident && planner.CanStream && planner.Mode == LowVramMode.Auto;
    }
}
