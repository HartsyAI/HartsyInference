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
    internal static bool Streams(VramPlanner planner, long weightBytes, long floorBytes, bool alreadyResident)
    {
        ArgumentNullException.ThrowIfNull(planner);
        return planner.PlanPhase("denoise", weightBytes, floorBytes, alreadyResident, canStream: true) == PhasePlacement.Streamed;
    }
}
