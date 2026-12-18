namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>What a step reads of the history: the history rows with their ids, times and buttons as placed on the control grid, and the
/// (at most) two frames the tower sees with their ids.</summary>
/// <typeparam name="TFrame">What the caller keeps for a frame (its pixels, or a handle to them).</typeparam>
/// <param name="Frames">The input frames, earlier first.</param>
/// <param name="InputFrameIds">The ids of <paramref name="Frames"/>.</param>
/// <param name="States">The history rows, <see cref="DexterConfig.ActionDim"/> values (or as many as the caller recorded) each.</param>
/// <param name="FrameIds">The frame id of each history row.</param>
/// <param name="Times">The time in seconds of each history row.</param>
public sealed record DexterHistoryWindow<TFrame>(
    IReadOnlyList<TFrame> Frames, IReadOnlyList<int> InputFrameIds, IReadOnlyList<float[]> States, IReadOnlyList<int> FrameIds,
    IReadOnlyList<double> Times)
    where TFrame : class;
