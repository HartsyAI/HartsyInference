namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>What the prefix layout of one step is built from. Grids are in merged tokens (rows by columns).</summary>
public sealed record DexterLayoutInputs
{
    /// <summary>The prompt token ids, in order.</summary>
    public required IReadOnlyList<int> PromptIds { get; init; }

    /// <summary>The time of each history row, in seconds, oldest first.</summary>
    public required IReadOnlyList<double> RowTimes { get; init; }

    /// <summary>Cursor of each history row in the unit square, <c>[rows, 2]</c> (x then y), as <c>(state + 1) / 2</c> of the normalised
    /// state.</summary>
    public required IReadOnlyList<float> CursorUnitXy { get; init; }

    /// <summary>Token rows of the frame.</summary>
    public required int FrameRows { get; init; }

    /// <summary>Token columns of the frame.</summary>
    public required int FrameCols { get; init; }

    /// <summary>Token rows of the zoomed crop.</summary>
    public required int FoveaRows { get; init; }

    /// <summary>Token columns of the zoomed crop.</summary>
    public required int FoveaCols { get; init; }

    /// <summary>The crop's place in the frame: x, y, width, height in the unit square.</summary>
    public required IReadOnlyList<float> FoveaBox { get; init; }
}
