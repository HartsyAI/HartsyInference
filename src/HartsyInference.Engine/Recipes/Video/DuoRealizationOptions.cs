using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>How a Duo pipeline renders a conversation (<see cref="DuoRecipePipeline.OpenConversation"/>): the output size, the release's sampler, the
/// history window, the seed the per-block noise is drawn from, and the assistant's portrait.</summary>
public sealed record DuoRealizationOptions
{
    /// <summary>Output width in pixels, a multiple of 32.</summary>
    public required int Width { get; init; }

    /// <summary>Output height in pixels, a multiple of 32.</summary>
    public required int Height { get; init; }

    /// <summary>Denoise steps per block; on the release's stage grid.</summary>
    public required int Steps { get; init; }

    /// <summary>The flow shift of the step grid.</summary>
    public required double Shift { get; init; }

    /// <summary>History window in frames, counting the current block: at least two 17-frame blocks. A conversation has no end, so there is no
    /// keep-all setting.</summary>
    public int WindowFrames { get; init; } = DuoRecipePipeline.DefaultWindowFrames;

    /// <summary>The noise of block <c>k</c> is drawn from a stream seeded by this and <c>k</c>, so a block that runs again draws the same noise.</summary>
    public required long Seed { get; init; }

    /// <summary>The assistant's portrait, decoded upright.</summary>
    public required ImageData Portrait { get; init; }

    /// <summary>Most Intent rows one block takes (the Intent's new-token limit), which bounds a block's rows.</summary>
    public required int MaxBodyRows { get; init; }

    /// <summary>Bytes the Intent holds on the Realization's device, for the memory plan's report.</summary>
    public long IntentBytesHere { get; init; }
}
