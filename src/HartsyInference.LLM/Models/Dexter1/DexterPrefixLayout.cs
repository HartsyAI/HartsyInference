namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The slots of one prefix: where each embedding comes from and the three-axis position it is rotated by. The embeddings
/// themselves are gathered later, from the token table, the vision tower, the state projection and the head tokens.</summary>
public sealed class DexterPrefixLayout
{
    internal DexterPrefixLayout(DexterSegment[] segments, int[] indices, int[] textIds, int[] positions, float[] imageCentres,
        float[] imageSizes, int promptLength)
    {
        Segments = segments;
        Indices = indices;
        TextIds = textIds;
        Positions = positions;
        ImageCentres = imageCentres;
        ImageSizes = imageSizes;
        PromptLength = promptLength;
    }

    /// <summary>Slots in the prefix.</summary>
    public int Length => Segments.Length;

    /// <summary>Where each slot's embedding comes from.</summary>
    public DexterSegment[] Segments { get; }

    /// <summary>Row inside the slot's source: the text id list, the state rows, the patches of its image, the head tokens.</summary>
    public int[] Indices { get; }

    /// <summary>The token ids of the text slots, in order.</summary>
    public int[] TextIds { get; }

    /// <summary>Rotary positions, axis-major: <c>[3 * Length]</c> (time, height, width), as <c>Qwen35Model.BuildMultimodalRope</c> takes
    /// them.</summary>
    public int[] Positions { get; }

    /// <summary>Centre of each slot's patch in the frame's unit square, <c>[Length, 2]</c>; zero for slots that are not patches.</summary>
    public float[] ImageCentres { get; }

    /// <summary>Size of each slot's patch in the unit square, <c>[Length, 2]</c>; zero for slots that are not patches.</summary>
    public float[] ImageSizes { get; }

    /// <summary>Prompt tokens, which open the prefix.</summary>
    public int PromptLength { get; }

    /// <summary>Whether slot <paramref name="slot"/> is a patch of the frame or of the crop.</summary>
    public bool IsPatch(int slot) => Segments[slot] is DexterSegment.Frame or DexterSegment.Fovea;
}
