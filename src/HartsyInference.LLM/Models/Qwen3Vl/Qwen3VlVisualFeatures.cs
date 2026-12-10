using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>One vision block of a Qwen3-VL prompt (a still image, or one temporal patch of a video): the vision tower's merged tokens,
/// its deepstack features and its merged grid. The tensors are borrowed; the caller owns them.</summary>
/// <param name="MergedTokens">The merged tokens <c>[H·W, hidden]</c> F32, spliced over the block's placeholder rows.</param>
/// <param name="Deepstack">One <c>[H·W, hidden]</c> F32 feature per deepstack layer, added to the placeholder rows after decoder
/// layer <c>k</c>; empty for a tower without deepstack.</param>
/// <param name="MergedHeight">The merged grid height (patch rows divided by the spatial merge size).</param>
/// <param name="MergedWidth">The merged grid width.</param>
public readonly record struct Qwen3VlVisualFeatures(Tensor MergedTokens, IReadOnlyList<Tensor> Deepstack, int MergedHeight, int MergedWidth)
{
    /// <summary>The block's placeholder count.</summary>
    public int Tokens => MergedHeight * MergedWidth;
}
