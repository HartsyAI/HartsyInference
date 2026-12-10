using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>One user chunk's video as the Intent sees it: the processor grid of its 17 frames (padded to 18) and, for a real model, the
/// encoded vision blocks, one per temporal patch.</summary>
/// <param name="GridT">Temporal patches (9 for a 17-frame chunk).</param>
/// <param name="GridH">Patch rows.</param>
/// <param name="GridW">Patch columns.</param>
/// <param name="Merge">The spatial merge size.</param>
public sealed record DuoIntentVisual(int GridT, int GridH, int GridW, int Merge)
{
    /// <summary>Placeholders per temporal patch: <c>h · w / merge²</c>.</summary>
    public int TokensPerPatch => GridH * GridW / (Merge * Merge);

    /// <summary>The encoded blocks, <see cref="GridT"/> of them, or null for a stand-in model.</summary>
    public IReadOnlyList<Qwen3VlVisualFeatures>? Blocks { get; init; }
}
