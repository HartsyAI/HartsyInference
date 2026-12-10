using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>The Intent model as the protocol drives it: one incremental forward at a time over a KV cache, returning the captured hidden
/// rows of chosen positions and the greedy next token, with marks to rewind to and a full reset.</summary>
/// <remarks>The real implementation is <see cref="Qwen3VlDuoIntentForward"/>; tests drive the protocol with a scripted stand-in.</remarks>
public interface IDuoIntentForward
{
    /// <summary>Width of a captured row.</summary>
    int HiddenSize { get; }

    /// <summary>Appends <paramref name="ids"/> (its placeholder runs filled from <paramref name="visuals"/>, in order) and returns the captured rows
    /// of <paramref name="selected"/> (positions within the segment), row-major, and the argmax of the logits after the last token.</summary>
    DuoIntentForwardResult Forward(int[] ids, IReadOnlyList<DuoIntentVisual> visuals, IReadOnlyList<int> selected);

    /// <summary>Where the stream stands now.</summary>
    Qwen3VlSessionMark Mark();

    /// <summary>Drops every token after <paramref name="mark"/>.</summary>
    void Rewind(Qwen3VlSessionMark mark);

    /// <summary>Drops every token.</summary>
    void Reset();
}
