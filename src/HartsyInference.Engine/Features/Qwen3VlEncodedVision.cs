using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Features;

/// <summary>The vision blocks of one image or video, encoded by <see cref="Qwen3VlChatModel"/>, in prompt order. Owns the tower's output
/// tensors: keep it alive until the forward that reads <see cref="Blocks"/> has run, then dispose it.</summary>
public sealed class Qwen3VlEncodedVision : IDisposable
{
    private readonly List<Tensor> _owned;
    private int _disposed;

    internal Qwen3VlEncodedVision(IReadOnlyList<Qwen3VlVisualFeatures> blocks, List<Tensor> owned)
    {
        Blocks = blocks;
        _owned = owned;
    }

    /// <summary>One entry per vision block: a still image is one block, a video one per temporal patch.</summary>
    public IReadOnlyList<Qwen3VlVisualFeatures> Blocks { get; }

    /// <summary>The placeholder count of each block (every block of one video has the same).</summary>
    public int TokensPerBlock => Blocks.Count == 0 ? 0 : Blocks[0].Tokens;

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (Tensor t in _owned) t.Dispose();
    }
}
