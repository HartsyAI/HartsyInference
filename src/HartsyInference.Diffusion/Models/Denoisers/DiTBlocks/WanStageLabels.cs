namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>The <see cref="Core.Backends.StageProfiler"/> labels the Wan block and the frame-wise forward record under
/// <c>diagnostics.stageProfile</c>, as <c>prefix.stage</c>. One place, so a reader of the snapshot matches what the scopes write.</summary>
internal static class WanStageLabels
{
    /// <summary>Prefix of the Wan block's stages.</summary>
    public const string Block = "wan";

    /// <summary>Self-attention: projections, QK norm, RoPE, the K/V rewrite, the attention call and the output projection.</summary>
    public const string SelfAttention = "selfAttn";

    /// <summary>Cross-attention to the text context, the text K/V projection included when no cache serves it.</summary>
    public const string CrossAttention = "crossAttn";

    /// <summary>The feed-forward branch.</summary>
    public const string Ffn = "ffn";

    /// <summary>Prefix of the frame-wise stages.</summary>
    public const string FrameWise = "frameWise";

    /// <summary>The frame cache's slot write and prefix join for one block (inside <see cref="SelfAttention"/>).</summary>
    public const string KvAppend = "kvAppend";

    /// <summary>The projected text context of a frame-wise forward (built once per prompt, then a cache hit).</summary>
    public const string TextContext = "textContext";

    /// <summary>The attention call of a token-major attention (<c>AttentionLayer</c> records it; on CUDA, Wan's self-attention).</summary>
    public const string SdpaTokenMajor = "attention.sdpaTokenMajor";

    /// <summary>The attention call of a head-major attention (<c>AttentionLayer</c> records it; Wan's text cross-attention).</summary>
    public const string SdpaHeadMajor = "attention.sdpaHeadMajor";

    /// <summary>The full label of <paramref name="prefix"/> and <paramref name="stage"/>, as the profiler records it.</summary>
    public static string Label(string prefix, string stage) => string.Concat(prefix, ".", stage);
}
