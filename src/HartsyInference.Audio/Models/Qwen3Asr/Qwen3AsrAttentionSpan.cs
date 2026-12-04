namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>Which audio rows a Qwen3-ASR audio-tower row attends to. Upstream's choice depends on the attention backend it
/// loads with, and the two agree for clips of up to <c>n_window_infer</c> mel frames (8 s on the released checkpoints).</summary>
public enum Qwen3AsrAttentionSpan
{
    /// <summary>Every row of the clip: upstream's eager and SDPA paths (the transformers default, and what Duo's
    /// <c>duo/preprocessing/speech.py</c> loads), whose encoder passes no attention mask.</summary>
    Full,

    /// <summary>Rows within the same <c>n_window_infer</c>-frame window: upstream's flash-attention varlen path.</summary>
    Windowed,
}
