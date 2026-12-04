using HartsyInference.Audio.Models.Whisper;

namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>Qwen3-ASR audio tower (<c>thinker_config.audio_config</c>): a three-layer stride-2 Conv2D stem over 100-frame mel
/// chunks, Whisper-style pre-norm layers, <c>ln_post</c> and a two-layer GELU projection to the text width.</summary>
public sealed record Qwen3AsrAudioConfig
{
    /// <summary>Mel bins of the Whisper front end.</summary>
    public required int NumMelBins { get; init; }

    /// <summary>Channels of the Conv2D stem (<c>downsample_hidden_size</c>).</summary>
    public required int DownsampleHiddenSize { get; init; }

    /// <summary>Tower width (<c>d_model</c>).</summary>
    public required int DModel { get; init; }

    /// <summary>Attention heads.</summary>
    public required int Heads { get; init; }

    /// <summary>Feed-forward inner width.</summary>
    public required int FfnDim { get; init; }

    /// <summary>Encoder layers.</summary>
    public required int Layers { get; init; }

    /// <summary>Half a conv chunk: the stem runs on chunks of <c>2 * NWindow</c> mel frames, positions restarting in each.</summary>
    public required int NWindow { get; init; }

    /// <summary>Mel frames per attention window on the windowed (flash-attention) path.</summary>
    public required int NWindowInfer { get; init; }

    /// <summary>Projection width, equal to the text hidden size.</summary>
    public required int OutputDim { get; init; }

    /// <summary>Rows of the sinusoidal position table.</summary>
    public int MaxSourcePositions { get; init; } = 1_500;

    /// <summary>Layer-norm epsilon (torch default).</summary>
    public float LayerNormEps { get; init; } = 1e-5f;

    /// <summary>Mel frames per conv chunk.</summary>
    public int ChunkFrames => 2 * NWindow;

    /// <summary>Frequency rows left after the three stride-2 convs; <c>conv_out</c> reads <c>DownsampleHiddenSize</c> times this.</summary>
    public int ConvFrequencyRows => Stem(NumMelBins);

    /// <summary>Audio tokens a full conv chunk yields.</summary>
    public int TokensPerChunk => Stem(ChunkFrames);

    /// <summary>Length after one stride-2, pad-1, kernel-3 conv: <c>(n - 1) / 2 + 1</c>.</summary>
    public static int ConvOut(int n) => n < 1 ? 0 : (n - 1) / 2 + 1;

    /// <summary>Length after the three-conv stem.</summary>
    public static int Stem(int n) => ConvOut(ConvOut(ConvOut(n)));

    /// <summary>Audio tokens (and <c>&lt;|audio_pad|&gt;</c> placeholders) for <paramref name="melFrames"/> frames, upstream's
    /// <c>_get_feat_extract_output_lengths</c>: whole chunks give <see cref="TokensPerChunk"/> each and the tail its stem length.</summary>
    public int AudioTokens(int melFrames)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(melFrames);
        return melFrames / ChunkFrames * TokensPerChunk + Stem(melFrames % ChunkFrames);
    }

    /// <summary>The Whisper layer configuration the shared encoder block is built from.</summary>
    internal WhisperConfig ToWhisperLayerConfig() => new()
    {
        NumMelBins = NumMelBins,
        HiddenSize = DModel,
        NumHeads = Heads,
        IntermediateSize = FfnDim,
        EncoderLayers = Layers,
        LayerNormEps = LayerNormEps,
    };

    /// <summary>Throws when the dimensions cannot form a tower.</summary>
    public void Validate()
    {
        if (NumMelBins < 1 || DownsampleHiddenSize < 1 || DModel < 4 || Heads < 1 || FfnDim < 1 || Layers < 1 || NWindow < 1
            || OutputDim < 1 || MaxSourcePositions < 1)
        {
            throw new ArgumentException("Every Qwen3-ASR audio-tower dimension must be positive.");
        }
        if (DModel % Heads != 0 || DModel % 2 != 0)
        {
            throw new ArgumentException($"d_model {DModel} must be even and divisible by the {Heads} heads.");
        }
        if (NWindowInfer < ChunkFrames || NWindowInfer % ChunkFrames != 0)
        {
            throw new ArgumentException($"n_window_infer {NWindowInfer} must be a whole number of {ChunkFrames}-frame chunks.");
        }
        if (TokensPerChunk > MaxSourcePositions)
        {
            throw new ArgumentException($"A chunk's {TokensPerChunk} tokens exceed the {MaxSourcePositions} position rows.");
        }
    }
}
