namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>The shape of a Magenta RT depthformer (upstream <c>MagentaRTA2A.depthformer_config</c>): a streaming encoder over the
/// per-frame conditioning tokens, a temporal decoder that attends to its own past frames and to the encoder output, and a
/// depth decoder that predicts the frame's codebooks one after another.</summary>
/// <remarks>Input ids arrive with upstream's offsets already applied: a data token of a channel that has a mask id is
/// stored at <c>token + reserved + 1</c> and its mask at <c>reserved</c>; a classifier-free-guidance token at
/// <c>token + reserved</c>.</remarks>
public sealed record MagentaDepthformerConfig
{
    /// <summary>The encoder stack.</summary>
    public required MagentaStackSpec Encoder { get; init; }

    /// <summary>The temporal decoder stack; its width is the encoder's, which its cross-attention reads.</summary>
    public required MagentaStackSpec Temporal { get; init; }

    /// <summary>The depth decoder stack.</summary>
    public required MagentaStackSpec Depth { get; init; }

    /// <summary>Past frames the encoder self-attention sees besides the current one.</summary>
    public required int EncoderPast { get; init; }

    /// <summary>Past frames the temporal self-attention sees besides the current one.</summary>
    public required int TemporalPast { get; init; }

    /// <summary>Past encoder frames the temporal cross-attention sees besides the current one.</summary>
    public required int CrossPast { get; init; }

    /// <summary>Style (MusicCoCa) levels fed per frame: the first input channels.</summary>
    public required int StyleLevels { get; init; }

    /// <summary>Style levels the dequantizer table holds rows for.</summary>
    public required int StyleTableLevels { get; init; }

    /// <summary>Ids per style level, reserved and mask ids included.</summary>
    public required int StyleVocab { get; init; }

    /// <summary>Width of a style embedding before its projection to the encoder width.</summary>
    public required int StyleEmbedding { get; init; }

    /// <summary>Ids per remaining input channel (input audio levels, role, then the guidance tokens), in channel order.</summary>
    public required IReadOnlyList<int> RegularVocab { get; init; }

    /// <summary>Input audio levels: the first regular channels.</summary>
    public required int AudioInputLevels { get; init; }

    /// <summary>Codebooks per output frame.</summary>
    public required int Codebooks { get; init; }

    /// <summary>Codes per codebook.</summary>
    public required int CodebookSize { get; init; }

    /// <summary>Ids before the first code of codebook 0; id 0 is the start-of-sequence frame.</summary>
    public int ReservedTokens { get; init; } = 6;

    /// <summary>The id every codebook of the start frame holds.</summary>
    public int StartId { get; init; }

    /// <summary>Depth logits are capped at <c>cap · tanh(x / cap)</c>.</summary>
    public float LogitCap { get; init; } = 30f;

    /// <summary>The largest rate of the temporal self-attention's distance-aware weighting, approached far from the query.</summary>
    public float DistanceDropRate { get; init; } = 0.999f;

    /// <summary>The default decay of that weighting per frame of distance.</summary>
    public float DistanceDropAlpha { get; init; } = 0.9f;

    /// <summary>Epsilon of every RMS and layer norm.</summary>
    public float NormEpsilon { get; init; } = 1e-6f;

    /// <summary>Longest RoPE wavelength.</summary>
    public float RopeWavelength { get; init; } = 10000f;

    /// <summary>Magenta RealTime 3 base (<c>mrt3_base</c>): 10-layer encoder and temporal decoder of 3072, a 6-layer depth decoder
    /// of 1024, windows of 50 past frames, 12 style levels, 8 input audio levels, role and three guidance channels, and 12
    /// output codebooks of 1024.</summary>
    public static MagentaDepthformerConfig Base { get; } = new()
    {
        Encoder = new MagentaStackSpec(10, 3072, 8192, 24, 128),
        Temporal = new MagentaStackSpec(10, 3072, 8192, 24, 128),
        Depth = new MagentaStackSpec(6, 1024, 4096, 8, 128),
        EncoderPast = 50,
        TemporalPast = 50,
        CrossPast = 50,
        StyleLevels = 12,
        StyleTableLevels = 12,
        StyleVocab = 1031,
        StyleEmbedding = 768,
        RegularVocab = [1031, 1031, 1031, 1031, 1031, 1031, 1031, 1031, 14, 32, 27, 32],
        AudioInputLevels = 8,
        Codebooks = 12,
        CodebookSize = 1024,
    };

    /// <summary>The SpectroStream code of each level for silent audio (upstream <c>SILENT_SPECTROSTREAM_TOKENS</c>).</summary>
    public static IReadOnlyList<int> SilentCodes { get; } =
        [681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6, 610, 299, 1009, 348];

    /// <summary>Ids of the output vocabulary: the reserved ids and every codebook's codes.</summary>
    public int OutputVocab => ReservedTokens + (Codebooks * CodebookSize);

    /// <summary>Input ids per frame: the style levels, then the regular channels.</summary>
    public int InputChannels => StyleLevels + RegularVocab.Count;

    /// <summary>Rows of the regular embedding table: every channel's ids, rounded up to a multiple of 128 as upstream allocates it.</summary>
    public int RegularRows => (RegularVocab.Sum() + 127) / 128 * 128;

    /// <summary>The input id of a masked channel (upstream's dropout token).</summary>
    public int MaskedInputId => ReservedTokens;

    /// <summary>The input id of data token <paramref name="token"/> on a channel that has a mask id, or the mask id for a
    /// negative token.</summary>
    public int DataInputId(int token) => token < 0 ? MaskedInputId : token + ReservedTokens + 1;

    /// <summary>The row of the regular embedding table that input <paramref name="id"/> of regular channel
    /// <paramref name="channel"/> reads: the channel's own block starts after every earlier channel's ids.</summary>
    public int RegularRow(int channel, int id)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(channel);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(channel, RegularVocab.Count);
        ArgumentOutOfRangeException.ThrowIfNegative(id);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(id, RegularVocab[channel]);
        int offset = 0;
        for (int c = 0; c < channel; c++) offset += RegularVocab[c];
        return offset + id;
    }

    /// <summary>The first id of codebook <paramref name="codebook"/>; its codes are the next <see cref="CodebookSize"/> ids.</summary>
    public int CodebookStart(int codebook) => ReservedTokens + (codebook * CodebookSize);
}
