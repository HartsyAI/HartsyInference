namespace HartsyInference.Audio.Models.Codecs.SpectroStream;

/// <summary>Decoder-side configuration of a SpectroStream codec (<c>magenta_rt.jax.spectrostream.SpectroStream.Config</c>):
/// RVQ codes to embeddings, a causal 2-D convolutional decoder from the embedding grid up to STFT bins, then an inverse
/// STFT that keeps DC and drops Nyquist. Ratios and multipliers are listed encoder-first, as upstream lists them.</summary>
public sealed record SpectroStreamConfig
{
    /// <summary>Audio sample rate in Hz.</summary>
    public required int SampleRate { get; init; }

    /// <summary>STFT frame (window) length in samples.</summary>
    public required int StftFrameLength { get; init; }

    /// <summary>STFT hop in samples.</summary>
    public required int StftFrameStep { get; init; }

    /// <summary>FFT length; equal to the frame length here.</summary>
    public required int FftLength { get; init; }

    /// <summary>Frequency bins the decoder produces (<c>FftLength / 2</c>: DC kept, Nyquist dropped).</summary>
    public required int NumBins { get; init; }

    /// <summary>Real channels the decoder produces: (real, imaginary) per audio channel.</summary>
    public required int NumChannels { get; init; }

    /// <summary>Per-block (time, frequency) downsampling ratios, encoder order.</summary>
    public required IReadOnlyList<(int Time, int Frequency)> Ratios { get; init; }

    /// <summary>Per-block channel multipliers, encoder order.</summary>
    public required IReadOnlyList<int> Mults { get; init; }

    /// <summary>Channels of the decoder's last block.</summary>
    public required int DecoderBaseDepth { get; init; }

    /// <summary>Square kernel size of the decoder's output convolution.</summary>
    public required int DecoderBaseKernel { get; init; }

    /// <summary>Decoder lookahead in token frames: that many frames of output are withheld (zeroed) at the start of a stream.</summary>
    public required int DecoderLookahead { get; init; }

    /// <summary>Channel groups that run the late blocks with shared weights (stereo halves), or 1.</summary>
    public required int ChannelSplits { get; init; }

    /// <summary>Block index (negative counts from the end) where the groups split off, upstream's <c>channel_recombo_block</c>.</summary>
    public required int ChannelRecomboBlock { get; init; }

    /// <summary>Embedding width of one token frame.</summary>
    public required int NumFeatures { get; init; }

    /// <summary>RVQ levels in the codebook table.</summary>
    public required int NumQuantizers { get; init; }

    /// <summary>Codewords per level.</summary>
    public required int CodebookSize { get; init; }

    /// <summary>Levels a decode may use (upstream's <c>truncation_level</c>).</summary>
    public required int RvqTruncation { get; init; }

    /// <summary>Gain before the 16-bit PCM rounding of the output, or null to return the decoder's floats unrounded.</summary>
    public float? OutputPcm16Gain { get; init; }

    /// <summary>Waveform samples per token frame, per audio channel.</summary>
    public int SamplesPerFrame => TimeStride * StftFrameStep;

    /// <summary>STFT frames per token frame.</summary>
    public int TimeStride
    {
        get
        {
            int stride = 1;
            foreach ((int time, _) in Ratios) stride *= time;
            return stride;
        }
    }

    /// <summary>Audio channels of the output.</summary>
    public int AudioChannels => NumChannels / 2;

    /// <summary>Magenta RealTime 3's codec (<c>stft_spectrostream_40ms_generic_48khz_stereo_config</c>): 48 kHz stereo,
    /// 25 token frames a second, 12 of 64 RVQ levels, output through the 16-bit grid at gain 0.5.</summary>
    public static SpectroStreamConfig MagentaRt3 { get; } = new()
    {
        SampleRate = 48000,
        StftFrameLength = 960,
        StftFrameStep = 480,
        FftLength = 960,
        NumBins = 480,
        NumChannels = 4,
        Ratios = [(1, 2), (1, 2), (1, 3), (1, 2), (1, 2), (2, 2), (2, 1)],
        Mults = [2, 1, 2, 1, 1, 2, 1],
        DecoderBaseDepth = 64,
        DecoderBaseKernel = 7,
        DecoderLookahead = 1,
        ChannelSplits = 2,
        ChannelRecomboBlock = -2,
        NumFeatures = 256,
        NumQuantizers = 64,
        CodebookSize = 1024,
        RvqTruncation = 12,
        OutputPcm16Gain = 0.5f,
    };
}
