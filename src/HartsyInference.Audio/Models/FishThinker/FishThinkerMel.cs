using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.FishThinker;

/// <summary>Non-centered 16 kHz Thinker features. Each available block has its own dynamic range.</summary>
internal static class FishThinkerMel
{
    private const int Bins = 128;
    private const int PadMultiple = 640;
    private static readonly MelSpectrogramExtractor Streaming = new(MelSpectrogramExtractor.WhisperConfig(Bins) with
    {
        Center = false, DropLastStftFrame = false
    });
    private static readonly MelSpectrogramExtractor Final = new(MelSpectrogramExtractor.WhisperConfig(Bins) with
    {
        Center = false
    });

    /// <summary>Complete blocks borrow the STFT overhang from the next block. Only the last block pads and drops a frame.</summary>
    internal static Tensor Extract(ReadOnlySpan<float> samples, bool isFinal)
    {
        (MelSpectrogramExtractor extractor, int length) = Layout(samples.Length, isFinal);
        Tensor mel = new(new TensorShape(Bins, extractor.OutputFrames(length)), DType.F32);
        try
        {
            extractor.ComputeZeroPadded(samples, length, mel.AsSpan<float>());
            return mel;
        }
        catch
        {
            mel.Dispose();
            throw;
        }
    }

    internal static int FrameCount(int samples, bool isFinal)
    {
        (MelSpectrogramExtractor extractor, int length) = Layout(samples, isFinal);
        return extractor.OutputFrames(length);
    }

    private static (MelSpectrogramExtractor, int) Layout(int samples, bool isFinal)
    {
        const int window = FishThinkerAudioEncoder.StepSamples + FishThinkerAudioEncoder.Lookahead;
        if (isFinal ? samples > window : samples != window)
        {
            throw new ArgumentException("Expected 16,240 samples for a continuing block or up to 16,240 for the final block.", nameof(samples));
        }
        int length = isFinal ? Math.Max(1, (samples + PadMultiple - 1) / PadMultiple) * PadMultiple : window;
        return (isFinal ? Final : Streaming, length);
    }
}
