namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>The span of a recording that holds speech, on the 24 fps clock (upstream's <c>speech_crop</c>).</summary>
/// <param name="FrameStart">First frame.</param>
/// <param name="FrameStop">One past the last frame.</param>
/// <param name="Chunks">17-frame chunks covering the span (the last padded).</param>
public sealed record DuoSpeechCrop(int FrameStart, int FrameStop, int Chunks)
{
    /// <summary>Start in seconds.</summary>
    public double Start => FrameStart / 24.0;

    /// <summary>End in seconds.</summary>
    public double End => FrameStop / 24.0;

    /// <summary>Frames in the span.</summary>
    public int Frames => FrameStop - FrameStart;

    /// <summary>Frames after padding to whole chunks.</summary>
    public int OutputFrames => Chunks * DuoIntentText.FramesPerChunk;
}
