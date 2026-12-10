namespace HartsyInference.Audio.Tests.Qwen3Asr;

/// <summary>The one-class bound on a Qwen3-ASR word time. A time is a timestamp class times 80 ms over 1000, rounded to three decimals, so two
/// times one class apart can differ by a hair over 0.080 in doubles (2.4 - 2.32); they are compared in whole milliseconds.</summary>
internal static class WordTimeBound
{
    /// <summary>One timestamp class.</summary>
    public const int OneClassMs = 80;

    /// <summary>Whether <paramref name="seconds"/> lies within one class of <paramref name="referenceSeconds"/>.</summary>
    public static bool WithinOneClass(double seconds, double referenceSeconds) =>
        Math.Abs(Math.Round((seconds - referenceSeconds) * 1000)) <= OneClassMs;
}
