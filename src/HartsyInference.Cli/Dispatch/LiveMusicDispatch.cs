using System.Diagnostics;
using System.Globalization;
using HartsyInference.Audio.Io;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Cli.Dispatch;

/// <summary><c>hartsy live-music</c>: renders a live music stream to a WAV, changing the style at the times a schedule gives, as a
/// listener would while it plays.</summary>
internal static class LiveMusicDispatch
{
    /// <summary>Seconds rendered when <c>--seconds</c> is not given.</summary>
    internal const double DefaultSeconds = 30;

    /// <summary>The longest render: the whole render is held in memory, about 3.5 GB for an hour with its copies and the WAV.</summary>
    internal const double MaxSeconds = 3600;

    /// <summary>Joins the <c>--then</c> entries in the parameter bag; a prompt cannot hold a line break.</summary>
    internal const char ScheduleSeparator = '\n';

    /// <summary>One style change: the second it lands at and its text.</summary>
    internal readonly record struct StyleChange(double Seconds, string Prompt);

    /// <summary>Parses <c>SECONDS:prompt</c>, such as <c>15:a jazz piano trio</c>.</summary>
    internal static StyleChange ParseChange(string entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        int colon = entry.IndexOf(':');
        if (colon <= 0 || !double.TryParse(entry.AsSpan(0, colon), NumberStyles.Float, CultureInfo.InvariantCulture, out double seconds)
            || !(seconds >= 0) || double.IsInfinity(seconds) || string.IsNullOrWhiteSpace(entry[(colon + 1)..])
            || entry.Contains(ScheduleSeparator, StringComparison.Ordinal))
        {
            throw new ArgumentException($"'{entry}' is not a style change: write SECONDS:prompt, such as 15:a jazz piano trio.");
        }
        return new StyleChange(seconds, entry[(colon + 1)..].Trim());
    }

    /// <summary>Refuses a length that is not positive or is over <see cref="MaxSeconds"/>.</summary>
    internal static void CheckSeconds(double seconds)
    {
        if (!(seconds > 0) || seconds > MaxSeconds)
        {
            throw new ArgumentException($"--seconds must be above 0 and at most {MaxSeconds:F0}.");
        }
    }

    /// <summary>The schedule in the parameter bag, in time order.</summary>
    internal static IReadOnlyList<StyleChange> Schedule(ParamState parameters) =>
        parameters.GetStringOrNull("then") is { Length: > 0 } joined
            ? [.. joined.Split(ScheduleSeparator, StringSplitOptions.RemoveEmptyEntries).Select(ParseChange).OrderBy(c => c.Seconds)]
            : [];

    /// <summary>Use the same opening settings before model acquisition and when starting the stream.</summary>
    internal static LiveMusicRequest Request(string prompt, ParamState parameters) => new()
    {
        Memory = parameters.Memory,
        Prompt = string.IsNullOrWhiteSpace(prompt) ? null : prompt,
        Seed = parameters.GetInt("seed", 0),
        Temperature = parameters.GetFloatOrNull("temperature"),
        TopK = parameters.GetIntOrNull("top-k"),
        StyleGuidance = parameters.GetFloatOrNull("style-guidance"),
    };

    /// <summary>Opens a stream with <paramref name="prompt"/> as its first style, renders <c>seconds</c> of it one frame at a time with
    /// the schedule applied at frame boundaries, and returns the WAV with the time per frame.</summary>
    public static async Task<GeneratedArtifact> RenderAsync(IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters,
        bool quiet, CancellationToken cancel)
    {
        double seconds = parameters.GetDoubleOrNull("seconds") ?? DefaultSeconds;
        CheckSeconds(seconds);
        IReadOnlyList<StyleChange> schedule = Schedule(parameters);
        LiveMusicRequest request = Request(prompt, parameters);
        Stopwatch open = Stopwatch.StartNew();
        using ILiveMusicSession session = await engine.LiveMusic.OpenAsync(spec, request, cancel).ConfigureAwait(false);
        double openSeconds = open.Elapsed.TotalSeconds;

        double frameSeconds = session.FrameSamples / (double)session.SampleRate;
        int frames = (int)Math.Ceiling(seconds / frameSeconds);
        int perFrame = session.FrameSamples * session.Channels;
        float[] audio = new float[(long)frames * perFrame];
        ConsoleStepProgress? progress = quiet ? null : new ConsoleStepProgress("frame");
        Stopwatch run = Stopwatch.StartNew();
        int next = 0;
        try
        {
            for (int f = 0; f < frames; f++)
            {
                cancel.ThrowIfCancellationRequested();
                while (next < schedule.Count && schedule[next].Seconds <= f * frameSeconds)
                {
                    session.SetStyle(schedule[next].Prompt);
                    next++;
                }
                session.Generate(1, audio.AsSpan((int)((long)f * perFrame), perFrame));
                progress?.Report(new StepPreview { Step = f + 1, TotalSteps = frames });
            }
        }
        finally
        {
            progress?.Finish();
        }
        double perFrameMs = run.Elapsed.TotalMilliseconds / frames;
        double realTime = perFrameMs / 1000 / frameSeconds;

        float[][] channels = Deinterleave(audio, session.Channels);
        GeneratedArtifact artifact = new()
        {
            Kind = ArtifactKind.Audio,
            Extension = "wav",
            FileBytes = WavFile.Encode(channels, session.SampleRate, WavSampleFormat.Pcm16),
            SlugHint = request.Prompt,
            Text = string.Create(CultureInfo.InvariantCulture,
                $"{frames * frameSeconds:F1}s at {session.SampleRate} Hz, {frames} frames, {perFrameMs:F1} ms per "
                + $"{frameSeconds * 1000:F0} ms frame (real-time factor {realTime:F2}; open {openSeconds:F1} s), {next} style change(s)")
                + (next < schedule.Count ? $"; {schedule.Count - next} change(s) after the end were not applied" : ""),
        };
        artifact.Meta["seconds"] = (frames * frameSeconds).ToString("F2", CultureInfo.InvariantCulture);
        artifact.Meta["sample_rate"] = session.SampleRate.ToString(CultureInfo.InvariantCulture);
        artifact.Meta["frames"] = frames.ToString(CultureInfo.InvariantCulture);
        artifact.Meta["ms_per_frame"] = perFrameMs.ToString("F1", CultureInfo.InvariantCulture);
        artifact.Meta["real_time_factor"] = realTime.ToString("F3", CultureInfo.InvariantCulture);
        return artifact;
    }

    private static float[][] Deinterleave(float[] audio, int channels)
    {
        int length = audio.Length / channels;
        float[][] split = new float[channels][];
        for (int c = 0; c < channels; c++)
        {
            split[c] = new float[length];
            for (int i = 0; i < length; i++)
            {
                split[c][i] = audio[(i * channels) + c];
            }
        }
        return split;
    }
}
