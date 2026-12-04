using System.Globalization;
using System.Text;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>The text of Duo's Intent protocol: the system prompt, the ChatML turns and the user turn's video run.</summary>
/// <remarks>Transcribed from inclusionAI/Duo at 068e357: the prompt strings from <c>duo/models/realization/modules/intent_conditioning.py</c>
/// (<c>INTRO</c>, <c>EXPLICIT_SPEAK_INSTRUCTION</c>, <c>SPEECH_CUE</c>), the system message from
/// <c>duo/models/intent/streaming.py::system_prefix</c>,
/// the user turn from <c>next_intent_states</c>, and the ChatML layout from the adapter's <c>chat_template.jinja</c> for string contents
/// (sha256 3636d0f0…, pinned by the protocol manifest).</remarks>
public static class DuoIntentText
{
    public const string ImStart = "<|im_start|>";
    public const string ImEnd = "<|im_end|>";
    public const string VisionStart = "<|vision_start|>";
    public const string VisionEnd = "<|vision_end|>";
    public const string VideoPad = "<|video_pad|>";
    public const string Wait = "<wait>";
    public const string Speak = "<speak>";
    public const string Blank = "<blank>";

    /// <summary>Video frames per chunk and the frame rate of the chunk clock.</summary>
    public const int FramesPerChunk = 17;

    public const int Fps = 24;

    /// <summary>The system prompt's opening; its <c>&lt;chunk_160&gt;</c> is replaced by the manifest's chunk token.</summary>
    public const string Intro = "<chunk_160> You are the assistant in a real-time full-reciprocal video call.\n"
        + "The assistant's visual appearance and scene are described as follows:\n\"";

    /// <summary>The instruction after the description for a checkpoint with an explicit speak token (Duo 1.0 and 1.2).</summary>
    public const string ExplicitSpeakInstruction = "\"\nBegin every speaking chunk with <speak>. Output <wait> if the assistant is "
        + "waiting or continuing an unfinished utterance.\n";

    /// <summary>The cue whose rows, with the description's, are the shared Intent rows.</summary>
    public const string SpeechCue = "In this chunk, the assistant should say:";

    /// <summary>The system message content: intro, description, instruction, cue. The description is trimmed as upstream strips it.</summary>
    public static string SystemContent(string chunkToken, string description) =>
        Intro.Replace("<chunk_160>", chunkToken, StringComparison.Ordinal) + description + ExplicitSpeakInstruction + SpeechCue;

    /// <summary>ChatML for string contents: <c>&lt;|im_start|&gt;role\ncontent&lt;|im_end|&gt;\n</c> per message, then the generation
    /// prompt.</summary>
    public static string Render(IEnumerable<DuoIntentMessage> messages, bool generationPrompt)
    {
        StringBuilder text = new();
        foreach (DuoIntentMessage message in messages)
        {
            text.Append(ImStart).Append(message.Role).Append('\n').Append(message.Content).Append(ImEnd).Append('\n');
        }
        if (generationPrompt) text.Append(ImStart).Append("assistant\n");
        return text.ToString();
    }

    /// <summary>The user turn's video run for chunk <paramref name="globalIndex"/>: per temporal patch its timestamp, then the vision start,
    /// <paramref name="tokensPerPatch"/> placeholders and the vision end.</summary>
    public static string UserVideo(int globalIndex, int temporalPatches, int tokensPerPatch)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(globalIndex);
        ArgumentOutOfRangeException.ThrowIfLessThan(temporalPatches, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(tokensPerPatch, 1);
        int start = globalIndex * FramesPerChunk, stop = start + FramesPerChunk;
        StringBuilder text = new();
        for (int j = 0; j < temporalPatches; j++)
        {
            text.Append(Timestamp(start, stop, j)).Append(VisionStart);
            for (int i = 0; i < tokensPerPatch; i++) text.Append(VideoPad);
            text.Append(VisionEnd);
        }
        return text.ToString();
    }

    /// <summary>The timestamp of temporal patch <paramref name="patch"/> of a chunk: upstream's
    /// <c>f"&lt;{round(min(start + 2j + 1, stop - 1) * 1000 / 24) / 1000:.1f} seconds&gt;"</c>, each patch observed at its last frame.</summary>
    /// <remarks>Python formats the double <c>ms / 1000</c> to one decimal by rounding its exact binary value half to even. .NET's "F1" rounds
    /// a tie away from zero, which differs only when the double is an exact tie (x.25, x.75), so the digit is chosen here from the exact
    /// value instead.</remarks>
    public static string Timestamp(int frameStart, int frameStop, int patch)
    {
        int frame = Math.Min(frameStart + (2 * patch) + 1, frameStop - 1);
        double ms = Math.Round(frame * 1000.0 / Fps, MidpointRounding.ToEven);
        return "<" + PythonFixed1(ms / 1000.0) + " seconds>";
    }

    /// <summary>Python's <c>format(value, ".1f")</c> for a non-negative finite double: the exact binary value rounded half to even.</summary>
    internal static string PythonFixed1(double value)
    {
        if (!double.IsFinite(value) || value < 0) throw new ArgumentOutOfRangeException(nameof(value));
        // .NET Core 3.0 and later print the exact digits of a double; 40 places reach far past where a tie could be decided.
        string exact = value.ToString("F40", CultureInfo.InvariantCulture);
        int dot = exact.IndexOf('.');
        string whole = exact[..dot];
        int tenth = exact[dot + 1] - '0';
        string rest = exact[(dot + 2)..];
        bool beyondFive = rest[1..].TrimEnd('0').Length > 0;
        bool up = rest[0] > '5' || (rest[0] == '5' && (beyondFive || tenth % 2 == 1));
        decimal result = decimal.Parse(whole + "." + tenth, CultureInfo.InvariantCulture) + (up ? 0.1m : 0m);
        return result.ToString("F1", CultureInfo.InvariantCulture);
    }
}
