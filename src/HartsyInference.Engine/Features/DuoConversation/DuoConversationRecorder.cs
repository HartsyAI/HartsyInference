using System.Globalization;
using System.Text;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>Runs a scripted conversation to the end and writes it as it goes: every published frame as <c>frame_NNNN.png</c>, one line per chunk in
/// <c>chunks.tsv</c> (decision, texts and the per-phase times against the 0.708 s clock), then the soundtrack (<c>audio.wav</c>) and the muxed
/// <c>video.mp4</c>. The CLI's offline route; the HTTP routes return each chunk instead.</summary>
public static class DuoConversationRecorder
{
    /// <summary>The chunk table's header.</summary>
    public const string TableHeader =
        "chunk\tdecision\tsource\tinterrupted\tuser_text\tassistant_text\t"
        + "asr_ms\tintent_ms\tdenoise_ms\tdecode_ms\twall_ms\tend_to_end_ms\treal_time_factor";

    /// <summary>Pushes <paramref name="turns"/>, pulls chunks until the conversation waits with nothing queued (or <paramref name="maxChunks"/> ran),
    /// ends it, and writes everything under <paramref name="directory"/>, which must be new or empty (leftover frames would join the video). A
    /// cancelled run stops at the chunk it was in and still writes the soundtrack and the video of the chunks before it.</summary>
    /// <exception cref="ArgumentException">The directory holds files.</exception>
    /// <param name="onChunk">Called after each chunk is written, for progress.</param>
    /// <param name="ffmpegPath">The executable the MP4 is muxed with.</param>
    public static DuoConversationRecord Run(DuoConversationSession session, IReadOnlyList<DuoUserTurn> turns, string directory, int maxChunks,
        Action<DuoConversationChunk>? onChunk = null, string ffmpegPath = "ffmpeg", CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(turns);
        ArgumentException.ThrowIfNullOrEmpty(directory);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxChunks);
        if (Directory.Exists(directory) && Directory.EnumerateFileSystemEntries(directory).Any())
        {
            throw new ArgumentException($"'{directory}' is not empty; a conversation is written to a new or empty folder.", nameof(directory));
        }
        Directory.CreateDirectory(directory);
        bool cancelled = false;
        try
        {
            foreach (DuoUserTurn turn in turns)
            {
                session.Push(turn, cancel);
            }
        }
        catch (OperationCanceledException)
        {
            cancelled = true;
        }

        StringBuilder table = new(TableHeader + "\n");
        List<float[]> audio = [];
        List<DuoChunkTimings> timings = [];
        int frames = 0, width = 0, height = 0;
        void Publish(IReadOnlyList<DuoDecodedBlock> video, float[] sound)
        {
            foreach (DuoDecodedBlock block in video)
            {
                int bytes = block.Width * block.Height * 3;
                (width, height) = (block.Width, block.Height);
                for (int f = 0; f < block.Frames; f++)
                {
                    FrameWriter.WriteFrame(directory, frames++, block.Rgb.AsSpan(f * bytes, bytes).ToArray(), block.Width, block.Height);
                }
            }
            if (sound.Length > 0)
            {
                audio.Add(sound);
            }
        }

        while (!cancelled && timings.Count < maxChunks)
        {
            DuoConversationChunk? chunk;
            try
            {
                chunk = session.Next(cancel: cancel);
            }
            catch (OperationCanceledException)
            {
                cancelled = true;
                break;
            }
            if (chunk is null)
            {
                break;
            }
            Publish(chunk.Video, chunk.Audio);
            timings.Add(chunk.Timings);
            DuoChunkTimings t = chunk.Timings;
            table.Append(CultureInfo.InvariantCulture,
                $"{chunk.Index}\t{(chunk.Speak ? "speak" : "wait")}\t{chunk.DecisionSource}\t{chunk.Interrupted}\t")
                .Append(CultureInfo.InvariantCulture, $"{Clean(chunk.UserText)}\t{Clean(chunk.Text)}\t")
                .Append(CultureInfo.InvariantCulture,
                $"{t.RecognitionMilliseconds:F1}\t{t.IntentMilliseconds:F1}\t{t.DenoiseMilliseconds:F1}\t")
                .Append(CultureInfo.InvariantCulture, $"{t.DecodeMilliseconds:F1}\t{t.WallMilliseconds:F1}\t")
                .Append(CultureInfo.InvariantCulture, $"{t.EndToEndMilliseconds:F1}\t{t.RealTimeFactor:F2}\n");
            File.WriteAllText(Path.Combine(directory, "chunks.tsv"), table.ToString());
            onChunk?.Invoke(chunk);
        }
        // Capped only when the cap cut something: a conversation that ends exactly at the cap was not stopped by it.
        bool capped = !cancelled && timings.Count >= maxChunks && !session.Waiting;
        if (!cancelled)
        {
            DuoStreamOutput end = session.End();
            Publish(end.Video, end.Audio);
        }
        AudioBuffer? track = audio.Count == 0 ? null : DuoConversationSession.Soundtrack(audio);
        VideoOutputWriter.Written written = VideoOutputWriter.Finish(directory, track, DuoCodecSpec.Fps, ffmpegPath);
        return new DuoConversationRecord(directory, written.Mp4Path, timings.Count, frames, width, height, capped, session.EndReason, timings)
        {
            Cancelled = cancelled,
        };
    }

    private static string Clean(string text) => text.Replace('\t', ' ').Replace('\n', ' ').Replace('\r', ' ');
}
