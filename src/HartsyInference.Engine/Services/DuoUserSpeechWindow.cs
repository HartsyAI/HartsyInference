using System.Diagnostics;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>The chunk-session bookkeeping every <see cref="IDuoUserSpeechTranscriber"/> shares: it keeps the last
/// <see cref="DuoUserSpeechOptions.ContextChunks"/> chunks, has a recogniser re-decode them at every step, places the timed words
/// on the session timeline, and commits a word once its end is <see cref="DuoUserSpeechOptions.HoldBackSeconds"/> behind the
/// newest audio, never reporting it twice.</summary>
internal sealed class DuoUserSpeechWindow
{
    // A later decode times the same word a little differently; the same text starting within this is the same word.
    private const double SameWordToleranceSeconds = 0.5;

    private const int FrameSamples = IDuoUserSpeechTranscriber.SampleRate / 50;

    private const float RelativeVoicedLevel = 0.1f;

    private sealed record ContextChunk(int Index, long StartSample, float[] Samples, float Rms);

    private readonly DuoUserSpeechOptions _options;
    private readonly Func<float[], IReadOnlyList<WordSegment>> _decode;
    private readonly bool _trimSilence;
    private readonly bool _isStandIn;
    private readonly string _source;
    private readonly string _model;
    private readonly Queue<ContextChunk> _context = new();
    private readonly List<DuoUserSpeechWord> _pending = [];
    private long _totalSamples;
    private int _chunkCount;
    private double _committedUntil;
    private string _lastCommittedText = string.Empty;
    private double _lastCommittedStart;
    private bool _anyCommitted;

    /// <summary>Steps <paramref name="decode"/> (the words of an audio buffer, timed from its first sample) over the session.
    /// <paramref name="trimSilence"/> moves word edges off silent frames, for recognisers whose times run into pauses.</summary>
    public DuoUserSpeechWindow(DuoUserSpeechOptions options, Func<float[], IReadOnlyList<WordSegment>> decode, bool trimSilence,
        bool isStandIn, string source, string model)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(decode);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        options.Validate();
        _options = options;
        _decode = decode;
        _trimSilence = trimSilence;
        _isStandIn = isStandIn;
        _source = source;
        _model = model;
    }

    /// <inheritdoc cref="IDuoUserSpeechTranscriber.Step"/>
    public DuoUserSpeechChunk Step(ReadOnlySpan<float> chunkPcm)
    {
        if (chunkPcm.Length is < IDuoUserSpeechTranscriber.MinChunkSamples or > IDuoUserSpeechTranscriber.MaxChunkSamples)
        {
            throw new ArgumentException($"A chunk is {IDuoUserSpeechTranscriber.MinChunkSamples} or "
                + $"{IDuoUserSpeechTranscriber.MaxChunkSamples} samples (0.708 s at 16 kHz), not {chunkPcm.Length}.", nameof(chunkPcm));
        }
        long started = Stopwatch.GetTimestamp();
        ContextChunk chunk = new(_chunkCount, _totalSamples, chunkPcm.ToArray(), Rms(chunkPcm));
        float[] audio = ContextAudio(chunk, out long contextStart, out bool silent);
        IReadOnlyList<WordSegment> timed = silent ? [] : _decode(audio);

        // The decode returned, so the session moves on; a failed one leaves it where it was.
        _context.Enqueue(chunk);
        while (_context.Count > _options.ContextChunks)
        {
            _context.Dequeue();
        }
        _totalSamples += chunk.Samples.Length;
        _chunkCount++;
        List<DuoUserSpeechWord> heard = Place(timed, audio, contextStart);

        double windowEnd = _totalSamples / (double)IDuoUserSpeechTranscriber.SampleRate;
        List<DuoUserSpeechWord> newlyFinal = [];
        _pending.Clear();
        bool held = false;
        for (int i = FirstUncommitted(heard); i < heard.Count; i++)
        {
            DuoUserSpeechWord word = heard[i];
            held |= word.EndSeconds > windowEnd - _options.HoldBackSeconds;
            if (held)
            {
                _pending.Add(word);
                continue;
            }
            DuoUserSpeechWord committed = word with { IsFinal = true };
            Commit(committed);
            newlyFinal.Add(committed);
        }

        List<DuoUserSpeechWord> inChunk = [];
        foreach (DuoUserSpeechWord word in newlyFinal)
        {
            if (word.ChunkIndex == chunk.Index)
            {
                inChunk.Add(word);
            }
        }
        foreach (DuoUserSpeechWord word in _pending)
        {
            if (word.ChunkIndex == chunk.Index)
            {
                inChunk.Add(word);
            }
        }
        return new DuoUserSpeechChunk
        {
            ChunkIndex = chunk.Index,
            StartSeconds = chunk.StartSample / (double)IDuoUserSpeechTranscriber.SampleRate,
            EndSeconds = windowEnd,
            Text = Join(inChunk),
            Words = inChunk,
            NewlyFinal = newlyFinal,
            DecodeSkipped = silent,
            ElapsedMilliseconds = Stopwatch.GetElapsedTime(started).TotalMilliseconds,
            IsStandIn = _isStandIn,
            Source = _source,
            Model = _model,
        };
    }

    /// <inheritdoc cref="IDuoUserSpeechTranscriber.Flush"/>
    public IReadOnlyList<DuoUserSpeechWord> Flush()
    {
        List<DuoUserSpeechWord> flushed = new(_pending.Count);
        foreach (DuoUserSpeechWord word in _pending)
        {
            DuoUserSpeechWord committed = word with { IsFinal = true };
            Commit(committed);
            flushed.Add(committed);
        }
        _pending.Clear();
        return flushed;
    }

    /// <inheritdoc cref="IDuoUserSpeechTranscriber.Reset"/>
    public void Reset()
    {
        _context.Clear();
        _pending.Clear();
        _totalSamples = 0;
        _chunkCount = 0;
        _committedUntil = 0d;
        _lastCommittedText = string.Empty;
        _lastCommittedStart = 0d;
        _anyCommitted = false;
    }

    /// <summary>The audio a decode sees once <paramref name="next"/> is appended: the newest chunks up to the context size.
    /// <paramref name="silent"/> is true when none of them is above the silence level.</summary>
    private float[] ContextAudio(ContextChunk next, out long contextStart, out bool silent)
    {
        int skip = Math.Max(0, _context.Count - (_options.ContextChunks - 1));
        List<ContextChunk> kept = new(_options.ContextChunks);
        foreach (ContextChunk chunk in _context)
        {
            if (skip-- <= 0)
            {
                kept.Add(chunk);
            }
        }
        kept.Add(next);
        int length = 0;
        silent = true;
        foreach (ContextChunk chunk in kept)
        {
            length += chunk.Samples.Length;
            silent &= chunk.Rms < _options.SilenceRms;
        }
        float[] audio = new float[length];
        int offset = 0;
        contextStart = kept[0].StartSample;
        foreach (ContextChunk chunk in kept)
        {
            chunk.Samples.CopyTo(audio, offset);
            offset += chunk.Samples.Length;
        }
        return audio;
    }

    /// <summary>Puts the words <paramref name="timed"/> of a decode of <paramref name="audio"/>, which starts at sample
    /// <paramref name="contextStart"/> of the session, on the session timeline, dropping the ones past the audio and, when
    /// trimming, the silent ones.</summary>
    private List<DuoUserSpeechWord> Place(IReadOnlyList<WordSegment> timed, float[] audio, long contextStart)
    {
        double origin = contextStart / (double)IDuoUserSpeechTranscriber.SampleRate;
        double length = audio.Length / (double)IDuoUserSpeechTranscriber.SampleRate;
        List<DuoUserSpeechWord> words = new(timed.Count);
        foreach (WordSegment segment in timed)
        {
            string text = segment.Word.Trim();
            double start = segment.Start;
            double end = Math.Min(segment.End, length);
            // A span past the audio is text invented for padding; one over silence is invented too.
            if (text.Length == 0 || start >= length || (_trimSilence && !TrimSilence(audio, ref start, ref end)))
            {
                continue;
            }
            words.Add(new DuoUserSpeechWord(text, origin + start, origin + end, ChunkOf(origin + start), IsFinal: false));
        }
        return words;
    }

    /// <summary>The chunk that contains <paramref name="seconds"/>; one before the kept context belongs to its oldest chunk.</summary>
    private int ChunkOf(double seconds)
    {
        long sample = (long)(seconds * IDuoUserSpeechTranscriber.SampleRate);
        int index = _context.Peek().Index;
        foreach (ContextChunk chunk in _context)
        {
            if (chunk.StartSample > sample)
            {
                break;
            }
            index = chunk.Index;
        }
        return index;
    }

    private void Commit(DuoUserSpeechWord word)
    {
        _committedUntil = Math.Max(_committedUntil, word.EndSeconds);
        _lastCommittedText = Normalize(word.Text);
        _lastCommittedStart = word.StartSeconds;
        _anyCommitted = true;
    }

    /// <summary>Index of the first word of <paramref name="heard"/> that no earlier step committed. A re-decode times the
    /// committed words a little differently, so the resume point is the last committed word found again by its text and
    /// place; when the model no longer hears it, the words that start past the committed edge.</summary>
    private int FirstUncommitted(List<DuoUserSpeechWord> heard)
    {
        if (!_anyCommitted)
        {
            return 0;
        }
        int match = -1;
        double nearest = double.MaxValue;
        for (int i = 0; i < heard.Count; i++)
        {
            double offset = Math.Abs(heard[i].StartSeconds - _lastCommittedStart);
            if (offset <= SameWordToleranceSeconds && offset < nearest
                && string.Equals(Normalize(heard[i].Text), _lastCommittedText, StringComparison.Ordinal))
            {
                match = i;
                nearest = offset;
            }
        }
        if (match >= 0)
        {
            return match + 1;
        }
        int first = 0;
        while (first < heard.Count && (heard[first].StartSeconds + heard[first].EndSeconds) / 2d < _committedUntil)
        {
            first++;
        }
        return first;
    }

    private static string Normalize(string text)
    {
        Span<char> kept = stackalloc char[Math.Min(text.Length, 64)];
        int count = 0;
        foreach (char c in text)
        {
            if (char.IsLetterOrDigit(c) && count < kept.Length)
            {
                kept[count++] = char.ToLowerInvariant(c);
            }
        }
        return new string(kept[..count]);
    }

    private static string Join(List<DuoUserSpeechWord> words)
    {
        string[] texts = new string[words.Count];
        for (int i = 0; i < texts.Length; i++)
        {
            texts[i] = words[i].Text;
        }
        return string.Join(' ', texts);
    }

    private static float Rms(ReadOnlySpan<float> samples)
    {
        double sum = 0d;
        foreach (float sample in samples)
        {
            sum += (double)sample * sample;
        }
        return samples.IsEmpty ? 0f : (float)Math.Sqrt(sum / samples.Length);
    }

    /// <summary>Trims the silent edges off the span <paramref name="startSeconds"/> to <paramref name="endSeconds"/> of
    /// <paramref name="audio"/>: Whisper's alignment starts the first word after a pause at the pause's own start, which would
    /// put it in an earlier chunk. A frame is silent when it is below the silence level or a tenth of the span's loudest
    /// frame. Returns false when the whole span is silent.</summary>
    private bool TrimSilence(float[] audio, ref double startSeconds, ref double endSeconds)
    {
        int from = Math.Clamp((int)(startSeconds * IDuoUserSpeechTranscriber.SampleRate), 0, audio.Length);
        int to = Math.Clamp((int)(endSeconds * IDuoUserSpeechTranscriber.SampleRate), from, audio.Length);
        if (to - from < FrameSamples)
        {
            // A word timed to under a frame is still a word: judge the audio around it.
            from = Math.Max(0, (from + to) / 2 - FrameSamples / 2);
            to = Math.Min(audio.Length, from + FrameSamples);
        }
        int frames = (to - from + FrameSamples - 1) / FrameSamples;
        float peak = 0f;
        for (int f = 0; f < frames; f++)
        {
            peak = Math.Max(peak, FrameRms(audio, from, to, f));
        }
        if (frames == 0 || peak < _options.SilenceRms)
        {
            return false;
        }
        float level = Math.Max(_options.SilenceRms, peak * RelativeVoicedLevel);
        int first = 0;
        while (FrameRms(audio, from, to, first) < level)
        {
            first++;
        }
        int last = frames - 1;
        while (FrameRms(audio, from, to, last) < level)
        {
            last--;
        }
        startSeconds = (from + first * FrameSamples) / (double)IDuoUserSpeechTranscriber.SampleRate;
        endSeconds = (from + Math.Min((last + 1) * FrameSamples, to - from)) / (double)IDuoUserSpeechTranscriber.SampleRate;
        return true;
    }

    private static float FrameRms(float[] audio, int from, int to, int frame)
    {
        int start = from + frame * FrameSamples;
        return Rms(audio.AsSpan(start, Math.Min(FrameSamples, to - start)));
    }
}
