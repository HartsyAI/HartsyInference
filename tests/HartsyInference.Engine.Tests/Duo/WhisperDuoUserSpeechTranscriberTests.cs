using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The chunk-by-chunk assignment of the Whisper stand-in: each word is committed once, in the chunk it starts in,
/// with its end held back, and silence is never decoded. A lease replays whisper-base's saved word times for the saved
/// clip the way a decode of a growing context would report them, so no weights are needed.</summary>
public sealed class WhisperDuoUserSpeechTranscriberTests
{
    private const int Rate = 16_000;
    private const double Lead = 0.9;

    /// <summary>Stands in for a Whisper lease: for the context it is handed, it reports the saved words that lie in it, with
    /// the one the context ends inside cut short, as a decode of audio cut mid-word would.</summary>
    private sealed class ReplayLease(double lead) : ITranscriberLease
    {
        private readonly (string Word, double Start, double End)[] _truth = DuoUserSpeechFixture.ClipWords();

        /// <summary>Samples of the stream fed so far; the test sets it before each step.</summary>
        public long StreamEndSample { get; set; }

        public int Calls { get; private set; }

        public List<int> ContextLengths { get; } = [];

        /// <summary>Words to report as well, on the stream timeline, whatever the audio holds.</summary>
        public List<(string Word, double Start, double End)> Extra { get; } = [];

        /// <summary>Seconds every other call shifts every word by, as a re-decode times the same word differently.</summary>
        public double Jitter { get; set; }

        /// <summary>Starts the first word at the start of the context, as Whisper's alignment does for a word after a pause.</summary>
        public bool FirstWordFromContextStart { get; set; }

        public bool Revoked { get; set; }

        public bool Disposed { get; private set; }

        public string Transcribe(ReadOnlySpan<float> pcm, int sampleRate, AudioRequest options) => throw new NotSupportedException();

        public IReadOnlyList<WordSegment> TranscribeWords(ReadOnlySpan<float> pcm, int sampleRate, AudioRequest options)
        {
            ObjectDisposedException.ThrowIf(Revoked, this);
            Assert.Equal(Rate, sampleRate);
            Assert.Equal("en", options.Language);
            Calls++;
            ContextLengths.Add(pcm.Length);
            double origin = (StreamEndSample - pcm.Length) / (double)Rate;
            double end = StreamEndSample / (double)Rate;
            double shift = Calls % 2 == 0 ? Jitter : 0d;
            List<WordSegment> words = [];
            foreach ((string word, double clipStart, double clipEnd) in _truth.Concat(Extra.Select(e => (e.Word, e.Start - lead, e.End - lead))))
            {
                double start = lead + clipStart + shift;
                double stop = lead + clipEnd + shift;
                if (start < origin || start >= end)
                {
                    continue;
                }
                string heard = stop <= end ? word : word[..Math.Max(1, word.Length / 3)];
                double reported = FirstWordFromContextStart && words.Count == 0 ? origin : start;
                words.Add(new WordSegment { Word = " " + heard, Start = reported - origin, End = Math.Min(stop, end) - origin });
            }
            return words;
        }

        public void Dispose() => Disposed = true;
    }

    private sealed class GateProbe
    {
        public int Open { get; private set; }

        public int Acquired { get; private set; }

        public IDisposable Acquire()
        {
            Acquired++;
            Open++;
            return new Release(this);
        }

        private sealed class Release(GateProbe probe) : IDisposable
        {
            public void Dispose() => probe.Open--;
        }
    }

    private static List<DuoUserSpeechChunk> Feed(WhisperDuoUserSpeechTranscriber transcriber, ReplayLease lease, float[] stream)
    {
        List<DuoUserSpeechChunk> chunks = [];
        int offset = 0;
        for (int index = 0; offset < stream.Length; index++)
        {
            int length = DuoUserSpeechFixture.ChunkLength(index);
            float[] chunk = new float[length];
            Array.Copy(stream, offset, chunk, 0, Math.Min(length, stream.Length - offset));
            offset += length;
            lease.StreamEndSample = offset;
            chunks.Add(transcriber.Step(chunk));
        }
        return chunks;
    }

    private static int ChunkContaining(double seconds)
    {
        long sample = (long)(seconds * Rate);
        int index = 0;
        while ((index + 1L) * 17 * Rate / 24 <= sample)
        {
            index++;
        }
        return index;
    }

    [Fact]
    public void EveryWordIsFinalOnce_InOrder_InTheChunkItStartsIn_WithTheSavedTimes()
    {
        ReplayLease lease = new(Lead);
        GateProbe gate = new();
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base", acquireDevice: gate.Acquire);

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        DuoUserSpeechWord[] finals = chunks.SelectMany(chunk => chunk.NewlyFinal).ToArray();
        (string Word, double Start, double End)[] truth = DuoUserSpeechFixture.ClipWords();
        Assert.Equal(truth.Select(word => word.Word), finals.Select(word => word.Text));
        for (int i = 0; i < truth.Length; i++)
        {
            Assert.True(finals[i].IsFinal);
            // The silent edges of a span are trimmed, so a word sits inside its saved span.
            Assert.InRange(finals[i].StartSeconds, Lead + truth[i].Start - 1e-3, Lead + truth[i].End);
            Assert.InRange(finals[i].EndSeconds, finals[i].StartSeconds, Lead + truth[i].End + 1e-3);
            Assert.Equal(ChunkContaining(finals[i].StartSeconds), finals[i].ChunkIndex);
        }
        Assert.Empty(transcriber.Flush());
        Assert.Equal(lease.Calls, gate.Acquired);
        Assert.Equal(0, gate.Open);
    }

    [Fact]
    public void ChunkText_IsTheWordsThatStartInThatChunk_AndTheChunksTogetherSpellTheSentence()
    {
        ReplayLease lease = new(Lead);
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        foreach (DuoUserSpeechChunk chunk in chunks)
        {
            Assert.All(chunk.Words, word => Assert.Equal(chunk.ChunkIndex, word.ChunkIndex));
            Assert.Equal(string.Join(' ', chunk.Words.Select(word => word.Text)), chunk.Text);
        }
        // A word is final only after its end is held back, so the last chunk's own view can trail by one step; the
        // finals, grouped by the chunk each starts in, spell the sentence in order.
        string spoken = string.Join(' ', chunks.SelectMany(chunk => chunk.NewlyFinal).GroupBy(word => word.ChunkIndex)
            .OrderBy(group => group.Key).SelectMany(group => group).Select(word => word.Text));
        Assert.Equal("Hello there. Please turn the lights on in the kitchen.", spoken);
    }

    [Fact]
    public void ALateWordIsHeldBack_NotFinalUntilFlushed_AndNeverReportedTwice()
    {
        ReplayLease lease = new(Lead);
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");
        // Six chunks end at 4.25 s, 10 ms after the last word ends: too near the newest audio to be settled.
        float[] stream = DuoUserSpeechFixture.Stream(Lead, 0d).AsSpan(0, 68_000).ToArray();

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, stream);

        // "in" ends 0.39 s before the newest audio, inside the 0.4 s hold-back, so it is held and every word after it with it.
        DuoUserSpeechChunk last = chunks[^1];
        string[] final = chunks.SelectMany(chunk => chunk.NewlyFinal).Select(word => word.Text).ToArray();
        Assert.Equal("Hello there. Please turn the lights on", string.Join(' ', final));
        DuoUserSpeechWord pending = Assert.Single(last.Words, word => word.Text == "kitchen.");
        Assert.False(pending.IsFinal);
        IReadOnlyList<DuoUserSpeechWord> flushed = transcriber.Flush();
        DuoUserSpeechWord committed = flushed[^1];
        Assert.Equal("kitchen.", committed.Text);
        Assert.All(flushed, word => Assert.True(word.IsFinal));
        Assert.Equal(pending.ChunkIndex, committed.ChunkIndex);
        Assert.Empty(transcriber.Flush());
    }

    [Fact]
    public void Silence_IsNeverDecoded_AndYieldsNoText()
    {
        ReplayLease lease = new(Lead);
        GateProbe gate = new();
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base", acquireDevice: gate.Acquire);

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, new float[12 * IDuoUserSpeechTranscriber.MinChunkSamples]);

        Assert.Equal(0, lease.Calls);
        Assert.Equal(0, gate.Acquired);
        Assert.All(chunks, chunk =>
        {
            Assert.True(chunk.DecodeSkipped);
            Assert.Equal(string.Empty, chunk.Text);
            Assert.Empty(chunk.Words);
            Assert.Empty(chunk.NewlyFinal);
        });
    }

    [Fact]
    public void AWordHeardInSilence_IsDropped()
    {
        ReplayLease lease = new(Lead);
        // The clip ends at 5.2 s; the stream is digital silence after it, where Whisper would invent text.
        lease.Extra.Add(("Thank you.", 6.0, 6.5));
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        Assert.DoesNotContain(chunks.SelectMany(chunk => chunk.NewlyFinal.Concat(chunk.Words)), word => word.Text == "Thank you.");
        Assert.Equal(10, chunks.SelectMany(chunk => chunk.NewlyFinal).Count());
    }

    [Fact]
    public void AWordTimedToNoLength_InsideSpeech_IsKept_NotTakenForSilence()
    {
        ReplayLease lease = new(Lead);
        lease.Extra.Add(("um", 3.0, 3.0));
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        DuoUserSpeechWord[] finals = chunks.SelectMany(chunk => chunk.NewlyFinal).ToArray();
        DuoUserSpeechWord um = Assert.Single(finals, word => word.Text == "um");
        Assert.InRange(um.StartSeconds, 2.9, 3.1);
        Assert.Equal(11, finals.Length);
    }

    [Fact]
    public void AWordTimedFromTheStartOfAPause_StartsWhereItIsVoiced_SoItLandsInItsOwnChunk()
    {
        ReplayLease lease = new(Lead) { FirstWordFromContextStart = true };
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        DuoUserSpeechWord first = chunks.SelectMany(chunk => chunk.NewlyFinal).First();
        Assert.Equal("Hello", first.Text);
        Assert.InRange(first.StartSeconds, Lead, Lead + 0.4);
        Assert.Equal(1, first.ChunkIndex);
    }

    [Fact]
    public void AWordReTimedByALaterDecode_IsNotCommittedTwice()
    {
        ReplayLease lease = new(Lead) { Jitter = 0.12 };
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        Assert.Equal(DuoUserSpeechFixture.ClipWords().Select(word => word.Word),
            chunks.SelectMany(chunk => chunk.NewlyFinal).Select(word => word.Text));
    }

    [Fact]
    public void TheContextIsTheLastChunks_AndNeverMoreThanWhisperDecodes()
    {
        ReplayLease lease = new(Lead);
        DuoUserSpeechOptions options = new() { ContextChunks = 3 };
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base", options);

        Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        Assert.NotEmpty(lease.ContextLengths);
        Assert.All(lease.ContextLengths, length => Assert.InRange(length, IDuoUserSpeechTranscriber.MinChunkSamples,
            3 * IDuoUserSpeechTranscriber.MaxChunkSamples));
        Assert.True(lease.ContextLengths.Max() < 30 * Rate);
    }

    [Fact]
    public void EveryResult_SaysItIsAStandIn_AndWhichModelRan()
    {
        ReplayLease lease = new(Lead);
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");

        List<DuoUserSpeechChunk> chunks = Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 1.0));

        Assert.All(chunks, chunk =>
        {
            Assert.True(chunk.IsStandIn);
            Assert.Equal("whisper-stopgap", chunk.Source);
            Assert.Equal("whisper:base", chunk.Model);
        });
        Assert.Equal(Enumerable.Range(0, chunks.Count), chunks.Select(chunk => chunk.ChunkIndex));
        Assert.Equal(0d, chunks[0].StartSeconds);
        Assert.Equal(chunks[0].EndSeconds, chunks[1].StartSeconds, 9);
    }

    [Theory]
    [InlineData(11_332)]
    [InlineData(11_335)]
    [InlineData(0)]
    public void AChunkOfAnotherLength_IsRefused(int samples)
    {
        using WhisperDuoUserSpeechTranscriber transcriber = new(new ReplayLease(Lead), "whisper:base");

        Assert.Throws<ArgumentException>(() => transcriber.Step(new float[samples]));
    }

    [Fact]
    public void Reset_StartsANewSessionOnTheTimelineFromZero()
    {
        ReplayLease lease = new(Lead);
        using WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");
        Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        transcriber.Reset();
        List<DuoUserSpeechChunk> again = Feed(transcriber, lease, DuoUserSpeechFixture.Stream(Lead, 2.0));

        Assert.Equal(0, again[0].ChunkIndex);
        Assert.Equal(DuoUserSpeechFixture.ClipWords().Select(word => word.Word),
            again.SelectMany(chunk => chunk.NewlyFinal).Select(word => word.Text));
    }

    [Fact]
    public void ARevokedLease_Throws_LeavesTheSessionWhereItWas_AndDisposeClosesTheLeaseOnce()
    {
        ReplayLease lease = new(Lead) { Revoked = true };
        WhisperDuoUserSpeechTranscriber transcriber = new(lease, "whisper:base");
        float[] loud = Enumerable.Repeat(0.1f, IDuoUserSpeechTranscriber.MinChunkSamples).ToArray();

        Assert.Throws<ObjectDisposedException>(() => transcriber.Step(loud));
        lease.Revoked = false;
        DuoUserSpeechChunk first = transcriber.Step(loud);
        Assert.Equal(0, first.ChunkIndex);
        Assert.Equal(0d, first.StartSeconds);
        transcriber.Dispose();
        transcriber.Dispose();

        Assert.True(lease.Disposed);
        Assert.Throws<ObjectDisposedException>(() => transcriber.Step(loud));
    }

    [Theory]
    [InlineData(1, 0.4)]
    [InlineData(41, 0.4)]
    [InlineData(8, -0.1)]
    public void OptionsThatCannotWork_AreRefused(int contextChunks, double holdBack)
    {
        DuoUserSpeechOptions options = new() { ContextChunks = contextChunks, HoldBackSeconds = holdBack };

        Assert.ThrowsAny<ArgumentException>(() => new WhisperDuoUserSpeechTranscriber(new ReplayLease(Lead), "whisper:base", options));
    }
}
