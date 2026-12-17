using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>How word-timed spans move through the engine's transcript assembly: joining, long-form offsets and diarization spans.</summary>
public sealed class WordTimedTranscriptTests
{
    private sealed class FakeRunner(Queue<IReadOnlyList<SttSegment>> timed, string plain) : ISttRunner
    {
        public double? MaxInputSeconds => 10d;

        public string Transcribe(IBackend backend, float[] audioMono, AudioRequest request) => plain;

        public IReadOnlyList<SttSegment>? TranscribeTimed(IBackend backend, float[] audioMono, AudioRequest request) => timed.Dequeue();

        public ScoreTranscriptResult? TranscribeScore(IBackend backend, float[] audioMono, AudioRequest request, CancellationToken cancel = default, Action<int, int>? progress = null) => null;

        public void Dispose()
        {
        }
    }

    private static SttSegment Word(string text, double start, double end) => new() { Text = text, Start = start, End = end, IsWord = true };

    private static AudioRequest Request(bool words) => new() { Audio = new AudioClip { Data = [] }, WordTimestamps = words, Diarization = !words };

    /// <summary>Whisper's phrase segments before the shared rule were joined as <c>string.Join(" ", trimmed)</c>. The result is the same for Latin and for
    /// Latin mixed with Japanese; it differs only where two neighbouring pieces are both Japanese or Chinese, which Whisper writes without a space.</summary>
    [Fact]
    public void Join_WhisperPhraseTextIsUnchangedExceptBetweenTwoNoSpaceScriptPieces()
    {
        static string Legacy(string[] pieces) => string.Join(" ", pieces.Select(p => p.Trim())).Trim();
        static string Now(string[] pieces) => SttSegment.Join([.. pieces.Select(p => new SttSegment { Text = p, Start = 0, End = 1 })]);

        string[] latin = [" The quick brown fox", " jumps over the lazy dog.", " Then it sleeps. "];
        string[] mixed = [" 会議は", " Zoom で行います。", " Next item is the budget.", " 予算の件です"];
        string[] japanese = [" 今日は天気が", " いいですね。", " 散歩に行きましょう"];
        Assert.Equal(Legacy(latin), Now(latin));
        Assert.Equal(Legacy(mixed), Now(mixed));
        Assert.Equal("今日は 天気が いいですね。 散歩に行きましょう".Replace(" ", string.Empty), Now(japanese));
        Assert.NotEqual(Legacy(japanese), Now(japanese));
    }

    [Fact]
    public void Join_PhrasesFollowTheScriptAtTheJoin()
    {
        SttSegment Phrase(string text) => new() { Text = text, Start = 0, End = 1 };
        Assert.Equal("今日は天気がいいですね", SttSegment.Join([Phrase("今日は天気が"), Phrase(" いいですね ")]));
        Assert.Equal("สวัสดีครับยินดีที่ได้รู้จัก", SttSegment.Join([Phrase("สวัสดีครับ"), Phrase("ยินดีที่ได้รู้จัก")]));
        Assert.Equal("안녕하세요 반갑습니다", SttSegment.Join([Phrase("안녕하세요"), Phrase("반갑습니다")]));
        Assert.Equal("Hello world", SttSegment.Join([Phrase("Hello"), Phrase("world")]));
    }

    [Fact]
    public void Join_ConcatenatesWordsAsTheyAre_AndSpacesPhrases()
    {
        Assert.Equal("Hello, world", SttSegment.Join([Word(" Hello,", 0, 1), Word(" world", 1, 2)]));
        Assert.Equal("你好", SttSegment.Join([Word("你", 0, 1), Word("好", 1, 2)]));
        Assert.Equal("one two", SttSegment.Join([
            new SttSegment { Text = " one ", Start = 0, End = 1 },
            new SttSegment { Text = "two", Start = 1, End = 2 },
        ]));
    }

    [Fact]
    public void LongForm_MovesWordsOntoTheClipTimeline_AndJoinsTheWindowsText()
    {
        Queue<IReadOnlyList<SttSegment>> timed = new();
        timed.Enqueue([Word(" Hello", 0.0, 0.5), Word(" world", 0.5, 1.0)]);
        timed.Enqueue([Word(" again", 0.2, 0.9)]);
        SpeechWindow[] windows = [new(0, 100, false, false), new(100, 100, false, false)];

        LongFormTranscript result = LongFormTranscription.Transcribe(new FakeRunner(timed, "unused"), new CpuBackend(),
            new float[200], sampleRate: 10, windows, Request(words: true), timed: true, CancellationToken.None);

        Assert.Equal("Hello world again", result.Text);
        Assert.NotNull(result.Segments);
        Assert.Equal([0.0, 0.5, 10.2], result.Segments.Select(span => span.Start).ToArray());
        Assert.All(result.Segments, span => Assert.True(span.IsWord));
    }

    [Fact]
    public void LongForm_LeavesAWholeWindowPhraseOutOfAWordRequest_ButKeepsItForPhraseTimestamps()
    {
        SpeechWindow[] windows = [new(0, 100, false, false)];

        LongFormTranscript forWords = LongFormTranscription.Transcribe(new FakeRunner(new Queue<IReadOnlyList<SttSegment>>([[]]), "spoken"),
            new CpuBackend(), new float[100], sampleRate: 10, windows, Request(words: true), timed: true, CancellationToken.None);
        LongFormTranscript forPhrases = LongFormTranscription.Transcribe(new FakeRunner(new Queue<IReadOnlyList<SttSegment>>([[]]), "spoken"),
            new CpuBackend(), new float[100], sampleRate: 10, windows, Request(words: false), timed: true, CancellationToken.None);

        Assert.Equal("spoken", forWords.Text);
        Assert.Empty(forWords.Segments!);
        Assert.Equal("spoken", forPhrases.Text);
        Assert.Single(forPhrases.Segments!);
    }

    [Fact]
    public void Diarization_EmbedsRunsOfWords_NotWordsTooShortToEmbed()
    {
        SttSegment[] words =
        [
            Word(" a", 0.0, 0.3), Word(" b", 0.3, 0.6), Word(" c", 0.6, 0.9),
            Word(" d", 3.0, 3.3), Word(" e", 3.3, 3.6),
        ];

        List<SttSegment> spans = SpeakerDiarizer.BuildSpans(words, totalSeconds: 4.0);

        Assert.Equal(2, spans.Count);
        Assert.Equal((0.0, 0.9, "a b c"), (spans[0].Start, spans[0].End, spans[0].Text));
        Assert.Equal((3.0, 3.6, "d e"), (spans[1].Start, spans[1].End, spans[1].Text));
    }
}
