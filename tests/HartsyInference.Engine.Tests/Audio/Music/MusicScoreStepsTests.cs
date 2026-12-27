using HartsyInference.Audio.Io;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Duo;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.Engine.Tests.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The score steps of the music service (a cover from a recording, an instrumental) through the real service, with a fake music runner, a fake transcriber
/// and a device that reports a GPU: what happens in which order, and what is loaded when. No weights.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class MusicScoreStepsTests : IDisposable
{
    private const string TranscriberRepo = "Comfy-Org/YuE2";

    internal const string Header = "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=96\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\nV: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:C\n";

    internal const string Melody = Header + "% verse\nV: Vocal\nC8D8E16|\nV: Ins\nZ|\n";
    internal const string Full = Header + "% verse\nV: Vocal\n\"C\"C8D8E16|\nV: Ins\nZ|\n";

    private readonly string _folder = Directory.CreateTempSubdirectory("music-score-steps").FullName;
    private readonly DuoTrackingDevice _device = new(new CpuBackend(), DeviceKind.Cuda(0));
    private readonly InferenceEngine _engine;
    private readonly List<string> _events = [];
    private readonly object _lock = new();
    private ModelSpec _spec = null!;

    public MusicScoreStepsTests()
    {
        _engine = new InferenceEngine(_device.Backend, "cpu");
        Music.RunnerLoader = (_, _, _, token) =>
        {
            token.ThrowIfCancellationRequested();
            Log($"music-load(stt-resident={_engine.AudioRuntime.Stt.IsResident(TranscriberRepo)})");
            if (LoadFails) throw new InvalidOperationException("the music model would not load");
            return Task.FromResult<IMusicRunner>(Runner = new FakeMusic(this));
        };
    }

    public void Dispose()
    {
        _engine.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    private MusicService Music => (MusicService)_engine.Music;

    internal FakeMusic? Runner { get; private set; }

    public bool LoadFails { get; set; }

    public Func<ScorePlanResult>? PlanResult { get; set; }

    internal Action<StagedProgress?, CancellationToken>? OnRender { get; set; }

    internal Action<StagedProgress?, CancellationToken>? OnPlan { get; set; }

    public MusicRequest? Rendered { get; private set; }

    public MusicRequest? Planned { get; private set; }

    private void Log(string name)
    {
        lock (_lock) _events.Add(name);
    }

    private List<string> Events
    {
        get
        {
            lock (_lock) return [.. _events];
        }
    }

    private int Count(string prefix) => Events.Count(e => e.StartsWith(prefix, StringComparison.Ordinal));

    internal sealed class FakeMusic(MusicScoreStepsTests test) : IMusicRunner
    {
        public int SampleRate => 8000;

        public bool Disposed { get; private set; }

        public MusicAudio Synthesize(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
        {
            test.Log("render");
            test.Rendered = request;
            progress?.Report("semantic", 1, 2);
            test.OnRender?.Invoke(progress, cancel);
            progress?.Report("decode", 1, 1);
            return MusicAudio.Stereo([0.5f, -0.5f], [0.25f, 0.25f]);
        }

        public ScorePlanResult? PlanScore(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
        {
            test.Log("plan");
            test.Planned = request;
            progress?.Report("score", 1, 2);
            test.OnPlan?.Invoke(progress, cancel);
            return test.PlanResult?.Invoke() ?? new ScorePlanResult { Abc = Full };
        }

        public ScorePlanResult? Budget(MusicRequest request)
        {
            test.Log("budget");
            test.Rendered = request;
            return new ScorePlanResult { Abc = "unused", ScoreTokens = 7, BudgetSeconds = 12 };
        }

        public void Dispose() => Disposed = true;
    }

    /// <summary>A transcriber that answers with a given result, or throws, or waits for a cancel.</summary>
    private sealed class FakeStt(MusicScoreStepsTests test) : ISttRunner
    {
        public bool Disposed { get; private set; }

        public double? MaxInputSeconds => null;

        public string Transcribe(IBackend backend, float[] audioMono, AudioRequest request) => throw new NotSupportedException();

        public IReadOnlyList<SttSegment>? TranscribeTimed(IBackend backend, float[] audioMono, AudioRequest request) => null;

        public ScoreTranscriptResult? TranscribeScore(IBackend backend, float[] audioMono, AudioRequest request, CancellationToken cancel = default,
            Action<int, int>? progress = null)
        {
            test.Log("transcribe");
            progress?.Invoke(0, 2000);
            progress?.Invoke(1000, 2000);
            test.OnTranscribe?.Invoke(cancel);
            progress?.Invoke(2000, 2000);
            return test.Transcript;
        }

        public void Dispose() => Disposed = true;
    }

    public Action<CancellationToken>? OnTranscribe { get; set; }

    public ScoreTranscriptResult Transcript { get; set; } = new() { FullAbc = Full, MelodyAbc = Melody, Duration = 20, WindowCount = 2 };

    private FakeStt? _stt;

    /// <summary>Puts the fake transcriber in the cache, as a model that is resident; the run takes it from there.</summary>
    private async Task SeedTranscriber()
    {
        _stt = new FakeStt(this);
        await _engine.AudioRuntime.Stt.GetOrLoadAsync(TranscriberRepo, _ => Task.FromResult<ISttRunner>(_stt), CancellationToken.None);
    }

    private async Task<ModelSpec> Spec()
    {
        string path = Path.Combine(_folder, "not-a-model.safetensors");
        await File.WriteAllTextAsync(path, "not a model");
        return _spec = new ModelSpec { Requested = "yue2", Modality = Modality.Music, LocalPath = path };
    }

    private AudioClip Recording()
    {
        float[] samples = new float[24000];
        for (int i = 0; i < samples.Length; i++) samples[i] = 0.1f * MathF.Sin(i * 0.05f);
        return new AudioClip { Data = AudioClipCodec.EncodeWav(samples, null, 24000, WavSampleFormat.Pcm16), Format = "wav" };
    }

    private MusicRequest Cover(Func<MusicRequest, MusicRequest>? edit = null)
    {
        MusicRequest request = new() { Prompt = "[verse]\nla la", Genre = "pop", Duration = 10, Cover = Recording() };
        return edit?.Invoke(request) ?? request;
    }

    private static IEnumerable<string> Sorted(IEnumerable<string> names) => names.Order(StringComparer.Ordinal);

    [Fact]
    public async Task UnsupportedCoverLimitPrecedesTranscriptionForEveryScoreRoute()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        MusicRequest request = Cover() with { Memory = new() { RamLimit = "1GiB" } };
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(spec, request, scoreOnly: true));
        await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.GenerateAsync(spec, request));
        await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.PlanScoreAsync(spec, request));
        await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.BudgetAsync(spec, request));
        Assert.Empty(Events);
        Assert.False(_stt!.Disposed);
    }

    [Fact]
    public async Task CoverRetentionReachesTheTranscriberAndTheMusicRunner()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        MusicRequest request = Cover() with { Memory = new() { Retention = "keep", VramReserve = "0" } };
        await _engine.Music.GenerateAsync(spec, request);
        Assert.False(_stt!.Disposed);
        Assert.True(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
        Assert.Equal("keep", Rendered!.Memory!.Retention);

        await _engine.Music.BudgetAsync(spec, Cover() with { Memory = new() { Retention = "unload" } });
        Assert.True(_stt.Disposed);
        Assert.True(Runner!.Disposed);
    }

    [Fact]
    public async Task A_cover_transcribes_releases_the_transcriber_then_loads_the_music_model_once_and_renders()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        StagedProgressTests.Collect sink = new();

        AudioResult result = await _engine.Music.GenerateAsync(spec, Cover(), sink);

        Assert.Equal(["transcribe", "music-load(stt-resident=False)", "render"], Events);
        Assert.False(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
        Assert.True(_stt!.Disposed);
        Assert.Equal(Melody, Rendered!.Yue2Abc);
        Assert.Equal("melody", Rendered.Yue2Cot);
        Assert.Null(Rendered.Cover);
        Assert.Equal("[verse]\nla la", Rendered.Prompt);
        Assert.Equal(Melody, result.Meta["abc"]);
        Assert.Equal("2", result.Meta["transcriptionWindows"]);
        Assert.Equal("false", result.Meta["transcriptionTruncated"]);
        Assert.DoesNotContain("transcriptionWarning", result.Meta.Keys);
        Assert.Equal(sink.Ticks.Select(t => t.OverallFraction).Order(), sink.Ticks.Select(t => t.OverallFraction));
        Assert.Equal(1f, sink.Ticks[^1].OverallFraction);
        Assert.Contains(sink.Ticks, t => t.Stage == "transcribe");
    }

    [Fact]
    public async Task Keeping_the_harmony_renders_the_full_score_with_full_planning()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();

        await _engine.Music.GenerateAsync(spec, Cover(r => r with { KeepHarmony = true }));

        Assert.Equal(Full, Rendered!.Yue2Abc);
        Assert.Equal("full", Rendered.Yue2Cot);
    }

    [Fact]
    public async Task A_truncated_transcription_goes_on_with_a_warning_in_the_notes()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        Transcript = Transcript with { Truncated = true };

        AudioResult result = await _engine.Music.GenerateAsync(spec, Cover());

        Assert.Equal("true", result.Meta["transcriptionTruncated"]);
        Assert.Contains("cut", result.Meta["transcriptionWarning"]);
        Assert.Equal(1, Count("render"));
    }

    [Fact]
    public async Task A_cover_uses_the_duration_as_any_song_does()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();

        await _engine.Music.GenerateAsync(spec, Cover(r => r with { Duration = 33 }));

        Assert.Equal(33, Rendered!.Duration);
    }

    public static TheoryData<string, string> Refusals => new()
    {
        { "abc with a cover", "Cover" },
        { "cot off with a cover", "off" },
        { "full without keep-harmony", "KeepHarmony" },
        { "melody with keep-harmony", "melody" },
        { "instrumental with cot off", "off" },
        { "instrumental with a bad score", "Instrumental" },
        { "instrumental with a bad section", "section" },
    };

    private MusicRequest Refused(string what) => what switch
    {
        "abc with a cover" => Cover(r => r with { Yue2Abc = Melody }),
        "cot off with a cover" => Cover(r => r with { Yue2Cot = "off" }),
        "full without keep-harmony" => Cover(r => r with { Yue2Cot = "full" }),
        "melody with keep-harmony" => Cover(r => r with { Yue2Cot = "melody", KeepHarmony = true }),
        "instrumental with cot off" => new MusicRequest { Prompt = "", Genre = "pop", Instrumental = true, Yue2Cot = "off" },
        "instrumental with a bad score" => new MusicRequest { Prompt = "", Genre = "pop", Instrumental = true, Yue2Abc = "not a score" },
        "instrumental with a bad section" => new MusicRequest { Prompt = "", Genre = "pop", Instrumental = true, Yue2Abc = Melody.Replace("% verse", "% zzz") },
        _ => throw new ArgumentOutOfRangeException(nameof(what)),
    };

    [Theory]
    [MemberData(nameof(Refusals))]
    public async Task A_refused_request_loads_and_transcribes_nothing(string what, string mentions)
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        MusicRequest request = Refused(what);

        ArgumentException refusal = await Assert.ThrowsAnyAsync<ArgumentException>(() => _engine.Music.GenerateAsync(spec, request));
        Assert.Contains(mentions, refusal.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Throws<ArgumentException>(() => _engine.Music.Validate(spec, request));

        Assert.Empty(Events);
        Assert.True(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
    }

    [Fact]
    public async Task A_cover_on_the_cpu_is_refused_before_anything_loads()
    {
        using InferenceEngine cpu = new("cpu");
        ModelSpec spec = await Spec();

        NotSupportedException refusal = Assert.Throws<NotSupportedException>(() => cpu.Music.Validate(spec, Cover()));
        Assert.Contains("SheetSage2 needs a GPU", refusal.Message);
        await Assert.ThrowsAsync<NotSupportedException>(() => cpu.Music.GenerateAsync(spec, Cover()));
        Assert.False(cpu.AudioRuntime.Stt.IsResident(TranscriberRepo));
        Assert.False(cpu.AudioRuntime.Music.IsResident("anything"));
    }

    [Fact]
    public async Task Keep_harmony_without_a_cover_is_reported_as_ignored_and_a_stray_cover_strength_stays_quiet()
    {
        ModelSpec spec = await Spec();
        MusicRequest request = new() { Prompt = "[verse]\nla", Genre = "pop", Duration = 10, KeepHarmony = true, CoverStrength = 0.7, Yue2Cot = "off" };

        AudioResult result = await _engine.Music.GenerateAsync(spec, request);

        string[] ignored = result.Meta["ignoredInputs"].Split(',');
        Assert.Contains("KeepHarmony", ignored);
        // A client may send the strength with every request; without a cover it says nothing.
        Assert.DoesNotContain("CoverStrength", ignored);
    }

    [Fact]
    public async Task A_cover_strength_with_a_score_cover_is_reported_as_ignored()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();

        AudioResult result = await _engine.Music.GenerateAsync(spec, Cover(r => r with { CoverStrength = 0.6 }));

        Assert.Contains("CoverStrength", result.Meta["ignoredInputs"].Split(','));
    }

    public static TheoryData<string> Phases => new() { "transcribe-fails", "transcribe-cancelled", "load-fails", "render-fails", "render-cancelled" };

    [Theory]
    [MemberData(nameof(Phases))]
    public async Task The_transcriber_is_gone_after_a_failure_or_a_cancel_in_every_phase(string phase)
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        using CancellationTokenSource cts = new();
        switch (phase)
        {
            case "transcribe-fails": OnTranscribe = _ => throw new InvalidOperationException("the transcriber broke"); break;
            case "transcribe-cancelled": OnTranscribe = token => { cts.Cancel(); token.ThrowIfCancellationRequested(); }; break;
            case "load-fails": LoadFails = true; break;
            case "render-fails": OnRender = (_, _) => throw new InvalidOperationException("the render broke"); break;
            case "render-cancelled": OnRender = (_, token) => { cts.Cancel(); token.ThrowIfCancellationRequested(); }; break;
        }

        Exception error = await Assert.ThrowsAnyAsync<Exception>(() => _engine.Music.GenerateAsync(spec, Cover(), cancel: cts.Token));

        Assert.False(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
        Assert.True(_stt!.Disposed);
        Assert.Equal(1, Count("transcribe"));
        if (phase.StartsWith("transcribe", StringComparison.Ordinal))
        {
            Assert.Equal(0, Count("music-load"));
        }
        else
        {
            Assert.Equal(["transcribe", "music-load(stt-resident=False)"], Events.Take(2));
        }
        Assert.Equal(phase.EndsWith("cancelled", StringComparison.Ordinal), error is OperationCanceledException);
    }

    [Fact]
    public async Task A_transcription_with_no_notes_is_refused_by_name_before_the_music_model_loads()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        Transcript = Transcript with { MelodyAbc = Melody.Replace("C8D8E16|", "Z|"), FullAbc = Full.Replace("C8D8E16|", "Z|") };

        Exception error = await Assert.ThrowsAnyAsync<Exception>(() => _engine.Music.GenerateAsync(spec, Cover()));

        Assert.Contains("transcription", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, Count("music-load"));
        Assert.False(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
    }

    [Fact]
    public async Task A_transcription_the_parser_refuses_is_refused_by_name_before_the_music_model_loads()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        Transcript = Transcript with { MelodyAbc = "this is not a score" };

        Exception error = await Assert.ThrowsAnyAsync<Exception>(() => _engine.Music.GenerateAsync(spec, Cover()));

        Assert.Contains("transcription", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, Count("music-load"));
        Assert.False(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
    }

    [Fact]
    public async Task A_music_model_that_is_already_resident_is_kept_while_memory_allows()
    {
        // This case models ample host room regardless of competing jobs on the test machine.
        _engine.AudioRuntime.HostRoomProbe = static () => long.MaxValue;
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        await _engine.Music.GenerateAsync(spec, Cover());
        Assert.Equal(1, Count("music-load"));
        await SeedTranscriber();
        _events.Clear();

        await _engine.Music.GenerateAsync(spec, Cover());

        Assert.Equal(["transcribe", "render"], Events);
        Assert.False(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
        Assert.False(Runner!.Disposed);
    }

    /// <summary>The note text of one ABC voice: its body lines with chord symbols and spaces removed.</summary>
    private static string VoiceNotes(string abc, string voice)
    {
        System.Text.StringBuilder body = new();
        bool inside = false;
        foreach (string raw in abc.Split('\n'))
        {
            string line = raw.TrimEnd('\r');
            if (line.StartsWith("V:", StringComparison.Ordinal))
            {
                inside = line[2..].Trim().Split(' ')[0] == voice;
                continue;
            }
            if (inside && !line.StartsWith("%", StringComparison.Ordinal)) body.Append(line).Append('\n');
        }
        return System.Text.RegularExpressions.Regex.Replace(body.ToString(), "\"[^\"]*\"|\\s", "");
    }

    [Fact]
    public async Task An_instrumental_with_a_given_score_moves_the_vocal_melody_and_sends_only_the_section_tags()
    {
        ModelSpec spec = await Spec();
        MusicRequest request = new() { Prompt = "[verse]\nla la la", Genre = "pop", Duration = 10, Instrumental = true, Yue2Abc = Full };

        AudioResult result = await _engine.Music.GenerateAsync(spec, request);

        Assert.Equal(["music-load(stt-resident=False)", "render"], Events);
        Assert.Equal("[Verse]\n", Rendered!.Prompt);
        Assert.Equal("Instrumental, pop, no vocals, no singing, no choir, no spoken words.", Rendered.Genre);
        Assert.Equal("full", Rendered.Yue2Cot);
        // The melody sits in the instrumental voice; the vocal voice is rests only, with no lyric line.
        Assert.Contains("C8D8E16", VoiceNotes(Rendered!.Yue2Abc!, "Ins"));
        Assert.Empty(System.Text.RegularExpressions.Regex.Matches(VoiceNotes(Rendered!.Yue2Abc!, "Vocal"), "[a-g]", System.Text.RegularExpressions.RegexOptions.IgnoreCase));
        Assert.DoesNotContain("\nw:", Rendered.Yue2Abc, StringComparison.Ordinal);
        Assert.Equal("true", result.Meta["instrumentalLyricsDropped"]);
        Assert.Equal(Rendered.Yue2Abc, result.Meta["abc"]);
    }

    [Fact]
    public async Task An_instrumental_without_chords_plans_in_melody_mode()
    {
        ModelSpec spec = await Spec();
        MusicRequest request = new() { Prompt = "", Genre = "pop", Duration = 10, Instrumental = true, Yue2Abc = Melody };

        AudioResult result = await _engine.Music.GenerateAsync(spec, request);

        Assert.Equal("melody", Rendered!.Yue2Cot);
        Assert.DoesNotContain("instrumentalLyricsDropped", result.Meta.Keys);
    }

    [Fact]
    public async Task An_instrumental_without_a_score_plans_one_on_the_same_runner_and_seed_and_converts_it()
    {
        ModelSpec spec = await Spec();
        MusicRequest request = new() { Prompt = "[Intro]\n\n[Verse]\n", Genre = "jazz", Duration = 10, Instrumental = true, Seed = 77 };
        StagedProgressTests.Collect sink = new();

        AudioResult result = await _engine.Music.GenerateAsync(spec, request, sink);

        Assert.Equal(["music-load(stt-resident=False)", "plan", "render"], Events);
        Assert.Equal(1, Count("music-load"));
        Assert.Equal(77, Planned!.Seed);
        Assert.Equal(77, Rendered!.Seed);
        Assert.Equal("[Intro]\n\n[Verse]\n", Planned.Prompt);
        Assert.Equal("full", Planned.Yue2Cot);
        Assert.Contains("C8D8E16", Rendered.Yue2Abc);
        Assert.DoesNotContain("Vocal\nC8", Rendered.Yue2Abc);
        Assert.Equal("[Verse]\n", Rendered.Prompt);
        Assert.Equal(Rendered.Yue2Abc, result.Meta["abc"]);
        Assert.Equal(sink.Ticks.Select(t => t.OverallFraction).Order(), sink.Ticks.Select(t => t.OverallFraction));
        Assert.Equal(1f, sink.Ticks[^1].OverallFraction);
    }

    [Fact]
    public async Task The_planner_gets_the_reference_default_lyrics_and_style_when_none_were_given()
    {
        ModelSpec spec = await Spec();

        await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Duration = 10, Instrumental = true });

        Assert.Equal("[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n", Planned!.Prompt);
        Assert.Equal("Instrumental, warm lyrical acoustic piano, no vocals, no singing, no choir", Planned.Genre);
        Assert.Equal("Instrumental, Expressive instrumental music, no vocals, no singing, no choir, no spoken words.", Rendered!.Genre);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_truncated_or_empty_plan_is_an_error_and_nothing_renders(bool truncated)
    {
        ModelSpec spec = await Spec();
        PlanResult = () => truncated ? new ScorePlanResult { Abc = Full, Truncated = true } : new ScorePlanResult { Abc = "" };

        HartsyInferenceException error = await Assert.ThrowsAsync<HartsyInferenceException>(
            () => _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Duration = 10, Instrumental = true }));

        Assert.Contains("score", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, Count("render"));
    }

    [Fact]
    public async Task An_instrumental_cover_converts_the_transcription_and_drops_its_chords_unless_asked()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();

        await _engine.Music.GenerateAsync(spec, Cover(r => r with { Instrumental = true }));

        Assert.Equal(["transcribe", "music-load(stt-resident=False)", "render"], Events);
        Assert.Equal("melody", Rendered!.Yue2Cot);
        Assert.Equal("[Verse]\n", Rendered.Prompt);
        Assert.DoesNotContain("\"C\"", Rendered.Yue2Abc);

        await SeedTranscriber();
        await _engine.Music.GenerateAsync(spec, Cover(r => r with { Instrumental = true, KeepHarmony = true }));
        Assert.Contains("\"C\"", Rendered!.Yue2Abc);
        Assert.Equal("full", Rendered.Yue2Cot);
    }

    [Fact]
    public async Task An_instrumental_cover_without_keep_harmony_drops_chords_even_when_the_transcription_has_some()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        Transcript = Transcript with { MelodyAbc = Full };

        await _engine.Music.GenerateAsync(spec, Cover(r => r with { Instrumental = true }));

        Assert.DoesNotContain("\"C\"", Rendered!.Yue2Abc);
        Assert.Equal("melody", Rendered.Yue2Cot);
    }

    [Fact]
    public async Task A_score_only_cover_returns_the_transcription_without_loading_the_music_model()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        Transcript = Transcript with { Truncated = true };

        ScorePlanResult plan = await _engine.Music.PlanScoreAsync(spec, Cover());

        Assert.Equal(Melody, plan.Abc);
        Assert.True(plan.Truncated);
        Assert.Equal(["transcribe"], Events);
        Assert.False(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
        Assert.Contains(plan.ScoreWarnings ?? [], w => w.Contains("cut"));
    }

    [Fact]
    public async Task A_score_only_instrumental_with_a_score_returns_the_converted_score_without_loading()
    {
        ModelSpec spec = await Spec();

        ScorePlanResult plan = await _engine.Music.PlanScoreAsync(spec, new MusicRequest { Prompt = "", Genre = "pop", Instrumental = true, Yue2Abc = Full });

        Assert.Empty(Events);
        Assert.DoesNotContain("Vocal\nC8", plan.Abc);
        Assert.Contains("C8D8E16", plan.Abc);
    }

    [Fact]
    public async Task A_score_only_instrumental_without_a_score_plans_with_the_model_and_returns_the_converted_score()
    {
        ModelSpec spec = await Spec();

        ScorePlanResult plan = await _engine.Music.PlanScoreAsync(spec, new MusicRequest { Prompt = "", Genre = "pop", Instrumental = true });

        Assert.Equal(["music-load(stt-resident=False)", "plan", "budget"], Events);
        Assert.Contains("C8D8E16", plan.Abc);
        Assert.DoesNotContain("Vocal\nC8", plan.Abc);
    }

    [Fact]
    public async Task A_score_only_cover_with_a_cpu_engine_is_refused_before_anything_loads()
    {
        using InferenceEngine cpu = new("cpu");
        ModelSpec spec = await Spec();

        await Assert.ThrowsAsync<NotSupportedException>(() => cpu.Music.PlanScoreAsync(spec, Cover()));
    }

    [Fact]
    public async Task A_request_without_the_new_fields_runs_exactly_as_before()
    {
        ModelSpec spec = await Spec();
        MusicRequest request = new() { Prompt = "[verse]\nla", Genre = "pop", Duration = 10, Seed = 5, Yue2Cot = "off" };

        AudioResult result = await _engine.Music.GenerateAsync(spec, request);

        Assert.Equal(["music-load(stt-resident=False)", "render"], Events);
        Assert.Equal("[verse]\nla", Rendered!.Prompt);
        Assert.Equal("pop", Rendered.Genre);
        Assert.Equal("off", Rendered.Yue2Cot);
        Assert.Null(Rendered.Yue2Abc);
        Assert.Equal(["channels", "model", "seed"], Sorted(result.Meta.Keys));
    }

    [Fact]
    public async Task A_family_that_cannot_make_an_instrumental_refuses_by_name_and_loads_nothing()
    {
        ModelSpec musicgen = new() { Requested = "musicgen", Modality = Modality.Music };

        NotSupportedException refusal = Assert.Throws<NotSupportedException>(
            () => _engine.Music.Validate(musicgen, new MusicRequest { Prompt = "a song", Instrumental = true }));

        Assert.Contains("musicgen", refusal.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("Instrumental", refusal.Message);
    }

    [Fact]
    public async Task The_transcriber_leaves_the_device_by_name_not_by_a_full_sweep_while_the_music_model_is_resident()
    {
        ModelSpec spec = await Spec();
        await SeedTranscriber();
        await _engine.Music.GenerateAsync(spec, Cover());
        await SeedTranscriber();
        int placementsBefore = _device.Placements;

        await _engine.Music.GenerateAsync(spec, Cover());

        // The weights of the resident music model are not sent away by the release: no device weight was freed beyond the transcriber's own.
        Assert.False(_engine.AudioRuntime.Stt.IsResident(TranscriberRepo));
        Assert.Equal(placementsBefore, _device.Placements);
        Assert.False(Runner!.Disposed);
    }
}
