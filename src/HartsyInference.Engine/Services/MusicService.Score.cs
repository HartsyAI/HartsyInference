using System.Globalization;
using HartsyInference.Audio.Io;
using HartsyInference.Audio.Notation;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>The score steps of a music run: a cover transcribed from a recording, and an instrumental song. They sit in front of the family's own run, in the service,
/// for every family that declares them (<see cref="Recipes.MusicInputs.ScoreCover"/>, <see cref="Recipes.MusicInputs.ScoreInstrumental"/>).
/// What they need no model for runs before the model loads, so a request that will be refused costs nothing.</summary>
public sealed partial class MusicService
{
    /// <summary>Result note: how many windows the cover recording was transcribed in.</summary>
    internal const string TranscriptionWindowsKey = "transcriptionWindows";

    /// <summary>Result note: whether the transcription of the cover recording was cut at the transcriber's token limit. It sits beside <c>abcTruncated</c>.</summary>
    internal const string TranscriptionTruncatedKey = "transcriptionTruncated";

    /// <summary>Result note: what to know when the transcription was cut.</summary>
    internal const string TranscriptionWarningKey = "transcriptionWarning";

    /// <summary>Result note: the lyrics held sung words and an instrumental song dropped them.</summary>
    internal const string InstrumentalLyricsDroppedKey = "instrumentalLyricsDropped";

    /// <summary>Result note: the score that was rendered, as the family reports it too.</summary>
    internal const string ScoreKey = "abc";

    /// <summary>Share of a run's progress given to transcribing a recording; an estimate, like the other stage weights.</summary>
    private const double TranscribeWeight = 10;

    /// <summary>Share of a run's progress given to planning a score first; the weight a family gives its own score stage.</summary>
    private const double PlanWeight = 10;

    /// <summary>What the steps of one run have found so far; filled before the model loads.</summary>
    private sealed class ScoreWork(CheckedRequest checkedRequest)
    {
        /// <summary>The planning mode the caller wrote.</summary>
        public string? CallerMode { get; } = MusicScoreSteps.CallerMode(checkedRequest.Request);

        /// <summary>The result notes the steps add.</summary>
        public Dictionary<string, string> Notes { get; } = new(StringComparer.Ordinal);

        /// <summary>The problems and warnings of the score, from the caller's own and from the transcription.</summary>
        public List<string> ScoreProblems { get; } = [.. checkedRequest.ScoreWarnings];

        /// <summary>What the caller should read about this run besides the score's problems.</summary>
        public List<string> Notices { get; } = [];

        /// <summary>The transcription was cut at the transcriber's token limit.</summary>
        public bool TranscriptionTruncated { get; set; }

        /// <summary>The notes of the finished run: the steps' own, and the score that was rendered.</summary>
        public IReadOnlyDictionary<string, string> NotesFor(MusicRequest rendered)
        {
            Dictionary<string, string> notes = new(Notes, StringComparer.Ordinal);
            if (MusicScoreSteps.ScoreOf(rendered) is { Length: > 0 } score) notes[ScoreKey] = score;
            return notes;
        }

        /// <summary>The score's problems then the notices, for the one place a plan result reports them.</summary>
        public IReadOnlyList<string> Everything() => [.. ScoreProblems, .. Notices];
    }

    private Task<AudioResult> GenerateWithScoreAsync(ModelSpec spec, CheckedRequest checkedRequest, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        ScoreSteps steps = checkedRequest.Steps;
        AudioModelSelector selector = checkedRequest.Selector;
        MusicRequest request = checkedRequest.Request;
        MusicModelDescriptor descriptor = MusicCatalog.Resolve(selector.Id);
        ThrottledProgress throttle = new ThrottledProgress(progress ?? new LoggedProgress(LogTag));
        WavSampleFormat wavFormat = request.WavFormat ?? WavSampleFormat.Pcm16;
        IBackend backend = _engine.Backend;
        MusicLoadContext loadContext = BuildLoadContext(backend, request, descriptor.SupportsLayerSharding);
        string checkpointKey = descriptor.CacheKey(selector);
        string key = checkpointKey + loadContext.CacheSuffix();
        RequireTranscriberDevice(steps);

        return FlushOnFailure(throttle, async () =>
        {
            ScoreWork work = new ScoreWork(checkedRequest);
            StagedProgress staged = new StagedProgress(ScoreStages(steps, descriptor, request, ResidentAtStart(steps, key)), throttle);
            MusicRequest prepared = await PrepareScoreAsync(checkedRequest, work, staged, cancel).ConfigureAwait(false);
            return await _engine.AudioRuntime.RunAsync(backend, Job(key, checkpointKey, loadContext, prepared, FootprintOf(descriptor, prepared)), async ct =>
            {
                if (!_engine.AudioRuntime.Music.IsResident(key))
                    staged.Report(MusicStageNames.Loading, 0, 1);
                IMusicRunner runner = await _engine.AudioRuntime.Music
                    .GetOrLoadAsync(key, token => LoadRunner(descriptor, loadContext, selector, token), ct).ConfigureAwait(false);
                ct.ThrowIfCancellationRequested();
                // Derived from the prepared request every time the work runs, so a retry after running out of memory plans again from the same start.
                MusicRequest rendered = steps.PlansFirst ? PlanScoreFirst(runner, backend, prepared, staged, ct) : prepared;
                MusicRequest run = await WithDecoderAsync(descriptor, checkedRequest.DecoderName, rendered, ct).ConfigureAwait(false);
                return Render(runner, backend, run, staged, ct, key, wavFormat, checkedRequest.Ignored, work.ScoreProblems, work.NotesFor(rendered), descriptor.StageSchema);
            }, cancel, stageBackends: loadContext.ShardStages is { Count: >= 2 } stages ? [.. stages.Select(s => s.Backend)] : null).ConfigureAwait(false);
        });
    }

    private Task<ScorePlanResult> SymbolicWithScoreAsync(ModelSpec spec, CheckedRequest checkedRequest, string what, bool plansScore, bool reportsProgress,
        IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        ScoreSteps steps = checkedRequest.Steps;
        AudioModelSelector selector = checkedRequest.Selector;
        MusicRequest request = checkedRequest.Request;
        MusicModelDescriptor descriptor = MusicCatalog.Resolve(selector.Id);
        IBackend backend = _engine.Backend;
        MusicLoadContext loadContext = BuildLoadContext(backend, request, descriptor.SupportsLayerSharding);
        string checkpointKey = descriptor.CacheKey(selector);
        string key = checkpointKey + loadContext.CacheSuffix();
        ThrottledProgress? throttle = reportsProgress ? new ThrottledProgress(progress ?? new LoggedProgress(LogTag)) : null;
        // A score that is settled without the model is returned without loading one; a budget always needs the model's tokenizer.
        bool needsModel = !plansScore || steps.PlansFirst;
        RequireTranscriberDevice(steps);

        return FlushOnFailure(throttle, async () =>
        {
            ScoreWork work = new ScoreWork(checkedRequest);
            StagedProgress? staged = throttle is null ? null
                : new StagedProgress(Compose(steps, steps.PlansFirst ? [(MusicStageNames.Score, PlanWeight)] : [], ResidentAtStart(steps, key)), throttle);
            MusicRequest prepared = await PrepareScoreAsync(checkedRequest, work, staged, cancel).ConfigureAwait(false);
            if (!needsModel)
            {
                staged?.Complete();
                return WithNotices(new ScorePlanResult { Abc = MusicScoreSteps.ScoreOf(prepared), Truncated = work.TranscriptionTruncated }, checkedRequest, work);
            }
            ScorePlanResult result = await _engine.AudioRuntime.RunAsync(backend, Job(key, checkpointKey, loadContext, prepared), async ct =>
            {
                if (!_engine.AudioRuntime.Music.IsResident(key))
                    staged?.Report(MusicStageNames.Loading, 0, 1);
                IMusicRunner runner = await _engine.AudioRuntime.Music
                    .GetOrLoadAsync(key, token => LoadRunner(descriptor, loadContext, selector, token), ct).ConfigureAwait(false);
                ct.ThrowIfCancellationRequested();
                MusicRequest rendered = steps.PlansFirst ? PlanScoreFirst(runner, backend, prepared, staged, ct) : prepared;
                // The family's budget of the score as it will be rendered, which is not the score it planned.
                ScorePlanResult budget = runner.Budget(rendered) ?? throw new NotSupportedException($"The music model '{selector.Id}' cannot {what}.");
                staged?.Complete();
                return budget with { Abc = MusicScoreSteps.ScoreOf(rendered), Truncated = work.TranscriptionTruncated };
            }, cancel, stageBackends: loadContext.ShardStages is { Count: >= 2 } stages ? [.. stages.Select(s => s.Backend)] : null).ConfigureAwait(false);
            return WithNotices(result, checkedRequest, work);
        });
    }

    private static ScorePlanResult WithNotices(ScorePlanResult result, CheckedRequest checkedRequest, ScoreWork work)
    {
        if (checkedRequest.Ignored.Count > 0) result = result with { IgnoredInputs = checkedRequest.Ignored };
        IReadOnlyList<string> warnings = work.Everything();
        return warnings.Count == 0 ? result : result with { ScoreWarnings = warnings };
    }

    /// <summary>The warning for an instrumental request whose lyrics hold sung words, which no instrumental song sings; null when it holds none. Logs it once, here.</summary>
    private static string? DroppedWordsNotice(MusicRequest request)
    {
        if (!request.Instrumental || !AbcInstrumentalPrompt.HasSungWords(request.Prompt))
        {
            return null;
        }
        const string dropped = "The lyrics hold sung words; an instrumental song has none, so the words were dropped.";
        Logs.Warning($"{LogTag} {dropped}");
        return dropped;
    }

    /// <summary>The result notes of a run with no score step: only the dropped words of a family that makes its own instrumental song.</summary>
    private static IReadOnlyDictionary<string, string>? PlainNotes(MusicRequest request)
        => DroppedWordsNotice(request) is null ? null : new Dictionary<string, string> { [InstrumentalLyricsDroppedKey] = "true" };

    /// <summary>Whether the stage table counts the music model as loaded. A run that transcribes first cannot know: making room for the transcriber may evict the music model, so
    /// the table keeps its loading stage and a model that stayed simply skips it.</summary>
    private bool ResidentAtStart(ScoreSteps steps, string key) => !steps.Transcribe && _engine.AudioRuntime.Music.IsResident(key);

    /// <summary>Refuses the CPU for a cover before anything is fetched or loaded: the transcriber of a recording needs a GPU.</summary>
    private void RequireTranscriberDevice(ScoreSteps steps)
    {
        if (steps.Transcribe) _engine.TranscribeInternal.RequireBackend(MusicScoreSteps.TranscriberSpec);
    }

    /// <summary>The steps that need no music model, in order: the cover is transcribed (and the transcriber leaves the device), then a score that is already in hand is made
    /// instrumental. Returns the request the family is run with, or, when it still has to plan a score first, the request that carries what the plan needs.</summary>
    private async Task<MusicRequest> PrepareScoreAsync(CheckedRequest checkedRequest, ScoreWork work, StagedProgress? staged, CancellationToken cancel)
    {
        ScoreSteps steps = checkedRequest.Steps;
        MusicRequest request = checkedRequest.Request;
        if (DroppedWordsNotice(request) is { } dropped)
        {
            work.Notes[InstrumentalLyricsDroppedKey] = "true";
            work.Notices.Add(dropped);
        }
        if (steps.Transcribe)
        {
            request = await TranscribeCoverAsync(request, steps, work, staged, cancel).ConfigureAwait(false);
        }
        if (steps.Instrumental && !steps.PlansFirst)
        {
            // The reference keeps a cover's chords only when asked; a score that was given or planned keeps its own.
            request = MusicScoreSteps.Instrumentalize(request, steps.Transcribe ? MusicScoreSteps.ScoreOrigin.Transcription : MusicScoreSteps.ScoreOrigin.Given,
                keepChords: !steps.Transcribe || steps.KeepHarmony, callerMode: steps.Transcribe ? null : work.CallerMode);
        }
        return request;
    }

    /// <summary>Transcribes the cover recording through the transcription service, which drops the transcriber from the device whatever the outcome, and puts the score
    /// into the request in place of the recording.</summary>
    private async Task<MusicRequest> TranscribeCoverAsync(MusicRequest request, ScoreSteps steps, ScoreWork work, StagedProgress? staged, CancellationToken cancel)
    {
        staged?.Report(MusicStageNames.Transcribe, 0, 1);
        TranscribeService.ScoreRun run = new(
            staged is null ? null : (done, total) => staged.Report(MusicStageNames.Transcribe, done, total),
            ReleaseAfter: true);
        ScoreTranscriptResult transcript = await _engine.TranscribeInternal
            .RunScoreAsync(MusicScoreSteps.TranscriberSpec, new AudioRequest { Audio = request.Cover!, Memory = request.Memory }, run, cancel).ConfigureAwait(false);
        cancel.ThrowIfCancellationRequested();

        work.Notes[TranscriptionWindowsKey] = transcript.WindowCount.ToString(CultureInfo.InvariantCulture);
        work.Notes[TranscriptionTruncatedKey] = transcript.Truncated ? "true" : "false";
        if (transcript.Truncated)
        {
            const string cut = "The transcription of the cover recording was cut at the transcriber's token limit, so the score stops before the recording does.";
            Logs.Warning($"{LogTag} {cut}");
            work.Notes[TranscriptionWarningKey] = cut;
            work.Notices.Add(cut);
            work.TranscriptionTruncated = true;
        }
        string abc = steps.KeepHarmony ? transcript.FullAbc : transcript.MelodyAbc;
        work.ScoreProblems.AddRange(MusicScoreSteps.RequireUsableTranscription(abc));
        return MusicScoreSteps.WithScore(request, abc, steps.KeepHarmony ? "full" : "melody") with { Cover = null };
    }

    /// <summary>Plans the score with the loaded runner and makes it instrumental: the same runner and the same seed as the render.</summary>
    private static MusicRequest PlanScoreFirst(IMusicRunner runner, IBackend backend, MusicRequest prepared, StagedProgress? staged, CancellationToken cancel)
    {
        ScorePlanResult plan = runner.PlanScore(backend, MusicScoreSteps.ForPlanning(prepared), staged, cancel)
            ?? throw new NotSupportedException("The music model plans no score, so it cannot plan the score of an instrumental song.");
        cancel.ThrowIfCancellationRequested();
        return MusicScoreSteps.FromPlan(prepared, plan);
    }

    /// <summary>The stage table of a run with score steps: the transcription, then the family's own stages with a loading stage before them when it is not resident.</summary>
    private static IReadOnlyList<(string Name, double Weight)> ScoreStages(ScoreSteps steps, MusicModelDescriptor descriptor, MusicRequest request, bool resident)
    {
        List<(string Name, double Weight)> model = [];
        if (steps.PlansFirst) model.Add((MusicStageNames.Score, PlanWeight));
        model.AddRange(descriptor.Stages(MusicScoreSteps.WithPlaceholderScore(request)));
        return Compose(steps, model, resident);
    }

    private static IReadOnlyList<(string Name, double Weight)> Compose(ScoreSteps steps, IReadOnlyList<(string Name, double Weight)> model, bool resident)
    {
        List<(string Name, double Weight)> stages = [];
        if (steps.Transcribe) stages.Add((MusicStageNames.Transcribe, TranscribeWeight));
        stages.AddRange(model.Count == 0 ? model : WithLoading(model, resident));
        return stages;
    }
}
