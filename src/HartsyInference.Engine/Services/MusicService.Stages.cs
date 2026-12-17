using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Saving and resuming the stages of a music run, and choosing a decoder: the request side of it. A family opts in with <see cref="MusicConstraints.Stages"/> and
/// <see cref="MusicConstraints.Decoders"/>; nothing here names a family.</summary>
public sealed partial class MusicService
{
    /// <summary>The words <see cref="PlanScoreAsync"/> reports a score pass under; a request that saves stages is honoured only there.</summary>
    private const string PlanScoreWhat = "plan a score";

    /// <summary>Reads what a request says about stages and decoders, before anything loads: opens its bundle, picks the stage, fills what it leaves unset from the bundle, and refuses what a resume cannot take.
    /// Adds the settings the resumed stage does not read to <paramref name="ignored"/>.</summary>
    /// <returns>The resume (null for a whole run) and the listed decoder to fetch (null for the checkpoint's own or a local file).</returns>
    private static (StageResume? Resume, string? DecoderName) CheckStages(ModelSpec spec, AudioModelSelector selector, MusicConstraints constraints, string? scoreWhat,
        ref MusicRequest request, ref IReadOnlyList<string> ignored)
    {
        StageResume? resume = null;
        if (request.ResumeFrom is not null || !string.IsNullOrWhiteSpace(request.ResumeStage))
        {
            if (scoreWhat is not null)
            {
                throw new ArgumentException($"A resume renders the song in its bundle; it cannot {scoreWhat}. Drop ResumeFrom.", nameof(request));
            }
            StageSchema schema = MusicCatalog.Resolve(selector.Id).StageSchema
                ?? throw new NotSupportedException($"The '{selector.Id}' music family saves no stages, so it has nothing to resume.");
            StageResume prepared = MusicStageResume.Prepare(schema, request, out MusicRequest resolved) ?? throw new ArgumentException("ResumeStage names the stage a resume starts at, but ResumeFrom holds no bundle.", nameof(request));
            resume = prepared;
            request = resolved with { Resume = resume };
            if (!request.Instrumental && !HasPromptOrConditioning(spec, request))
            {
                throw new ArgumentException("The bundle holds no prompt or genre and the request brings none; give one to resume.", nameof(request));
            }
            if (resume.Ignored.Count > 0)
            {
                ignored = [.. ignored.Concat(resume.Ignored).Distinct(StringComparer.Ordinal)];
            }
        }
        if (request.SaveStages && (scoreWhat is not null && scoreWhat != PlanScoreWhat))
        {
            ignored = [.. ignored, nameof(MusicRequest.SaveStages)];
        }
        (string? name, string? path) = MusicDecoderChoice.Parse(request.Decoder, constraints);
        if (path is not null)
        {
            request = request with { DecoderFile = path };
        }
        return (resume, name);
    }

    /// <summary>The request with the file of a decoder the family lists by name, fetched when it is not there; the request itself when it names none.</summary>
    private static async Task<MusicRequest> WithDecoderAsync(MusicModelDescriptor descriptor, string? decoderName, MusicRequest request, CancellationToken cancel)
    {
        if (decoderName is null)
        {
            return request;
        }
        Func<string, CancellationToken, Task<string>> fetch = descriptor.FetchDecoderAsync
            ?? throw new NotSupportedException($"This music family lists the decoder '{decoderName}' but cannot fetch it.");
        return request with { DecoderFile = await fetch(decoderName, cancel).ConfigureAwait(false) };
    }

    /// <summary>The weights a run needs on the device, when that is less than the whole checkpoint: a resume counts only the stages it runs. Null counts the checkpoint.</summary>
    private static long? FootprintOf(MusicModelDescriptor descriptor, MusicRequest request)
        => request.Resume is { } resume ? descriptor.ResumeFootprintBytes?.Invoke(resume.Stage) : null;

    /// <summary>Adds what a run that saves or resumes stages reports: the resume's notes and, when asked, the bundle.</summary>
    private static AudioResult WithStages(AudioResult result, StageSchema? schema, IMusicRunner runner, MusicRequest request, MusicAudio audio)
    {
        if (schema is null)
        {
            return result;
        }
        Dictionary<string, string>? meta = null;
        if (request.Resume is { } resume)
        {
            meta = new Dictionary<string, string>(result.Meta, StringComparer.Ordinal);
            foreach ((string name, string value) in MusicStageRun.ResumeNotes(resume, runner.StageIdentity)) meta[name] = value;
        }
        byte[]? bundle = request.SaveStages ? MusicStageRun.Bundle(schema, runner.StageIdentity, request, audio.Stages) : null;
        return meta is null && bundle is null ? result : result with { Meta = meta ?? result.Meta, StageBundle = bundle };
    }
}
