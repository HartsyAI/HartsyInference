using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>Matches a request to the stage bundle it resumes: reads and checks the bundle, picks the stage, fills what the request leaves unset from the bundle, and sorts every field that
/// differs into read, ignored or refused, by the family's schema. Nothing here knows a family.</summary>
internal static class MusicStageResume
{
    /// <summary>Resumes <paramref name="request"/> from its <see cref="MusicRequest.ResumeFrom"/>, or returns null when it has none.</summary>
    /// <param name="resolved">The request with the unset fields taken from the bundle.</param>
    /// <exception cref="StageBundleException">The bundle is damaged or foreign, or holds nothing the named stage can continue from.</exception>
    /// <exception cref="ArgumentException">The request changes what the stage it resumes at cannot take, or brings an input a resume cannot serve.</exception>
    internal static StageResume? Prepare(StageSchema schema, MusicRequest request, out MusicRequest resolved)
    {
        ArgumentNullException.ThrowIfNull(schema);
        ArgumentNullException.ThrowIfNull(request);
        resolved = request;
        if (request.ResumeFrom is null)
        {
            if (!string.IsNullOrWhiteSpace(request.ResumeStage))
            {
                throw new ArgumentException("ResumeStage names the stage a resume starts at, but ResumeFrom holds no bundle.", nameof(request));
            }
            return null;
        }
        StageBundle bundle = StageBundleCodec.Read(schema, request.ResumeFrom);
        string stage = ChooseStage(schema, bundle, request.ResumeStage);
        RefuseInputsOfOtherRuns(request);
        resolved = Inherit(request, bundle);

        List<string> changed = [], ignored = [], refused = [], warnings = [];
        foreach (StageFieldRule rule in schema.Fields)
        {
            string? now = MusicRequestFields.Get(resolved, rule.Field), was = bundle.Request.GetValueOrDefault(rule.Field);
            if (string.Equals(now, was, StringComparison.Ordinal))
            {
                continue;
            }
            bool reads = rule.ReadAt.Contains(stage);
            if (rule.MustMatchAt?.Contains(stage) == true)
            {
                refused.Add(rule.Field);
            }
            else if (rule.Field == nameof(MusicRequest.Loras))
            {
                (reads ? warnings : ignored).Add(reads ? LoraWarning(was, now) : rule.Field);
            }
            else
            {
                (reads ? changed : ignored).Add(rule.Field);
            }
        }
        if (refused.Count > 0)
        {
            throw new ArgumentException(RefusalText(schema, stage, refused), nameof(request));
        }
        return new StageResume(bundle, stage, changed, ignored, warnings);
    }

    /// <summary>The stage a resume starts at: the one named, which the bundle must be able to continue, or the one after the last stage it holds.</summary>
    private static string ChooseStage(StageSchema schema, StageBundle bundle, string? named)
    {
        List<string> possible = [.. schema.Outputs.Take(bundle.Outputs.Held.Count).Select(output => output.ResumeStage)];
        if (string.IsNullOrWhiteSpace(named))
        {
            return possible[^1];
        }
        string wanted = named.Trim().ToLowerInvariant();
        if (possible.Contains(wanted))
        {
            return wanted;
        }
        throw new ArgumentException(schema.ResumeStages.Contains(wanted)
            ? $"The bundle holds the {string.Join(", ", bundle.Outputs.Held)} stage(s) only, so it cannot resume at '{wanted}'. Resume at {string.Join(", ", possible.Select(s => $"'{s}'"))}."
            : $"'{named}' is not a stage of the '{schema.Family}' family. Choose one of: {string.Join(", ", schema.ResumeStages)}.", nameof(MusicRequest.ResumeStage));
    }

    /// <summary>A resume continues a song as it was rendered: a source clip, a cover or an instrumental rewrite belongs to a run that makes the score, which this one does not.</summary>
    private static void RefuseInputsOfOtherRuns(MusicRequest request)
    {
        string? name = request.Cover is { Data.Length: > 0 } ? nameof(MusicRequest.Cover)
            : request.Continuation is { Data.Length: > 0 } ? nameof(MusicRequest.Continuation)
            : request.Repaint is { Data.Length: > 0 } ? nameof(MusicRequest.Repaint)
            : request.Instrumental ? nameof(MusicRequest.Instrumental) : null;
        if (name is not null)
        {
            throw new ArgumentException(
                $"A resume continues the song in its bundle as it was rendered, so it cannot take {name}. Drop {name}, or run the song again from the start with it.", nameof(request));
        }
    }

    /// <summary>The request with each stored field it leaves unset taken from the bundle, so a resume needs only what it changes.</summary>
    private static MusicRequest Inherit(MusicRequest request, StageBundle bundle)
    {
        foreach ((string name, string value) in bundle.Request)
        {
            if (MusicRequestFields.Get(request, name) is null)
            {
                request = MusicRequestFields.Set(request, name, value);
            }
        }
        return request;
    }

    private static string RefusalText(StageSchema schema, string stage, List<string> refused)
    {
        string? earlier = schema.ResumeStages.TakeWhile(s => s != stage).LastOrDefault(s => refused.All(field =>
            schema.Fields.First(rule => rule.Field == field) is { } rule && rule.ReadAt.Contains(s) && rule.MustMatchAt?.Contains(s) != true));
        string where = earlier is null ? "Run the song again from the start" : $"Resume at '{earlier}' to change them";
        return $"{string.Join(", ", refused)} differ from the bundle, and the '{stage}' stage continues from what they wrote into it. {where}, or leave them as the bundle has them.";
    }

    private static string LoraWarning(string? was, string? now)
        => $"The bundle was made with {(was is null ? "no LoRA" : $"the LoRA(s) {was}")}; this resume runs with {(now is null ? "none" : now)}.";
}
