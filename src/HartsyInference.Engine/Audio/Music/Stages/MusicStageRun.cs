using HartsyInference.Core.Logging;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Audio;

/// <summary>What the service adds to a run that saves or resumes stages: the bundle of the finished run, and the notes about a resume. Nothing here knows a family.</summary>
internal static class MusicStageRun
{
    /// <summary>Result note: the stage a resume started at.</summary>
    internal const string ResumedFromKey = "resumedFrom";

    /// <summary>Result note: the settings that differ from the bundle and were read.</summary>
    internal const string ResumeChangesKey = "resumeChanges";

    /// <summary>Result note: what to read about a resume besides the ignored settings (another checkpoint, other adapters).</summary>
    internal const string ResumeWarningsKey = "resumeWarnings";

    private static readonly string EngineVersion = Describe(typeof(MusicStageRun).Assembly);

    /// <summary>The engine version as a bundle records it: the informational version without the build's commit suffix.</summary>
    private static string Describe(System.Reflection.Assembly assembly)
    {
        string? version = assembly.GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
            .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion
            ?? assembly.GetName().Version?.ToString();
        return version is null ? "unknown" : version.Split('+')[0];
    }

    /// <summary>The notes of a resume: the stage, what the request changed, and the warnings, including a checkpoint other than the one that made the bundle. Logs each warning once.</summary>
    internal static IReadOnlyDictionary<string, string> ResumeNotes(StageResume resume, CheckpointIdentity? loaded)
    {
        Dictionary<string, string> notes = new(StringComparer.Ordinal) { [ResumedFromKey] = resume.Stage };
        if (resume.Changed.Count > 0) notes[ResumeChangesKey] = string.Join(",", resume.Changed);
        List<string> warnings = [.. resume.Warnings];
        CheckpointIdentity made = resume.Bundle.Checkpoint;
        if (loaded is not null && loaded != made)
        {
            warnings.Add($"The bundle was made with the checkpoint '{made.FileName}' ({made.Size} bytes); this run uses '{loaded.FileName}' ({loaded.Size} bytes). "
                + "The saved stages are used as they are, and the song can differ from the one the bundle came from.");
        }
        foreach (string warning in warnings) Logs.Warning($"[Audio][Music] {warning}");
        if (warnings.Count > 0) notes[ResumeWarningsKey] = string.Join("\n", warnings);
        return notes;
    }

    /// <summary>The bundle of a finished run: the request as it ran and the stage outputs. A resume's ignored settings go back to what the bundle had, because the stages that ran never read the new values.</summary>
    /// <exception cref="InvalidOperationException">The family returned no stage outputs for a request that asked to save them.</exception>
    internal static byte[] Bundle(StageSchema schema, CheckpointIdentity? identity, MusicRequest request, StageOutputs? outputs)
    {
        if (identity is null || outputs is null)
        {
            throw new InvalidOperationException($"The '{schema.Family}' music model returned no stages to save.");
        }
        // A seed nobody gave is recorded as the 0 the run sampled with, so a resume without one takes the same seed.
        SortedDictionary<string, string> fields = MusicRequestFields.Describe(request with { Seed = request.Seed ?? 0 });
        if (request.Resume is { } resume)
        {
            foreach (string name in resume.Ignored)
            {
                if (resume.Bundle.Request.TryGetValue(name, out string? was)) fields[name] = was;
                else fields.Remove(name);
            }
        }
        StageBundle bundle = new(StageBundleCodec.CurrentVersion, schema.Family, identity, EngineVersion, fields, outputs);
        return StageBundleCodec.Write(schema, bundle);
    }
}
