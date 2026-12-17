using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Spectre.Console;

namespace HartsyInference.Cli.Commands;

/// <summary>Makes the songs of a batch file with one loaded model, one after another. A song that fails is written down and the rest go on; Ctrl+C ends the song it is in at the next stage check and
/// the rest are not run. <c>results.jsonl</c> in the output folder holds one line per song.</summary>
internal static class MusicBatch
{
    /// <summary>The results file in the batch's output folder.</summary>
    internal const string ResultsFile = "results.jsonl";

    /// <summary>Exit code of a batch with a line that fails its check, which runs nothing.</summary>
    internal const int InvalidExitCode = 2;

    /// <summary>Exit code of a batch in which a song failed.</summary>
    internal const int FailedExitCode = 1;

    /// <summary>Runs the batch file <paramref name="file"/>.</summary>
    internal static int Run(string file, MusicCommand.Settings settings, ParamState parameters, ModelSpec spec, string label, int? gpu, EngineOptions? engineOptions)
    {
        if (!File.Exists(file))
        {
            AnsiConsole.MarkupLine($"[red]Batch file not found:[/] {Markup.Escape(file)}");
            return 1;
        }
        string folder = Path.GetFullPath(string.IsNullOrWhiteSpace(settings.Output) ? Path.Combine(RepoPaths.OutputRoot(), "batch-" + DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture)) : settings.Output);
        using CancellationTokenSource cts = new();
        using IDisposable cancelBinding = CommandRunner.BindCancelKey(cts);
        using InferenceEngine engine = gpu.HasValue || engineOptions is not null
            ? new InferenceEngine(settings.Backend, gpu ?? 0, engineOptions)
            : new InferenceEngine(settings.Backend);
        try
        {
            MusicRequest defaults = GenerationDispatch.BuildMusicRequest("", parameters);
            IReadOnlyList<MusicBatchSong> songs = MusicBatchFile.Parse(File.ReadAllLines(file), defaults, out IReadOnlyList<string> errors);
            List<string> problems = [.. errors, .. Problems(engine.Music, spec, songs)];
            if (problems.Count > 0)
            {
                foreach (string problem in problems)
                {
                    AnsiConsole.MarkupLine($"[red]{Markup.Escape(problem)}[/]");
                }
                AnsiConsole.MarkupLine($"[red]{problems.Count} problem(s) in {Markup.Escape(Path.GetFileName(file))}; nothing was run.[/]");
                return InvalidExitCode;
            }

            using AcquiredModel acquired = ModelAcquisition.EnsurePresent(spec);
            if (!settings.Quiet)
            {
                AnsiConsole.MarkupLine($"[#9aa4af]model[/] [{CliTheme.Accent}]{Markup.Escape(label)}[/]   [#9aa4af]backend[/] [{CliTheme.Accent}]{Markup.Escape(engine.BackendDescription)}[/]   "
                    + $"[#9aa4af]songs[/] [{CliTheme.Accent}]{songs.Count}[/]   [#9aa4af]folder[/] [{CliTheme.Accent}]{Markup.Escape(folder)}[/]");
            }
            Directory.CreateDirectory(folder);
            return RunSongs(engine.Music, acquired.Spec, songs, folder, settings.SkipDone, settings.Quiet, cts.Token);
        }
        catch (OperationCanceledException)
        {
            AnsiConsole.MarkupLine("\n[yellow]Cancelled.[/]");
            return 130;
        }
        catch (Exception ex)
        {
            return CliErrors.Report(ex, Modality.Music);
        }
    }

    /// <summary>What the service refuses of each song before any runs, one message per song with its line and id.</summary>
    internal static IReadOnlyList<string> Problems(IMusicService music, ModelSpec spec, IReadOnlyList<MusicBatchSong> songs)
    {
        List<string> problems = [];
        foreach (MusicBatchSong song in songs)
        {
            try
            {
                music.Validate(spec, song.Request);
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or InvalidOperationException or HartsyInference.Core.Exceptions.HartsyInferenceException)
            {
                problems.Add($"line {song.Line} ({song.Id}): {ex.Message}");
            }
        }
        return problems;
    }

    /// <summary>Runs the songs in order into <paramref name="folder"/>; the result is the exit code.</summary>
    internal static int RunSongs(IMusicService music, ModelSpec spec, IReadOnlyList<MusicBatchSong> songs, string folder, bool skipDone, bool quiet, CancellationToken cancel)
    {
        string resultsPath = Path.Combine(folder, ResultsFile);
        Dictionary<string, string> done = skipDone ? DoneLines(resultsPath, folder) : [];
        List<string> lines = [];
        int failed = 0, notRun = 0;
        bool cancelled = false;
        foreach (MusicBatchSong song in songs)
        {
            if (cancelled || cancel.IsCancellationRequested)
            {
                cancelled = true;
                notRun++;
                lines.Add(Line(song, ok: false, error: "not run: the batch was stopped"));
                File.WriteAllLines(resultsPath, lines);
                continue;
            }
            if (done.TryGetValue(song.Id, out string? earlier))
            {
                lines.Add(earlier);
                File.WriteAllLines(resultsPath, lines);
                if (!quiet) AnsiConsole.MarkupLine($"[#9aa4af]skipped[/] {Markup.Escape(song.Id)} (done)");
                continue;
            }
            if (!quiet) AnsiConsole.MarkupLine($"[#9aa4af]song[/] [{CliTheme.Accent}]{Markup.Escape(song.Id)}[/] (line {song.Line})");
            lines.Add(RunSong(music, spec, song, folder, quiet, cancel, out bool stopped, out bool ok));
            File.WriteAllLines(resultsPath, lines);
            if (!ok) failed++;
            cancelled = stopped;
        }
        if (!quiet)
        {
            AnsiConsole.MarkupLine($"[#9aa4af]batch[/] {songs.Count - failed - notRun} of {songs.Count} songs made, {failed} failed, {notRun} not run; see {Markup.Escape(resultsPath)}");
        }
        return cancelled ? 130 : failed > 0 ? FailedExitCode : 0;
    }

    private static string RunSong(IMusicService music, ModelSpec spec, MusicBatchSong song, string folder, bool quiet, CancellationToken cancel, out bool stopped, out bool ok)
    {
        stopped = false;
        ok = false;
        Stopwatch clock = Stopwatch.StartNew();
        try
        {
            ConsoleStepProgress? progress = quiet ? null : new ConsoleStepProgress(song.Id);
            AudioResult result;
            try
            {
                result = music.GenerateAsync(spec, song.Request, progress, cancel).GetAwaiter().GetResult();
            }
            finally
            {
                progress?.Finish();
            }
            string wav = Path.Combine(folder, song.Stem.Replace('/', Path.DirectorySeparatorChar) + ".wav");
            Directory.CreateDirectory(Path.GetDirectoryName(wav)!);
            File.WriteAllBytes(wav, result.Data);
            Dictionary<string, string> files = new(StringComparer.Ordinal) { ["wav"] = Relative(folder, wav) };
            if (result.Meta.GetValueOrDefault("abc") is { Length: > 0 } score)
            {
                string abc = Path.ChangeExtension(wav, ".abc");
                File.WriteAllText(abc, score, new UTF8Encoding(false));
                files["abc"] = Relative(folder, abc);
            }
            if (result.StageBundle is { } bundle)
            {
                string stages = Path.ChangeExtension(wav, ".stages.safetensors");
                File.WriteAllBytes(stages, bundle);
                files["stages"] = Relative(folder, stages);
            }
            ok = true;
            return Line(song, ok: true, error: null, files, result, clock.Elapsed);
        }
        catch (OperationCanceledException)
        {
            stopped = true;
            return Line(song, ok: false, error: "cancelled");
        }
        catch (Exception ex)
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(song.Id)} failed:[/] {Markup.Escape(ex.Message)}");
            return Line(song, ok: false, error: ex.Message);
        }
    }

    private static string Relative(string folder, string path) => Path.GetRelativePath(folder, path).Replace('\\', '/');

    /// <summary>One line of <c>results.jsonl</c>.</summary>
    private static string Line(MusicBatchSong song, bool ok, string? error, Dictionary<string, string>? files = null, AudioResult? result = null, TimeSpan? took = null)
    {
        JsonObject line = new() { ["id"] = song.Id, ["line"] = song.Line, ["ok"] = ok };
        if (error is not null) line["error"] = error;
        if (files is not null) foreach ((string kind, string path) in files) line[kind] = path;
        if (result is not null)
        {
            line["seconds"] = Math.Round(result.DurationSeconds, 3);
            line["took"] = Math.Round((took ?? TimeSpan.Zero).TotalSeconds, 1);
            JsonObject notes = [];
            foreach (string key in new[] { "seed", "truncated", "abcTruncated", "ignoredInputs", "resumedFrom", "resumeChanges", "resumeWarnings", "scoreWarnings" })
            {
                if (result.Meta.GetValueOrDefault(key) is { Length: > 0 } value) notes[key] = value;
            }
            if (notes.Count > 0) line["notes"] = notes;
        }
        return line.ToJsonString();
    }

    /// <summary>The lines of an earlier results file for songs that are done: made, and with their WAV still in the folder.</summary>
    private static Dictionary<string, string> DoneLines(string resultsPath, string folder)
    {
        Dictionary<string, string> done = new(StringComparer.OrdinalIgnoreCase);
        if (!File.Exists(resultsPath))
        {
            return done;
        }
        foreach (string text in File.ReadAllLines(resultsPath))
        {
            try
            {
                if (JsonNode.Parse(text) is JsonObject line && line["ok"]?.GetValue<bool>() == true && line["id"]?.GetValue<string>() is { } id
                    && line["wav"]?.GetValue<string>() is { } wav && File.Exists(Path.Combine(folder, wav)))
                {
                    done[id] = text;
                }
            }
            catch (Exception ex) when (ex is JsonException or InvalidOperationException or FormatException)
            {
                // A line this engine did not write is not a finished song.
            }
        }
        return done;
    }
}
