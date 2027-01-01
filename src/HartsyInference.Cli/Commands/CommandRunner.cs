using System.Globalization;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Requests;
using Spectre.Console;

namespace HartsyInference.Cli.Commands;

/// <summary>Shared generation lifecycle for the modality commands: header, run, artifact save, cancellation, error handling.</summary>
/// <remarks>The engine owns backend + model load; this only adds the CLI-side header, result presentation, and persistence.</remarks>
public static class CommandRunner
{
    /// <summary>An omitted ordinal lets the engine choose the primary from the policy, including a nonzero first device.</summary>
    internal static InferenceEngine CreateEngine(string backend, int? gpu, EngineOptions? options) =>
        gpu is int ordinal ? new InferenceEngine(backend, ordinal, options) : new InferenceEngine(backend, options);

    /// <summary>Runs one generation end to end through the engine facade.</summary>
    public static int Run(
        Modality modality,
        ModelSpec spec,
        string prompt,
        ParamState parameters,
        string backendSelector,
        bool quiet,
        string? outputDir,
        string headerLabel,
        bool showResponseRule,
        int? gpuOrdinal = null,
        EngineOptions? engineOptions = null)
    {
        using CancellationTokenSource cts = new CancellationTokenSource();
        using IDisposable cancelBinding = BindCancelKey(cts);
        try
        {
            using InferenceEngine engine = CreateEngine(backendSelector, gpuOrdinal, engineOptions);
            // Before the fetch: a request the model cannot run must not cost a download.
            GenerationDispatch.Validate(engine, spec, prompt, parameters, out SpeechRequest? speech);
            using AcquiredModel acquired = ModelAcquisition.EnsureForGeneration(spec, parameters, prompt);
            spec = acquired.Spec;

            if (!quiet)
            {
                AnsiConsole.MarkupLine($"[#9aa4af]model[/] [{CliTheme.Accent}]{Markup.Escape(headerLabel)}[/]   " +
                    $"[#9aa4af]backend[/] [{CliTheme.Accent}]{Markup.Escape(engine.BackendDescription)}[/]");
            }

            if (!quiet && showResponseRule)
                AnsiConsole.Write(new Rule($"[{CliTheme.Accent}]response[/]").LeftJustified().RuleStyle("grey"));

            GeneratedArtifact artifact = GenerationDispatch
                .RunAsync(engine, spec, prompt, parameters, outputDir, quiet, speech, cts.Token)
                .GetAwaiter().GetResult();
            ResultPresenter.Present(artifact, quiet);

            string? saved = ArtifactWriter.Write(artifact, outputDir, prompt, force: ArtifactWriter.SaveTextResult(artifact, outputDir));
            if (saved is not null)
                AnsiConsole.MarkupLine($"[#9aa4af]saved[/] [{CliTheme.Accent}]{Markup.Escape(saved)}[/]");
            if (saved is not null && artifact.Companions.Count > 0)
            {
                string stem = Path.Combine(Path.GetDirectoryName(saved)!, Path.GetFileNameWithoutExtension(saved));
                foreach ((string suffix, _) in artifact.Companions)
                    AnsiConsole.MarkupLine($"[#9aa4af]saved[/] [{CliTheme.Accent}]{Markup.Escape($"{stem}.{suffix}")}[/]");
            }

            return 0;
        }
        catch (OperationCanceledException)
        {
            AnsiConsole.MarkupLine("\n[yellow]Cancelled.[/]");
            return 130;
        }
        catch (Exception ex)
        {
            // A long reply the engine could not use is the one thing worth keeping from a failed run: it goes to disk before the reason is printed.
            if (ex is UnusableReplyException unusable)
            {
                GeneratedArtifact reply = new() { Kind = ArtifactKind.Text, Text = unusable.RawText, Extension = "raw.txt", SlugHint = "unusable-reply" };
                if (ArtifactWriter.Write(reply, outputDir, "unusable-reply", force: true) is { } kept)
                    AnsiConsole.MarkupLine($"[#9aa4af]the model's reply, as written, is in[/] [{CliTheme.Accent}]{Markup.Escape(kept)}[/]");
            }

            return CliErrors.Report(ex, modality);
        }
    }

    /// <summary>Wires Ctrl+C to cancel <paramref name="cts"/> instead of killing the process; dispose the result to unhook.</summary>
    internal static IDisposable BindCancelKey(CancellationTokenSource cts)
    {
        ConsoleCancelEventHandler onCancel = (_, e) =>
        {
            e.Cancel = true;
            cts.Cancel();
        };
        Console.CancelKeyPress += onCancel;
        return new CancelKeyBinding(onCancel);
    }

    /// <summary>Returns false and prints <paramref name="message"/> in red when <paramref name="value"/> is null/whitespace.</summary>
    internal static bool RequireNonEmpty(string? value, string message, out int exitCode)
    {
        if (!string.IsNullOrWhiteSpace(value))
        {
            exitCode = 0;
            return true;
        }
        AnsiConsole.MarkupLine($"[red]{message}[/]");
        exitCode = 1;
        return false;
    }

    /// <summary>Returns false when both <paramref name="model"/> and <paramref name="modelPath"/> are null/whitespace.</summary>
    internal static bool RequireModelOrPath(string? model, string? modelPath, string modelFlag, string modelPathFlag, out int exitCode)
    {
        if (!string.IsNullOrWhiteSpace(model) || !string.IsNullOrWhiteSpace(modelPath))
        {
            exitCode = 0;
            return true;
        }
        AnsiConsole.MarkupLine($"[red]Specify a model with[/] [#2ea5e0]{modelFlag}[/] [red]or[/] [#2ea5e0]{modelPathFlag}[/][red].[/]");
        exitCode = 1;
        return false;
    }

    /// <summary>Returns false when <paramref name="path"/> names a directory. The preview is one PNG rewritten at each step, so a directory
    /// is refused here, before the model loads, rather than failing at the first write.</summary>
    internal static bool RequireFilePath(string? path, string flag, out int exitCode)
    {
        if (string.IsNullOrWhiteSpace(path) || (!Directory.Exists(path) && !Path.EndsInDirectorySeparator(path)))
        {
            exitCode = 0;
            return true;
        }
        AnsiConsole.MarkupLine($"[#2ea5e0]{flag}[/] [red]takes a file path, not a directory. Try[/] [#2ea5e0]{Markup.Escape(Path.Combine(path, "preview.png"))}[/][red].[/]");
        exitCode = 1;
        return false;
    }

    /// <summary>Picks a display label: catalog id, else checkpoint file name, else the model token, else <paramref name="fallback"/>.</summary>
    internal static string ResolveLabel(ModelSpec spec, string model, string? modelPath = null, string? fallback = null)
    {
        if (spec.Catalog?.Id is { } catalogId)
            return catalogId;
        if (modelPath is { Length: > 0 } path)
            return Path.GetFileName(path);
        if (model.Length > 0)
            return model;
        return fallback ?? model;
    }

    /// <summary>Forwards a tunable only when the flag was passed; an omitted flag reaches the engine as null.</summary>
    internal static void PutIfSet(this ParamState parameters, string key, IFormattable? value)
    {
        if (value is not null)
        {
            parameters.Put(key, value.ToString(null, CultureInfo.InvariantCulture));
        }
    }

    /// <summary>Forwards a string tunable only when the user actually passed a non-empty value.</summary>
    internal static void PutIfSet(this ParamState parameters, string key, string? value)
    {
        if (!string.IsNullOrWhiteSpace(value))
        {
            parameters.Put(key, value);
        }
    }

    /// <summary>Forwards the repeatable <c>--lora</c> names and their positionally matched <c>--lora-weight</c> strengths (a missing entry is 1.0), for every command that takes LoRAs.</summary>
    internal static void PutLoras(this ParamState parameters, string[]? loras, double[]? weights)
    {
        if (loras is not { Length: > 0 })
        {
            return;
        }
        parameters.Put("loras", string.Join('\n', loras));
        parameters.Put("lora-weights", string.Join('\n',
            loras.Select((_, i) => (weights is not null && i < weights.Length ? weights[i] : 1.0).ToString(CultureInfo.InvariantCulture))));
    }

    private sealed class CancelKeyBinding : IDisposable
    {
        private readonly ConsoleCancelEventHandler _handler;

        public CancelKeyBinding(ConsoleCancelEventHandler handler)
        {
            _handler = handler;
        }

        public void Dispose()
        {
            Console.CancelKeyPress -= _handler;
        }
    }
}
