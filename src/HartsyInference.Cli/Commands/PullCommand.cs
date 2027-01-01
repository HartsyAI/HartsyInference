using System.ComponentModel;
using HartsyInference.Cli.Infra;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.ModelAssets.Registry;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Downloads a model from HuggingFace (or registers a local path) into the on-disk cache.</summary>
public sealed class PullCommand : AsyncCommand<PullCommand.Settings>
{
    /// <summary>Options for <c>hartsy pull</c>.</summary>
    public sealed class Settings : CommandSettings
    {
        /// <summary>HuggingFace repo id (e.g. "stabilityai/sdxl") or a local file/directory path.</summary>
        [CommandArgument(0, "<model>")]
        [Description("HuggingFace repo id or local path to download and cache.")]
        public string Model { get; init; } = "";

        /// <summary>Catalog variant to pull instead of the default asset set.</summary>
        [CommandOption("--variant <ID>")]
        [Description("Catalog variant to download (for example nf4 or fp8 for moss-vl-realtime) instead of the default set.")]
        public string? Variant { get; init; }
    }

    /// <inheritdoc/>
    public override async Task<int> ExecuteAsync(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireNonEmpty(settings.Model, "A model repo id or local path is required.", out int exitCode))
            return exitCode;

        using CancellationTokenSource cts = new CancellationTokenSource();
        using IDisposable cancelBinding = CommandRunner.BindCancelKey(cts);
        using IDisposable granted = DownloadPermission.Grant();

        // Catalog ids first ("chroma", "qwen-image", ...): pull the pinned asset set into the Models tree —
        // the same flow `hartsy image -m <id>` uses, minus the confirmation prompt (pull IS the confirmation).
        // Previously these fell through to the raw HF path and died on a 401 for a nonexistent bare repo id.
        CatalogEntry? catalogEntry = ModelCatalog.Find(settings.Model);
        if (catalogEntry is not null && catalogEntry.Assets.Count > 0)
        {
            if (!string.IsNullOrWhiteSpace(settings.Variant))
                return await PullVariantAsync(catalogEntry, settings.Variant, cts.Token).ConfigureAwait(false);
            return await PullCatalogAsync(catalogEntry, cts.Token).ConfigureAwait(false);
        }
        // A manual-only mesh ID must never fall through to the raw repository downloader in pack mode.
        if (catalogEntry?.Modality == Modality.Mesh && !string.IsNullOrEmpty(EngineKnobs.Hartsy3dPacks.Value))
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(catalogEntry.DisplayName)} requires a manual installation.[/]");
            return 2;
        }
        if (!string.IsNullOrWhiteSpace(settings.Variant))
        {
            AnsiConsole.MarkupLine("[red]--variant applies to catalog ids only.[/]");
            return 2;
        }

        using ModelRegistry registry = new ModelRegistry();
        ModelCacheStore cache = new ModelCacheStore();

        try
        {
            LoadedModel? loaded = null;
            await AnsiConsole.Progress()
                .Columns(new ProgressColumn[]
                {
                    new TaskDescriptionColumn(),
                    new ProgressBarColumn(),
                    new PercentageColumn(),
                    new SpinnerColumn(),
                })
                .StartAsync(async ctx =>
                {
                    ProgressTask task = ctx.AddTask($"[{CliTheme.Accent}]pulling[/] {Markup.Escape(settings.Model)}", maxValue: 100);
                    Progress<double> progress = new Progress<double>(p => task.Value = Math.Clamp(p, 0, 1) * 100);
                    loaded = await registry.LoadAsync(settings.Model, cache, downloadProgress: progress, ct: cts.Token).ConfigureAwait(false);
                    task.Value = 100;
                }).ConfigureAwait(false);

            if (loaded is null)
            {
                AnsiConsole.MarkupLine("[red]Pull failed: no model returned.[/]");
                return 1;
            }

            string arch = loaded.Info.Architecture is { Length: > 0 } a ? a : "unknown";
            AnsiConsole.MarkupLine($"[green]✓[/] pulled [{CliTheme.Accent}]{Markup.Escape(settings.Model)}[/]");
            AnsiConsole.MarkupLine($"  [#9aa4af]architecture:[/] {Markup.Escape(arch)}");
            AnsiConsole.MarkupLine($"  [#9aa4af]path:[/] {Markup.Escape(loaded.Info.LocalPath)}");
            registry.Unload(settings.Model);
            return 0;
        }
        catch (OperationCanceledException)
        {
            AnsiConsole.MarkupLine("[yellow]Pull cancelled.[/]");
            return 130;
        }
        catch (Exception ex)
        {
            Logs.Error($"Pull failed for '{settings.Model}'", ex);
            AnsiConsole.MarkupLine($"[red]Pull failed:[/] {Markup.Escape(ex.Message)}");
            return 1;
        }
    }

    /// <summary>Downloads one catalog variant (a folder of shards at a pinned revision, or the default set for a single-file variant).</summary>
    private static async Task<int> PullVariantAsync(CatalogEntry cat, string variantId, CancellationToken ct)
    {
        try
        {
            CatalogVariant variant = ModelDownloader.FindVariant(cat, variantId);
            IReadOnlyList<ModelAsset> files = ModelDownloader.VariantAssets(cat, variant.Id);
            List<ModelAsset> missing = [.. files.Where(a => !File.Exists(ModelDownloader.TargetPath(a)))];
            if (missing.Count == 0)
            {
                AnsiConsole.MarkupLine($"[green]✓[/] [{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/] variant {Markup.Escape(variant.Id)} already present.");
                return 0;
            }
            AnsiConsole.MarkupLine($"[{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/] variant [{CliTheme.Accent}]{Markup.Escape(variant.Id)}[/] "
                + $"[#9aa4af]needs {missing.Count} file(s), about {variant.Source.TotalBytes / (1024.0 * 1024 * 1024):0.0} GB:[/]");
            ModelAcquisition.ListMissingAssets(missing, showTargetDir: true);
            await AnsiConsole.Progress()
                .Columns(new TaskDescriptionColumn(), new ProgressBarColumn(), new PercentageColumn(), new SpinnerColumn())
                .StartAsync(async ctx =>
                {
                    Dictionary<string, ProgressTask> tasks = new(StringComparer.Ordinal);
                    foreach (ModelAsset a in missing)
                        tasks[a.FileName] = ctx.AddTask(Markup.Escape(a.FileName), maxValue: 1.0);
                    await ModelDownloader.DownloadVariantAsync(cat, variant.Id, (a, fraction) =>
                    {
                        if (tasks.TryGetValue(a.FileName, out ProgressTask? task)) task.Value = fraction;
                    }, ct).ConfigureAwait(false);
                }).ConfigureAwait(false);
            AnsiConsole.MarkupLine($"[green]✓[/] pulled [{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/] ({Markup.Escape(variant.Id)})");
            string? where = ModelDownloader.VariantFolder(cat, variant.Id) ?? ModelDownloader.PrimaryLocalPath(cat);
            if (where is not null)
                AnsiConsole.MarkupLine($"  [#9aa4af]path:[/] {Markup.Escape(where)}");
            return 0;
        }
        catch (OperationCanceledException)
        {
            AnsiConsole.MarkupLine("[yellow]Pull cancelled.[/]");
            return 130;
        }
        catch (ArgumentException ex)
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
            return 2;
        }
        catch (Exception ex)
        {
            Logs.Error($"Variant pull failed for '{cat.Id}' ({variantId})", ex);
            AnsiConsole.MarkupLine($"[red]Pull failed:[/] {Markup.Escape(ex.Message)}");
            return 1;
        }
    }

    /// <summary>Downloads a catalog entry's missing assets (transformer + side models) into the Models tree.</summary>
    private static async Task<int> PullCatalogAsync(CatalogEntry cat, CancellationToken ct)
    {
        try
        {
            // Audio-cache-backed entries load via AudioModelCache at runtime — pulling them into the
            // Models tree would double-download. Same branch EnsurePresent takes, minus the confirm, so it cannot be declined.
            if (ModelAcquisition.UsesAudioCache(cat, cat.Modality))
            {
                if (!ModelAcquisition.EnsureAudioAssetsPresent(cat, cat.Modality, out _, confirm: false, ct))
                    return 1;
                AnsiConsole.MarkupLine($"[green]✓[/] pulled [{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/]");
                return 0;
            }

            IReadOnlyList<ModelAsset> missing = ModelDownloader.MissingAssets(cat);
            if (missing.Count == 0)
            {
                AnsiConsole.MarkupLine($"[green]✓[/] [{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/] already present.");
                string? path = ModelDownloader.PrimaryLocalPath(cat);
                if (path is not null)
                    AnsiConsole.MarkupLine($"  [#9aa4af]path:[/] {Markup.Escape(path)}");
                return 0;
            }

            AnsiConsole.MarkupLine($"[{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/] [#9aa4af]needs {missing.Count} file(s):[/]");
            ModelAcquisition.ListMissingAssets(missing, showTargetDir: true);
            await ModelAcquisition.DownloadWithProgressAsync(missing, ct).ConfigureAwait(false);

            AnsiConsole.MarkupLine($"[green]✓[/] pulled [{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/]");
            string? primary = ModelDownloader.PrimaryLocalPath(cat);
            if (primary is not null)
                AnsiConsole.MarkupLine($"  [#9aa4af]path:[/] {Markup.Escape(primary)}");
            return 0;
        }
        catch (OperationCanceledException)
        {
            AnsiConsole.MarkupLine("[yellow]Pull cancelled.[/]");
            return 130;
        }
        catch (Exception ex)
        {
            Logs.Error($"Catalog pull failed for '{cat.Id}'", ex);
            AnsiConsole.MarkupLine($"[red]Pull failed:[/] {Markup.Escape(ex.Message)}");
            return 1;
        }
    }
}
