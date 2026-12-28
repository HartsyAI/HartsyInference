using HartsyInference.Core.Configuration;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine;

/// <summary>Resolves local media tools on demand. Host hints are consulted only after configured and PATH installations.</summary>
public static class FfmpegRuntime
{
    /// <summary>One verified executable, with its discovery source and reported build.</summary>
    public sealed record Tool(string Path, string Source, string Version);

    /// <summary>Only requested tools are populated.</summary>
    public sealed record Tools(Tool? Ffmpeg, Tool? Ffprobe)
    {
        /// <summary>Creates a decoder without another search.</summary>
        public FfmpegProcessDecoder CreateDecoder() => new(
            Ffmpeg?.Path ?? throw new InvalidOperationException("Decoding requires ffmpeg."),
            Ffprobe?.Path ?? throw new InvalidOperationException("Decoding requires ffprobe."));
    }

    /// <summary>Which executables are needed by the operation.</summary>
    public enum Operation { Decode, Encode, Probe }

    private static readonly Dictionary<(string Path, string Name), (long Size, long Ticks, string Version, string? Encoders)> _checks = [];

    /// <summary>Checks installed tools without downloading or initializing a backend. Overrides are authoritative.</summary>
    public static Task<Tools> ResolveAsync(Operation operation = Operation.Decode, string? ffmpeg = null,
        string? ffprobe = null, Func<string?>? hostHint = null, string? encoder = null, CancellationToken cancel = default) =>
        ResolveLocalAsync(EngineKnobs.FfmpegDir.HostValue, Environment.GetEnvironmentVariable("PATH"), ffmpeg, ffprobe,
            hostHint, encoder, cancel, operation, cache: true);

    /// <summary>Resolve for a media operation, allowing a pinned install only with explicit host consent.</summary>
    public static Task<Tools> EnsureAsync(Operation operation = Operation.Decode, string? ffmpeg = null,
        string? ffprobe = null, Func<string?>? hostHint = null, string? encoder = null, CancellationToken cancel = default) =>
        ResolveLocalAsync(EngineKnobs.FfmpegDir.HostValue, Environment.GetEnvironmentVariable("PATH"), ffmpeg, ffprobe,
            hostHint, encoder, cancel, operation, cache: true, install: EngineKnobs.InstallFfmpeg.HostValue);

    /// <summary>Creates a decoder for the current host settings.</summary>
    public static async Task<FfmpegProcessDecoder> DecoderAsync(CancellationToken cancel = default) =>
        (await EnsureAsync(cancel: cancel).ConfigureAwait(false)).CreateDecoder();

    /// <summary>Local-only adapter for synchronous pipelines.</summary>
    internal static FfmpegProcessDecoder Decoder(CancellationToken cancel) =>
        ResolveAsync(cancel: cancel).GetAwaiter().GetResult().CreateDecoder();

    internal static async Task<Tools> ResolveLocalAsync(string? directory, string? path, string? ffmpeg, string? ffprobe,
        Func<string?>? hostHint, string? encoder, CancellationToken cancel, Operation operation = Operation.Decode,
        bool cache = false, bool install = false)
    {
        cancel.ThrowIfCancellationRequested();
        if (!Enum.IsDefined(operation)) throw new ArgumentOutOfRangeException(nameof(operation));
        bool encode = operation != Operation.Probe;
        bool probe = operation != Operation.Encode;
        Tool? video = encode ? await OverrideAsync("ffmpeg", ffmpeg, encoder).ConfigureAwait(false) : null;
        Tool? metadata = probe ? await OverrideAsync("ffprobe", ffprobe, null).ConfigureAwait(false) : null;
        if ((!encode || video != null) && (!probe || metadata != null)) return new(video, metadata);
        HashSet<string> seen = new(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
        await foreach ((string folder, string source, string? hint) in Candidates().ConfigureAwait(false))
        {
            cancel.ThrowIfCancellationRequested();
            if (!seen.Add(hint ?? folder)) continue;
            Tool? localVideo = !encode || ffmpeg != null ? video :
                await CheckAsync(hint ?? FfmpegLocator.Resolve("ffmpeg", folder), "ffmpeg", source, encoder, cancel).ConfigureAwait(false);
            Tool? localProbe = !probe || ffprobe != null ? metadata :
                await CheckAsync(FfmpegLocator.Resolve("ffprobe", folder), "ffprobe", source, null, cancel).ConfigureAwait(false);
            if ((!encode || localVideo != null) && (!probe || localProbe != null)) return new(localVideo, localProbe);
            video ??= localVideo;
            metadata ??= localProbe;
        }
        if ((!encode || video != null) && (!probe || metadata != null)) return new(video, metadata);
        string missing = (encode && video == null, probe && metadata == null) switch
        {
            (true, true) => "ffmpeg and ffprobe",
            (true, false) => "ffmpeg",
            _ => "ffprobe",
        };
        string policy = install && FfmpegInstaller.Supported ? "Pinned build unavailable." : "Local search only.";
        string codec = encoder != null && video == null ? $" with encoder {encoder}" : "";
        throw new InvalidOperationException($"No working {missing}{codec}. {policy} {FfmpegLocator.InstallHint}");

        async Task<Tool?> OverrideAsync(string name, string? command, string? codec)
        {
            if (command == null) return null;
            string? file = Path.IsPathFullyQualified(command) || Path.GetFileName(command) != command
                ? Path.GetFullPath(command) : FfmpegLocator.SearchPath(command, path).FirstOrDefault();
            if (!File.Exists(file)) throw new FileNotFoundException($"Missing {name} override: {command}", command);
            return await CheckAsync(file, name, "override", codec, cancel).ConfigureAwait(false)
                ?? throw new InvalidOperationException($"Invalid {name} override '{command}' or missing encoder '{codec}'.");
        }

        async IAsyncEnumerable<(string, string, string?)> Candidates()
        {
            if (video != null) yield return (Path.GetDirectoryName(video.Path)!, "sibling", null);
            if (metadata != null) yield return (Path.GetDirectoryName(metadata.Path)!, "sibling", null);
            if (!string.IsNullOrWhiteSpace(directory)) yield return (Path.GetFullPath(directory.Trim()), "paths.ffmpegDir", null);
            foreach (string folder in FfmpegLocator.Directories(path)) yield return (folder, "PATH", null);
            if (video != null && metadata != null) yield break;
            cancel.ThrowIfCancellationRequested();
            if (hostHint?.Invoke() is { Length: > 0 } hint && Path.IsPathFullyQualified(hint) && File.Exists(hint))
                yield return (Path.GetDirectoryName(hint)!, "host", hint);
            if (!cache || !FfmpegInstaller.Supported || (video != null && metadata != null)) yield break;
            string target = FfmpegInstaller.Target;
            if (!await FfmpegInstaller.VerifiedAsync(target, cancel).ConfigureAwait(false))
            {
                if (!install) yield break;
                using HttpClient http = new();
                await FfmpegInstaller.InstallAsync(target, http, cancel).ConfigureAwait(false);
            }
            yield return (target, "cache", null);
        }
    }

    private static async Task<Tool?> CheckAsync(string file, string name, string source, string? encoder, CancellationToken cancel)
    {
        if (!Path.IsPathFullyQualified(file) || !File.Exists(file)) return null;
        try
        {
            FileInfo info = new(file);
            (long Size, long Ticks, string Version, string? Encoders) check;
            lock (_checks) _checks.TryGetValue((file, name), out check);
            using CancellationTokenSource timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            timeout.CancelAfter(TimeSpan.FromSeconds(10));
            if (check.Version == null || check.Size != info.Length || check.Ticks != info.LastWriteTimeUtc.Ticks)
            {
                string output = await FfmpegProcess.RunAsync(file, ["-version"], timeout.Token).ConfigureAwait(false);
                if (!output.StartsWith(name + " version ", StringComparison.Ordinal)) return null;
                check = (info.Length, info.LastWriteTimeUtc.Ticks, output.Split(' ', 4)[2], null);
            }
            if (encoder != null)
            {
                check.Encoders ??= await FfmpegProcess.RunAsync(file, ["-hide_banner", "-encoders"], timeout.Token).ConfigureAwait(false);
                if (!check.Encoders.Split('\n').Any(line => line.Split(' ', StringSplitOptions.RemoveEmptyEntries)
                    is [_, string codec, ..] && codec == encoder)) return null;
            }
            lock (_checks)
            {
                if (_checks.Count >= 64) _checks.Clear();
                _checks[(file, name)] = check;
            }
            return new(file, source, check.Version);
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested) { return null; }
        catch (Exception error) when (error is InvalidOperationException or IOException or InvalidDataException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}
