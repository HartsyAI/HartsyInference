using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine;

namespace HartsyInference.MemoryCampaign;

/// <summary>Runs trusted, local CLI workloads sequentially. Each attempt owns a fresh process and output directory.</summary>
internal static class CaseRunner
{
    private static readonly HostGuard DefaultGuard = new();

    /// <summary>Runs each manifest entry to completion or a bounded failure and reuses completed cases.</summary>
    public static async Task<int> RunAsync(string cli, string manifest, string output, CancellationToken cancel)
    {
        cli = Path.GetFullPath(cli);
        if (!File.Exists(cli)) throw new FileNotFoundException("CLI apphost missing", cli);
        output = Directory.CreateDirectory(output).FullName;
        Workload[] workloads = JsonSerializer.Deserialize(File.ReadAllText(manifest), CaseJson.Default.WorkloadArray)
            ?? throw new InvalidDataException("Expected an array of cases.");
        if (workloads.Length == 0) throw new InvalidDataException("Empty campaign.");
        string binaries = string.Join('\n', Directory.GetFiles(Path.GetDirectoryName(cli)!, "HartsyInference*.dll")
            .Order(StringComparer.Ordinal).Prepend(cli).Select(FileStamp));
        int failures = 0;
        foreach (Workload work in workloads)
        {
            Validate(work);
            string settings = JsonSerializer.Serialize(work, CaseJson.Default.Workload);
            string sources = string.Join('\n', work.Files.Select(FileStamp));
            string key = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes($"{binaries}\n{settings}\n{sources}")));
            string folder = Path.Combine(output, key);
            Directory.CreateDirectory(folder);
            string report = Path.Combine(folder, "result.json");
            if (File.Exists(report) && JsonSerializer.Deserialize(File.ReadAllText(report), CaseJson.Default.Observation)
                is { Status: "completed", Outputs.Length: > 0 } previous &&
                previous.Outputs.All(path => new FileInfo(path) is { Exists: true, Length: > 0 }))
            {
                Console.WriteLine($"{work.Model}: already completed");
                continue;
            }
            cancel.ThrowIfCancellationRequested();
            Observation result;
            try
            {
                result = await ExecuteAsync(cli, work, folder, cancel);
            }
            catch (Exception error) when (error is IOException or System.ComponentModel.Win32Exception or UnauthorizedAccessException)
            {
                result = new Observation(work.Modality, work.Model, work.Backend) { Status = "worker-error", Error = error.Message };
            }
            string temporary = report + ".tmp";
            File.WriteAllText(temporary, JsonSerializer.Serialize(result, CaseJson.Default.Observation));
            File.Move(temporary, report, overwrite: true);
            Console.WriteLine($"{work.Modality} {work.Model}: {result.Status} ({result.Milliseconds} ms)");
            if (result.Status != "completed") failures++;
        }
        return failures == 0 ? 0 : 1;
    }

    private static string FileStamp(string path)
    {
        FileInfo file = new(path);
        return file.Exists ? $"{file.FullName}|{file.Length}|{file.LastWriteTimeUtc.Ticks}" : $"{file.FullName}|missing";
    }

    private static void Validate(Workload work)
    {
        if (!Enum.TryParse(work.Modality, out Modality modality) || !Enum.IsDefined(modality))
            throw new InvalidDataException($"Unknown modality '{work.Modality}'.");
        if (work.Arguments is not { Length: > 0 } || work.Files is not { Length: > 0 } || work.TimeoutSeconds <= 0 ||
            string.IsNullOrWhiteSpace(work.Model) || string.IsNullOrWhiteSpace(work.Root) || string.IsNullOrWhiteSpace(work.Backend) ||
            string.IsNullOrEmpty(work.Extension) || !work.Extension.StartsWith('.') ||
            work.Extension.Equals(".log", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Supply a model, root, backend, input files, arguments, positive timeout and output extension.");
        work.HostGuard?.Validate();
        if (work.Arguments[0] is not ("image" or "text" or "transcribe" or "signal" or "speak" or "3d" or "vision" or
            "music" or "convert" or "fx" or "video" or "restore" or "world"))
            throw new InvalidDataException("Expected a local inference command.");
        foreach (string argument in work.Arguments)
        {
            if (argument is null || argument.Split('=', 2)[0].ToLowerInvariant() is
                "--set" or "--profile" or "-m" or "--model" or "-o" or "--output" or "-b" or "--backend")
                throw new InvalidDataException("Settings, backend, model and output are supplied by the offline worker.");
        }
    }

    private static async Task<Observation> ExecuteAsync(string cli, Workload work, string folder, CancellationToken cancel)
    {
        HostGuard guard = work.HostGuard ?? DefaultGuard;
        Observation row = new(work.Modality, work.Model, work.Backend) { MaximumProcessMiB = guard.MaximumProcessMiB };
        string[] missing = [.. work.Files.Where(path => !File.Exists(path))];
        if (missing.Length > 0 || !Directory.Exists(work.Root))
            return row with { Status = "missing-assets", Missing = missing };
        Stopwatch wait = Stopwatch.StartNew();
        while (true)
        {
            cancel.ThrowIfCancellationRequested();
            HostSample room = HostSample.Read();
            row = row with { WaitMilliseconds = wait.ElapsedMilliseconds, LaunchCheck = room };
            string? blocked = guard.Check(room, launch: true);
            if (blocked is null) break;
            long remaining = guard.WaitSeconds * 1000L - wait.ElapsedMilliseconds;
            if (remaining <= 0) return row with { Status = blocked };
            await Task.Delay((int)Math.Min(remaining, 1000), cancel);
        }
        string trial = Directory.CreateDirectory(Path.Combine(folder, Guid.NewGuid().ToString("N"))).FullName;
        ProcessStartInfo start = new(cli)
        {
            UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true,
            RedirectStandardInput = true, CreateNoWindow = true,
        };
        foreach (string argument in work.Arguments) start.ArgumentList.Add(argument);
        foreach (string argument in new[] { "--model", work.Model, "--backend", work.Backend, "--output", trial,
            "--set", "paths.allowDownloads=false", "--set", $"paths.modelsRoot={Path.GetFullPath(work.Root)}" })
            start.ArgumentList.Add(argument);
        Stopwatch watch = Stopwatch.StartNew();
        using FileStream output = File.Create(Path.Combine(trial, "stdout.log"));
        using FileStream errors = File.Create(Path.Combine(trial, "stderr.log"));
        cancel.ThrowIfCancellationRequested();
        using Process child = Process.Start(start) ?? throw new InvalidOperationException("CLI launch failed.");
        Task stdout = child.StandardOutput.BaseStream.CopyToAsync(output);
        Task stderr = child.StandardError.BaseStream.CopyToAsync(errors);
        long peakRam = 0, peakPrivate = 0, lastSample = 0, longestGap = 0;
        int samples = 0;
        string? stop = null;
        try
        {
            child.StandardInput.Close();
            while (!child.HasExited)
            {
                child.Refresh();
                try
                {
                    peakRam = Math.Max(peakRam, child.PeakWorkingSet64);
                    peakPrivate = Math.Max(peakPrivate, child.PrivateMemorySize64);
                    long now = watch.ElapsedMilliseconds;
                    longestGap = Math.Max(longestGap, now - lastSample);
                    lastSample = now;
                    samples++;
                }
                catch (InvalidOperationException) when (child.HasExited)
                {
                    break;
                }
                if (guard.MaximumProcessMiB is int limit && Math.Max(peakRam, peakPrivate) >= ((long)limit << 20))
                    stop = "process-limit";
                else if (watch.Elapsed.TotalSeconds >= work.TimeoutSeconds) stop = "timeout";
                HostSample room = HostSample.Read();
                stop ??= guard.Check(room, launch: false);
                if (stop is not null)
                {
                    row = row with { StopCheck = room };
                    break;
                }
                // Redirected pipe reads can occupy both workers on a two-core runtime. Keep the
                // serial guard on this thread so pressure checks never queue behind worker output.
                if (cancel.WaitHandle.WaitOne(200)) cancel.ThrowIfCancellationRequested();
            }
            longestGap = Math.Max(longestGap, watch.ElapsedMilliseconds - lastSample);
        }
        finally
        {
            if (!child.HasExited)
            {
                try
                {
                    child.Kill(entireProcessTree: true);
                }
                catch (InvalidOperationException) when (child.HasExited)
                {
                    Console.Error.WriteLine("The worker exited during the stop request.");
                }
            }
            await child.WaitForExitAsync(CancellationToken.None);
            await Task.WhenAll(stdout, stderr);
        }
        string[] files = [.. Directory.EnumerateFiles(trial, "*", SearchOption.AllDirectories)
            .Where(p => Path.GetExtension(p).Equals(work.Extension, StringComparison.OrdinalIgnoreCase) && new FileInfo(p).Length > 0)];
        return row with
        {
            Status = stop ?? (child.ExitCode != 0 ? "failed" : files.Length == 0 ? "missing-output" : "completed"),
            ExitCode = child.ExitCode, Milliseconds = watch.ElapsedMilliseconds, PeakWorkingSet = peakRam, SampledPrivateBytes = peakPrivate,
            ProcessSamples = samples, LongestSampleGapMilliseconds = longestGap,
            Outputs = files, Trial = trial,
        };
    }
}

/// <summary>One explicit workload. Files identify all weights and inputs relevant to reuse of a completed run.</summary>
internal sealed record Workload(string Modality, string Model, string Root, string[] Files, string[] Arguments, string Extension,
    string Backend = "cpu", int TimeoutSeconds = 600,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] HostGuard? HostGuard = null);

/// <summary>Minimum free memory for a case and an optional stop threshold for the worker itself.</summary>
[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
internal sealed record HostGuard(int MinimumRamMiB = 2048, int MinimumCommitMiB = 2048,
    int? LaunchRamMiB = null, int? LaunchCommitMiB = null, int WaitSeconds = 0,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int? MaximumProcessMiB = null)
{
    public void Validate()
    {
        if (MaximumProcessMiB is <= 0)
            throw new InvalidDataException("HostGuard.MaximumProcessMiB must be positive when set.");
        if (WaitSeconds < 0 || MinimumRamMiB < 2048 || MinimumCommitMiB < 2048
            || LaunchRamMiB < MinimumRamMiB || LaunchCommitMiB < MinimumCommitMiB)
            throw new InvalidDataException("HostGuard requires nonnegative wait time and launch thresholds at least as high as the running floors (2048 MiB minimum).");
    }

    /// <summary>Null permits the worker to start or continue. Unknown applicable readings fail closed.</summary>
    public string? Check(HostSample room, bool launch)
    {
        long ram = launch ? LaunchRamMiB ?? MinimumRamMiB : MinimumRamMiB;
        long commit = launch ? LaunchCommitMiB ?? MinimumCommitMiB : MinimumCommitMiB;
        if (room.AvailableRamBytes is not long free) return "host-unknown";
        if (free < (ram << 20)) return launch ? "host-unavailable" : "host-pressure";
        if (!room.CommitApplicable) return null;
        if (room.AvailableCommitBytes is not long available) return "commit-unknown";
        if (available < (commit << 20)) return launch ? "commit-unavailable" : "commit-pressure";
        return null;
    }
}

/// <summary>Free RAM includes cgroup restrictions. Commit headroom is a separate Windows reading.</summary>
internal readonly record struct HostSample(long? AvailableRamBytes, long? AvailableCommitBytes, bool CommitApplicable)
{
    internal static HostSample Read() => new(HostMemoryInfo.AvailableBytes(), HostMemoryInfo.AvailableCommitBytes(), OperatingSystem.IsWindows());
}

/// <summary>A completed CLI run certifies non-empty output. Numerical parity requires a separate reference.</summary>
internal sealed record Observation(string Modality, string Model, string Backend)
{
    public string? Status { get; init; }
    public string? Trial { get; init; }
    public string? Error { get; init; }
    public int? ExitCode { get; init; }
    public long WaitMilliseconds { get; init; }
    public HostSample? LaunchCheck { get; init; }
    public HostSample? StopCheck { get; init; }
    public long Milliseconds { get; init; }
    public long PeakWorkingSet { get; init; }
    public long SampledPrivateBytes { get; init; }
    public int ProcessSamples { get; init; }
    public long LongestSampleGapMilliseconds { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MaximumProcessMiB { get; init; }
    public string[] Outputs { get; init; } = [];
    public string[] Missing { get; init; } = [];
}

[JsonSerializable(typeof(Workload[]))]
[JsonSerializable(typeof(Observation))]
internal sealed partial class CaseJson : JsonSerializerContext;
