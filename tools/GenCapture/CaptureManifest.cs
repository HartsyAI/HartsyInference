using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.GenCapture;

/// <summary>Records a completed capture's files and the operator-supplied identity of the generation.</summary>
internal sealed record CaptureManifest
{
    private const string FileName = "manifest.json";

    public required string Commit { get; init; }
    public required DateTime RecordedUtc { get; init; }
    public required string Backend { get; init; }
    public required string BackendKind { get; init; }
    public required string Device { get; init; }
    public required string? SettingsFile { get; init; }
    public required string? SettingsSha256 { get; init; }
    public required string? Note { get; init; }
    public required string? ModelSha256 { get; init; }
    public required string? InputsSha256 { get; init; }
    public required Dictionary<string, string> KernelHashes { get; init; }
    public required Dictionary<string, string> FileHashes { get; init; }

    /// <summary>Writes the file inventory after the generator has closed every output.</summary>
    public static int Write(Dictionary<string, string> opts)
    {
        string dir = opts["dir"];
        string selector = opts.GetValueOrDefault("backend", "auto");
        // CPU backend creation need not resolve any knob. Load the same settings file as a fresh CLI process.
        if (opts.TryGetValue("settings-file", out string? settingsFile))
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(settingsFile);
            KnobFile.ExplicitPath = settingsFile;
        }
        KnobFile.Reload();
        string? settings = KnobFile.LoadedFrom;
        string kind = BackendFactory.Resolve(selector);
        string device;
        using (IBackend backend = BackendFactory.Create(selector))
        {
            device = string.IsNullOrEmpty(backend.Capabilities.DeviceName) ? backend.Capabilities.Name : backend.Capabilities.DeviceName;
        }

        CaptureManifest manifest = new()
        {
            Commit = opts.GetValueOrDefault("commit") ?? GitHead(),
            RecordedUtc = DateTime.UtcNow,
            Backend = selector,
            BackendKind = kind,
            Device = device,
            SettingsFile = settings,
            SettingsSha256 = settings is null ? null : Hash(settings),
            Note = opts.GetValueOrDefault("note"),
            ModelSha256 = InputHash(opts, "model"),
            InputsSha256 = InputHash(opts, "inputs"),
            KernelHashes = kind switch
            {
                "cuda" => HashKernels(BackendFactory.PtxDirName),
                "vulkan" => HashKernels(BackendFactory.SpirvDirName),
                _ => [],
            },
            FileHashes = Files(dir).ToDictionary(f => f, f => Hash(Path.Combine(dir, f)), StringComparer.Ordinal),
        };
        if (manifest.FileHashes.Count == 0) throw new InvalidDataException($"No outputs in {dir}.");
        File.WriteAllText(Path.Combine(dir, FileName), JsonSerializer.Serialize(manifest, CaptureJson.Default.CaptureManifest));
        Console.WriteLine($"manifest: {manifest.FileHashes.Count} file(s), {kind} ({device}), commit {manifest.Commit}");
        return 0;
    }

    /// <summary>Checks the exact files and generation identity before comparing any values.</summary>
    public static void Verify(Dictionary<string, string> opts, string required)
    {
        CaptureManifest baseline = Read(opts["baseline"], opts["baseline-commit"]);
        CaptureManifest candidate = Read(opts["candidate"], opts["candidate-commit"]);
        if (string.Equals(baseline.Commit, candidate.Commit, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Baseline and candidate have the same commit.");
        if (baseline.ModelSha256 != candidate.ModelSha256 || baseline.InputsSha256 != candidate.InputsSha256)
            throw new InvalidDataException("Checkpoint or input hashes differ.");
        if (baseline.SettingsSha256 != candidate.SettingsSha256 || baseline.BackendKind != candidate.BackendKind
            || baseline.Backend != candidate.Backend || baseline.Device != candidate.Device)
            throw new InvalidDataException("Backend, device or settings differ.");
        if (!baseline.FileHashes.ContainsKey(required) || !candidate.FileHashes.ContainsKey(required))
            throw new InvalidDataException($"Missing required output '{required}'.");
        if (!baseline.FileHashes.Keys.ToHashSet(StringComparer.Ordinal).SetEquals(candidate.FileHashes.Keys))
            throw new InvalidDataException("Capture file sets differ.");
        Console.WriteLine($"commits: {baseline.Commit} -> {candidate.Commit}, {baseline.Backend} ({baseline.Device})");
        Console.WriteLine($"model SHA256: {baseline.ModelSha256}, inputs SHA256: {baseline.InputsSha256}");
        Console.WriteLine($"{required} SHA256: {baseline.FileHashes[required]} -> {candidate.FileHashes[required]}");
    }

    /// <summary>Enumerates output names in a stable order relative to the capture root.</summary>
    public static IEnumerable<string> Files(string dir) =>
        Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
            .Select(file => Path.GetRelativePath(dir, file).Replace(Path.DirectorySeparatorChar, '/'))
            .Where(file => file != FileName).Order(StringComparer.Ordinal);

    /// <summary>An unreadable file cannot establish identity.</summary>
    public static string Hash(string path) =>
        ArtifactProvenance.HashFile(path) ?? throw new IOException($"Could not hash '{path}'.");

    private static string? InputHash(Dictionary<string, string> opts, string key)
    {
        if (!opts.TryGetValue(key, out string? path)) return null;
        if (new FileInfo(path).Length == 0) throw new InvalidDataException($"Empty --{key} file.");
        return Hash(path);
    }

    private static CaptureManifest Read(string dir, string expected)
    {
        string file = Path.Combine(dir, FileName);
        CaptureManifest m = JsonSerializer.Deserialize(File.ReadAllText(file), CaptureJson.Default.CaptureManifest)
            ?? throw new InvalidDataException($"Missing manifest data in {dir}.");
        if (expected.Length is not (40 or 64) || !expected.All(char.IsAsciiHexDigit)
            || !string.Equals(m.Commit, expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Expected a matching full commit ID for {dir}.");
        if (!ValidHash(m.ModelSha256) || !ValidHash(m.InputsSha256) || string.IsNullOrWhiteSpace(m.Device)
            || string.IsNullOrWhiteSpace(m.Backend) || m.BackendKind is not ("cpu" or "cuda" or "vulkan")
            || (m.SettingsFile is null ? m.SettingsSha256 is not null : !ValidHash(m.SettingsSha256)))
            throw new InvalidDataException($"Incomplete capture identity in {dir}. Include --model and --inputs.");
        if (m.KernelHashes is null || (m.BackendKind != "cpu" && m.KernelHashes.Count == 0)
            || m.KernelHashes.Values.Any(hash => !ValidHash(hash)))
            throw new InvalidDataException($"Missing or malformed kernel hashes in {dir}.");
        if (m.FileHashes is null || m.FileHashes.Count == 0)
            throw new InvalidDataException($"Missing output hashes in {dir}.");
        int seen = 0;
        foreach (string name in Files(dir))
        {
            if (!m.FileHashes.TryGetValue(name, out string? hash) || hash != Hash(Path.Combine(dir, name)))
                throw new InvalidDataException($"New or altered output '{name}' in {dir}.");
            seen++;
        }
        if (seen != m.FileHashes.Count) throw new InvalidDataException($"A recorded output is missing from {dir}.");
        return m;
    }

    private static bool ValidHash(string? hash) => hash is { Length: 64 } && hash.All(char.IsAsciiHexDigit);

    private static Dictionary<string, string> HashKernels(string folder)
    {
        string dir = BackendFactory.KernelDir(folder);
        if (!Directory.Exists(dir)) return [];
        return Directory.EnumerateFiles(dir).Order(StringComparer.Ordinal)
            .ToDictionary(path => Path.GetFileName(path), Hash, StringComparer.Ordinal);
    }

    private static string GitHead()
    {
        try
        {
            using Process p = Process.Start(new ProcessStartInfo("git", "rev-parse HEAD")
            {
                RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true,
            })!;
            string head = p.StandardOutput.ReadToEnd().Trim();
            p.WaitForExit();
            return p.ExitCode == 0 && head.Length > 0 ? head : "unknown";
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            return "unknown";
        }
    }
}

/// <summary>Generation manifest schema.</summary>
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, WriteIndented = true)]
[JsonSerializable(typeof(CaptureManifest))]
internal sealed partial class CaptureJson : JsonSerializerContext;
