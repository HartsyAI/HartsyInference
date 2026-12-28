using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine;

/// <summary>Installs only the pinned Windows x64 pair and license. No model endpoint or credentials are involved.</summary>
internal static class FfmpegInstaller
{
    private const string Release = "9.1";
    private const string Folder = "ffmpeg-" + Release + "-essentials_build";
    private const string Url = "https://github.com/GyanD/codexffmpeg/releases/download/" + Release + "/" + Folder + ".zip";
    private const string ArchiveHash = "B9BBBB3ACECE000CBEEC994F856649354E52C773807841E78908374B24D658FD";
    private const long ArchiveSize = 119467219;
    private static readonly (string Entry, int Size, string Hash)[] Files =
    [
        ("bin/ffmpeg.exe", 110590976, "ED8F66CB877087A96F5BBB40A2944F0E764F2AD8870D5CB647360D912E62BC07"),
        ("bin/ffprobe.exe", 110374912, "DF0199F606FAA88E9AD192732A7C3987ACFB647663534C297772E17730611A08"),
        ("LICENSE", 35147, "8CEB4B9EE5ADEDDE47B31E975C1D90C73AD27B6B165A1DCD80C7C545EB65B903"),
    ];

    internal static bool Supported => OperatingSystem.IsWindows() && RuntimeInformation.ProcessArchitecture == Architecture.X64;

    internal static string Target => Path.Combine(EngineCache.Resolve(EngineKnobs.ModelCacheRoot.HostValue), "tools", "ffmpeg", Release, "win-x64");

    /// <summary>Verify before any cached executable is passed to the process launcher.</summary>
    internal static async Task<bool> VerifiedAsync(string directory, CancellationToken cancel)
    {
        if (!Directory.Exists(directory) || File.GetAttributes(directory).HasFlag(FileAttributes.ReparsePoint)) return false;
        foreach ((string entry, int size, string hash) in Files)
        {
            string file = Path.Combine(directory, Path.GetFileName(entry));
            if (!File.Exists(file) || File.GetAttributes(file).HasFlag(FileAttributes.ReparsePoint)) return false;
            await using FileStream input = File.OpenRead(file);
            if (input.Length != size || Convert.ToHexString(await SHA256.HashDataAsync(input, cancel).ConfigureAwait(false)) != hash)
                return false;
        }
        return true;
    }

    /// <summary>Serialize publishers across processes, then recheck for another publisher's finished installation.</summary>
    internal static async Task InstallAsync(string target, HttpClient http, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        DownloadPermission.DemandToolDownload("FFmpeg");
        if (!Supported) throw new PlatformNotSupportedException(FfmpegLocator.InstallHint);
        using CancellationTokenSource timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        timeout.CancelAfter(TimeSpan.FromMinutes(5));
        cancel = timeout.Token;
        Directory.CreateDirectory(Path.GetDirectoryName(target)!);
        await using FileStream gate = await LockAsync(target + ".lock", cancel).ConfigureAwait(false);
        if (await VerifiedAsync(target, cancel).ConfigureAwait(false)) return;
        string stage = target + "." + Guid.NewGuid().ToString("N") + ".tmp";
        Directory.CreateDirectory(stage);
        try
        {
            string archive = Path.Combine(stage, "tools.zip");
            DownloadPermission.DemandToolDownload("FFmpeg");
            using (Stream input = await http.GetStreamAsync(Url, cancel).ConfigureAwait(false))
                await CopyAsync(input, archive, ArchiveSize, ArchiveHash, cancel).ConfigureAwait(false);
            using (ZipArchive zip = ZipFile.OpenRead(archive))
            {
                foreach ((string entry, int size, string hash) in Files)
                {
                    ZipArchiveEntry item = zip.GetEntry(Folder + "/" + entry) ?? throw new InvalidDataException("Missing FFmpeg file.");
                    if (item.Length != size || ((item.ExternalAttributes >> 16) & 0xF000) == 0xA000 ||
                        (item.ExternalAttributes & (int)FileAttributes.ReparsePoint) != 0)
                        throw new InvalidDataException("Unexpected FFmpeg archive entry.");
                    using Stream input = item.Open();
                    await CopyAsync(input, Path.Combine(stage, Path.GetFileName(entry)), size, hash, cancel).ConfigureAwait(false);
                }
            }
            File.Delete(archive);
            foreach (string tool in new[] { "ffmpeg", "ffprobe" })
            {
                string version = await FfmpegProcess.RunAsync(Path.Combine(stage, tool + ".exe"), ["-version"], cancel).ConfigureAwait(false);
                if (!version.StartsWith(tool + " version " + Release + "-", StringComparison.Ordinal))
                    throw new InvalidDataException("Unexpected FFmpeg tool version.");
            }
            cancel.ThrowIfCancellationRequested();
            if (Directory.Exists(target)) Directory.Move(target, target + "." + Guid.NewGuid().ToString("N") + ".invalid");
            // Windows may retain an executable handle briefly after the validation child has exited.
            for (int attempt = 0; ; attempt++)
            {
                try
                {
                    Directory.Move(stage, target);
                    break;
                }
                catch (IOException error) when (attempt < 10 && (error.HResult & 0xffff) is 5 or 32)
                {
                    await Task.Delay(100 * (attempt + 1), cancel).ConfigureAwait(false);
                }
            }
        }
        finally
        {
            try { if (Directory.Exists(stage)) Directory.Delete(stage, true); }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException)
            {
                Logs.Warning($"Could not remove FFmpeg staging directory: {error.Message}");
            }
        }
    }

    private static async Task<FileStream> LockAsync(string file, CancellationToken cancel)
    {
        while (true)
        {
            cancel.ThrowIfCancellationRequested();
            try { return File.Open(file, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None); }
            catch (IOException error) when ((error.HResult & 0xffff) == 32)
            {
                await Task.Delay(150, cancel).ConfigureAwait(false);
            }
        }
    }

    private static async Task CopyAsync(Stream input, string path, long remaining, string expected, CancellationToken cancel)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        await using FileStream output = new(path, FileMode.CreateNew, FileAccess.Write, FileShare.None, 81920, true);
        byte[] buffer = new byte[81920];
        int n;
        while ((n = await input.ReadAsync(buffer, cancel).ConfigureAwait(false)) > 0)
        {
            remaining -= n;
            if (remaining < 0) throw new InvalidDataException("FFmpeg download exceeds its pinned length.");
            hash.AppendData(buffer, 0, n);
            await output.WriteAsync(buffer.AsMemory(0, n), cancel).ConfigureAwait(false);
        }
        if (remaining != 0 || Convert.ToHexString(hash.GetHashAndReset()) != expected)
            throw new InvalidDataException("FFmpeg integrity check failed.");
    }
}
