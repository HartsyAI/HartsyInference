using System.Text.Json;

namespace HartsyInference.Audio.Cache;

/// <summary>Remembers which files already passed their pinned SHA-256, so a model of tens of gigabytes is hashed once and not on every load.
/// An entry is the file's full path, size, last-write time and the hash it passed; it applies only while all four still match, so a file that was
/// replaced, truncated or touched is hashed again. The memo is a single JSON file; one that cannot be read or written is ignored, which only costs
/// the hash.</summary>
internal static class VerifiedHashMemo
{
    private static readonly object Gate = new();

    private sealed record Entry(string? Sha256, long Length, long LastWriteTicks);

    /// <summary>Runs <paramref name="verify"/> (path, expected hash) unless <paramref name="path"/> already passed <paramref name="expectedHex"/> and has
    /// not changed since; records a pass. A verify that throws records nothing. <paramref name="alwaysVerify"/> hashes whatever the memo says (a file
    /// just downloaded came from upstream, and its size and time may match an old entry) and still records the pass. True when the hash was skipped.</summary>
    internal static bool VerifyOrSkip(string memoFile, string path, string expectedHex, Action<string, string> verify, bool alwaysVerify = false)
    {
        ArgumentNullException.ThrowIfNull(verify);
        if (!TryStat(path, out long length, out long ticks))
        {
            verify(path, expectedHex);
            return false;
        }
        if (!alwaysVerify)
        {
            lock (Gate)
            {
                if (Load(memoFile).TryGetValue(path, out Entry? known)
                    && known.Length == length && known.LastWriteTicks == ticks && string.Equals(known.Sha256, expectedHex, StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }
        verify(path, expectedHex);
        lock (Gate)
        {
            Dictionary<string, Entry> entries = Load(memoFile);
            entries[path] = new Entry(expectedHex.ToLowerInvariant(), length, ticks);
            Save(memoFile, entries);
        }
        return false;
    }

    /// <summary>Size and last-write time of the file itself: a cache entry may be a link into another folder, and the link's own time is not the file's.</summary>
    private static bool TryStat(string path, out long length, out long ticks)
    {
        length = 0;
        ticks = 0;
        try
        {
            FileInfo info = new(path);
            FileInfo? file = info.LinkTarget is null ? info : info.ResolveLinkTarget(returnFinalTarget: true) as FileInfo;
            if (file is null || !file.Exists)
            {
                return false;
            }
            length = file.Length;
            ticks = file.LastWriteTimeUtc.Ticks;
            return true;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static Dictionary<string, Entry> Load(string memoFile)
    {
        try
        {
            if (File.Exists(memoFile))
            {
                // Valid JSON that is not ours (a null entry, an entry without a hash, keys that differ only in case) is read as no entry.
                Dictionary<string, Entry?>? stored = JsonSerializer.Deserialize<Dictionary<string, Entry?>>(File.ReadAllText(memoFile));
                Dictionary<string, Entry> entries = new(StringComparer.OrdinalIgnoreCase);
                foreach (KeyValuePair<string, Entry?> pair in stored ?? [])
                {
                    if (pair.Value?.Sha256 is not null)
                    {
                        entries[pair.Key] = pair.Value;
                    }
                }
                return entries;
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            // An unreadable memo is an empty one.
        }
        return new Dictionary<string, Entry>(StringComparer.OrdinalIgnoreCase);
    }

    private static void Save(string memoFile, Dictionary<string, Entry> entries)
    {
        try
        {
            string? dir = Path.GetDirectoryName(memoFile);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }
            string temp = memoFile + "." + Environment.ProcessId + ".tmp";
            File.WriteAllText(temp, JsonSerializer.Serialize(entries));
            File.Move(temp, memoFile, overwrite: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Not remembering only costs the next hash.
        }
    }
}
