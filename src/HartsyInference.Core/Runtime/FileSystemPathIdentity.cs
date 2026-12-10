namespace HartsyInference.Core.Runtime;

/// <summary>Canonical filesystem identity shared by components that bind or overwrite local artifacts.</summary>
internal static class FileSystemPathIdentity
{
    /// <summary>Links followed for one path before it is taken as a loop, as the kernel's ELOOP limit.</summary>
    internal const int MaxLinkHops = 40;

    internal static StringComparer Comparer { get; } = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;

    internal static StringComparison Comparison { get; } = OperatingSystem.IsWindows()
        ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;

    internal static string Identity(string path)
    {
        string canonical = Canonicalize(path);
        return OperatingSystem.IsWindows() ? canonical.ToUpperInvariant() : canonical;
    }

    internal static bool SamePath(string left, string right) =>
        Comparer.Equals(Canonicalize(left), Canonicalize(right));

    /// <summary>Returns an absolute path with symbolic links (and junctions) in parent directories and the final entry resolved.</summary>
    /// <exception cref="IOException">More than <see cref="MaxLinkHops"/> links, a loop.</exception>
    internal static string Canonicalize(string path) => Canonicalize(path, ReadLink);

    /// <summary><see cref="Canonicalize(string)"/> with the link reader supplied: it returns an entry's link target as stored (absolute or
    /// relative to the link's folder), or null when the entry is not a link. Each segment is resolved in turn, so a relative target is joined to
    /// its link's real folder, never to the path as written: <c>../../blobs/x</c> under a linked snapshot folder lands in the cache, not beside
    /// the link.</summary>
    internal static string Canonicalize(string path, Func<string, string?> readLink)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(readLink);
        int hops = 0;
        return Resolve(Path.GetFullPath(path), readLink, ref hops);
    }

    /// <summary>The target of the link at <paramref name="path"/> as stored, or null when it is not a link or not there.</summary>
    internal static string? ReadLink(string path) => new FileInfo(path).LinkTarget ?? new DirectoryInfo(path).LinkTarget;

    private static string Resolve(string fullPath, Func<string, string?> readLink, ref int hops)
    {
        string? root = Path.GetPathRoot(fullPath);
        if (string.IsNullOrEmpty(root))
        {
            return fullPath;
        }
        string current = root;
        string relative = Path.GetRelativePath(root, fullPath);
        foreach (string segment in relative.Split(
                     [Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar],
                     StringSplitOptions.RemoveEmptyEntries))
        {
            string candidate = Path.Combine(current, segment);
            string? target = segment is "." or ".." ? null : readLink(candidate);
            if (target is null)
            {
                current = Path.GetFullPath(candidate);
                continue;
            }
            if (++hops > MaxLinkHops)
            {
                throw new IOException($"Too many levels of symbolic links resolving '{fullPath}'.");
            }
            // current is already free of links, so collapsing '..' against it is what the kernel does.
            current = Resolve(Path.GetFullPath(Path.Combine(current, target)), readLink, ref hops);
        }
        return Path.GetFullPath(current);
    }
}
