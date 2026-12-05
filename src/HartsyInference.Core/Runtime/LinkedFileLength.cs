namespace HartsyInference.Core.Runtime;

/// <summary>A file's length with symbolic links followed, for sizing weights: <see cref="FileInfo.Length"/> on a link reports the link's own length
/// (zero on Windows, the target path's length on Linux), not the file it points at.</summary>
public static class LinkedFileLength
{
    /// <summary>The length of the file <paramref name="path"/> names after its links. Throws <see cref="FileNotFoundException"/> when nothing is there,
    /// including a link whose target is gone, as <see cref="FileInfo.Length"/> does on a missing file.</summary>
    public static long Of(string path) => Of(path, FollowLinks);

    /// <summary><see cref="Of(string)"/>, or zero when the file or its link's target is missing.</summary>
    public static long OrZero(string path) => OrZero(path, FollowLinks);

    /// <summary><see cref="Of(string)"/> with the link resolution supplied (null for a broken link), so the sizing is testable where links cannot be
    /// created.</summary>
    internal static long Of(string path, Func<FileInfo, FileInfo?> followLinks)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        FileInfo? target = followLinks(new FileInfo(path));
        if (target is null || !target.Exists)
            throw new FileNotFoundException($"'{path}' does not name a file, or it is a link whose target is missing.", path);
        return target.Length;
    }

    /// <summary><see cref="OrZero(string)"/> with the link resolution supplied.</summary>
    internal static long OrZero(string path, Func<FileInfo, FileInfo?> followLinks)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        FileInfo? target = followLinks(new FileInfo(path));
        return target is { Exists: true } ? target.Length : 0;
    }

    /// <summary>The file at the end of <paramref name="info"/>'s links, itself when it is not a link, or null when a link's target is missing.</summary>
    private static FileInfo? FollowLinks(FileInfo info)
    {
        if (info.LinkTarget is null) return info;
        return info.ResolveLinkTarget(returnFinalTarget: true) is FileInfo { Exists: true } target ? target : null;
    }
}
