namespace HartsyInference.Core.Runtime;

/// <summary>A file's length with symbolic links followed, for sizing weights: <see cref="FileInfo.Length"/> on a link reports the link's own length
/// (zero on Windows, the target path's length on Linux), not the file it points at.</summary>
/// <remarks>The path is canonicalized segment by segment (<see cref="FileSystemPathIdentity.Canonicalize(string)"/>), so a relative link under a
/// linked folder (a Hugging Face snapshot's <c>../../blobs/&lt;sha&gt;</c>) resolves where the kernel opens it.</remarks>
public static class LinkedFileLength
{
    /// <summary>The length of the file <paramref name="path"/> names after its links. Throws <see cref="FileNotFoundException"/> when nothing is there,
    /// including a link whose target is gone, as <see cref="FileInfo.Length"/> does on a missing file, and <see cref="IOException"/> on a link loop.</summary>
    public static long Of(string path) => Of(path, FileSystemPathIdentity.ReadLink);

    /// <summary><see cref="Of(string)"/>, or zero when the file is missing, a link's target is gone, the links loop, or the path is not readable.</summary>
    public static long OrZero(string path) => OrZero(path, FileSystemPathIdentity.ReadLink);

    /// <summary><see cref="Of(string)"/> with the link reader supplied (see <see cref="FileSystemPathIdentity.Canonicalize(string, Func{string, string?})"/>),
    /// so the sizing is testable where links cannot be created.</summary>
    internal static long Of(string path, Func<string, string?> readLink)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        FileInfo target = new(FileSystemPathIdentity.Canonicalize(path, readLink));
        if (!target.Exists)
            throw new FileNotFoundException($"'{path}' does not name a file, or it is a link whose target is missing.", path);
        return target.Length;
    }

    /// <summary><see cref="OrZero(string)"/> with the link reader supplied.</summary>
    internal static long OrZero(string path, Func<string, string?> readLink)
    {
        try
        {
            return Of(path, readLink);
        }
        catch (Exception unreadable) when (unreadable is IOException or UnauthorizedAccessException)
        {
            return 0;
        }
    }
}
