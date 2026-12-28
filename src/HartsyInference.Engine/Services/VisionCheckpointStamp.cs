using HartsyInference.Core.Runtime;

namespace HartsyInference.Engine.Services;

/// <summary>Cheap identity for a vision checkpoint. Snapshot paths can be links to other files.
/// Use the resolved target for both cache invalidation and mapped bytes in the host budget.</summary>
internal readonly record struct VisionCheckpointStamp(string Target, long Length, DateTime Written)
{
    internal static VisionCheckpointStamp Read(string path) => Read(path, FileSystemPathIdentity.ReadLink);

    internal static VisionCheckpointStamp Read(string path, Func<string, string?> readLink)
    {
        FileInfo file = new(FileSystemPathIdentity.Canonicalize(path, readLink));
        return new(file.FullName, file.Length, file.LastWriteTimeUtc);
    }
}
