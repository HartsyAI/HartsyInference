using System.Buffers.Binary;
using System.Security.Cryptography;

namespace HartsyInference.ModelAssets.Checkpoints;

/// <summary>Which checkpoint file a result was made with, without hashing gigabytes: the file's name (never its folder), its size, and the SHA-256 of its header.</summary>
/// <param name="FileName">The file's name alone.</param>
/// <param name="Size">The file's length in bytes.</param>
/// <param name="HeaderSha256">Lowercase hex SHA-256 of a safetensors file's JSON header, which fixes every tensor's name, type, shape and place. Another format is hashed over its first mebibyte.</param>
public sealed record CheckpointIdentity(string FileName, long Size, string HeaderSha256)
{
    private const int OtherFormatBytes = 1 << 20;

    /// <summary>Reads the identity of <paramref name="path"/>.</summary>
    public static CheckpointIdentity Of(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        using FileStream file = new(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        long size = file.Length;
        byte[] region = new byte[(int)Math.Min(size, OtherFormatBytes)];
        file.ReadExactly(region);
        ulong declared = region.Length >= 9 ? BinaryPrimitives.ReadUInt64LittleEndian(region) : 0;
        if (declared >= 2 && declared <= (ulong)(size - 8) && declared <= (1UL << 26) && region[8] == (byte)'{')
        {
            byte[] json = new byte[declared];
            file.Position = 8;
            file.ReadExactly(json);
            return new CheckpointIdentity(Path.GetFileName(path), size, Hex(SHA256.HashData(json)));
        }
        return new CheckpointIdentity(Path.GetFileName(path), size, Hex(SHA256.HashData(region)));
    }

    private static string Hex(byte[] hash) => Convert.ToHexString(hash).ToLowerInvariant();
}
