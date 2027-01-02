namespace HartsyInference.ThreeD.Document;

/// <summary>An encoded texture image carried as it came (PNG or JPEG bytes), never decoded or re-encoded.</summary>
/// <param name="MimeType">The media type, <c>image/png</c> or <c>image/jpeg</c>.</param>
/// <param name="Data">The encoded file bytes.</param>
public sealed record MeshImage(string MimeType, byte[] Data)
{
    /// <summary>The sampling modes of this texture slot. Different slots can share the same encoded bytes.</summary>
    internal MeshSampler Sampler { get; init; }

    /// <summary>The file extension for <see cref="MimeType"/>, without the dot.</summary>
    public string Extension => MimeType == "image/jpeg" ? "jpg" : "png";
}

/// <summary>glTF sampler modes. A missing field leaves the renderer's default in effect.</summary>
internal readonly record struct MeshSampler(int? MagFilter, int? MinFilter, int? WrapS, int? WrapT);
