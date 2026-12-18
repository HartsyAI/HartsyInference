using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines.Requests;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>The three keys of a Grog3D run, each built on the one before: the scene (photos and the weights of VGGT-Omega and DINOv3), the structure (the scene, the seed, the structure sampler and its
/// weights) and the geometry (the structure, the geometry sampler and its weight). A weight file is identified by its name and size, so stage files can move to another machine; the photos by a hash
/// of their pixels.</summary>
internal sealed class Grog3DRunKey
{
    private Grog3DRunKey(Grog3DStageKey scene, Grog3DStageKey structure, Grog3DStageKey geometry)
    {
        Scene = scene;
        Structure = structure;
        Geometry = geometry;
    }

    /// <summary>The key of the scene, its tokens and its meta file.</summary>
    public Grog3DStageKey Scene { get; }

    /// <summary>The key of the sampled structure.</summary>
    public Grog3DStageKey Structure { get; }

    /// <summary>The key of the sampled shape latent.</summary>
    public Grog3DStageKey Geometry { get; }

    /// <summary>The keys of a run over <paramref name="photos"/> with <paramref name="files"/> and <paramref name="options"/>.</summary>
    public static Grog3DRunKey Create(IReadOnlyList<Grog3DPhoto> photos, Grog3DModelFiles files, Grog3DOptions options, FlowSamplerParams structure, FlowSamplerParams geometry)
    {
        string scene = string.Create(
            CultureInfo.InvariantCulture,
            $"format {Grog3DStageStore.Format}; photos {photos.Count} of {photos[0].Width}x{photos[0].Height} sha256 {PhotoHash(photos)}; vggt {FileId(files.Vggt)}; dinov3 {FileId(files.Dino)}");
        string structureSettings = string.Create(
            CultureInfo.InvariantCulture,
            $"{scene}; seed {options.Seed}; structure flow {FileId(files.StructureFlow)}, decoder {FileId(files.StructureDecoder)}, sampler {structure}");
        string geometrySettings = string.Create(CultureInfo.InvariantCulture, $"{structureSettings}; geometry flow {FileId(files.GeometryFlow)}, sampler {geometry}");
        return new Grog3DRunKey(Key(scene), Key(structureSettings), Key(geometrySettings));
    }

    private static Grog3DStageKey Key(string settings) => new(Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(settings))), settings);

    private static string FileId(string path) => $"{Path.GetFileName(path)} ({new FileInfo(path).Length} bytes)";

    private static string PhotoHash(IReadOnlyList<Grog3DPhoto> photos)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> size = stackalloc byte[8];
        foreach (Grog3DPhoto photo in photos)
        {
            BitConverter.TryWriteBytes(size, photo.Width);
            BitConverter.TryWriteBytes(size[4..], photo.Height);
            hash.AppendData(size);
            hash.AppendData(photo.Rgb);
        }

        return Convert.ToHexString(hash.GetHashAndReset())[..16];
    }
}
