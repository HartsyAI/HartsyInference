using HartsyInference.Core.Runtime;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Research.ActionMeshV2;

/// <summary>A manually placed FAIR noncommercial research checkpoint, pinned by relative path and whole-file digest.</summary>
internal sealed record ActionMeshCheckpoint(string Directory, long Size, string Sha256)
{
    /// <summary>The exact release whose component paths and hashes are accepted.</summary>
    internal const string Release = "https://huggingface.co/facebook/ActionMeshV2/tree/72506f48bfa2f7179dd31c2f8cca6eafd29d113c";

    /// <summary>The motion model shared by both asset types.</summary>
    internal static readonly ActionMeshCheckpoint Motion = new("motion_diffusion_model", 6_486_814_196,
        "7320dc0d22ead951fffacf251db242cb2ab83f44f9e8b94554cd3d95ad7c6d95");

    /// <summary>The mesh identity encoder.</summary>
    internal static readonly ActionMeshCheckpoint MeshDecoupler = new("mesh/decoupler", 2_017_763_544,
        "b60ead81f5a0acb18cc0fe50e96d26fafd263fa039eca965bc1fed0f4431d414");

    /// <summary>The mesh identity decoder.</summary>
    internal static readonly ActionMeshCheckpoint MeshCoupler = new("mesh/coupler", 2_017_763_544,
        "b7b14eccb772613e21b7fc1457b417b5d0941d62a16600f827b00b4d792a25cb");

    /// <summary>The Gaussian identity encoder.</summary>
    internal static readonly ActionMeshCheckpoint GaussianDecoupler = new("gaussians/decoupler", 2_017_370_328,
        "94fe05d6fda677c52671efe286c63972ce7614372199608ceb70bce5a2b1f1ac");

    /// <summary>The Gaussian identity decoder.</summary>
    internal static readonly ActionMeshCheckpoint GaussianCoupler = new("gaussians/coupler", 2_017_370_136,
        "e288b37b3160f7b1bc0c60bbc1639d02893874a328013d938db9494662babfd0");

    /// <summary>Verifies the release pin and maps the file. The caller owns the mapping.</summary>
    internal CheckpointSource Open(string root)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(root);
        string file = Path.Combine(root, Directory, "model.safetensors");
        if (!File.Exists(file))
        {
            throw new FileNotFoundException(
                $"For FAIR noncommercial research, place {Directory}/model.safetensors from {Release} at '{file}'.", file);
        }

        // Both mesh components have exactly the same byte length.
        if (LinkedFileLength.Of(file) != Size || ArtifactProvenance.HashFile(file) != Sha256)
            throw new InvalidDataException($"ActionMeshV2 {Directory} expects {Size} bytes with SHA-256 {Sha256}.");
        return CheckpointSource.Open(file);
    }
}
