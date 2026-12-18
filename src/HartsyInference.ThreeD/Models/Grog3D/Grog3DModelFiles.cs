using HartsyInference.ThreeD.Models.TrellisV2;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The files of a Grog3D install: VGGT-Omega, the structure and geometry flows (plain torch state dicts), the structure decoder and the shape decoder (the same
/// files TRELLIS.2 uses), and the DINOv3 encoder. The texture flow and decoder are optional: without them the pipeline makes geometry only.
/// <para>Non-commercial: Grog3D and VGGT-Omega are released under research-only licences (FAIR Noncommercial Research License); an install is for research use, not for a hosted service.</para></summary>
public sealed record Grog3DModelFiles
{
    public const string VggtFile = "vggt_omega_1b_512.pt";
    public const string StructureFlowFile = "ss_flow.pt";
    public const string GeometryFlowFile = "geo_flow.pt";
    public const string TextureFlowFile = "tex_flow.pt";
    public const string ShapeEncoderFile = "shape_enc_next_dc_f16c32_fp16.safetensors";
    public const string StructureDecoderFile = Trellis2ModelFiles.StructureDecoderFile;
    public const string ShapeDecoderFile = Trellis2ModelFiles.ShapeDecoderFile;
    public const string TextureDecoderFile = Trellis2ModelFiles.TextureDecoderFile;

    /// <summary>The DINOv3 folder the release names (Hugging Face layout; the file is the one TRELLIS.2 and Pixal3D use).</summary>
    public const string DinoFolder = "dinov3-vitl16-pretrain-lvd1689m";

    public required string Vggt { get; init; }

    public required string StructureFlow { get; init; }

    public required string GeometryFlow { get; init; }

    public required string StructureDecoder { get; init; }

    public required string ShapeDecoder { get; init; }

    public required string Dino { get; init; }

    /// <summary>The texture flow, or null when it is not installed.</summary>
    public string? TextureFlow { get; init; }

    /// <summary>The texture decoder, or null when it is not installed.</summary>
    public string? TextureDecoder { get; init; }

    /// <summary>The shape encoder that turns the mesh into the texture flow's shape condition, or null when it is not installed.</summary>
    public string? ShapeEncoder { get; init; }

    /// <summary>Whether the texture flow, its shape encoder and the texture decoder are all installed.</summary>
    public bool HasTexture => TextureFlow is not null && TextureDecoder is not null && ShapeEncoder is not null;

    /// <summary>Finds every file from the Grog3D folder (or any file inside it). The decoders and the DINOv3 encoder may also sit where TRELLIS.2 keeps them
    /// (<c>TRELLIS2-ShapeVAE</c>, <c>DINOv3</c> or <c>Vision/Dinov3</c>, beside the folder or at the models root).</summary>
    /// <exception cref="DirectoryNotFoundException">The folder does not exist.</exception>
    /// <exception cref="FileNotFoundException">One or more files are missing; the message names each with the places searched.</exception>
    public static Grog3DModelFiles Resolve(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string dir = File.Exists(path) ? Path.GetDirectoryName(Path.GetFullPath(path))! : Path.GetFullPath(path);
        if (!Directory.Exists(dir))
        {
            throw new DirectoryNotFoundException($"Grog3D model directory not found: '{dir}'.");
        }

        List<string> missing = [];
        string Find(string name, params string[] candidates)
        {
            foreach (string candidate in candidates)
            {
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }

            missing.Add($"{name} (looked in: {string.Join("; ", candidates.Select(Path.GetDirectoryName))})");
            return string.Empty;
        }

        string? Optional(params string[] candidates) => candidates.FirstOrDefault(File.Exists);

        string[] dino = [Path.Combine(dir, DinoFolder, Trellis2ModelFiles.DinoFile), .. Trellis2ModelFiles.DinoCandidates(dir)];
        Grog3DModelFiles files = new()
        {
            Vggt = Find(VggtFile, Path.Combine(dir, VggtFile)),
            StructureFlow = Find(StructureFlowFile, Path.Combine(dir, StructureFlowFile)),
            GeometryFlow = Find(GeometryFlowFile, Path.Combine(dir, GeometryFlowFile)),
            StructureDecoder = Find(StructureDecoderFile, Path.Combine(dir, StructureDecoderFile)),
            ShapeDecoder = Find(ShapeDecoderFile, Trellis2ModelFiles.ShapeDecoderCandidates(dir)),
            Dino = Find("DINOv3 " + Trellis2ModelFiles.DinoFile, dino),
            TextureFlow = Optional(Path.Combine(dir, TextureFlowFile)),
            ShapeEncoder = Optional(Path.Combine(dir, ShapeEncoderFile)),
            TextureDecoder = Optional(Trellis2ModelFiles.TextureDecoderCandidates(dir)),
        };
        if (missing.Count > 0)
        {
            throw new FileNotFoundException("Grog3D files not found: " + string.Join(" | ", missing));
        }

        return files;
    }
}
