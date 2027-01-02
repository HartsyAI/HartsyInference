using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Registry;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ThreeD.Models.Pixal3D;
using HartsyInference.ThreeD.Models.TrellisV2;

namespace HartsyInference.Engine.Services;

/// <summary>Answers <see cref="IMeshAssetService"/> from the catalog and the places the loaders look; nothing is loaded or read beyond file metadata.</summary>
public sealed class MeshAssetService : IMeshAssetService
{
    private const string NoFilesMessage = "This model has no downloadable files in the catalog. Place its checkpoint folder on disk and pass it as the model path.";

    /// <inheritdoc/>
    public MeshAssetStatus GetStatus(ModelSpec spec) => GetInventory(spec).Status;

    /// <summary>The catalog files (optional ones too: a feature's files are fetched when asked for) <paramref name="spec"/>'s loader does not find, looked up where the loader looks (a DINOv2 copy inside an
    /// installed Hunyuan3D shape checkpoint counts for Paint 2.1, the folder named as the model path counts for the part and Omni models): the files a download would have to fetch. The asset status and this
    /// list therefore never disagree.</summary>
    public IReadOnlyList<ModelAsset> MissingAssets(ModelSpec spec)
    {
        MeshInventory inventory = GetInventory(spec);
        List<ModelAsset> missing = [];
        for (int i = 0; i < inventory.Catalog.Count; i++)
        {
            MeshAssetInfo row = inventory.Status.Assets[i];
            if (inventory.Catalog[i] is { } asset && !row.Present)
                missing.Add(asset);
        }

        return missing;
    }

    /// <summary>The instructions of a gated file the user has to unlock on Hugging Face.</summary>
    internal static string GatedInstructions(string repo) =>
        $"{repo} is gated: accept its terms on Hugging Face and set HF_TOKEN to a token with read access, then fetch again.";

    /// <summary>The status of <paramref name="spec"/>'s model with the catalog asset and found path behind each row.</summary>
    internal MeshInventory GetInventory(ModelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        string id = MeshService.IdOf(spec);
        if (MeshModelProfiles.Find(id) is null)
            throw new NotSupportedException($"3D model '{id}' has no wired pipeline; supported: {string.Join(", ", MeshModelIds.Described)}.");
        CatalogEntry? entry = spec.Catalog ?? ModelCatalog.Find(id);
        if (entry is null || entry.Assets.Count == 0)
        {
            MeshAssetStatus none = new()
            {
                ModelId = id,
                Assets = [],
                ModelBlocker = new MeshAssetBlocker("checkpoint", MeshAssetBlockerKind.NoCatalogEntry, NoFilesMessage),
            };
            return new MeshInventory(none, [], []);
        }

        bool token = HasToken();
        string root = RepoPaths.ModelsRoot();
        List<MeshAssetInfo> assets = [];
        List<ModelAsset?> catalog = [];
        List<string?> paths = [];
        Trellis2FlowPack? pack = id is MeshModelIds.Trellis2 or MeshModelIds.Pixal3D && ModelFolderOf(spec.LocalPath) is string folder
            ? Trellis2FlowPack.Find(folder, id == MeshModelIds.Pixal3D) : null;
        foreach (ModelAsset asset in entry.Assets)
        {
            bool packed = pack is not null && Trellis2FlowPack.IsFlow(asset.FileName);
            string? path = packed ? pack!.PathFor(asset.FileName) : Locate(asset, id, entry, spec.LocalPath, root);
            bool gated = IsGated(asset);
            bool blockedByToken = gated && !token;
            assets.Add(new MeshAssetInfo
            {
                Role = asset.Role,
                RelativePath = Relative(asset),
                Required = !IsOptional(asset),
                Present = path is not null,
                // Several stages can be groups in a single diffusion file. Count its bytes once.
                SizeBytes = path is null ? null : packed && paths.Contains(path) ? 0 : new FileInfo(path).Length,
                Gated = gated,
                Blocker = path is null && blockedByToken ? MeshAssetBlockerKind.Gated : null,
                Instructions = path is null && blockedByToken ? GatedInstructions(asset.Repo) : null,
            });
            catalog.Add(asset);
            paths.Add(path);
        }
        return new MeshInventory(new MeshAssetStatus { ModelId = id, Assets = assets }, catalog, paths);
    }

    /// <summary>Whether a Hugging Face token is configured, the way the downloader reads it.</summary>
    internal static bool HasToken() => !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("HF_TOKEN"));

    /// <summary>The catalog marks a gated repository in the role text, as <c>encoder (gated)</c>; the catalog test pins every role that carries the word.</summary>
    internal static bool IsGated(ModelAsset asset) => asset.Role.Contains("gated", StringComparison.OrdinalIgnoreCase);

    /// <summary>The catalog marks an asset only an optional feature needs in the role text, as <c>matting (optional)</c>.</summary>
    internal static bool IsOptional(ModelAsset asset) => asset.Role.Contains("optional", StringComparison.OrdinalIgnoreCase);

    /// <summary>The path the loader will read <paramref name="asset"/> from, or null: the catalog path, a legacy name, the model folder the caller named, or a folder the loader also searches.</summary>
    private static string? Locate(ModelAsset asset, string id, CatalogEntry entry, string? localPath, string root)
    {
        // For the two part models a path the caller names decides, found or not: their loaders read it and never the catalog folder.
        if (localPath is not null && id is MeshModelIds.P3Sam or MeshModelIds.XPart or MeshModelIds.Omni)
            return LoaderPath(asset, id, localPath);
        // The flows in a precision variant have the same names as the originals. Never fill gaps from another install.
        if (id is MeshModelIds.Trellis2 or MeshModelIds.Pixal3D && ModelFolderOf(localPath) is string named)
        {
            if (asset.TargetSubdir.EndsWith(Trellis2ModelFiles.DinoFolder, StringComparison.OrdinalIgnoreCase))
                return Trellis2ModelFiles.DinoCandidates(named).FirstOrDefault(File.Exists);
            if (asset.TargetSubdir.StartsWith("3D/", StringComparison.OrdinalIgnoreCase))
                return TrellisPath(asset, id, named);
        }
        string? found = ModelDownloader.FindExisting(asset, ignoreCase: false) ?? ModelDownloader.FindExisting(asset, ignoreCase: true) ?? ModelDownloader.FindRepacked(asset);
        if (found is not null)
            return found;
        string? folder = ModelFolderOf(localPath);
        if (entry.LoadsFromFolder && folder is not null && Directory.Exists(folder))
        {
            string inFolder = Path.Combine(folder, asset.FileName);
            if (File.Exists(inFolder))
                return inFolder;
            string repackedInFolder = RepackedCheckpoint.SiblingOf(inFolder);
            if (asset.Repack is not null && File.Exists(repackedInFolder))
                return repackedInFolder;
            // SAM 3D accepts Meta's pickled .ckpt in place of the safetensors conversion.
            string ckpt = Path.Combine(folder, Path.ChangeExtension(asset.FileName, ".ckpt"));
            if (id == MeshModelIds.Sam3dObjects && File.Exists(ckpt))
                return ckpt;
        }
        return Alternative(asset, id, root);
    }

    /// <summary>Flows and configs belong to the named install. Only the decoders can be shared with another folder.</summary>
    private static string? TrellisPath(ModelAsset asset, string id, string folder)
    {
        string file = Path.Combine(folder, asset.FileName);
        if (asset.Repack is not null)
            return FirstExisting(RepackedCheckpoint.Resolve(file));
        if (File.Exists(file))
            return file;
        string? shared = null;
        if (id == MeshModelIds.Pixal3D && asset.FileName is Trellis2ModelFiles.StructureDecoderFile
            or Trellis2ModelFiles.ShapeDecoderFile or Trellis2ModelFiles.TextureDecoderFile)
        {
            shared = FirstExisting(Path.GetFullPath(Path.Combine(folder, "..", Pixal3DModelFiles.Trellis2Folder, asset.FileName)));
        }
        return asset.FileName switch
        {
            Trellis2ModelFiles.ShapeDecoderFile => Trellis2ModelFiles.ShapeDecoderCandidates(folder).FirstOrDefault(File.Exists) ?? shared,
            Trellis2ModelFiles.TextureDecoderFile => shared ?? Trellis2ModelFiles.TextureDecoderCandidates(folder).FirstOrDefault(File.Exists),
            _ => shared,
        };
    }

    /// <summary>Where the P3-SAM and X-Part loaders read <paramref name="asset"/> from when the caller names a path: P3-SAM takes the checkpoint file or the folder holding it (itself or in <c>p3sam/</c>), X-Part the folder with
    /// the four checkpoint subfolders or a file or subfolder inside it. The status then agrees with what a run would load, file by file.</summary>
    private static string? LoaderPath(ModelAsset asset, string id, string? localPath)
    {
        if (localPath is null)
            return null;
        if (id == MeshModelIds.P3Sam)
        {
            try
            {
                return MeshService.PartCheckpoint(localPath);
            }
            catch (FileNotFoundException)
            {
                return null;
            }
        }
        if (id is not (MeshModelIds.XPart or MeshModelIds.Omni))
            return null;
        // The folder the loader would use, then each file in it: a file found in another folder is not one the loader reads.
        string folder = (id == MeshModelIds.XPart ? MeshService.XPartInstall(localPath) : MeshService.OmniInstall(localPath)).Folder;
        string file = Path.Combine(folder, asset.FileName);
        return RepackedCheckpoint.Exists(file) ? RepackedCheckpoint.Resolve(file) : null;
    }

    /// <summary>Where a loader also looks for a shared file: the shape VAE folder beside the TRELLIS.2 flows, a DINOv3 folder at the root, the DINOv2 copy inside a Hunyuan3D shape checkpoint.</summary>
    private static string? Alternative(ModelAsset asset, string id, string root)
    {
        if (id is MeshModelIds.Trellis2 or MeshModelIds.Pixal3D)
        {
            if (asset.FileName is Trellis2ModelFiles.ShapeDecoderFile or Trellis2ModelFiles.TextureDecoderFile)
                return FirstExisting(Path.Combine(root, "TRELLIS2-ShapeVAE", asset.FileName));
            if (asset.FileName == Trellis2ModelFiles.DinoFile && asset.TargetSubdir.EndsWith("Dinov3", StringComparison.OrdinalIgnoreCase))
                return FirstExisting(Path.Combine(root, "DINOv3", asset.FileName));
        }
        if (id == "hunyuan3d-paint21" && asset.TargetName?.StartsWith("dino", StringComparison.OrdinalIgnoreCase) == true)
            return MeshService.FindPaintDino(Path.Combine(root, ModelFolders.MapSubdir(asset.TargetSubdir)));
        return null;
    }

    private static string? ModelFolderOf(string? localPath) => localPath is null ? null : File.Exists(localPath) ? Path.GetDirectoryName(localPath) : localPath;

    private static string? FirstExisting(string path) => File.Exists(path) ? path : null;

    private static string Relative(ModelAsset asset) => Path.Combine(asset.TargetSubdir, asset.FileName).Replace('\\', '/');
}
