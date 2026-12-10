namespace HartsyInference.Engine.Registry;

/// <summary>
/// The BiRefNet v1 rows: one network (Swin-L encoder, dual-scale decoder, 1024 px square input) with one checkpoint each. Every file has the same 754 tensor names and shapes, so a row
/// differs only in its weights. The sha256 pins verify the bytes, since an asset cannot name a revision.
/// <para><c>birefnet-matting</c> is <c>ZhengPeng7/BiRefNet-matting</c> (F32, at eccde0a8). <c>birefnet</c> is the general model, <c>Comfy-Org/BiRefNet</c>'s F16 file (at 884af709), the same
/// bytes as <c>ZhengPeng7/BiRefNet</c>'s. <c>birefnet-lucida</c> is the same repo's F32 file, the same bytes as the first release of <c>egeorcun/lucida</c> (at 0c1a2831, 2026-07-13);
/// upstream has since published newer weights (v7), which are not this file.</para>
/// <para>Licence: every card says MIT; the BiRefNet-matting repo ships no LICENSE file at that revision. Lucida's card adds that some of its training sets are distributed for
/// research purposes. Recorded, not enforced.</para>
/// </summary>
internal static class BiRefNetCatalog
{
    /// <summary>Catalog id of the soft-alpha matting row, the matter the 3D and H3 orbit paths use.</summary>
    internal const string MattingId = "birefnet-matting";

    /// <summary>Catalog id of the general background removal row.</summary>
    internal const string GeneralId = "birefnet";

    /// <summary>Catalog id of the Lucida fine-tune.</summary>
    internal const string LucidaId = "birefnet-lucida";

    /// <summary>Every row's id.</summary>
    internal static readonly string[] Ids = [MattingId, GeneralId, LucidaId];

    /// <summary>The soft-alpha matting row.</summary>
    internal static CatalogEntry Matting() => Row(MattingId, "BiRefNet-matting (general foreground matting, Swin-L)", "ZhengPeng7/BiRefNet-matting", "model.safetensors",
        "Vision/BiRefNet-matting", "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb");

    /// <summary>The general background removal row.</summary>
    internal static CatalogEntry General() => Row(GeneralId, "BiRefNet (general background removal, Swin-L)", "Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors",
        "Vision/BiRefNet", "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154");

    /// <summary>The Lucida row.</summary>
    internal static CatalogEntry Lucida() => Row(LucidaId, "BiRefNet Lucida (camouflage, glass, text and illustration cutouts, Swin-L)", "Comfy-Org/BiRefNet",
        "background_removal/lucida.safetensors", "Vision/BiRefNet-lucida", "a43e3dd84cbe84db76bd2015ef8f7034c9503c50d9b56fa2155803b69bd2f408");

    // Verified: each checkpoint matches the upstream model stage by stage on CPU F32 and on CUDA (RTX 3060).
    private static CatalogEntry Row(string id, string displayName, string repo, string repoPath, string folder, string sha256) => new()
    {
        Id = id, Modality = Modality.Vision, DisplayName = displayName,
        Architecture = "Swin-L encoder + BiRefNet dual-scale decoder (deformable ASPP, gradient gates)",
        Status = ModelStatus.Verified, CliDrivable = true,
        Assets = [new() { Repo = repo, RepoPath = repoPath, TargetSubdir = folder, Role = "transformer", Sha256 = sha256 }],
    };
}
