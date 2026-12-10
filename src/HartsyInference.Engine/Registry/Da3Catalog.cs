namespace HartsyInference.Engine.Registry;

/// <summary>
/// The <c>da3-s</c> and <c>da3-b</c> rows: ByteDance-Seed's Depth Anything 3 any-view models (<c>depth-anything/DA3-SMALL</c> and <c>DA3-BASE</c>, official repo
/// <c>ByteDance-Seed/Depth-Anything-3</c> at 3d835ec1), one ungated F32 safetensors file each. Single images and views of one scene (depth, depth confidence, camera pose);
/// the depth is relative (a scale shared by the views of one request), not metric. The sha256 pins verify the bytes (SMALL at e08cab65ca0e, BASE at f4a6c9b3c95e).
/// <para>Licence: both repos' cards say Apache-2.0. The other released sizes are not rows here: DA3-LARGE, DA3-GIANT and both DA3NESTED repos are CC BY-NC 4.0, and DA3-LARGE-1.1 is
/// ambiguous (its Hugging Face card says Apache-2.0, the GitHub README says CC BY-NC 4.0). DA3MONO-LARGE and DA3METRIC-LARGE (Apache-2.0) are not wired yet. Recorded, not
/// enforced: a licence never blocks a model here.</para>
/// </summary>
internal static class Da3Catalog
{
    /// <summary>Catalog id of the SMALL row, the default.</summary>
    internal const string SmallId = "da3-s";

    /// <summary>Catalog id of the BASE row.</summary>
    internal const string BaseId = "da3-b";

    /// <summary>Every row's id.</summary>
    internal static readonly string[] Ids = [SmallId, BaseId];

    // SMALL is Verified: the CPU F32 lane matches the official model and the CUDA F32 lane (RTX 3060) matches the CPU lane. BASE has CPU parity only, so it stays ValidationPending.

    /// <summary>The SMALL row (ViT-S/14, 34.3M parameters).</summary>
    internal static CatalogEntry Small() =>
        Row(SmallId, "S", "ViT-S/14", "SMALL", "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf", ModelStatus.Verified);

    /// <summary>The BASE row (ViT-B/14, 135M parameters).</summary>
    internal static CatalogEntry Base() =>
        Row(BaseId, "B", "ViT-B/14", "BASE", "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5", ModelStatus.ValidationPending);

    private static CatalogEntry Row(string id, string size, string backbone, string repoSize, string sha256, ModelStatus status) => new()
    {
        Id = id, Modality = Modality.Vision, DisplayName = $"Depth Anything 3 {size} (any-view relative depth and camera pose)",
        Architecture = $"DINOv2 {backbone} with local and all-view attention, camera token and 2D RoPE; dual DPT head (depth, ray); camera decoder",
        Status = status, CliDrivable = true, HuggingFaceRepo = "depth-anything/DA3-" + repoSize,
        Assets =
        [
            new() { Repo = "depth-anything/DA3-" + repoSize, RepoPath = "model.safetensors", TargetSubdir = "Vision/DA3-" + repoSize, Role = "transformer", Sha256 = sha256 },
        ],
    };
}
