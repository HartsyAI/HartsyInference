namespace HartsyInference.Engine.Registry;

/// <summary>
/// The Depth Anything 3 rows (ByteDance-Seed, official repo <c>ByteDance-Seed/Depth-Anything-3</c> at 3d835ec1), one ungated F32 safetensors file each:
/// <list type="bullet">
/// <item><c>da3-s</c> and <c>da3-b</c>: the any-view models (<c>depth-anything/DA3-SMALL</c> and <c>DA3-BASE</c>). Single images and views of one scene (depth, depth confidence,
/// camera pose); the depth is relative (a scale shared by the views of one request), not metric. The sha256 pins verify the bytes (SMALL at e08cab65ca0e, BASE at f4a6c9b3c95e).</item>
/// <item><c>da3-mono-l</c> and <c>da3-metric-l</c>: the single-view large models (<c>depth-anything/DA3MONO-LARGE</c> and <c>DA3METRIC-LARGE</c>, 335M parameters). One image at a
/// time, with a sky mask and no camera. Mono gives relative depth. Metric gives canonical depth that <c>focal·depth/300</c> turns into metres, so metric depth needs the caller's focal
/// length. The two files share every tensor name, shape and offset; only the weights (and these rows) tell them apart (sha256 7a799a7f95eb and bbea5b0b3ee3).</item>
/// </list>
/// <para>Licence: all four repos' cards say Apache-2.0. The other released sizes are not rows here: DA3-LARGE, DA3-GIANT and both DA3NESTED repos are CC BY-NC 4.0, and DA3-LARGE-1.1 is
/// ambiguous (its Hugging Face card says Apache-2.0, the GitHub README says CC BY-NC 4.0). Recorded, not enforced: a licence never blocks a model here.</para>
/// </summary>
internal static class Da3Catalog
{
    /// <summary>Catalog id of the SMALL row, the default.</summary>
    internal const string SmallId = "da3-s";

    /// <summary>Catalog id of the BASE row.</summary>
    internal const string BaseId = "da3-b";

    /// <summary>Catalog id of the mono-large row (relative depth and sky, one image).</summary>
    internal const string MonoLargeId = "da3-mono-l";

    /// <summary>Catalog id of the metric-large row (canonical metric depth and sky, one image).</summary>
    internal const string MetricLargeId = "da3-metric-l";

    /// <summary>The any-view rows' ids.</summary>
    internal static readonly string[] Ids = [SmallId, BaseId];

    /// <summary>The single-view rows' ids.</summary>
    internal static readonly string[] SingleViewIds = [MonoLargeId, MetricLargeId];

    // SMALL, mono-large and metric-large are Verified: the CPU F32 lane matches the official model and the CUDA F32 lane (RTX 3060) matches the CPU lane. BASE has CPU parity only, so it stays ValidationPending.

    /// <summary>The SMALL row (ViT-S/14, 34.3M parameters).</summary>
    internal static CatalogEntry Small() =>
        Row(SmallId, "S", "ViT-S/14", "SMALL", "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf", ModelStatus.Verified);

    /// <summary>The BASE row (ViT-B/14, 135M parameters).</summary>
    internal static CatalogEntry Base() =>
        Row(BaseId, "B", "ViT-B/14", "BASE", "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5", ModelStatus.ValidationPending);

    /// <summary>The mono-large row (ViT-L/14, relative depth and sky).</summary>
    internal static CatalogEntry MonoLarge() =>
        SingleViewRow(MonoLargeId, "Mono Large (single-image relative depth and sky mask)", "DA3MONO-LARGE", "DA3-MONO-LARGE",
            "7a799a7f95eb8d4c404c2ca8be3dc3276b350a417ddc4420db72ba850cc0e960", ModelStatus.Verified);

    /// <summary>The metric-large row (ViT-L/14, canonical metric depth and sky).</summary>
    internal static CatalogEntry MetricLarge() =>
        SingleViewRow(MetricLargeId, "Metric Large (single-image metric depth with a focal length, and sky mask)", "DA3METRIC-LARGE", "DA3-METRIC-LARGE",
            "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776", ModelStatus.Verified);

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

    private static CatalogEntry SingleViewRow(string id, string title, string repo, string folder, string sha256, ModelStatus status) => new()
    {
        Id = id, Modality = Modality.Vision, DisplayName = "Depth Anything 3 " + title,
        Architecture = "DINOv2 ViT-L/14 (four final-normed taps); DPT head with exp depth and a sky decoder",
        Status = status, CliDrivable = true, HuggingFaceRepo = "depth-anything/" + repo,
        Assets =
        [
            new() { Repo = "depth-anything/" + repo, RepoPath = "model.safetensors", TargetSubdir = "Vision/" + folder, Role = "transformer", Sha256 = sha256 },
        ],
    };
}
