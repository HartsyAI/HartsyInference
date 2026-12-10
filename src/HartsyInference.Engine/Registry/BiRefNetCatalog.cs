using HartsyInference.Vision.Matting.BiRefNet;

namespace HartsyInference.Engine.Registry;

/// <summary>
/// The BiRefNet rows. A row is a checkpoint and the size it was trained to see images at; the matter reads the version and the backbone size from the
/// checkpoint. Every v1 row runs one network (Swin-L, or Swin-T for the lite rows): the upstream model code of each repo differs only in comments and in which
/// backbone its configuration names. The v2 rows run another (DINOv3 ViT-L/16, or ViT-S+/16 for the lite row, and a new decoder). The sha256 pins verify the
/// bytes, since an asset cannot name a revision.
/// <para><c>birefnet</c> is the general model, <c>Comfy-Org/BiRefNet</c>'s F16 file (at 884af709), the same bytes as <c>ZhengPeng7/BiRefNet</c>'s.
/// <c>birefnet-lucida</c> is the same repo's F32 file, the same bytes as the first release of <c>egeorcun/lucida</c> (at 0c1a2831, 2026-07-13); upstream has
/// since published newer weights (v7), which are not this file. The v2 rows are the BF16 files of <c>Comfy-Org/BiRefNet-v2</c> (at cdde562a), repacked from
/// <c>ZhengPeng7/BiRefNet-V2-*</c>. Every other row is a <c>ZhengPeng7</c> repo's <c>model.safetensors</c>.
/// <c>ZhengPeng7/BiRefNet-DIS5K-TR_TEs</c> is not a row: it states no licence.</para>
/// <para>Licences: every v1 card says MIT; no v1 repo ships a LICENSE file. Lucida's card adds that some of its training sets are distributed for research
/// purposes. The v2 weights are under the DINOv3 License (Meta, custom) beside the MIT of their cards: the upstream repos ship both texts, and Comfy-Org's card
/// names the DINOv3 License. Recorded, not enforced.</para>
/// <para>A row is Verified when its own file matched the upstream code on real weights. The others were read by header only, hold the same names and shapes as a
/// Verified one, and stay ValidationPending.</para>
/// </summary>
internal static class BiRefNetCatalog
{
    /// <summary>Catalog id of the soft-alpha matting row, the matter the 3D and H3 orbit paths use.</summary>
    internal const string MattingId = "birefnet-matting";

    /// <summary>Catalog id of the general background removal row.</summary>
    internal const string GeneralId = "birefnet";

    /// <summary>Catalog id of the Lucida fine-tune.</summary>
    internal const string LucidaId = "birefnet-lucida";

    private const string SwinLarge = "Swin-L", SwinTiny = "Swin-T", VitLarge = "DINOv3 ViT-L/16", VitSmallPlus = "DINOv3 ViT-S+/16";

    private static readonly BiRefNetInputSize Default = BiRefNetInputSize.Default;

    private static readonly Checkpoint[] Checkpoints =
    [
        Upstream(MattingId, "BiRefNet-matting", "BiRefNet-matting (general foreground matting)", "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb",
            Default, ModelStatus.Verified),
        new(GeneralId, "Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", "Vision/BiRefNet", "BiRefNet (general background removal)",
            "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154", Default, SwinLarge, ModelStatus.Verified),
        new(LucidaId, "Comfy-Org/BiRefNet", "background_removal/lucida.safetensors", "Vision/BiRefNet-lucida",
            "BiRefNet Lucida (camouflage, glass, text and illustration cutouts)", "a43e3dd84cbe84db76bd2015ef8f7034c9503c50d9b56fa2155803b69bd2f408", Default,
            SwinLarge, ModelStatus.Verified),
        Upstream("birefnet-portrait", "BiRefNet-portrait", "BiRefNet portrait (people)", "4a4eb3a5469b75f0cccaec6772c22fc30e6c12ed429c2c0ba71b43e3d8d97182", Default),
        Upstream("birefnet-cod", "BiRefNet-COD", "BiRefNet COD (camouflaged objects)", "6c321deba6f15147f325566d0470e75e7258bf481f5e0b6c667659530d40019e", Default),
        Upstream("birefnet-dis5k", "BiRefNet-DIS5K", "BiRefNet DIS5K (fine structures)", "6641691e0484f458e1f72ec15ecf2856c07de1bd9500a05895ba57f9b9da7bee", Default),
        Upstream("birefnet-hrsod", "BiRefNet-HRSOD", "BiRefNet HRSOD (main subject of high-resolution photos)",
            "dcc61b9f2074f5d4cb36c022c060543359047811cab426aa6dfa8a48f5034b8c", Default),
        Upstream("birefnet-legacy", "BiRefNet-legacy", "BiRefNet legacy (general, trained without portraits)",
            "40e4ef76d28bc11380c7833fb2a834c327a90fae698797fca3c2afbf9d9a42cc", Default),
        Upstream("birefnet-512", "BiRefNet_512x512", "BiRefNet 512 (general, faster, lower resolution)",
            "d94ae0eefb2d2020192001e984ecd6b367478118257a3132e6a484bbf18b0f41", BiRefNetInputSize.Fixed(512, 512), ModelStatus.Verified),
        Upstream("birefnet-hr", "BiRefNet_HR", "BiRefNet HR (general, 2048 px)", "9d678bafec0b0019fbb073b7fd02f05ede25dc4b15254f23b2fb0be333200c0d",
            BiRefNetInputSize.Fixed(2048, 2048), ModelStatus.Verified),
        Upstream("birefnet-hr-matting", "BiRefNet_HR-matting", "BiRefNet HR matting (2048 px)", "a5a4de698739ea5e0e8bbab28e1b293dde95092b87a442d566cbc585c53cef55",
            BiRefNetInputSize.Fixed(2048, 2048)),
        Upstream("birefnet-dynamic", "BiRefNet_dynamic", "BiRefNet dynamic (general, at the image's own size)",
            "e3d2e4884e51ff30f0cd630edc6b1e41b06b7f23a0a2a5169f7b7cb33a711c2d", BiRefNetInputSize.Native, ModelStatus.Verified),
        Upstream("birefnet-dynamic-matting", "BiRefNet_dynamic-matting", "BiRefNet dynamic matting (at the image's own size)",
            "ae177d331c79dcb849ef5b8aea39cea6effd6ca0df36b5a41431658f990e9ee7", BiRefNetInputSize.Native),
        Upstream("birefnet-lite", "BiRefNet_lite", "BiRefNet lite (general, small)", "4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815", Default,
            ModelStatus.Verified, SwinTiny),
        Upstream("birefnet-lite-matting", "BiRefNet_lite-matting", "BiRefNet lite matting (small)",
            "ce8bcfc045e336322c0424a5863dcfb7e9ce8fed0a5fd4d1b2b20adf12d97243", Default, backbone: SwinTiny),
        Upstream("birefnet-lite-2k", "BiRefNet_lite-2K", "BiRefNet lite 2K (general, small, 2560 x 1440)",
            "aa2e4a5af5eb3904694feb40f2b39ec5dd7cd9110906590cfeb982f09a46021d", BiRefNetInputSize.Fixed(2560, 1440),
            ModelStatus.Verified, SwinTiny),
        V2("birefnet-v2-dis5k", "dis5k", "BiRefNet-v2 DIS5K (general, hair and thin structures)", "173c6334faa6e6622a08fbc7ecc69187ccf797323006be9cd51aae31d85a18e1",
            ModelStatus.Verified),
        V2("birefnet-v2-lite-dis5k", "lite_dis5k", "BiRefNet-v2 lite DIS5K (general, small)", "a48ac78f2032585406560961102e9a217d424c80649ebc737a42d5c09dbc212a",
            ModelStatus.Verified, VitSmallPlus),
        V2("birefnet-v2-cod", "cod", "BiRefNet-v2 COD (camouflaged objects)", "ed154cac39f6b67e54da65934902d79d15c414bdd056cb57e03cae8bbc256842"),
        V2("birefnet-v2-hrsod", "hrsod", "BiRefNet-v2 HRSOD (main subject of high-resolution photos)",
            "4381665909516655f8c9c12b0182e044f0f24824a6a2ef0ec70ce34c8c6e0ee0"),
    ];

    /// <summary>Every row's id.</summary>
    internal static readonly string[] Ids = [.. Checkpoints.Select(checkpoint => checkpoint.Id)];

    /// <summary>The catalog rows.</summary>
    internal static IEnumerable<CatalogEntry> Rows() => Checkpoints.Select(checkpoint => new CatalogEntry
    {
        Id = checkpoint.Id, Modality = Modality.Vision, DisplayName = $"{checkpoint.Name}, {checkpoint.Backbone}",
        Architecture = checkpoint.Backbone is VitLarge or VitSmallPlus ? $"{checkpoint.Backbone} encoder + BiRefNet-v2 decoder (windowed image references, edge gates)"
            : $"{checkpoint.Backbone} encoder + BiRefNet dual-scale decoder (deformable ASPP, gradient gates)",
        Status = checkpoint.Status, CliDrivable = true,
        Assets = [new() { Repo = checkpoint.Repo, RepoPath = checkpoint.File, TargetSubdir = checkpoint.Folder, Role = "transformer", Sha256 = checkpoint.Sha256 }],
    });

    /// <summary>The input size of row <paramref name="id"/>.</summary>
    internal static BiRefNetInputSize InputSizeOf(string id) => Checkpoints.Single(checkpoint => checkpoint.Id == id).InputSize;

    private static Checkpoint Upstream(string id, string repo, string name, string sha256, BiRefNetInputSize inputSize,
        ModelStatus status = ModelStatus.ValidationPending, string backbone = SwinLarge) =>
        new(id, "ZhengPeng7/" + repo, "model.safetensors", "Vision/" + repo, name, sha256, inputSize, backbone, status);

    private static Checkpoint V2(string id, string file, string name, string sha256, ModelStatus status = ModelStatus.ValidationPending, string backbone = VitLarge) =>
        new(id, "Comfy-Org/BiRefNet-v2", $"background_removal/birefnet_v2_{file}_bf16.safetensors", "Vision/BiRefNet-v2", name, sha256, Default, backbone, status);

    private sealed record Checkpoint(string Id, string Repo, string File, string Folder, string Name, string Sha256, BiRefNetInputSize InputSize, string Backbone,
        ModelStatus Status);
}
