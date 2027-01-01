using HartsyInference.Audio.Pipelines;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Worlds;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines;

namespace HartsyInference.Engine.Registry;

/// <summary>Static, data-driven catalog of the models the engine can drive, mirroring the README support table. Shared single source of truth: backs the CLI's <c>hartsy list</c>/REPL/shell-completion as well as the HTTP API's <c>/admin/catalog</c>.</summary>
public static class ModelCatalog
{
    private static readonly List<CatalogEntry> Entries = Build();
    // UniRig has no default download. Keep the manual entry available when pack mode is off.
    private static readonly CatalogEntry[] PackEntries = Entries.Select(entry => entry.Id == "unirig"
        ? entry with { LoadsFromFolder = true, Assets = UniRigAssets() } : entry).ToArray();

    /// <summary>Available single-checkpoint stereo music separators. Reading capabilities requires no device or weights.</summary>
    public static IReadOnlyList<StemSeparatorInfo> StemSeparators => FxCatalog.StemSeparators;

    /// <summary>Every catalogued model in display order.</summary>
    public static IReadOnlyList<CatalogEntry> All => Hartsy3dPacks.Enabled ? PackEntries : Entries;

    /// <summary>All models for one modality, in catalog order.</summary>
    public static IReadOnlyList<CatalogEntry> ForModality(Modality modality) =>
        All.Where(e => e.Modality == modality).ToList();

    /// <summary>Looks up a model by its CLI id (case-insensitive), or null when unknown.</summary>
    public static CatalogEntry? Find(string id) =>
        All.FirstOrDefault(e => string.Equals(e.Id, id, StringComparison.OrdinalIgnoreCase));

    private static ModelAsset[] UniRigAssets() =>
    [
        UniRigStage(UniRigPipeline.SkeletonCheckpoint, "skeleton", "013bc852dec0ab9d5a89ce4be68d0993046f4a61f90ab1e94bdd944cb3ed6003"),
        UniRigStage(UniRigPipeline.SkinCheckpoint, "skin", "e1fafb94b26acb0b6e096e165c650448ea1cd4b04d2e1f23e05611e3998060c9"),
    ];

    private static ModelAsset UniRigStage(string checkpoint, string role, string sha256) => new()
    {
        Repo = "apozz/UniRig-safetensors", RepoPath = UniRigPipeline.FlatName(checkpoint), Revision = "d0ba4ef9784eee71dd88b47d207f0c2c8f9dd623",
        TargetSubdir = "3D/unirig", TargetName = RepackedCheckpoint.SiblingOf(checkpoint),
        LegacyTargetNames = [checkpoint, UniRigPipeline.FlatName(checkpoint)], Role = role, Sha256 = sha256,
    };

    private static CatalogEntry E(string id, Modality modality, string name, string arch, ModelStatus status, bool cli = false) =>
        new CatalogEntry { Id = id, Modality = modality, DisplayName = name, Architecture = arch, Status = status, CliDrivable = cli };

    /// <summary>One transformer shard of an Iris-Z build (<paramref name="size"/> is <c>small</c> or <c>big</c>), kept in the
    /// release's own folder layout so the index beside it resolves the set.</summary>
    private static ModelAsset IrisZShard(string size, int index, int count, string sha256) => new ModelAsset
    {
        Repo = "speridlabs/iris-z",
        RepoPath = $"Iris-Z-{size}/transformer-{index:D5}-of-{count:D5}.safetensors",
        TargetSubdir = $"Stable-Diffusion/IrisZ/Iris-Z-{size}",
        Role = "transformer",
        Sha256 = sha256,
    };

    /// <summary>The shard index of an Iris-Z build.</summary>
    private static ModelAsset IrisZIndex(string size) => new ModelAsset
    {
        Repo = "speridlabs/iris-z",
        RepoPath = $"Iris-Z-{size}/transformer.safetensors.index.json",
        TargetSubdir = $"Stable-Diffusion/IrisZ/Iris-Z-{size}",
        Role = "config",
    };

    /// <summary>One transformer shard of an Open Vision Banana build, kept under its own folder so the index beside it resolves
    /// the set. <paramref name="checkpoint"/> is the release folder, e.g. <c>final_models/4B/zeroshot/checkpoint-87500-95000-w25</c>.</summary>
    private static ModelAsset OvbShard(string folder, string checkpoint, int index, int count, string sha256) => new ModelAsset
    {
        Repo = "FunAILab/Open-Vision-Banana",
        RepoPath = $"{checkpoint}/transformer/diffusion_pytorch_model-{index:D5}-of-{count:D5}.safetensors",
        TargetSubdir = $"Stable-Diffusion/OpenVisionBanana/{folder}",
        Role = "transformer",
        Sha256 = sha256,
    };

    /// <summary>The shard index of an Open Vision Banana build.</summary>
    private static ModelAsset OvbIndex(string folder, string checkpoint) => new ModelAsset
    {
        Repo = "FunAILab/Open-Vision-Banana",
        RepoPath = $"{checkpoint}/transformer/diffusion_pytorch_model.safetensors.index.json",
        TargetSubdir = $"Stable-Diffusion/OpenVisionBanana/{folder}",
        Role = "config",
    };

    /// <summary>The <c>merge_manifest.json</c> beside an Open Vision Banana build's shards. Its <c>format</c> is the release's
    /// signature (<c>Flux2Variants.OpenVisionBananaManifestFormat</c>), so a catalog download carries it like the release folder does.</summary>
    private static ModelAsset OvbManifest(string folder, string checkpoint, string sha256) => new ModelAsset
    {
        Repo = "FunAILab/Open-Vision-Banana",
        RepoPath = $"{checkpoint}/transformer/merge_manifest.json",
        TargetSubdir = $"Stable-Diffusion/OpenVisionBanana/{folder}",
        Role = "config",
        Sha256 = sha256,
    };

    /// <summary>Oasis's one-shot rollout runs 10 DDIM steps per frame when a request names none. Its other world options keep
    /// the <see cref="WorldCapabilities"/> defaults: any backend, 24 fps, 16 frames, no camera input.</summary>
    private static WorldCapabilities OasisWorld => new WorldCapabilities { DefaultSteps = 10, LiveControls = OasisControlScheme.Instance };

    /// <summary>DIAMOND keeps the default capabilities; only its live controls are declared.</summary>
    private static WorldCapabilities DiamondWorld => new WorldCapabilities { LiveControls = DiamondControlScheme.Instance };

    /// <summary>SANA-WM stage 1 (<c>flow_euler_ltx</c>, no refiner): CUDA and BF16 only, 16 fps because the camera smoothing is
    /// defined per frame at 16 fps, 9 to 161 frames on the 8n+1 grid with off-grid counts refused, a camera path given as poses
    /// or an action script, and intrinsics required. Batch generation; the DiT accepts batch 1, so sequential CFG is available.</summary>
    private static WorldCapabilities SanaWmWorld => new WorldCapabilities
    {
        Backends = ["cuda"],
        Precisions = ["bf16"],
        DefaultFps = 16,
        Fps = [16],
        DefaultFrames = 161,
        MinFrames = 9,
        Frames = Recipes.FrameGrid.StepPlusOne(8, Recipes.FrameNormalization.Reject, 161),
        DefaultSteps = 60,
        CameraModes = [WorldCameraMode.PerFramePose, WorldCameraMode.ActionScript],
        CameraScript = SanaWmCameraScript.Instance,
        CameraRequired = true,
        Intrinsics = WorldIntrinsicsPolicy.Required,
        Samplers = ["flow_euler_ltx"],
        SupportsGuidance = true,
        SupportsFlowShift = true,
        SupportsRefiner = false,
        SupportsProgressivePreview = false,
        SupportsSequentialCfg = true,
    };

    /// <summary>SANA-WM streaming (the chunk-causal distilled student, the causal LTX-2 VAE, no refiner): CUDA and BF16 only,
    /// 16 fps, 25 or more frames on the 24n+1 grid (a first chunk of 25 frames, then 24 per chunk) or an unbounded run. The
    /// camera is steered by live actions, with an action script as the opening move, or follows a fixed pose path; intrinsics
    /// are required. The distilled schedule fixes the step count, and guidance defaults to 1. The LTX-2 refiner stage is
    /// optional and off unless asked for: it needs its own checkpoints and far more memory than stage 1.</summary>
    private static WorldCapabilities SanaWmStreamingWorld => new WorldCapabilities
    {
        Backends = ["cuda"],
        Precisions = ["bf16"],
        DefaultFps = 16,
        Fps = [16],
        DefaultFrames = World.Pipelines.SanaWmStreamingPipeline.DefaultFrames,
        MinFrames = World.Pipelines.SanaWmStreamingPipeline.FramesPerChunk + 1,
        Frames = Recipes.FrameGrid.StepPlusOne(World.Pipelines.SanaWmStreamingPipeline.FramesPerChunk, Recipes.FrameNormalization.Reject),
        DefaultSteps = 0,
        CameraModes = [WorldCameraMode.PerFramePose, WorldCameraMode.ActionScript],
        CameraScript = SanaWmCameraScript.Instance,
        CameraRequired = true,
        Intrinsics = WorldIntrinsicsPolicy.Required,
        Samplers = ["self_forcing"],
        LiveControls = SanaWmControlScheme.Instance,
        SupportsGuidance = true,
        SupportsFlowShift = false,
        SupportsRefiner = true,
        SupportsProgressivePreview = false,
        SupportsSequentialCfg = false,
        Streaming = new WorldStreamingCapabilities
        {
            Only = true,
            FirstChunkFrames = World.Pipelines.SanaWmStreamingPipeline.FramesPerChunk + 1,
            ChunkFrames = World.Pipelines.SanaWmStreamingPipeline.FramesPerChunk,
            SupportsUnbounded = true,
            SupportsLiveActions = true,
        },
    };

    /// <summary>Commit of nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 the <c>nemotron-decision-8b</c> files are fetched at.</summary>
    private const string NemotronDecisionRevision = "ef1a265d1bb1cf78685ef48cf249a9e3e0b28535";

    /// <summary>Commit of Nanbeige/Nanbeige4.3-3B-GGUF the <c>nanbeige43-3b</c> and <c>nanbeige43-3b-q4km</c> files are fetched at.</summary>
    private const string Nanbeige3bGgufRevision = "fe50591c889c2beeb957f0bc39a9bec23783846f";

    /// <summary>Commit of Nanbeige/Nanbeige4.3-3B the <c>nanbeige43-3b-safetensors</c> files are fetched at.</summary>
    private const string Nanbeige3bRevision = "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12";

    private const string Hunyuan3DBaseWeightsSha = "360bc281fc956d4acac0c3d36d5ec0ebf8cdddbf4b8892e894d12419388d479b";
    private const string Hunyuan3DBaseConfigSha = "70bbfcdd18b9686ee56fe011c3a059b222eae1f5450f904577c50f0e107a8a53";

    /// <summary>The weights and config of one Hunyuan3D-2 shape build, in a folder named for its catalog id; the weights come first so they are the primary asset.</summary>
    private static ModelAsset[] Hunyuan3DAssets(string repo, string folder, string id, string weightsSha, string configSha) =>
    [
        new() { Repo = "tencent/" + repo, RepoPath = folder + "/model.fp16.safetensors", TargetSubdir = "3D/" + id, Role = "transformer", Sha256 = weightsSha },
        new() { Repo = "tencent/" + repo, RepoPath = folder + "/config.yaml", TargetSubdir = "3D/" + id, Role = "config", Sha256 = configSha },
    ];

    /// <summary>The Realization LoRA of one Duo release: <c>.metadata</c> and <c>__0_0.distcp</c> of the repo's <c>realization/dcp</c> folder (2.78 GB), the only Duo-specific weights. The backbone is MiniMax-H3's Ref2VA transformer, which the
    /// same repo repeats byte for byte, so it is not listed here. Hashes are the repo's own LFS sha256 at the revision named in <c>docs/Research/DUO_V1_WEIGHTS.md</c>.</summary>
    private static ModelAsset[] DuoLoraAssets(string repo, string id, string metadataSha, string distcpSha) =>
    [
        new() { Repo = repo, RepoPath = "realization/dcp/__0_0.distcp", TargetSubdir = "Stable-Diffusion/Duo/" + id, TargetName = "realization/dcp/__0_0.distcp",
            Role = "LoRA (distributed checkpoint)", Sha256 = distcpSha },
        new() { Repo = repo, RepoPath = "realization/dcp/.metadata", TargetSubdir = "Stable-Diffusion/Duo/" + id, TargetName = "realization/dcp/.metadata",
            Role = "LoRA index", Sha256 = metadataSha },
    ];

    /// <summary>Hunyuan3D Paint 2.0 (<c>tencent/Hunyuan3D-2</c> at <c>9cd649ba</c>): the multiview UNet and the SD VAE, both safetensors, in the diffusers layout the loader reads.</summary>
    private static ModelAsset[] Hunyuan3DPaintAssets =>
    [
        new() { Repo = "tencent/Hunyuan3D-2", RepoPath = "hunyuan3d-paint-v2-0/unet/diffusion_pytorch_model.safetensors", TargetSubdir = "3D/hunyuan3d-paint",
            TargetName = "unet/diffusion_pytorch_model.safetensors", Role = "transformer", Sha256 = "1c5ce434ba976b30bbb51a080917ecd39f8d8761691887b5df3be765ef4bd9e9" },
        new() { Repo = "tencent/Hunyuan3D-2", RepoPath = "hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors", TargetSubdir = "3D/hunyuan3d-paint",
            TargetName = "vae/diffusion_pytorch_model.safetensors", Role = "vae", Sha256 = "abcec86e499e1ce9f05d1630725d386dc533b61fe0947ab034f07f89042e7a61" },
    ];

    /// <summary>Hunyuan3D-Part P3-SAM (<c>tencent/Hunyuan3D-Part</c> at <c>67717446</c>): the one safetensors file with the Sonata encoder and the mask and IoU heads.
    /// The Tencent 3D-Part Community License applies (it excludes the EU, UK and South Korea); the file's Sonata weights come from Pointcept, whose own terms were not verified.</summary>
    private static ModelAsset[] Hunyuan3DPartAssets =>
    [
        new() { Repo = "tencent/Hunyuan3D-Part", RepoPath = "p3sam/p3sam.safetensors", TargetSubdir = "3D/hunyuan3d-part", TargetName = "p3sam/p3sam.safetensors",
            Role = "transformer", Sha256 = "eb76550cfbe06f154c6e9b17167ccfc28222bb4a216ec7b12ac2bf7d762de38c" },
    ];

    /// <summary>Hunyuan3D-Part X-Part (<c>tencent/Hunyuan3D-Part</c> at <c>67717446</c>): the P3-SAM file above plus the part DiT (BF16, 6.6 GB), the ShapeVAE (BF16) and the conditioner (BF16 and
    /// F32 Sonata). Same Tencent 3D-Part Community License.</summary>
    private static ModelAsset[] Hunyuan3DXPartAssets =>
    [
        // The part DiT is the one transformer, so it is the entry's primary asset; the P3-SAM copy (same path and hash as hunyuan3d-part's) takes another role.
        new() { Repo = "tencent/Hunyuan3D-Part", RepoPath = "model/model.safetensors", TargetSubdir = "3D/hunyuan3d-part", TargetName = "model/model.safetensors",
            Role = "transformer", Sha256 = "4ca47998e1357432302d7de0ec85f7e4076b8e64037935f033b881e2fd9973e0" },
        .. Hunyuan3DPartAssets.Select(a => a with { Role = "segmenter" }),
        new() { Repo = "tencent/Hunyuan3D-Part", RepoPath = "conditioner/conditioner.safetensors", TargetSubdir = "3D/hunyuan3d-part", TargetName = "conditioner/conditioner.safetensors",
            Role = "conditioner", Sha256 = "730518ae5f2b6af51db12137ed0dc0ac791ee04d927cf8e4f2043db9c8218251" },
        new() { Repo = "tencent/Hunyuan3D-Part", RepoPath = "shapevae/shapevae.safetensors", TargetSubdir = "3D/hunyuan3d-part", TargetName = "shapevae/shapevae.safetensors",
            Role = "vae", Sha256 = "3d46179a603c529c42ce8c1eac6d56667700b1f16626e4bc5bc319c99a4f3b88" },
    ];

    /// <summary>Hunyuan3D Paint 2.1 (<c>tencent/Hunyuan3D-2.1</c> at <c>0b946776</c>): the PBR UNet and VAE (pickles, read by the safe parser only), DINOv2-giant and Real-ESRGAN x4plus.</summary>
    private static ModelAsset[] Hunyuan3DPaint21Assets =>
    [
        new() { Repo = "tencent/Hunyuan3D-2.1", RepoPath = "hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin", TargetSubdir = "3D/hunyuan3d-paint21",
            TargetName = "unet/diffusion_pytorch_model.bin", Role = "transformer", Sha256 = "675a1b5cd0098b2002637c443946529c03c5cd54427f40245263350feb3dd5b8",
            Repack = new AssetRepack { MirrorPath = "hunyuan3d-paint21/unet/diffusion_pytorch_model.safetensors", Sha256 = "01736c5f5800528fd8487bcf01f541d29e86b6be04ff57800b7dd3f9206075a8" } },
        new() { Repo = "tencent/Hunyuan3D-2.1", RepoPath = "hunyuan3d-paintpbr-v2-1/vae/diffusion_pytorch_model.bin", TargetSubdir = "3D/hunyuan3d-paint21",
            TargetName = "vae/diffusion_pytorch_model.bin", Role = "vae", Sha256 = "1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc",
            Repack = new AssetRepack { MirrorPath = "hunyuan3d-paint21/vae/diffusion_pytorch_model.safetensors", Sha256 = "ed31a6bcc917e4da1b694281b7242f1246ffb5adba47eb81133d1bbae7a7ac3b" } },
        new() { Repo = "facebook/dinov2-giant", RepoPath = "model.safetensors", TargetSubdir = "3D/hunyuan3d-paint21", TargetName = "dino/model.safetensors",
            Role = "image encoder", Sha256 = "917d3c470db999d32a312f8542149be91c7cbac61ee8fb4b67ae3d82b79ce21f" },
        // The view upscaler upstream runs on every generated view (knob numerics.paintUpscaleViews, on by default). A pickle, read by the safe parser only.
        new() { Repo = "lllyasviel/Annotators", RepoPath = "RealESRGAN_x4plus.pth", TargetSubdir = "3D/hunyuan3d-paint21", TargetName = "RealESRGAN_x4plus.pth",
            Role = "upscaler", Sha256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1" },
    ];

    /// <summary>Hunyuan3D-Omni (<c>tencent/Hunyuan3D-Omni</c> at <c>70e803bf</c>): the DiT, the VAE and the control encoder (pickles, read by the safe parser only) with their configs, and DINOv2-large (<c>facebook/dinov2-large</c> at
    /// <c>47b73eef</c>, Apache-2.0), which the Omni repository does not contain.</summary>
    private static ModelAsset[] Hunyuan3DOmniAssets =>
    [
        new() { Repo = "tencent/Hunyuan3D-Omni", RepoPath = "model/pytorch_model.bin", TargetSubdir = "3D/hunyuan3d-omni", TargetName = "model/pytorch_model.bin",
            Role = "transformer", Sha256 = "01c95e5f2588e324ebc05268231c92b3b1d9e83e5163723100ac958226c12a24",
            Repack = new AssetRepack { MirrorPath = "hunyuan3d-omni/model/pytorch_model.safetensors", Sha256 = "1418d6af744d0f4a55a6b161c6f10f231dd9adf199c1267852b14ac09d720fcd" } },
        new() { Repo = "tencent/Hunyuan3D-Omni", RepoPath = "vae/pytorch_model.bin", TargetSubdir = "3D/hunyuan3d-omni", TargetName = "vae/pytorch_model.bin",
            Role = "vae", Sha256 = "379995ca170d8a899019125f389ba8692b2e35625ff64ddc3fdaa8c9302ac340",
            Repack = new AssetRepack { MirrorPath = "hunyuan3d-omni/vae/pytorch_model.safetensors", Sha256 = "53c96d1691201da7d72823f3f4415500a6b7f32e7a5f48235d6192245145f5f6" } },
        new() { Repo = "tencent/Hunyuan3D-Omni", RepoPath = "cond_encoder/pytorch_model.bin", TargetSubdir = "3D/hunyuan3d-omni", TargetName = "cond_encoder/pytorch_model.bin",
            Role = "control encoder", Sha256 = "f3f308e73153000ed566e985e2b1e38e9b40c12e23b7e6ecf89ce3ea1699c432",
            Repack = new AssetRepack { MirrorPath = "hunyuan3d-omni/cond_encoder/pytorch_model.safetensors", Sha256 = "a119c75aaca803e7567e8bcd06e32fe173ba5b582cd2c36ecddb001cae2bde03" } },
        new() { Repo = "facebook/dinov2-large", RepoPath = "model.safetensors", TargetSubdir = "3D/hunyuan3d-omni", TargetName = "dinov2-large/model.safetensors",
            Role = "image encoder", Sha256 = "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23" },
        new() { Repo = "tencent/Hunyuan3D-Omni", RepoPath = "config.json", TargetSubdir = "3D/hunyuan3d-omni", TargetName = "config.json",
            Role = "config", Sha256 = "efea7858ac17dd786ae41e512d877f4f3ff638bf6f64b8ad3eeb7cae62eb9eae" },
        new() { Repo = "tencent/Hunyuan3D-Omni", RepoPath = "model/config.json", TargetSubdir = "3D/hunyuan3d-omni", TargetName = "model/config.json",
            Role = "config", Sha256 = "c508943a4a85f56c285dd53c00d785569cbfae8261aff68a5547dc5e789053eb" },
        new() { Repo = "tencent/Hunyuan3D-Omni", RepoPath = "vae/config.json", TargetSubdir = "3D/hunyuan3d-omni", TargetName = "vae/config.json",
            Role = "config", Sha256 = "e895305a8a487ff4c42a69712c0c8c6fd1dac22ad29b29dcf8c8801f646e08e8" },
    ];

    /// <summary>The turbo VAE FlashVDM decodes with (<see cref="Hunyuan3DFlashVdmVaeRole"/>), shared by every build that decodes with FlashVDM.</summary>
    private static ModelAsset[] Hunyuan3DFlashVdmVaeAssets =>
    [
        new() { Repo = "tencent/Hunyuan3D-2", RepoPath = "hunyuan3d-vae-v2-0-turbo/model.fp16.safetensors", TargetSubdir = "3D/hunyuan3d-vae-turbo",
            Role = Hunyuan3DFlashVdmVaeRole, Sha256 = "66b7af697118db2de00c22f63a385c75f9049709739281971837af9e4ce31cb4" },
        new() { Repo = "tencent/Hunyuan3D-2", RepoPath = "hunyuan3d-vae-v2-0-turbo/config.yaml", TargetSubdir = "3D/hunyuan3d-vae-turbo",
            Role = "config", Sha256 = "91355c5acc412149996d19dbe46040d10fab888efd8bb910c76bad3a550f6ceb" },
    ];

    /// <summary>The <see cref="ModelAsset.Role"/> of the VAE that FlashVDM replaces the bundled one with.</summary>
    public const string Hunyuan3DFlashVdmVaeRole = "flashvdm vae";

    /// <summary>SANA-WM's release files in the upstream layout under <c>World/SanaWm</c>: the DiT (primary), the LTX-2 VAE, and
    /// the Gemma-2-2B-it text encoder with its tokenizer.</summary>
    private static IReadOnlyList<ModelAsset> SanaWmAssets =>
    [
        new() { Repo = "Efficient-Large-Model/SANA-WM_bidirectional", RepoPath = "dit/sana_wm_1600m_720p.safetensors",
            TargetSubdir = "World/SanaWm/dit", Role = "transformer",
            Sha256 = "93a20c3fc184c44299234b0ed78b5895030533ff453fca2b66f9ed391e0ac258" },
        new() { Repo = "Efficient-Large-Model/SANA-WM_bidirectional", RepoPath = "vae/diffusion_pytorch_model.safetensors",
            TargetSubdir = "World/SanaWm/vae", Role = "vae",
            Sha256 = "107cc359e3c4bce18c53d98686f4b3fe10c4207b6665d89b38b0741270514bfb" },
        new() { Repo = "Efficient-Large-Model/gemma-2-2b-it", RepoPath = "gemma-2-2b-it.safetensors",
            TargetSubdir = "World/SanaWm/text_encoder/gemma-2-2b-it", Role = "text encoder",
            Sha256 = "bf06a1e6cfe1610beb98a2975e5602e7fc108d902b3ff9dd62282d749c7a2394" },
        new() { Repo = "Efficient-Large-Model/gemma-2-2b-it", RepoPath = "tokenizer.model",
            TargetSubdir = "World/SanaWm/text_encoder/gemma-2-2b-it", Role = "tokenizer",
            Sha256 = "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2" },
    ];

    /// <summary>Official DreamLite2 layout, with each variant in its own component directory.</summary>
    private static CatalogEntry DreamLite2(string variant, string sha)
    {
        const string repo = "ByteDance/DreamLite2";
        string folder = $"DreamLite2-{variant}";
        ModelAsset Asset(string role, string path, string hash) => new()
        {
            Role = role, Repo = repo, RepoPath = $"{folder}/{path}", TargetName = path,
            TargetSubdir = $"diffusion_models/{folder}", Sha256 = hash, Revision = "416e6f2ef2136514d7bd036157ce6c31ea2767e6",
        };
        return new CatalogEntry
        {
            Id = $"dreamlite2-{variant}", DisplayName = variant == "mobile" ? "DreamLite2 Mobile" : "DreamLite2 Base",
            Architecture = "Hybrid U-DiT, flow matching", Modality = Modality.Image, Status = ModelStatus.ValidationPending,
            Licence = "CC BY-NC 4.0", HuggingFaceRepo = repo, CliDrivable = true,
            Assets =
            [
                Asset("transformer", "transformer/diffusion_pytorch_model.safetensors", sha),
                Asset("text encoder", "text_encoder/model.safetensors",
                    "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"),
                Asset("text config", "text_encoder/config.json",
                    "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"),
                Asset("tokenizer", "tokenizer/tokenizer.json",
                    "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
                Asset("vae", "vae/diffusion_pytorch_model.safetensors",
                    "701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a"),
                Asset("pipeline", "model_index.json",
                    variant == "mobile"
                    ? "2fd7e1455eb9e16b2f1cf30f7ff5c71dd93b4787f1150a5614ea2206cc293801"
                    : "129a0f2b11fdccd3bc90405d6edc28308b640c4bfd96fa23694d98b700571a87"),
                Asset("licence", "LICENSE",
                    "db2e35513dbadcdc67f5819a3bfee2777786538dd3531620cd5fbd4b6ed6e538"),
            ],
        };
    }

    /// <summary>One MOSS-Image build from Comfy-Org's export, with the side models <see cref="Recipes.Image.MossImageRecipe"/>
    /// falls back to outside an OpenMOSS folder.</summary>
    private static CatalogEntry MossImage(string id, string name, string file, string sha) => new CatalogEntry
    {
        Id = id, Modality = Modality.Image, DisplayName = name, Architecture = "single-stream DiT, flow-matching",
        Status = ModelStatus.ValidationPending, CliDrivable = true,
        Assets = new ModelAsset[]
        {
            new() { Repo = "Comfy-Org/MOSS-Image", RepoPath = $"diffusion_models/{file}", TargetSubdir = "diffusion_models",
                Role = "transformer", Sha256 = sha },
            SideModels.Qwen35_9BBf16,
            SideModels.Qwen35Tokenizer,
            SideModels.Flux2VaeSmall,
        },
    };

    /// <summary>A Wan 2.2 A14B mixture-of-experts entry: Comfy-Org's fp8_scaled high-noise transformer as the primary asset and
    /// its low-noise sibling as the <see cref="ModelAsset.LowNoiseExpertRole"/> asset. The engine pairs the two when the caller
    /// names no swap model. The generic <c>wan</c> recipe serves both ids and derives the 14B config from the weights.
    /// Licence: Apache-2.0. The native swap path has no real-weight A14B run through the catalog yet.</summary>
    /// <summary>One OneReward build: a FLUX.1 Fill transformer with Fill's side models and the object-removal LoRA. Not
    /// CLI-drivable for the same reason as <c>flux1-fill</c>: every request needs an init image and a mask.</summary>
    private static CatalogEntry OneRewardFill(string id, string name, string file, string sha) => new CatalogEntry
    {
        Id = id, Modality = Modality.Image, DisplayName = name, Architecture = "single-stream DiT, flow-matching, inpaint",
        Status = ModelStatus.ValidationPending, CliDrivable = false,
        Assets = new ModelAsset[]
        {
            new() { Repo = "Comfy-Org/OneReward", RepoPath = $"split_files/diffusion_models/{file}",
                TargetSubdir = "Stable-Diffusion/Flux", Role = "transformer", Sha256 = sha },
            SideModels.ClipL,
            SideModels.T5XxlEnconly,
            SideModels.FluxAe,
            SideModels.OneRewardObjectRemovalLora,
        },
    };

    /// <summary>One file of BFL's FLUX.3 Klein prompt upsampler, in the folder <c>--prompt-upsampler default</c> reads.</summary>
    private static ModelAsset Flux3Upsampler(string file, string role, string sha) => new()
    {
        Repo = "black-forest-labs/flux-3-image-klein-pup", Revision = "a57899549f8f6f64c6c4d88db30827d496ff76d0", RepoPath = file,
        TargetSubdir = "LLM/flux-3-image-klein-pup", Role = role, Sha256 = sha,
    };

    private static CatalogEntry WanA14B(string id, string name, string task, string highSha, string lowSha) => new CatalogEntry
    {
        Id = id, Modality = Modality.Video, DisplayName = name, Architecture = "DiT (high/low-noise experts) + Wan VAE",
        Status = ModelStatus.ValidationPending,
        CliDrivable = false,
        Assets = new ModelAsset[]
        {
            new() { Repo = "Comfy-Org/Wan-2.2", RepoPath = $"split_files/diffusion_models/wan2.2_{task}_high_noise_14B_fp8_scaled.safetensors",
                TargetSubdir = "Stable-Diffusion/Wan", Role = "transformer", Sha256 = highSha },
            new() { Repo = "Comfy-Org/Wan-2.2", RepoPath = $"split_files/diffusion_models/wan2.2_{task}_low_noise_14B_fp8_scaled.safetensors",
                TargetSubdir = "Stable-Diffusion/Wan", Role = ModelAsset.LowNoiseExpertRole, Sha256 = lowSha },
        },
    };

    /// <summary>One file of the Comfy-Org repack of ByteDance's Bernini-R (Apache-2.0). umT5-XXL and the Wan 2.1 VAE resolve as side models.</summary>
    private static ModelAsset BerniniAsset(string file, string role, string sha256) => new()
    {
        Repo = "Comfy-Org/Bernini-R", RepoPath = $"diffusion_models/{file}", TargetSubdir = "Stable-Diffusion/Wan", Role = role, Sha256 = sha256,
    };

    /// <summary>HairDeck: one character image to hair cards (with optional colours and spring-bone chains). Pinned to the Hugging Face
    /// revision 7d2e07c5b4b22fbffa2df58d20b242db035ed69c; ModelAsset cannot name a revision, so each file's sha256 (from the repository's
    /// MANIFEST.json) verifies the bytes. The primary asset is config.json, whose folder is the model directory. The Vision assets are
    /// the SAM 3 and BiRefNet-matting checkpoints the preprocessing uses, with the DINOv3 encoder of the image model.
    /// Licences: HairDeck weights Apache-2.0; SAM 3 under the SAM License (gated); DINOv3 under the DINOv3 License (Meta, custom);
    /// BiRefNet-matting MIT (Hugging Face metadata, 2026-11-08).</summary>
    private static CatalogEntry HairDeck() => new CatalogEntry
    {
        Id = "hairdeck", Modality = Modality.Mesh, DisplayName = "HairDeck (hair cards from one image)",
        Architecture = "DINOv3 ViT-L/16 conditioning, set DiT over hair cards with a card VAE, spring-bone chain DiT",
        Status = ModelStatus.ValidationPending, CliDrivable = true, HuggingFaceRepo = "hyz317/HairDeck",
        Assets = new ModelAsset[]
        {
            new() { Repo = "hyz317/HairDeck", RepoPath = "config.json", TargetSubdir = "3D/HairDeck", Role = "config",
                Sha256 = "09e0f564364c156118e9fc1ea596a83f34f05d4d0058d18b497160bfe50ab8e8" },
            new() { Repo = "hyz317/HairDeck", RepoPath = "ckpt/image_model/model.safetensors", TargetSubdir = "3D/HairDeck/ckpt/image_model",
                Role = "transformer", Sha256 = "7348fa7f1595a4560e836ae0db7fe2a14d2abfe7730db5665f9c976f942997be" },
            new() { Repo = "hyz317/HairDeck", RepoPath = "ckpt/color_model/model.safetensors", TargetSubdir = "3D/HairDeck/ckpt/color_model",
                Role = "colour model", Sha256 = "47126c70c06b32fd87e5d419109fee4ba4e23363eba090e3fee00a6ccd8264cc" },
            new() { Repo = "hyz317/HairDeck", RepoPath = "ckpt/chain_model/model.safetensors", TargetSubdir = "3D/HairDeck/ckpt/chain_model",
                Role = "chain model", Sha256 = "4d2b44ea9c9b81fb5c9973e050ffecd32b5dc13a7e47c5ca6ecf903cd83d31bf" },
            new() { Repo = "hyz317/HairDeck", RepoPath = "ckpt/card_vae/model.safetensors", TargetSubdir = "3D/HairDeck/ckpt/card_vae",
                Role = "card VAE", Sha256 = "c19a8149ca07ea0710729475543cdc21f2bc35fbac684b21adb23671cd2c6fd8" },
            new() { Repo = "hyz317/HairDeck", RepoPath = "ckpt/card_vae/stats.json", TargetSubdir = "3D/HairDeck/ckpt/card_vae",
                Role = "card VAE statistics", Sha256 = "a59083fbeff3151e9bbb24b029f0e520e59226adc0861706922893162dc6bd28" },
            new() { Repo = "hyz317/HairDeck", RepoPath = "ckpt/card_vae/latent_stats_head.json", TargetSubdir = "3D/HairDeck/ckpt/card_vae",
                Role = "latent statistics", Sha256 = "85a8470491342675c5fd2b026d060efb8c2fa1cc67a0ee2a158d5244d92f0263" },
            new() { Repo = "hyz317/HairDeck", RepoPath = "data/token_stats_head.json", TargetSubdir = "3D/HairDeck/data",
                Role = "token statistics", Sha256 = "c7a1babaac873afd989f25c0f2b8b2d178499df31a4b70653973be3aaab070e2" },
            new() { Repo = "hyz317/HairDeck", RepoPath = "data/spring/chain_stats_head.json", TargetSubdir = "3D/HairDeck/data/spring",
                Role = "chain statistics", Sha256 = "059b051ef2f3e9dd8980f95f08c3c7d067c05fcf3e705b2294beb77171f5b70b" },
            new() { Repo = "facebook/sam3", RepoPath = "sam3.pt", TargetSubdir = "Vision/sam3", Role = "segmenter (gated)",
                Sha256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e" },
            new() { Repo = "ZhengPeng7/BiRefNet-matting", RepoPath = "model.safetensors", TargetSubdir = "Vision/BiRefNet-matting",
                Role = "matting", Sha256 = "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb" },
            new() { Repo = "facebook/dinov3-vitl16-pretrain-lvd1689m", RepoPath = "model.safetensors", TargetSubdir = "Vision/Dinov3",
                Role = "encoder (gated)", Sha256 = "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179" },
        },
    };

    /// <summary>TRELLIS.2 (microsoft/TRELLIS.2-4B), image to mesh with optional texture flows (512 and 1024) and PBR decoder. The shape path uses the structure, 512 and 1024
    /// shape flows with their configs, <c>pipeline.json</c>, the sparse-structure decoder (from TRELLIS-image-large), the shape VAE decoder,
    /// the DINOv3 encoder and an optional BiRefNet matting checkpoint for images without alpha. Pinned to TRELLIS.2-4B revision
    /// af44b45f2e35a493886929c6d786e563ec68364d and TRELLIS-image-large 25e0d31ffbebe4b5a97464dd851910efc3002d96; the safetensors hashes are the
    /// repositories' LFS oids, the small config files' hashes were computed from the downloaded bytes.
    /// Licences: TRELLIS.2 and TRELLIS-image-large weights MIT; DINOv3 under the DINOv3 License (Meta, custom, gated); BiRefNet-matting MIT.
    /// Upstream preprocessing uses briaai/RMBG-2.0 (CC BY-NC 4.0, gated), which is not used here.</summary>
    private static CatalogEntry Trellis2() => new CatalogEntry
    {
        Id = "trellis2", Modality = Modality.Mesh, DisplayName = "TRELLIS.2 (image to mesh, textured with --texture)",
        Architecture = "DINOv3 conditioning, 1.3B dense structure flow, sparse shape flows (512/1024 cascade), shape VAE with dual-grid meshing",
        Status = ModelStatus.Structural, CliDrivable = true, HuggingFaceRepo = "microsoft/TRELLIS.2-4B",
        Assets = new ModelAsset[]
        {
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "pipeline.json", TargetSubdir = "3D/trellis2", Role = "config",
                Sha256 = "222c359ab1ed9bc6735a640a34f95d47f8681b9bc4aaa101bfb80274676253c6" },
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors", TargetSubdir = "3D/trellis2",
                Role = "structure flow", Sha256 = "ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6" },
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/ss_flow_img_dit_1_3B_64_bf16.json", TargetSubdir = "3D/trellis2",
                Role = "structure flow config", Sha256 = "6cdfb636854f60ffcadd8c49244169cd449f34c5ccdb55b5ff7c04678f9c399e" },
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors", TargetSubdir = "3D/trellis2",
                Role = "shape flow 512", Sha256 = "ec5e0917ef9b7e25ad51dffc7d19687a42019871f94239f2fa7f86264c55b70f" },
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json", TargetSubdir = "3D/trellis2",
                Role = "shape flow 512 config", Sha256 = "ddbd7a1d34ce9a8e7af2f6ef9ae686d9ab49f69e62dacb98d8409b511cdbd5e2" },
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors", TargetSubdir = "3D/trellis2",
                Role = "shape flow 1024", Sha256 = "07cd0596f634c5adc1890023d16023afc5eed02fb84b22bb23aff5bf0030fbbd" },
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json", TargetSubdir = "3D/trellis2",
                Role = "shape flow 1024 config", Sha256 = "7ebd6d367393f52fee9e92c2b3d727a9026a338549c6a6fa84c7ea122140ffdd" },
            new() { Repo = "microsoft/TRELLIS-image-large", RepoPath = "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", TargetSubdir = "3D/trellis2",
                Role = "structure decoder", Sha256 = "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a" },
            new() { Repo = "microsoft/TRELLIS-image-large", RepoPath = "ckpts/ss_dec_conv3d_16l8_fp16.json", TargetSubdir = "3D/trellis2",
                Role = "structure decoder config", Sha256 = "646781293f1cda74720de85d1cef50a957fb4aebd9a4bd014e454e32f2330ac5" },
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", TargetSubdir = "3D/trellis2",
                Role = "shape VAE decoder", Sha256 = "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581" },
            new() { Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/shape_dec_next_dc_f16c32_fp16.json", TargetSubdir = "3D/trellis2",
                Role = "shape VAE decoder config", Sha256 = "5f1b856dffce79466fb18f5f0eefc08f08c673b24b3c05b20359c0b6d318a209" },
            Trellis2Texture(Path.ChangeExtension(Trellis2ModelFiles.TextureFlow512File, ".json"), "flow 512 config", "3093796257a62f838d2e5578ac4580ca3b7d88d10b87d348065d3fdfcc4c2077"),
            Trellis2Texture(Trellis2ModelFiles.TextureFlow512File, "flow 512", "8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d"),
            Trellis2Texture(Path.ChangeExtension(Trellis2ModelFiles.TextureFlow1024File, ".json"), "flow 1024 config", "31f4fdad9974930e5e9324ac9dfb6ef7de6b30cea51854ba515ef827a8d353b2"),
            Trellis2Texture(Trellis2ModelFiles.TextureFlow1024File, "flow 1024", "580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686"),
            Trellis2Texture(Trellis2ModelFiles.TextureDecoderFile, "decoder", "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c"),
            new() { Repo = "facebook/dinov3-vitl16-pretrain-lvd1689m", RepoPath = "model.safetensors", TargetSubdir = "Vision/Dinov3",
                Role = "encoder (gated)", Sha256 = "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179" },
            new() { Repo = "ZhengPeng7/BiRefNet-matting", RepoPath = "model.safetensors", TargetSubdir = "Vision/BiRefNet-matting",
                Role = "matting (optional)", Sha256 = "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb" },
        },
    };

    private static ModelAsset Trellis2Texture(string file, string role, string sha256) => new()
    {
        Repo = "microsoft/TRELLIS.2-4B", RepoPath = "ckpts/" + file, TargetSubdir = "3D/trellis2",
        Role = $"texture {role} (optional, for --texture)", Sha256 = sha256,
    };

    /// <summary>Pixal3D (TencentARC/Pixal3D), image to mesh, shape-only or with the optional texture flow and decoder: TRELLIS.2's cascade with the image reaching each flow as global DINOv3 tokens plus
    /// per-voxel features read at the voxel's projected position (NAF-upsampled for the shape flows). The asset set is the shape path of the main branch:
    /// the three projection-mode flows with their configs, <c>pipeline.json</c>, the two decoders (byte-identical to TRELLIS.2's, repeated here so the
    /// entry stands alone), the 1024 texture flow with its config and the texture decoder (also byte-identical to TRELLIS.2's; about 6.5 GB, needed only
    /// for <c>--texture</c>), the DINOv3 encoder shared with TRELLIS.2 and an optional BiRefNet matting checkpoint. The hashes pin revision
    /// b0cb2e1b794cab9aa0ac38a95d794a4d9337437f (an asset carries no revision field, so a changed file fails the hash check); the safetensors hashes are the repository's LFS oids, the small files' hashes were computed from the downloaded
    /// bytes. NAF (<c>naf_release.pth</c>, valeoai/NAF release <c>model</c>, 2664431 bytes, sha256 c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f)
    /// is a GitHub release asset, fetched by its URL with the pinned hash (a repack on the weights mirror is tried first). Multi-view and MoGe are not part of this entry.
    /// Licences: Pixal3D code and weights MIT; DINOv3 under the DINOv3 License (Meta, custom, gated); BiRefNet-matting MIT; the NAF weights' licence is not stated.</summary>
    private static CatalogEntry Pixal3D() => new CatalogEntry
    {
        Id = "pixal3d", Modality = Modality.Mesh, DisplayName = "Pixal3D (image to mesh, textured with --texture)",
        Architecture = "TRELLIS.2 cascade with view-aligned projected DINOv3 features (NAF-upsampled), 1.3B projection-mode flows, shape VAE with dual-grid meshing",
        Status = ModelStatus.Structural, CliDrivable = true, HuggingFaceRepo = "TencentARC/Pixal3D",
        Assets = new ModelAsset[]
        {
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "pipeline.json", TargetSubdir = "3D/pixal3d", Role = "config",
                Sha256 = "1647217de06e32477702d14895e826fea73497d94537b809a53637f13482a237" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors", TargetSubdir = "3D/pixal3d",
                Role = "structure flow", Sha256 = "6d0147bb347eb61fa81c304cc68c7fd69d447e91870357a549b47e1d0fd77242" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/ss_flow_img_dit_1_3B_64_bf16.json", TargetSubdir = "3D/pixal3d",
                Role = "structure flow config", Sha256 = "2b3ef4c63b72a3de8adf745bd9d9d36b7960bdd7ba3740a6fa4d18fea6c475dd" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors", TargetSubdir = "3D/pixal3d",
                Role = "shape flow 512", Sha256 = "63569838c1da93f010e2fa805b202ecf802cc758830230abac202a81b70e5b45" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json", TargetSubdir = "3D/pixal3d",
                Role = "shape flow 512 config", Sha256 = "2f7b736e8535aae96e7c41e8d123c24a14ee809fc25bea76eeac72643d21b997" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors", TargetSubdir = "3D/pixal3d",
                Role = "shape flow 1024", Sha256 = "3e6d1df0e62bc5bc863320d1d63d6b996235eef4abb8b851e878c88f316369f1" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json", TargetSubdir = "3D/pixal3d",
                Role = "shape flow 1024 config", Sha256 = "f47fca56311959a643e8cfd2750229a2c53cbab0027406d8426cd564ce4fb5bc" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", TargetSubdir = "3D/pixal3d",
                Role = "structure decoder", Sha256 = "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", TargetSubdir = "3D/pixal3d",
                Role = "shape VAE decoder", Sha256 = "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors", TargetSubdir = "3D/pixal3d",
                Role = "texture flow 1024 (optional, for --texture)", Sha256 = "65df179ad02f9e92bc18335d7861fadd95f268e6249217352468dd83cb79d1d0" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json", TargetSubdir = "3D/pixal3d",
                Role = "texture flow 1024 config (optional, for --texture)", Sha256 = "f18455729d08d2ce7ef809f947ffa47f6f468b3bcf8a86473e8c326e80128ac2" },
            new() { Repo = "TencentARC/Pixal3D", RepoPath = "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors", TargetSubdir = "3D/pixal3d",
                Role = "texture decoder (optional, for --texture)", Sha256 = "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c" },
            new() { Repo = "valeoai/NAF", RepoPath = "releases/download/model/naf_release.pth", TargetSubdir = "3D/pixal3d", Role = "NAF upsampler",
                Url = "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth", Sha256 = "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f",
                Repack = new AssetRepack { MirrorPath = "pixal3d/naf_release.safetensors", Sha256 = "383095c45e08e5d8025251254f068d6cd3215722f54df5389944afb0b2c1fba2" } },
            new() { Repo = "facebook/dinov3-vitl16-pretrain-lvd1689m", RepoPath = "model.safetensors", TargetSubdir = "Vision/Dinov3",
                Role = "encoder (gated)", Sha256 = "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179" },
            new() { Repo = "ZhengPeng7/BiRefNet-matting", RepoPath = "model.safetensors", TargetSubdir = "Vision/BiRefNet-matting",
                Role = "matting (optional)", Sha256 = "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb" },
        },
    };

    /// <summary>Idol (Sperid Labs, <c>speridlabs/idol</c>), one picture of an object to up to a million 3D Gaussians: DINOv3 ViT-H+/16 and the FLUX.2 VAE encode the picture, a 370 M rectified-flow transformer denoises an
    /// 8192-token latent (50 guided steps), and an octree decoder and a Gaussian decoder place and shape the splats. The files are Comfy-Org's ungated repack <c>Comfy-Org/Idol</c> (revision
    /// e907d8dca6c465735eaf4ce9b3a3c2c6401d5705; an asset carries no revision field, so a changed file fails the hash check); the hashes are the repository's LFS oids, checked against the downloaded bytes. They keep
    /// Comfy's folders (<c>diffusion_models</c>, <c>clip_vision</c>, <c>vae</c>) under <c>3D/idol</c>. Idol's token positions (<c>pos_pe</c>, 98 KB) are in no repack and ship inside the engine. Licences: Idol weights
    /// and code Apache-2.0; DINOv3 under the DINOv3 License (Meta, custom; the original repository is gated, this file is Comfy-Org's redistribution of it); the FLUX.2 VAE Apache-2.0 (FLUX.2-klein-4B); BiRefNet-matting MIT.</summary>
    private static CatalogEntry Idol() => new CatalogEntry
    {
        Id = "idol", Modality = Modality.Mesh, DisplayName = "Idol (image to Gaussian splats)",
        Architecture = "DINOv3 ViT-H+/16 + FLUX.2 VAE conditioning, 370M rectified-flow transformer with learned RoPE, octree and Gaussian decoders",
        Status = ModelStatus.Structural, CliDrivable = true, HuggingFaceRepo = "Comfy-Org/Idol",
        Assets = new ModelAsset[]
        {
            new() { Repo = "Comfy-Org/Idol", RepoPath = "diffusion_models/idol_fp16.safetensors", TargetSubdir = "3D/idol", TargetName = "diffusion_models/idol_fp16.safetensors",
                Role = "denoiser", Sha256 = "9abf6a99fc6bdad701901b12de8fe1b256f02cae4948f7489d25d86b11b52a93" },
            new() { Repo = "Comfy-Org/Idol", RepoPath = "clip_vision/dino_v3_vit_h_bf16.safetensors", TargetSubdir = "3D/idol", TargetName = "clip_vision/dino_v3_vit_h_bf16.safetensors",
                Role = "image encoder (DINOv3 ViT-H+/16)", Sha256 = "a29ef35101a16966972a0d50732a6f3a608ff7cfffb2afa9bbe9007cb842cc53" },
            new() { Repo = "Comfy-Org/Idol", RepoPath = "vae/flux2-vae.safetensors", TargetSubdir = "3D/idol", TargetName = "vae/flux2-vae.safetensors",
                Role = "image encoder (FLUX.2 VAE)", Sha256 = "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3" },
            new() { Repo = "Comfy-Org/Idol", RepoPath = "vae/idol_decoder_fp16.safetensors", TargetSubdir = "3D/idol", TargetName = "vae/idol_decoder_fp16.safetensors",
                Role = "octree and Gaussian decoders", Sha256 = "6a146a1e6b2653f74422f7ea835eb8715c547c7de8fc4545051f15c247ae54a9" },
            new() { Repo = "ZhengPeng7/BiRefNet-matting", RepoPath = "model.safetensors", TargetSubdir = "Vision/BiRefNet-matting",
                Role = "matting (optional)", Sha256 = "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb" },
        },
    };

    /// <summary>Idol-turbo (<c>akhaliq/idol-turbo</c>, Apache-2.0): Idol's denoiser distilled into two rank-32 phase LoRAs (slow while the shifted time is 0.5 or more, fast below), so 5 guidance-free steps replace 50 guided ones.
    /// It runs the base Idol files, so the entry lists them at the same folder and with the same hashes as <c>idol</c> (a model that has them already downloads only the two LoRAs, 59 MB each) and adds the Comfy-format
    /// LoRAs, which are pre-scaled for strength 1.0, in <c>loras/</c> (revision 45cdd41f1f4d6d70496daa7d619f57ad79307a37; an asset carries no revision field, so a changed file fails the hash check). The hashes are the repository's LFS
    /// oids, equal to the sha256 of the downloaded bytes.</summary>
    private static CatalogEntry IdolTurbo() => new CatalogEntry
    {
        Id = "idol-turbo", Modality = Modality.Mesh, DisplayName = "Idol-turbo (image to Gaussian splats, 5 steps)",
        Architecture = "Idol (DINOv3 ViT-H+/16 + FLUX.2 VAE, 370M rectified-flow transformer, octree and Gaussian decoders) with slow and fast rank-32 phase LoRAs",
        Status = ModelStatus.Structural, CliDrivable = true, HuggingFaceRepo = "Comfy-Org/Idol",
        Assets =
        [
            .. Idol().Assets!,
            new ModelAsset { Repo = "akhaliq/idol-turbo", RepoPath = "loras/idol_turbo_slow_comfy.safetensors", TargetSubdir = "3D/idol", TargetName = "loras/idol_turbo_slow_comfy.safetensors",
                Role = "slow phase LoRA (high-noise steps)", Sha256 = "4b27bbbf87d002762d8d0c840fdbf8b48d740c9fac2ba34d4e607196861f843f" },
            new ModelAsset { Repo = "akhaliq/idol-turbo", RepoPath = "loras/idol_turbo_fast_comfy.safetensors", TargetSubdir = "3D/idol", TargetName = "loras/idol_turbo_fast_comfy.safetensors",
                Role = "fast phase LoRA (low-noise steps)", Sha256 = "1111341fbe27c2e80534fcac236a12c4484b334c407d993d601e9a86f9b36e8a" },
        ],
    };

    /// <summary>Budget3D-Idol (<c>BudgetAny/Budget3D-Idol</c>, Apache-2.0, code MIT): Idol's denoiser fine-tuned to run on an adaptive number of its 8192 latent tokens, so a token budget trades detail for speed. The released file is a full
    /// float32 denoiser (the backbone was fine-tuned too) with the 82 adapter tensors, not an adapter on Idol's file; it uses Idol's encoders and decoders, so the entry lists those at the same folder and hashes as <c>idol</c>
    /// (a model that has them downloads only this 1.5 GB file) and places the checkpoint in <c>diffusion_models/</c>. Revision 2dd6d83c57e7853234dbbb24c54b78edc842d074; an asset carries no revision field, so a changed file fails the hash
    /// check. The hash is the repository's LFS oid.</summary>
    private static CatalogEntry Budget3DIdol() => new CatalogEntry
    {
        Id = "budget3d-idol", Modality = Modality.Mesh, DisplayName = "Budget3D-Idol (image to Gaussian splats at a token budget)",
        Architecture = "Idol (DINOv3 ViT-H+/16 + FLUX.2 VAE, 370M rectified-flow transformer, octree and Gaussian decoders) fine-tuned for adaptive token counts: Sobol octree, scale mixers, integrated position encoding, refine stages",
        Status = ModelStatus.Structural, CliDrivable = true, HuggingFaceRepo = "BudgetAny/Budget3D-Idol",
        Assets =
        [
            new ModelAsset { Repo = "BudgetAny/Budget3D-Idol", RepoPath = "budget3d_idol.safetensors", TargetSubdir = "3D/idol", TargetName = "diffusion_models/budget3d_idol.safetensors",
                Role = "denoiser (Budget3D-Idol)", Sha256 = "8d87669ab02823d6fde862b4f1a0be6628f862ec16bbdb263a0838b5bbc4c1fe" },
            .. Idol().Assets!.Where(a => a.Role != "denoiser"),
        ],
    };

    /// <summary>Budget3D-Idol-Turbo (<c>BudgetAny/Budget3D-Idol-Turbo</c>, Apache-2.0, code MIT): Budget3D-Idol with idol-turbo's slow and fast phase experts inside the checkpoint (each block matrix as <c>.base</c> plus <c>slow_A</c>, <c>slow_B</c>,
    /// <c>fast_A</c>, <c>fast_B</c> at LoRA alpha 128 over rank 32), so 5 guidance-free steps run on a token budget. Revision ba76450efdc888310741659665ec72b8c7d0ebc0; the hash is the repository's LFS oid. Same shared files as <c>idol</c>.</summary>
    private static CatalogEntry Budget3DIdolTurbo() => new CatalogEntry
    {
        Id = "budget3d-idol-turbo", Modality = Modality.Mesh, DisplayName = "Budget3D-Idol-Turbo (image to Gaussian splats, 5 steps at a token budget)",
        Architecture = "Budget3D-Idol with slow and fast rank-32 phase experts embedded in its block matrices",
        Status = ModelStatus.Structural, CliDrivable = true, HuggingFaceRepo = "BudgetAny/Budget3D-Idol-Turbo",
        Assets =
        [
            new ModelAsset { Repo = "BudgetAny/Budget3D-Idol-Turbo", RepoPath = "budget3d_idol_turbo.safetensors", TargetSubdir = "3D/idol", TargetName = "diffusion_models/budget3d_idol_turbo.safetensors",
                Role = "denoiser (Budget3D-Idol-Turbo)", Sha256 = "4f0c31ed6979f80478ce75e5002c81353604bf8560d392fc4ea06687be193c05" },
            .. Idol().Assets!.Where(a => a.Role != "denoiser"),
        ],
    };

    /// <summary>SAM 3D Objects (facebookresearch/sam-3d-objects), image plus object mask to Gaussian splats with a pose: a mixture-of-transformers structure flow conditioned on two DINOv2 towers and a
    /// pointmap, a sparse SLAT flow, and the Gaussian decoder, with MoGe estimating the pointmap. Meta's checkpoints are gated and pickled; this entry names the ungated third-party safetensors conversion
    /// <c>apozz/sam-3d-objects-safetensors</c> (revision cbb995af47eae6c30d2f2a087f5195be2365a2e2; an asset carries no revision field, so a changed file fails
    /// the hash check). The four generator and decoder files are byte-identical to Meta's <c>.ckpt</c> contents (see docs/Research/SAM3D_OBJECTS_ARCHITECTURE.md). The safetensors hashes are the repository's LFS oids,
    /// the small files' were computed from the downloaded bytes. The SAM License binds on use and on redistribution, a repack included, so its text is fetched beside the weights; it has no non-commercial clause but
    /// ends use for trade-controlled parties and for military, nuclear, espionage and weapons end uses (read the licence, not this comment). The mesh decoder (<c>slat_decoder_mesh</c>) is not part of this entry: it is not ported.</summary>
    private static CatalogEntry Sam3dObjects() => new CatalogEntry
    {
        Id = "sam3d-objects", Modality = Modality.Mesh, DisplayName = "SAM 3D Objects (image + mask to Gaussian splats; SAM License)",
        Architecture = "MoT shortcut-flow structure generator (DINOv2-L x2 + pointmap), TRELLIS sparse SLAT flow, Gaussian decoder, MoGe pointmap",
        Status = ModelStatus.Structural, CliDrivable = true, HuggingFaceRepo = "apozz/sam-3d-objects-safetensors", LoadsFromFolder = true,
        Assets = new ModelAsset[]
        {
            new() { Repo = "apozz/sam-3d-objects-safetensors", RepoPath = "ss_generator.safetensors", TargetSubdir = "3D/sam3d-objects", Role = "structure generator (with both DINOv2 towers)",
                Sha256 = "9f0fd0a7e288eadf7e51b6ead30f70aea0cd2ac4fe4160ee1deb412916bcfa0d" },
            new() { Repo = "apozz/sam-3d-objects-safetensors", RepoPath = "ss_decoder.safetensors", TargetSubdir = "3D/sam3d-objects", Role = "structure decoder",
                Sha256 = "f192156b047dc467f82f8efa851157c32ad9d7a008f01bc92c846f5ef0a4293f" },
            new() { Repo = "apozz/sam-3d-objects-safetensors", RepoPath = "slat_generator.safetensors", TargetSubdir = "3D/sam3d-objects", Role = "SLAT generator",
                Sha256 = "ee0c1601f3259f61cb22030bad839a3fe30a95b5f78bc9451babdbd8836fd06d" },
            new() { Repo = "apozz/sam-3d-objects-safetensors", RepoPath = "slat_decoder_gs.safetensors", TargetSubdir = "3D/sam3d-objects", Role = "Gaussian decoder",
                Sha256 = "48a3dc3271f56efe9c8b1e601d0350d9ab7914fec0e635048682aa8f7c9e86be" },
            new() { Repo = "apozz/sam-3d-objects-safetensors", RepoPath = "slat_decoder_mesh.safetensors", TargetSubdir = "3D/sam3d-objects", Role = "mesh decoder (the mesh output)",
                Sha256 = "51f27a1c7a7892eff9576cf73bb888a255d4a184a76a9bfd9675f0d9ba464f5a" },
            new() { Repo = "apozz/sam-3d-objects-safetensors", RepoPath = "moge_vitl.safetensors", TargetSubdir = "3D/sam3d-objects", Role = "MoGe pointmap model",
                Sha256 = "dbdf89d1f7651b9213a507923b4f100fed87489bb7425fda7f7d430bcb31d8a9" },
            new() { Repo = "apozz/sam-3d-objects-safetensors", RepoPath = "moge_vitl_config.json", TargetSubdir = "3D/sam3d-objects", Role = "MoGe config",
                Sha256 = "2cbf99f5e52882af6963f6c99064f9504d5ed923af73ed2ff7f9bf8675d85201" },
            new() { Repo = "apozz/sam-3d-objects-safetensors", RepoPath = "SAM3D_LICENSE", TargetSubdir = "3D/sam3d-objects", Role = "licence (SAM License, binds on use)",
                Sha256 = "b3a5a0e2d973ab80e6610ccf1cffc40756050d0ace3cd4fec879b3ec290b2e9b" },
        },
    };

    /// <summary>The base LongCat-Video DiT's files (the six shards, their index and config), shared by the base and the distilled rows. The shard
    /// sha256 are the HF tree's LFS oids at 03b55529.</summary>
    private static ModelAsset[] LongCatVideoDitAssets() =>
    [
        new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "dit/diffusion_pytorch_model-00001-of-00006.safetensors",
            TargetSubdir = "LongCat/LongCat-Video/dit", Role = "transformer", Sha256 = "4a64ebfe319eaea7144a3e38acaf79e031736c254b53cd3d59643d5673444b7c" },
        new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "dit/diffusion_pytorch_model-00002-of-00006.safetensors",
            TargetSubdir = "LongCat/LongCat-Video/dit", Role = "transformer", Sha256 = "711a92e5bb38be84508869d62f451e8a1cb14cd903faf34b8291b1b3e299bab7" },
        new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "dit/diffusion_pytorch_model-00003-of-00006.safetensors",
            TargetSubdir = "LongCat/LongCat-Video/dit", Role = "transformer", Sha256 = "977b90558908fa725ff66995ac72993e4092e9c040092893766acd60ad8e086f" },
        new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "dit/diffusion_pytorch_model-00004-of-00006.safetensors",
            TargetSubdir = "LongCat/LongCat-Video/dit", Role = "transformer", Sha256 = "902f38deacdb75d97639968c98a2b520d97d268cfde9698c55810ed26e9170e2" },
        new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "dit/diffusion_pytorch_model-00005-of-00006.safetensors",
            TargetSubdir = "LongCat/LongCat-Video/dit", Role = "transformer", Sha256 = "f3e7ef21120757e658d501fa70fa8db2af3ff95945de72c4904fbe5ccbe0050b" },
        new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "dit/diffusion_pytorch_model-00006-of-00006.safetensors",
            TargetSubdir = "LongCat/LongCat-Video/dit", Role = "transformer", Sha256 = "dac297b544a030ce961648994ea791f58bab0e3d722092ac8c11a1475b2f4989" },
        new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "dit/diffusion_pytorch_model.safetensors.index.json",
            TargetSubdir = "LongCat/LongCat-Video/dit", Role = "config" },
        new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "dit/config.json",
            TargetSubdir = "LongCat/LongCat-Video/dit", Role = "config" },
    ];

    /// <summary>One sharded PixVid release: its shards (sha256 from the hub's LFS ids), their index, and the config the recipe reads.</summary>
    private static ModelAsset[] PixVidAssets(string name, string indexSha256, string configSha256, string[] shardSha256)
    {
        return
        [
            .. shardSha256.Select((sha, i) => File($"model-{i + 1:D5}-of-{shardSha256.Length:D5}.safetensors", "transformer", sha)),
            File("model.safetensors.index.json", "config", indexSha256),
            File("config.json", "config", configSha256),
        ];

        ModelAsset File(string file, string role, string sha256) => new()
        {
            Repo = "Roblox/PixVid", RepoPath = $"{name}/{file}", TargetSubdir = $"PixVid/{name}", TargetName = file, Role = role, Sha256 = sha256,
        };
    }

    /// <summary>The 1.5 distillation LoRA, shared by the 1.5 rows: the recipe reads it from <c>lora/</c> beside the checkpoint's own folder and
    /// refuses to run without it.</summary>
    private static ModelAsset LongCatAvatar15DmdLora() => new()
    {
        Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "lora/dmd_lora.safetensors",
        TargetSubdir = "LongCat/avatar-1.5/lora", TargetName = "dmd_lora.safetensors", Role = "lora",
        Sha256 = "d969115a7f3fbc212a277ed4399f77a1a065d170148c6d4bc272e980cd3e907a",
    };

    /// <summary>The DMD (loraA) and OPSD (loraB) adapters of the 1.6 card, shared by the 1.6 rows and laid out as the release does, beside the
    /// checkpoint's own folder.</summary>
    private static ModelAsset[] LongCatAvatar16Loras() =>
    [
        new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "loraA/lora.safetensors",
            TargetSubdir = "LongCat/avatar-1.6/loraA", TargetName = "lora.safetensors", Role = "lora",
            Sha256 = "6e0d1ce0d8b3fdfd63fbdae4c25e1bbbb286b1cb198a2ec07d4c945e883c188c" },
        new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "loraB/lora.safetensors",
            TargetSubdir = "LongCat/avatar-1.6/loraB", TargetName = "lora.safetensors", Role = "lora",
            Sha256 = "5efc11d8eaa298cfa60fa20ce8f57e894df07deff61c922166aed8f4503e660b" },
    ];

    private static List<CatalogEntry> Build()
    {
        const Modality img = Modality.Image;
        const Modality txt = Modality.Text;
        const Modality tts = Modality.Speech;
        const Modality mus = Modality.Music;
        const Modality stt = Modality.Transcribe;
        const Modality vis = Modality.Vision;
        const Modality vid = Modality.Video;
        const Modality d3 = Modality.Mesh;
        const Modality act = Modality.World;
        const Modality vc = Modality.VoiceConvert;
        const Modality fx = Modality.Fx;
        const Modality emb = Modality.Embedding;
        const ModelStatus ok = ModelStatus.Verified;
        const ModelStatus vp = ModelStatus.ValidationPending;
        const ModelStatus st = ModelStatus.Structural;

        return
        [
            // Text / LLM
            E("qwen2", txt, "Qwen2.5 (0.5B → 7B)", "Qwen2 dense transformer", ok, cli: true),
            new CatalogEntry
            {
                // `hartsy text -m qwen3` verified end-to-end 2026-07-22 (CLI catalog pass): coherent output on
                // both the 3060 (--low-vram-quant) and 4090, and --thinking/--no-thinking confirmed to produce
                // genuinely different output against this real checkpoint (see MODEL_STATUS_LLM.md).
                Id = "qwen3", Modality = txt, DisplayName = "Qwen3 (0.6B → 7B)", Architecture = "Qwen3 dense transformer",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Qwen/Qwen3-4B-GGUF", RepoPath = "Qwen3-4B-Q4_K_M.gguf",
                        TargetSubdir = "LLM/qwen3", Role = "transformer",
                        Sha256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5" },
                },
            },
            // NVIDIA Nemotron Dory 1.0 4B: looped (latent-recurrent) normalized-GPT decoder, 8/20/8 input/recurrent/output blocks
            // (each block counted in attention+MLP pairs; 72 single-sublayer physical layers), hybrid sliding-window/full attention,
            // the recurrent block dialled at runtime to 1-4 passes (`--loops` / `loops`). ValidationPending: the pinned Q5_K_M has not
            // been run on real weights yet (see MODEL_STATUS_LLM.md).
            new CatalogEntry
            {
                Id = "dory", Modality = txt, DisplayName = "Nemotron Dory 1.0 (4B looped)",
                Architecture = "looped nGPT transformer: shared recurrent block run 1-4 times per request, hybrid SWA/full attention, per-loop or last-loop KV cache",
                Status = vp, CliDrivable = true, HuggingFaceRepo = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B",
                Assets = new ModelAsset[]
                {
                    new() { Repo = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF", RepoPath = "NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf",
                        TargetSubdir = "LLM/dory", Role = "transformer",
                        Sha256 = "96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0" },
                },
            },
            // Kolibri-1 (Aleph-Alpha, 78B sparse MoE). ValidationPending: the pinned Q4_K_M has not been run (see MODEL_STATUS_LLM.md).
            new CatalogEntry
            {
                Id = "kolibri1", Modality = txt, DisplayName = "Kolibri-1 (78B MoE)", Architecture = "Kolibri-1 sparse MoE transformer",
                Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Hob-forge/Kolibri-1-GGUF", RepoPath = "Kolibri-1-Q4_K_M.gguf",
                        TargetSubdir = "LLM/kolibri1", Role = "transformer",
                        Sha256 = "c2ac1301424441ef210b6de50ce25e8ccf69f86494df53d6ba52ed558456062e" },
                },
            },
            // `hartsy text -m llama3/mistral` verified end-to-end 2026-07-22 (CLI catalog pass): both coherent
            // and correct on the 3060 (--low-vram-quant).
            new CatalogEntry
            {
                Id = "llama3", Modality = txt, DisplayName = "Llama-3.x", Architecture = "Llama dense transformer",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "hugging-quants/Llama-3.2-1B-Instruct-Q4_K_M-GGUF", RepoPath = "llama-3.2-1b-instruct-q4_k_m.gguf",
                        TargetSubdir = "LLM/llama3", Role = "transformer",
                        Sha256 = "1d0e9419ec4e12aef73ccf4ffd122703e94c48344a96bc7c5f0f2772c2152ce3" },
                },
            },
            new CatalogEntry
            {
                Id = "mistral", Modality = txt, DisplayName = "Mistral (dense)", Architecture = "Mistral dense transformer",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "bartowski/Mistral-7B-Instruct-v0.3-GGUF", RepoPath = "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
                        TargetSubdir = "LLM/mistral", Role = "transformer",
                        Sha256 = "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6" },
                },
            },
            E("gguf", txt, "Quantized GGUF (Q4/Q8)", "config-driven, any GGUF LLM", ok, cli: true),
            new CatalogEntry
            {
                // LiquidAI LFM3-1.7B: gated short-conv + full/sliding attention hybrid, sandwich norms (Lfm3Model, Hugging Face directory).
                // LFM Open License v1.0: commercial use only below USD 10M annual revenue (licensee plus affiliates). CPU logits and a
                // 12-token greedy decode match transformers F32 on the real weights; no CUDA or Vulkan run yet. Pass the downloaded
                // directory as the model path; the Text path reads it as a Hugging Face checkpoint.
                Id = "lfm3", Modality = txt, DisplayName = "LFM3 (1.7B, conv + attention hybrid)",
                Architecture = "gated short conv + full/sliding GQA attention, sandwich norm", Status = vp, CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "LiquidAI/LFM3-1.7B", RepoPath = "model.safetensors", TargetSubdir = "LLM/lfm3", Role = "transformer",
                        Sha256 = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330" },
                    new() { Repo = "LiquidAI/LFM3-1.7B", RepoPath = "config.json", TargetSubdir = "LLM/lfm3", Role = "config",
                        Sha256 = "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d" },
                    new() { Repo = "LiquidAI/LFM3-1.7B", RepoPath = "tokenizer.json", TargetSubdir = "LLM/lfm3", Role = "tokenizer",
                        Sha256 = "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701" },
                    new() { Repo = "LiquidAI/LFM3-1.7B", RepoPath = "chat_template.jinja", TargetSubdir = "LLM/lfm3", Role = "chat template",
                        Sha256 = "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818" },
                },
            },
            new CatalogEntry
            {
                // Nanbeige4.3-33B (Apache-2.0): a plain Llama architecture (52 layers, hidden 7168, GQA 56/8, rope theta 1.2e8, vocab 166912), so the
                // existing GGUF transformer path runs it. The header of bartowski's GGUF matches config.json, and its SentencePiece tokenizer and chat
                // template reproduce the ids of the checkpoint's own tokenizer through transformers. No full-model run: the weights do not fit the dev box
                // (the CPU backend widens GGUF weights to F32), and no GPU run yet.
                Id = "nanbeige43", Modality = txt, DisplayName = "Nanbeige4.3 (33B, dense Llama)",
                Architecture = "Llama dense transformer, GQA 56/8, rope theta 1.2e8", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "bartowski/Nanbeige_Nanbeige4.3-33B-GGUF", RepoPath = "Nanbeige_Nanbeige4.3-33B-Q4_K_M.gguf",
                        TargetSubdir = "LLM/nanbeige43", Role = "transformer",
                        Sha256 = "2cef79855ca47ee6571e166db32a07089e34f3cf78e0397b262d124ddb814c37" },
                },
            },

            new CatalogEntry
            {
                // Nanbeige4.3-3B (Apache-2.0): a Llama layer stack (22 layers, GQA 48/8, hidden 3072, rope theta 1.2e8) that runs twice per token over the same weights
                // (num_loops 2, norm after each loop), so it holds 44 KV slots per token. The loop count is read from the GGUF's nanbeige.num_loops; a file converted without
                // that key would load as a plain 22-layer Llama and answer wrongly. Decode is eager only (no graph, speculative or batched decode for a looped stack).
                // Q8_0 here: against the checkpoint's own class it matches the forced continuations on every prompt of the saved set (36 of 36 CPU), and llama.cpp reads the same file to the
                // same answers. Q4_K_M is the named variant nanbeige43-3b-q4km; the repo also has Q6_K and BF16.
                Id = "nanbeige43-3b", Modality = txt, DisplayName = "Nanbeige4.3 (3B, looped Llama stack)",
                Architecture = "Llama layers x2 loops, GQA 48/8, rope theta 1.2e8", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Nanbeige/Nanbeige4.3-3B-GGUF", RepoPath = "Nanbeige4.3-3B-Q8_0.gguf", Revision = Nanbeige3bGgufRevision,
                        TargetSubdir = "LLM/nanbeige43-3b", Role = "transformer",
                        Sha256 = "ce7e36fe9782fbe45d960d3dcca0fce46026b7cffdc7c209ddb8b10b75aad097" },
                },
            },

            new CatalogEntry
            {
                // The smaller file of the same model (2.8 GB against 4.4 GB). 4-bit weights cost quality: on the saved forced continuations the engine and llama.cpp (on the same weights in F32)
                // both agree with the checkpoint's top token on 29 of 36 steps, against 36 of 36 for Q8_0.
                Id = "nanbeige43-3b-q4km", Modality = txt, DisplayName = "Nanbeige4.3 (3B, looped Llama stack, Q4_K_M)",
                Architecture = "Llama layers x2 loops, GQA 48/8, rope theta 1.2e8", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Nanbeige/Nanbeige4.3-3B-GGUF", RepoPath = "Nanbeige4.3-3B-Q4_K_M.gguf", Revision = Nanbeige3bGgufRevision,
                        TargetSubdir = "LLM/nanbeige43-3b-q4km", Role = "transformer",
                        Sha256 = "13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8" },
                },
            },

            new CatalogEntry
            {
                // The same model as a Hugging Face directory (BF16 safetensors, two shards): pass the directory as the model path. Its tokenizer.json is a byte-fallback BPE with a
                // Metaspace pre-tokenizer; the chat template comes from tokenizer_config.json. The modeling_nanbeige.py in the repo is never run.
                Id = "nanbeige43-3b-safetensors", Modality = txt, DisplayName = "Nanbeige4.3 (3B, looped Llama stack, safetensors)",
                Architecture = "Llama layers x2 loops, GQA 48/8, rope theta 1.2e8", Status = vp, CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Nanbeige/Nanbeige4.3-3B", RepoPath = "model-00001-of-00002.safetensors", Revision = Nanbeige3bRevision, TargetSubdir = "LLM/nanbeige43-3b-hf", Role = "transformer",
                        Sha256 = "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f" },
                    new() { Repo = "Nanbeige/Nanbeige4.3-3B", RepoPath = "model-00002-of-00002.safetensors", Revision = Nanbeige3bRevision, TargetSubdir = "LLM/nanbeige43-3b-hf", Role = "transformer",
                        Sha256 = "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405" },
                    new() { Repo = "Nanbeige/Nanbeige4.3-3B", RepoPath = "model.safetensors.index.json", Revision = Nanbeige3bRevision, TargetSubdir = "LLM/nanbeige43-3b-hf", Role = "transformer",
                        Sha256 = "736e328f9f487891967582308f0f3fa79e9115447dbead79e0d9342ee630486c" },
                    new() { Repo = "Nanbeige/Nanbeige4.3-3B", RepoPath = "config.json", Revision = Nanbeige3bRevision, TargetSubdir = "LLM/nanbeige43-3b-hf", Role = "transformer",
                        Sha256 = "350d5eb349adc6b8c55d9cea729680357742bca0f272436e69d13fa6d7c5393d" },
                    new() { Repo = "Nanbeige/Nanbeige4.3-3B", RepoPath = "tokenizer.json", Revision = Nanbeige3bRevision, TargetSubdir = "LLM/nanbeige43-3b-hf", Role = "transformer",
                        Sha256 = "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f" },
                    new() { Repo = "Nanbeige/Nanbeige4.3-3B", RepoPath = "tokenizer_config.json", Revision = Nanbeige3bRevision, TargetSubdir = "LLM/nanbeige43-3b-hf", Role = "transformer",
                        Sha256 = "91f4aec9f1fafb9924659bc3d843130bd3b092418327f31a998156aa07aa44b7" },
                },
            },

            new CatalogEntry
            {
                // XHToken Spark-X2.6-4B (Apache-2.0): dense GELU-gated decoder, fused QKV, head-wise sigmoid output gate, sliding (512) and
                // full attention with a partial RoPE (SparkModel, Hugging Face directory). CPU logits and a 12-token greedy decode match an F32
                // PyTorch script written from modeling_spark.py, including with a lowered sliding window; no CUDA or Vulkan run yet. Pass the
                // downloaded directory as the model path; the Text path reads it as a Hugging Face checkpoint.
                Id = "spark-x2.6", Modality = txt, DisplayName = "Spark-X2.6 (4B, gated attention)",
                Architecture = "dense GELU decoder, head-wise gated GQA, sliding/full attention", Status = vp, CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "model-00001-of-00005.safetensors", TargetSubdir = "LLM/spark", Role = "transformer",
                        Sha256 = "9ba8a59a47ce4197d5c749c76c04272e0b4b880747b31b9167a82d8757e90665" },
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "model-00002-of-00005.safetensors", TargetSubdir = "LLM/spark", Role = "transformer",
                        Sha256 = "f0cad973670dda858a177d62a1845f9ec3c3e2a7a1cdbd34f98ab6789fbd452d" },
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "model-00003-of-00005.safetensors", TargetSubdir = "LLM/spark", Role = "transformer",
                        Sha256 = "479c8aecd24d1d4c6c2243541b36acc6a84df4c0706a7ccaacda748eac46b8e8" },
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "model-00004-of-00005.safetensors", TargetSubdir = "LLM/spark", Role = "transformer",
                        Sha256 = "766cd843c58676b0be533b465368a76f574f36bea074f4d16f7e37d910423d08" },
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "model-00005-of-00005.safetensors", TargetSubdir = "LLM/spark", Role = "transformer",
                        Sha256 = "e2cb22cc6aa1dccdc30042170841058a1a8cffb7e9eb57356c86ae14fc4ca0e3" },
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "model.safetensors.index.json", TargetSubdir = "LLM/spark", Role = "config",
                        Sha256 = "77a11d49b279b5e44fcb1f2453f71a8023237f93992fe5275d842e149d896edd" },
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "config.json", TargetSubdir = "LLM/spark", Role = "config",
                        Sha256 = "767161ece8ed2891e44345afdf98d29c1cacb964116cb6db7d20dc1c757490ad" },
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "tokenizer.json", TargetSubdir = "LLM/spark", Role = "tokenizer",
                        Sha256 = "710cce15cf3565674c499f9413997c6e8101f2bdd96245cff8f0311fb501248c" },
                    new() { Repo = "XHToken/Spark-X2.6-4B", RepoPath = "chat_template.jinja", TargetSubdir = "LLM/spark", Role = "chat template",
                        Sha256 = "480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929" },
                },
            },

            new CatalogEntry
            {
                // Recursive Flint (Apache-2.0): 39.8B-total / 2.5B-active MoE for coding agents. 49 layers (2 dense, 47 MoE: 256 routed experts with
                // sigmoid routing and normalized top-6, plus an ungated shared expert), per-head QK RMSNorm, learned attention sinks, sliding-window (513)
                // RoPE layers and full-attention layers without positional encoding. The official int4 GGUF (Q4_1, 26 GB) loads through the `flint`
                // architecture. A tiny random Flint matches transformers through the real GGUF path, and the official GGUF's header, tokenizer and chat
                // template match the checkpoint's. No full-model run: it does not fit the dev box (the CPU backend widens GGUF weights to F32), and no GPU run yet.
                // CliDrivable stays off until the full model has generated once.
                Id = "flint", Modality = txt, DisplayName = "Flint (40B-A2.5B, coding MoE)",
                Architecture = "MoE 256 experts top-6 + shared expert, sinks, sliding/NoPE attention", Status = vp, CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "RecursiveSI/flint-int4-gguf", RepoPath = "flint-int4-q4_1.gguf", TargetSubdir = "LLM/flint", Role = "transformer",
                        Sha256 = "43c07baccdba42eb7528a9630ee15699b1942c297291dc1b39a061f508ee1a4b" },
                },
            },
            new CatalogEntry
            {
                // FLUX.3 Klein's prompt upsampler: BFL's Qwen3.5-9B vision-language fine-tune, BF16, 18.8 GB, ungated, Apache-2.0. Not a chat
                // model: `hartsy image --prompt-upsampler default` reads the folder these files land in. q4_k and q6_k have run on an RTX 3060.
                Id = "flux3-klein-upsampler", Modality = txt, DisplayName = "FLUX.3 Klein prompt upsampler",
                Architecture = "Qwen3.5 Gated-DeltaNet hybrid + vision tower", Status = vp, CliDrivable = false,
                HuggingFaceRepo = "black-forest-labs/flux-3-image-klein-pup",
                Assets =
                [
                    Flux3Upsampler("model.safetensors", "transformer", "f5062a1fba3e63afe5c88349a311903fec06c959b362f1247127e63d5c860ed4"),
                    Flux3Upsampler("config.json", "config", "7d7fc026d8bcb9f1fc505af1004779330fe59bb3256fe0271ec2568e8dc89db1"),
                    Flux3Upsampler("generation_config.json", "config", "e92258e3c39afbaa73fd53a98640c56f6d42fb091e1664697bd5396a1dcbb761"),
                    Flux3Upsampler("preprocessor_config.json", "config", "3a159dfec9978a186a72ba085e0ad6a050f3968d8b364218d7bd13f5c89381f2"),
                    Flux3Upsampler("processor_config.json", "config", "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1"),
                    Flux3Upsampler("system_prompts.json", "system prompts", "b5da3ed8bc04ab59dbdb747930f7dbff847e868903fed8028f85ee1a4ac82fb4"),
                    Flux3Upsampler("tokenizer.json", "tokenizer", "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"),
                    Flux3Upsampler("tokenizer_config.json", "tokenizer", "7488550a894dcf741616126e322ea31d66cf9457b59ec5825f4c7efdced421f8"),
                    Flux3Upsampler("chat_template.jinja", "chat template", "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"),
                ],
            },
            // Qwen3.5/3.6 Gated-DeltaNet hybrid (SSM path, Qwen35Model). `qwen35` = dense 0.8B, verified 2026-07-27
            // for BOTH text and vision (its mmproj sidecar downloads alongside → `hartsy text -m qwen35 -i img.png`
            // captions/OCRs correctly). See MODEL_STATUS_LLM.md + docs/Design/TRENDING_MODELS_PHASED_PLAN.md.
            new CatalogEntry
            {
                Id = "qwen35", Modality = txt, DisplayName = "Qwen3.5-VL (0.8B, dense hybrid)",
                Architecture = "Gated-DeltaNet + full-attn hybrid (+Qwen3-VL vision)", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "unsloth/Qwen3.5-0.8B-GGUF", RepoPath = "Qwen3.5-0.8B-Q4_K_M.gguf",
                        TargetSubdir = "LLM/qwen35", Role = "transformer",
                        Sha256 = "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517" },
                    new() { Repo = "unsloth/Qwen3.5-0.8B-GGUF", RepoPath = "mmproj-F16.gguf",
                        TargetSubdir = "LLM/qwen35", Role = "mmproj" },
                },
            },
            // `qwen35moe` = the 35B-A3B MoE tier (256 experts, top-8 softmax + shared expert; same hybrid attention).
            // Implemented 2026-07-27; code + dense/VL regressions pass, but the smallest quant (~10.7GB IQ2_XXS) OOMs
            // the dev box — Status ValidationPending until a real-weight run on a larger GPU (see the GPU harness).
            new CatalogEntry
            {
                Id = "qwen35moe", Modality = txt, DisplayName = "Qwen3.5-VL-MoE (35B-A3B)",
                Architecture = "hybrid attn + 256-expert MoE FFN + shared expert (+vision)", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "unsloth/Qwen3.5-35B-A3B-GGUF", RepoPath = "Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
                        TargetSubdir = "LLM/qwen35moe", Role = "transformer" },
                    new() { Repo = "unsloth/Qwen3.5-35B-A3B-GGUF", RepoPath = "mmproj-F16.gguf",
                        TargetSubdir = "LLM/qwen35moe", Role = "mmproj" },
                },
            },
            // `qwen4exp` = Qwen4-35B-A3B (ggml-org Q4_K_M, three shards, plus the Q8_0 mmproj). Apache-2.0 (the repository's card; the sha256 pins
            // are the Hugging Face LFS ids). It runs through the CLI and the API (text, image chat, tools). ValidationPending until every gate of
            // docs/Checklists/QWEN4_POD_RUNBOOK.md holds: llama.cpp comparisons exist (one pre-series, two prompts on the series head) and the Hugging Face
            // comparison has not run. Status in MODEL_STATUS_LLM.md.
            new CatalogEntry
            {
                Id = "qwen4exp", Modality = txt, DisplayName = "Qwen4-35B-A3B (Q4_K_M)",
                Architecture = "hybrid GDN/attn + 256-expert MoE + shared expert + 4-stream gated residual + PLE (+vision)", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "ggml-org/Qwen4-35B-A3B-GGUF", RepoPath = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                        TargetSubdir = "LLM/qwen4exp", Role = "transformer", Sha256 = "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c" },
                    new() { Repo = "ggml-org/Qwen4-35B-A3B-GGUF", RepoPath = "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
                        TargetSubdir = "LLM/qwen4exp", Role = "transformer", Sha256 = "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634" },
                    new() { Repo = "ggml-org/Qwen4-35B-A3B-GGUF", RepoPath = "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
                        TargetSubdir = "LLM/qwen4exp", Role = "transformer", Sha256 = "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7" },
                    new() { Repo = "ggml-org/Qwen4-35B-A3B-GGUF", RepoPath = "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                        TargetSubdir = "LLM/qwen4exp", Role = "mmproj", Sha256 = "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491" },
                },
            },
            // Cloudflare Clef GGUF (Q2_K): 64-layer Qwen3.5 hybrid VLM for chat. The typed-decision release is "clef-flash".
            // Pending until the real-weight run is green.
            new CatalogEntry
            {
                Id = "clef", Modality = txt, DisplayName = "Cloudflare Clef",
                Architecture = "Qwen3.5 Gated-DeltaNet + full-attn hybrid (+Qwen3-VL vision)",
                Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "bartowski/Cloudflare_clef-GGUF", RepoPath = "Cloudflare_clef-Q2_K.gguf",
                        TargetSubdir = "LLM/clef", Role = "transformer",
                        Sha256 = "be3985c88b2fee90f1aabdaa7e5546f94a30d8b37b2f626121a725c5404b523b" },
                    new() { Repo = "bartowski/Cloudflare_clef-GGUF", RepoPath = "mmproj-Cloudflare_clef-f16.gguf",
                        TargetSubdir = "LLM/clef", Role = "mmproj",
                        Sha256 = "f0e2930e301586f0932262c7d232c74e385d7b4281170111c36a686e16e59ba8" },
                },
            },

            // SenseNova-Loop-9B (SenseTime, Apache-2.0: "Licensed under the Apache License, Version 2.0"; no territory or commercial limit found).
            // Qwen3.5 trunk with layers 4-27 run twice (own cache per visit), two-stream mHC and YaRN. The official GGUF (OpenSenseNova/llama.cpp
            // layout, sensenova_loop) at sensenova/SenseNova-Loop-9B-GGUF @ b489b15c; the official AWQ build has no reader and is not offered.
            // Pending until the real-weight run is green.
            new CatalogEntry
            {
                Id = "sensenova-loop-9b", Modality = txt, DisplayName = "SenseNova-Loop-9B (looped Qwen3.5 + mHC, text and image)",
                Architecture = "Qwen3.5 Gated-DeltaNet + full-attn hybrid, layers 4-27 looped x2, two-stream mHC, YaRN (+Qwen3-VL vision)",
                Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "sensenova/SenseNova-Loop-9B-GGUF", RepoPath = "SenseNova-Loop-9B-Q4_K_M.gguf",
                        TargetSubdir = "LLM/sensenova-loop-9b", Role = "transformer",
                        Sha256 = "5528b06c41a92d0a2413e827ab08531be56b10f881606c6659361b5da507eeed" },
                    new() { Repo = "sensenova/SenseNova-Loop-9B-GGUF", RepoPath = "mmproj-SenseNova-Loop-9B-F16.gguf",
                        TargetSubdir = "LLM/sensenova-loop-9b", Role = "mmproj",
                        Sha256 = "1bb6afd085020f555b3dca73b6d2139f3a7b28455228b0f07285d0f0ebc61481" },
                },
            },

            // Text / LLM — dense families. `hartsy text -m <id>` verified end-to-end 2026-07-22 (CLI catalog
            // pass) on the 3060 (--low-vram-quant) unless noted; see MODEL_STATUS_LLM.md for the exact
            // prompt/output per model and PARITY_VERIFICATION.md for the full session record.
            new CatalogEntry
            {
                Id = "gemma", Modality = txt, DisplayName = "Gemma 2 / Gemma 3 (text)",
                Architecture = "GeGLU, √d embed scale, sandwich norm, dual-RoPE, attn/final logit soft-cap",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "ggml-org/gemma-3-4b-it-GGUF", RepoPath = "gemma-3-4b-it-Q4_K_M.gguf",
                        TargetSubdir = "LLM/gemma", Role = "transformer",
                        Sha256 = "882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863" },
                },
            },
            new CatalogEntry
            {
                Id = "phi", Modality = txt, DisplayName = "Phi-3 / Phi-3.5-mini / Phi-4-mini",
                Architecture = "fused QKV split, LongRoPE, partial rotary, gpt-4o tokenizer",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "microsoft/Phi-3-mini-4k-instruct-gguf", RepoPath = "Phi-3-mini-4k-instruct-q4.gguf",
                        TargetSubdir = "LLM/phi", Role = "transformer",
                        Sha256 = "8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef" },
                },
            },
            new CatalogEntry
            {
                // Factual prompt ("capital of Italy" -> "Rome") correct and coherent; a separate arithmetic
                // prompt got a rambling wrong answer — a real 1.6B-model capability limit (confirmed the
                // template/generation pipeline itself is correct via the factual prompt), not an engine bug.
                Id = "stablelm2", Modality = txt, DisplayName = "StableLM-2 (1.6B)", Architecture = "partial rotary + QKV bias",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // The base (non-chat) repo has no usable chat template for this CLI's single-turn prompting —
                    // use the chat-tuned repack.
                    new() { Repo = "brittlewis12/stablelm-2-1_6b-chat-GGUF", RepoPath = "stablelm-2-1_6b-chat.Q4_K_M.gguf",
                        TargetSubdir = "LLM/stablelm2", Role = "transformer",
                        Sha256 = "a465c9a5a8e0afdef7f29e6dd0066dce7d8aeea484c3a9e11cf21478df4f435d" },
                },
            },
            new CatalogEntry
            {
                Id = "granite3", Modality = txt, DisplayName = "Granite-3",
                Architecture = "embedding/attention/residual/logit scalar multipliers", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "bartowski/granite-3.0-2b-instruct-GGUF", RepoPath = "granite-3.0-2b-instruct-Q4_K_M.gguf",
                        TargetSubdir = "LLM/granite3", Role = "transformer",
                        Sha256 = "06e5f1fdb176a2d79a2f33febfbbd521935fc0c00573326e91439b7d21e89df0" },
                },
            },
            // NOTE: antares-1b (fine-tune of IBM Granite-4.0-1B) was trialed here and REVERTED. Its GGUF reports
            // general.architecture="granite" with purely dense tensors (attn_q/k/v/output + ffn_gate/up/down, no
            // ssm_*/expert tensors), so it loads through the granite path — but generation is GARBAGE on both the
            // quant-resident and full-precision paths. Granite-4.0 diverges from the Granite-3-validated path in
            // something subtler (most likely tokenizer.ggml.pre pre-tokenizer and/or rope config). Needs real parity
            // work before it can be catalogued. See docs/Design/TRENDING_MODELS_PHASED_PLAN.md (Phase 0).
            // command-r: a real, ungated Q3_K_S source was confirmed and downloads/parses fine, but generation
            // genuinely OOM'd on this box — kernel-killed at ~48.7GB resident RAM (confirmed via dmesg), above
            // even the loader's own 2.5x-file-size headroom estimate (~40GB) for this 15.9GB file; real peak was
            // closer to 3.1x. This is a 35B dense model — Status stays Structural (never actually completed a
            // generation) pending a host with >64GB RAM. Assets included since the source is real and correct.
            new CatalogEntry
            {
                Id = "command-r", Modality = txt, DisplayName = "Cohere Command-R",
                Architecture = "LayerNorm, parallel residual, interleaved RoPE, NoPE global layers, logit-scale",
                Status = st, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "bartowski/c4ai-command-r-v01-GGUF", RepoPath = "c4ai-command-r-v01-Q3_K_S.gguf",
                        TargetSubdir = "LLM/command-r", Role = "transformer",
                        Sha256 = "3d039ff1205bec9294d70d4e3cfedac50c0cad5738e5429a1772a40573c21917" },
                },
            },
            new CatalogEntry
            {
                Id = "olmoe", Modality = txt, DisplayName = "OLMoE (1B-7B-0924)", Architecture = "MoE, whole-vector Q/K norm",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "allenai/OLMoE-1B-7B-0924-Instruct-GGUF", RepoPath = "olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
                        TargetSubdir = "LLM/olmoe", Role = "transformer",
                        Sha256 = "8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f" },
                },
            },
            new CatalogEntry
            {
                Id = "granite-moe", Modality = txt, DisplayName = "Granite-MoE", Architecture = "scalar multipliers + MoE",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "bartowski/granite-3.0-1b-a400m-instruct-GGUF", RepoPath = "granite-3.0-1b-a400m-instruct-Q4_K_M.gguf",
                        TargetSubdir = "LLM/granite-moe", Role = "transformer",
                        Sha256 = "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc" },
                },
            },
            new CatalogEntry
            {
                // Correct output but notably slow (~15s) for its size with GPU sm% near 0% throughout the run —
                // inconclusive whether that's decode-phase host-glue in the PLE (per-layer-embedding) gather path
                // or just one-time load/setup overhead dominating a very short (~1 token) completion; worth a
                // longer-generation re-check if Gemma-4 perf becomes a priority. See MODEL_STATUS_LLM.md.
                Id = "gemma4", Modality = txt, DisplayName = "Gemma-4 (E2B/E4B mobile)",
                Architecture = "per-layer embeddings, per-layer head-dim, cross-layer KV donor sharing, weightless V-norm",
                Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "unsloth/gemma-4-E2B-it-GGUF", RepoPath = "gemma-4-E2B-it-Q4_K_M.gguf",
                        TargetSubdir = "LLM/gemma4", Role = "transformer",
                        Sha256 = "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8" },
                },
            },

            // Text / LLM — MoE / large dense: real ungated sources exist for all six (HF-API-confirmed
            // 2026-07-22), but none reach a coherent CLI-verified generation on this box's hardware (24GB 4090 /
            // 62GB RAM) — each hit a genuinely distinct blocker, not a uniform "too big". No Assets on any of
            // these: pointing `hartsy text -m <id>` at a source that's confirmed to fail here would be worse than
            // no default. Full detail + exact repro commands in MODEL_STATUS_LLM.md. TODO: re-verify all six once
            // a larger-VRAM/RAM box (rented GPU) is available.
            E("mixtral", txt, "Mixtral 8x7B", "llama+experts MoE, interleaved RoPE, renorm — 47B total params. " +
                "TODO(rented GPU): real Q4_K_M source confirmed (TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF) but its " +
                "~26GB VRAM footprint exceeds this 24GB 4090; not downloaded (disk budget spent on the other five).", st, cli: true),
            E("qwen3-moe", txt, "Qwen3-MoE (30B-A3B / 235B)", "per-head Q/K norm, no shared expert. " +
                "TODO(rented GPU): official Qwen/Qwen3-30B-A3B-GGUF Q4_K_M (18.6GB) downloaded and loaded, but " +
                "CUDA_ERROR_OUT_OF_MEMORY during weight preload on the 24GB 4090 even with --low-vram-quant — " +
                "confirmed doesn't fit this card at Q4.", st, cli: true),
            E("deepseek-v2-lite", txt, "DeepSeek-V2-Lite", "MLA + DeepSeek-MoE. " +
                "TODO(needs debugging, not just a bigger GPU): mradermacher/DeepSeek-V2-Lite-GGUF Q4_K_M (10.4GB) " +
                "loads and generates on the 4090 without crashing, but output is incoherent garbage " +
                "(\"\\\" ! +—————— »\\n...\\n- = 20.\\n##\") — a real MLA-attention-path bug, not root-caused.", st, cli: true),
            E("deepseek-v3", txt, "DeepSeek-V3 (671B) / Kimi-K2 (1T)", "MLA + MoE + sigmoid group-routing + q-LoRA query. " +
                "TODO(rented multi-GPU): real ungated GGUF sources confirmed to exist (bullerwins/DeepSeek-V3-GGUF, " +
                "unsloth/DeepSeek-V3.1-GGUF) but 671B/1T params is not attemptable on any single-box config this " +
                "project has access to at any quant; not downloaded.", st, cli: true),
            E("gpt-oss", txt, "GPT-OSS (20B / 120B)", "attention sinks, MoE, o200k tokenizer. " +
                "MXFP4 decode support ADDED 2026-07-22 (DType.MXFP4 + Codec_MXFP4, verified bit-for-bit against " +
                "upstream ggml source; routes through the existing CPU-dequant fallback, no new CUDA kernel needed) " +
                "— the 'Unsupported GGUF tensor type: 39' load crash is fixed. Still BLOCKED on this box: every " +
                "available public GGUF (native ggml-org/gpt-oss-20b-GGUF MXFP4 release and unsloth's \"Q4_K_M\" " +
                "repack alike, which keeps the MoE expert tensors in MXFP4 regardless of the label) exceeds this " +
                "hardware's VRAM at any quant — a genuine size limit now, not an engine gap. See MODEL_STATUS_LLM.md.", st, cli: true),
            E("gemma4-moe", txt, "Gemma-4 (31B-dense / 26B-A4B-MoE)", "parallel dense+MoE branch, per-layer FFN width. " +
                "Root-caused + fixed 2026-07-22: unsloth/gemma-4-26B-A4B-it-GGUF Q3_K_M (12.7GB) fuses the MoE " +
                "gate+up expert projections into one ffn_gate_up_exps tensor (llama.cpp LLM_TENSOR_FFN_GATE_UP_EXPS) " +
                "instead of separate ffn_gate_exps/ffn_up_exps, which Gemma4KeyMapper had no case for at all — " +
                "confirmed via a partial HTTP range-fetch of the real checkpoint's header, not guessed. Fixed: " +
                "Gemma4KeyMapper maps the fused tensor, GgufLanguageModel.SplitStackedExperts gained a fused-split " +
                "path (gate=first half/up=second half of each expert's row-block, matches ggml build_moe_ffn's view " +
                "split), regression-tested. The original KeyNotFoundException is gone. Still BLOCKED: exceeds this " +
                "box's VRAM (12.7GB > 3060, tight on the 4090 alongside everything else), AND the same checkpoint " +
                "carries a ffn_down_exps.scale per-expert post-matmul correction (ggml's build_lora_mm_id w_s) that " +
                "MoeFeedForward has no support for yet — deliberately left unmapped rather than half-wired; expect " +
                "numerics to still be off by a per-expert scale factor even once VRAM allows a run. See " +
                "MODEL_STATUS_LLM.md.", st, cli: true),

            // Text / LLM — vision-language (VLM). Attach an image with `--image <path>`. `hartsy text -m <id> -i
            // <img>` verified 2026-07-22 against tests/HartsyInference.Vision.Tests/TestData/bus.png (a real photo
            // of a person and an electric "cero emisiones" bus at a street crossing) on the 4090. 4 of 5 produce
            // genuinely grounded (not hallucinated) descriptions — see MODEL_STATUS_LLM.md for exact output per
            // model and how each was judged.
            new CatalogEntry
            {
                // PARTIAL: correctly identifies bus/street/people/trees (the real subjects) but gets the bus color
                // wrong (reports white; it's blue) and does not reliably stop at content end — confirmed the
                // model's own eos token (128009) IS registered in StopIds (not a stop-token wiring bug), the
                // checkpoint itself sometimes just doesn't emit it within a normal token budget and free-runs into
                // a hallucinated follow-up turn with leaked special tokens. Lower --max-tokens (~35) truncates
                // cleanly. Status stays Structural pending a cleaner-terminating checkpoint or generation-side fix.
                Id = "llama32-vision", Modality = txt, DisplayName = "Llama-3.2-Vision-11B (mllama)",
                Architecture = "gated cross-attention VLM, own 560px ViT (no token splice)", Status = st, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "leafspark/Llama-3.2-11B-Vision-Instruct-GGUF", RepoPath = "Llama-3.2-11B-Vision-Instruct.Q4_K_M.gguf",
                        TargetSubdir = "LLM/llama32-vision", Role = "transformer",
                        Sha256 = "652e85aa1e14c9087a4ccc3ab516fb794cbcf152f8b4b8d3c0b828da4ada62d9" },
                    new() { Repo = "leafspark/Llama-3.2-11B-Vision-Instruct-GGUF", RepoPath = "Llama-3.2-11B-Vision-Instruct-mmproj.f16.gguf",
                        TargetSubdir = "LLM/llama32-vision", Role = "mmproj",
                        Sha256 = "622429e8d31810962dd984bc98559e706db2fb1d40e99cb073beb7148d909d73" },
                },
            },
            // gemma3-vision: FAIL, confirmed real and deeply diagnosed, narrowed further 2026-07-22 but still NOT
            // resolved. Consistently and confidently describes an unrelated street/market scene (originally
            // "Barcelona", now "Madrid" after the fix below — a real change, not the same failure) instead of
            // bus.png's actual content. A from-scratch PyTorch reference replay of the vision tower + projector
            // (patch-embed -> 27 ViT blocks -> post-LN -> avg-pool -> RMSNorm -> linear) against this exact
            // checkpoint's real weights matched the C# SiglipVlmEncoder at cosine similarity 0.99996-1.0 at every
            // stage — the vision math itself is numerically correct, ruling that out. Cross-checked against
            // smolvlm2/llava15/qwen25-vl (different VLM families, same --image pipeline, same bus.png) which all
            // produce genuinely grounded output — rules out a systemic --image bug.
            // FOUND + FIXED 2026-07-22 (real bug, confirmed against HF transformers source, not guessed):
            // MultimodalGenerator.Generate applied the Gemma-3 √hidden embedding normalizer to the SPLICED IMAGE
            // embeddings too. HF's Gemma3TextScaledWordEmbedding bakes that scale into the TOKEN embedding lookup
            // only (`super().forward(input_ids) * embed_scale`); Gemma3Model.forward calls that scaled lookup
            // THEN `inputs_embeds.masked_scatter(image_mask, image_features)`, overwriting the image positions
            // with the RAW (unscaled) vision-projector output — so the image embeddings were being amplified by
            // ~50.6x (sqrt(2560)) beyond what the decoder was ever trained on. Every other VLM family has
            // EmbeddingScale=1.0 so this bug could only ever affect gemma3 — consistent with it being the only
            // family that failed. Fixed: image embeddings now spliced in raw. Re-verified live against bus.png —
            // STILL HALLUCINATES (different wrong content, so the fix is real, just not sufficient alone).
            // FOUND, NOT FIXED (real new-engine-capability work, out of scope for this pass): Gemma-3's real
            // attention mask is NOT pure-causal across a multimodal sequence — HF's
            // get_block_sequence_ids_for_mask/create_masks_for_vision_model give image tokens BIDIRECTIONAL
            // attention to every token in the same contiguous image block (OR'd with the ordinary causal mask
            // for everything else); GenericTransformer's decode path only ever passes a boolean `causal: true`
            // to FlashAttention, with no mechanism for a mixed causal/blockwise mask at all. This is a strong,
            // evidence-based lead for the remaining hallucination (each image token currently can't attend to
            // LATER image tokens in the LLM's own cross-sequence attention, on top of whatever's inside the
            // vision tower's own self-contained attention), but implementing it needs a real masked-attention
            // capability this engine's LLM decode path doesn't have yet — not a quick fix. No Assets — don't
            // want `hartsy text -m gemma3-vision` defaulting to a source still confirmed to hallucinate.
            E("gemma3-vision", txt, "Gemma-3-4B-vision", "SigLIP + avg-pool/RMSNorm/Linear projector — FAIL, see comment above and MODEL_STATUS_LLM.md", st, cli: true),
            new CatalogEntry
            {
                Id = "smolvlm2", Modality = txt, DisplayName = "SmolVLM2-2.2B",
                Architecture = "SigLIP + idefics3 pixel-shuffle projector", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "ggml-org/SmolVLM2-2.2B-Instruct-GGUF", RepoPath = "SmolVLM2-2.2B-Instruct-Q4_K_M.gguf",
                        TargetSubdir = "LLM/smolvlm2", Role = "transformer",
                        Sha256 = "0cf76814555b8665149075b74ab6b5c1d428ea1d3d01c1918c12012e8d7c9f58" },
                    new() { Repo = "ggml-org/SmolVLM2-2.2B-Instruct-GGUF", RepoPath = "mmproj-SmolVLM2-2.2B-Instruct-f16.gguf",
                        TargetSubdir = "LLM/smolvlm2", Role = "mmproj",
                        Sha256 = "db9a3a1648cab1ebc3af4a2b0c8145dd8faebf6f7dd7b16e7dc1842229f14ac4" },
                },
            },
            new CatalogEntry
            {
                Id = "llava15", Modality = txt, DisplayName = "LLaVA-1.5-7B",
                Architecture = "CLIP ViT (CLS token, pre-LN, quick-GELU) + MLP projector", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "second-state/Llava-v1.5-7B-GGUF", RepoPath = "llava-v1.5-7b-Q4_K_M.gguf",
                        TargetSubdir = "LLM/llava15", Role = "transformer",
                        Sha256 = "2687b20ac8b7a23f6c70296d5b1e7f908fef2ce4769ecdebd1bb9503528a75bf" },
                    new() { Repo = "second-state/Llava-v1.5-7B-GGUF", RepoPath = "llava-v1.5-7b-mmproj-model-f16.gguf",
                        TargetSubdir = "LLM/llava15", Role = "mmproj",
                        Sha256 = "50da4e5b0a011615f77686f9b02613571e65d23083c225e107c08c3b1775d9b1" },
                },
            },
            new CatalogEntry
            {
                Id = "llava16", Modality = txt, DisplayName = "LLaVA-NeXT (1.6) Vicuna-7B",
                Architecture = "CLIP ViT (same tower as LLaVA-1.5) + MLP projector, anyres dynamic tiling " +
                    "(select_best_resolution -> resize+pad -> tile) with pack_image_features merge " +
                    "(reshape/unpad/image_newline, base tile first)", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "cjpais/llava-v1.6-vicuna-7b-gguf", RepoPath = "llava-v1.6-vicuna-7b.Q4_K_M.gguf",
                        TargetSubdir = "LLM/llava16", Role = "transformer",
                        Sha256 = "bc3360111db647026db732a528aa5c4dbcb1525e12a58f08acf7edbc46cd488c" },
                    new() { Repo = "cjpais/llava-v1.6-vicuna-7b-gguf", RepoPath = "mmproj-model-f16.gguf",
                        TargetSubdir = "LLM/llava16", Role = "mmproj",
                        Sha256 = "d1b9981bda94fb0bdddad5ff60f84bb226ec29ade04a6474e0168185d659357d" },
                },
            },
            new CatalogEntry
            {
                // Best VLM result of the pass: correctly read the actual "cero emisiones" text painted on the
                // bus in the test photo, not just the broad scene.
                Id = "qwen25-vl", Modality = txt, DisplayName = "Qwen2.5-VL (3B / 7B)",
                Architecture = "own ViT, Conv3D patch embed, 2D-RoPE, window attention", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF", RepoPath = "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                        TargetSubdir = "LLM/qwen25-vl", Role = "transformer",
                        Sha256 = "d16776dcd9a28d42758c2958ed3a752aabf20a305252cd64ff2be72b4a78c503" },
                    new() { Repo = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF", RepoPath = "mmproj-F16.gguf",
                        TargetSubdir = "LLM/qwen25-vl", Role = "mmproj",
                        Sha256 = "987dd0733033fb5dd9b124d1ca926ae865572e432384eee7618b2eec3e735e17" },
                },
            },

            // Text / LLM — non-transformer / hybrid decoders (Ssm/*Model.cs, not GenericTransformer). All three
            // dispatch through SsmGenerationPipeline, not TextGenerationPipeline — confirmed working 2026-07-22.
            new CatalogEntry
            {
                // Correct, coherent output, stops cleanly — but ~0.8 tok/s (26.6s for ~20 tokens) with GPU sm%
                // staying at 2-14% the ENTIRE run, unlike the transformer families' periodic 30%+ decode bursts.
                // Root cause (confirmed by direct code read, not inference): Mamba1Model/Mamba2Model run their
                // causal Conv1d AND the actual selective-scan recurrence host-side EVERY layer, by design (own
                // doc comment: "the recurrence is inherently sequential... run host-side") — GPU handles only the
                // big linear projections. This is the real "host glue, not using the GPU" pattern to flag: a
                // legitimate architectural tradeoff (a fused parallel-scan CUDA kernel is substantial dedicated
                // engineering, same class of justified exception as diffusion's CPU-side interleaved RoPE), not
                // an oversight bug — but a genuine, measured perf cost worth a future dedicated kernel if Mamba
                // throughput matters. See MODEL_STATUS_LLM.md / PARITY_VERIFICATION.md for the numbers.
                Id = "mamba", Modality = txt, DisplayName = "Mamba-1 / Mamba-2, Falcon-Mamba",
                Architecture = "selective state-space scan + causal Conv1d, no attention", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "dranger003/mamba-2.8b-hf-GGUF", RepoPath = "ggml-mamba-2.8b-hf-q4_k.gguf",
                        TargetSubdir = "LLM/mamba", Role = "transformer",
                        Sha256 = "0fb59e6e6c46503dda44e983a17fb84f7707d9b32e9f704c38a0696cc516324c" },
                },
            },
            // rwkv: REAL BUG FOUND + FIXED (GgufLanguageModel.cs BuildTemplate — some llama.cpp GGUF converters,
            // RWKV-World among them, store a bare format-name sentinel like "rwkv-world" in tokenizer.chat_template
            // instead of real Jinja source; JinjaChatTemplate "compiled" it as literal text with nothing to
            // substitute, so every render silently produced that same constant regardless of the actual prompt —
            // confirmed via 3 different prompts all giving byte-identical output before the fix). Fixed by
            // detecting templates with no {{/{% syntax and routing straight to ChatML. Prompt-sensitivity is
            // restored and verified, but the downloadable RWKV-6-World checkpoint is a base multilingual model,
            // not ChatML-instruction-tuned, so its answers are still often wrong against a ChatML-formatted
            // prompt — Status stays Structural (the engine bug is fixed; a real end-to-end pass needs an
            // instruction-tuned RWKV GGUF with its own real chat template, not this one). Same shared-recurrence
            // host-glue tradeoff as mamba applies here too (RwkvModel/Rwkv7Model doc comments).
            E("rwkv", txt, "RWKV-6 / RWKV-7", "WKV recurrence + data-dependent token-shift LoRA + GroupNorm — chat-template " +
                "sentinel bug found+fixed (GgufLanguageModel.BuildTemplate); needs an instruct-tuned checkpoint for a full pass", st, cli: true),

            new CatalogEntry
            {
                // NOT reachable via `hartsy text` today: TextService.LoadInto only routes a GGUF to the
                // decoder-only GgufLanguageModel path or (for SSM architectures) SsmLanguageModel — there is no
                // seq2seq branch that calls the standalone Seq2Seq/T5Model.cs loader, so a T5/FLAN-T5 GGUF would
                // load as (and fail as) a decoder-only transformer. T5Model itself is verified encoder+decoder
                // parity (cosine = 1.0 vs HF) per MODEL_STATUS_LLM.md, but that's exercised directly in the
                // Diffusion package's text-encoder tests, not through TextService/hartsy text. Listed for
                // discoverability; CliDrivable stays false until TextService gains a seq2seq generation path.
                // Gap reconfirmed 2026-07-22 by direct grep of TextService.cs: zero Seq2Seq/T5Model references.
                Id = "t5", Modality = txt, DisplayName = "T5 / FLAN-T5", Architecture = "encoder-decoder, rel-pos bias, cross-attention, GeGLU",
                Status = st, CliDrivable = false,
            },

            // Text / LLM — architectures with a real IGgufKeyMapper (GgufKeyMapperRegistry) but no bring-up/e2e
            // run documented anywhere in this repo's checklists, unlike every family above. `gpt2`/`starcoder2`
            // are now CLI-verified 2026-07-22; `glm4` surfaced exactly the class of bug this comment predicted.
            new CatalogEntry
            {
                // TWO real, distinct bugs found. (1) FIXED 2026-07-22: legraphista/glm-4-9b-chat-GGUF declares
                // general.architecture=chatglm — the OLDER llama.cpp lineage, genuinely different from glm4 per
                // Glm4KeyMapper's own doc comment. No IGgufKeyMapper is registered for chatglm, so it fell back to
                // key-heuristic detection, which produced wrong tensor byte offsets and crashed with
                // ArgumentOutOfRangeException in GgufLoader.GetTensor. GgufModelLoader.Load now catches this class
                // of failure (any declared-but-unregistered architecture, not chatglm-specific) and throws a clear
                // UnsupportedModelException naming the declared arch instead — a wrong-architecture GGUF is still
                // unusable, but no longer an opaque crash. (2) PARTIALLY FIXED 2026-07-22 (follow-up session): the
                // CORRECT-architecture checkpoint's incoherent output was ONE real bug — a missing partial-rotary
                // guard in the interleaved/GPT-J RoPE path (now the interleaved RotaryCall factories); glm4
                // rotates only the first headDim/2 dims per HF/llama.cpp source but the kernel rotated the FULL
                // headDim. Fixed (kernel + launcher + CudaBackend + IBackend default + both GenericTransformer
                // call sites; regression test in RopeInterleavedPartialRotaryTests.cs) and confirmed via real
                // generation: open-ended prompts (a binary-search explanation, a 250+ token story) are now fully
                // coherent. BUT a SECOND, still-open bug remains: any prompt requiring exact retrieval of a
                // number from the user's own prompt fails ("What is 9 times 9?", "I have 12 apples...", "List
                // 1 through 5" all produce confused non-answers that drop the actual digits), while
                // llama-cpp-python running the byte-identical GGUF answers all three correctly — so this is a
                // real engine bug, not a checkpoint/quantization limitation. Not yet root-caused; leading
                // suspects are the extreme GQA ratio (2 kv-heads/32 q-heads) or the RoPE pairing convention
                // itself. See MODEL_STATUS_LLM.md for the full investigation and what's been ruled out.
                Id = "glm4", Modality = txt, DisplayName = "GLM-4", Architecture = "sandwich norm, fused gate/up projection (Glm4KeyMapper) — FAIL, see comment above",
                Status = st, CliDrivable = true,
            },
            new CatalogEntry
            {
                Id = "gpt2", Modality = txt, DisplayName = "GPT-2 / BLOOM / GPT-NeoX",
                Architecture = "absolute position embeddings, non-gated GELU (Gpt2KeyMapper)", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "RichardErkhov/openai-community_-_gpt2-medium-gguf", RepoPath = "gpt2-medium.Q4_K_M.gguf",
                        TargetSubdir = "LLM/gpt2", Role = "transformer",
                        Sha256 = "0dc1490576067f1683dc257b517e4a56a99816638fe8575161b00fa2753e6382" },
                },
            },
            new CatalogEntry
            {
                Id = "starcoder2", Modality = txt, DisplayName = "StarCoder2",
                Architecture = "shares the llama-family key-mapper path (LlamaKeyMapper)", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "second-state/StarCoder2-3B-GGUF", RepoPath = "starcoder2-3b-Q4_K_M.gguf",
                        TargetSubdir = "LLM/starcoder2", Role = "transformer",
                        Sha256 = "d8fb39287a463549b80d97473b0a7595c3a5a6da3ae2604ca33906a1a43f7175" },
                },
            },

            // Text / LLM — DeepSeek-V4.1-Flash: config, loader and catalog rows only; no model class yet.
            DeepSeekV41Catalog.Build(),

            // Text / LLM — ERNIE-5.5-Flash-Base: host reference model (Ernie5Model, MTP layer included) and catalog row; the Text path runs it on the requested device without MTP.
            Ernie5Catalog.Build(),

            // Text / LLM — Hy4 Flash (instruct, FP8, base): host reference text path for checkpoints up to 1 GiB; the released sizes are refused by name.
            Hy4FlashCatalog.Instruct(),
            Hy4FlashCatalog.Fp8(),
            Hy4FlashCatalog.Base(),
            Hy4FlashCatalog.Instruct41(),
            Hy4FlashCatalog.Int4(),
            // Text / LLM — Maxwell-V1.0-Flash: host reference model (MaxwellModel, block-sparse attention with its indexer) on the Text path; CUDA real-weight run passed through TextService, reference token comparison pending.
            MaxwellCatalog.Build(),

            // Text / LLM — Kimi K3.1 Pro: text decoder on the Text path (device-chosen backend, no vision, single device); structural until a real run.
            KimiK31Catalog.Build(),
            // Text / LLM - Ergo (MXFP4): native-layout loader and layer-split hosting on the Text path, tiny-checkpoint parity only; structural until a real run.
            ErgoCatalog.Build(),
            // Text / LLM - Sage S2.1 Flash (glm5_next): host reference decoder on the Text path, tiny-config parity only; structural until a real run.
            SageS21FlashCatalog.Build(),

            // Text / LLM — MOSS-VL-Realtime: cross-attention VLM; GGUF (vision inside) or the official BF16 checkpoint.
            MossVlCatalog.Build(),
            // Text / LLM — Unlimited-SVG: DeepSeek-OCR-family image-to-SVG model; folder checkpoint, image in, SVG text out.
            UnlimitedSvgCatalog.Build(),

            // Image / diffusion
            new CatalogEntry
            {
                Id = "sd15", Modality = img, DisplayName = "Stable Diffusion 1.5", Architecture = "UNet", Status = ok,
                CliDrivable = true, // `hartsy image -m sd15` verified end-to-end 2026-07-20
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/stable-diffusion-v1-5-archive", RepoPath = "v1-5-pruned-emaonly-fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/SD15", Role = "transformer",
                        Sha256 = "e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37db6e3916" },
                },
            },
            E("sdxl", img, "SDXL", "UNet (dual CLIP)", ok, cli: true),
            // No "sdxl-refiner" / "sdxl-inpaint" entries: neither is a standalone text-to-image family, so neither can
            // have an IArchitectureRecipe. The refiner is reachable as ImageRequest.Refiner on the sdxl entry (loaded by
            // Features/SdxlRefinerLoader), and inpainting as ImageRequest.Inpaint — listing them as selectable models
            // only produced a "no recipe lifted" throw.
            new CatalogEntry
            {
                Id = "flux1", Modality = img, DisplayName = "Flux.1-dev", Architecture = "single-stream DiT, flow-matching", Status = ok,
                CliDrivable = true, // `hartsy image -m flux1` verified end-to-end 2026-07-20
                Assets = new ModelAsset[]
                {
                    // All-in-one fp8 (bundles CLIP-L/T5-XXL/VAE); FluxCheckpointConverter resolves any component it omits from SideModels.
                    new() { Repo = "Comfy-Org/flux1-dev", RepoPath = "flux1-dev-fp8.safetensors",
                        TargetSubdir = "Stable-Diffusion/Flux", Role = "transformer",
                        Sha256 = "8e91b68084b53a7fc44ed2a3756d821e355ac1a7b6fe29be760c1db532f3d88a" },
                },
            },
            new CatalogEntry
            {
                // Flux.1 Fill (inpaint/outpaint): Comfy-Org's bf16 transformer-only file. FluxPipeline recognises Fill by its
                // 384-wide x_embedder and requires an init image and a mask. Licence: FLUX.1 [dev] non-commercial. The Fill path
                // is verified (MODEL_STATUS_IMAGE); this exact file has not been run through the catalog.
                Id = "flux1-fill", Modality = img, DisplayName = "Flux.1 Fill [dev]", Architecture = "single-stream DiT, flow-matching, inpaint",
                Status = vp,
                CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Flux-1-Dev", RepoPath = "split_files/diffusion_models/flux1-fill-dev.safetensors",
                        TargetSubdir = "Stable-Diffusion/Flux", Role = "transformer",
                        Sha256 = "03e289f530df51d014f48e675a9ffa2141bc003259bf5f25d75b957e920a41ca" },
                    SideModels.ClipL,
                    SideModels.T5XxlEnconly,
                    SideModels.FluxAe,
                },
            },
            // OneReward: a FLUX.1 Fill [dev] fine-tune (inpaint, outpaint, object removal), so the same Fill path and the same
            // side models, plus its object-removal LoRA, applied with --lora. ComfyUI's workflow runs the fp8 file at Flux
            // guidance 30, 20 steps. Licence: CC-BY-NC-4.0 on top of FLUX.1 [dev] non-commercial. Hashes are the LFS object ids
            // at Comfy-Org/OneReward @77a4042ca2.
            OneRewardFill("onereward-fill", "OneReward Fill", "flux.1-fill-dev-OneReward-transformer_bf16.safetensors",
                "1403db15d1d182776315922334b4412ca343a26c3c0d1c77793ceda4792b20e9"),
            OneRewardFill("onereward-fill-fp8", "OneReward Fill (fp8)", "flux.1-fill-dev-OneReward-transformer_fp8.safetensors",
                "dd5cc73df9d2fb1e5e9d8ec518bcb7ea1103f55f679ad58877aa192e00481d1a"),
            new CatalogEntry
            {
                Id = "flux2", Modality = img, DisplayName = "Flux.2", Architecture = "single-stream DiT, flow-matching", Status = ok,
                CliDrivable = true, // `hartsy image -m flux2` (Dev, Q4_K_S GGUF) verified end-to-end 2026-07-21
                // after adding GGUF support to Flux2Recipe/Flux2RecipePipeline (previously safetensors-only
                // despite an existing, unused Flux2KeyMapper) — see MODEL_STATUS_IMAGE.md
                Assets = new ModelAsset[]
                {
                    // Dev variant, Q4_K_S GGUF (19.3GB vs the 35.5GB fp8mixed all-in-one safetensors).
                    new() { Repo = "city96/FLUX.2-dev-gguf", RepoPath = "flux2-dev-Q4_K_S.gguf",
                        TargetSubdir = "Stable-Diffusion/Flux2", Role = "transformer",
                        Sha256 = "b9c1c8295ed044f54c3a9894a800e003b4ecc94bfb0f63192b68bafc232c2b27" },
                    SideModels.MistralSmallFlux2,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                // Flux.2 Klein 4B (distilled): Comfy-Org's transformer-only file. Flux2Recipe reads hidden size 3072 and pairs it with
                // the Qwen3-4B encoder. Licence: Apache-2.0. Klein 4B is verified (MODEL_STATUS_IMAGE); this exact file has not been
                // run through the catalog.
                Id = "flux2-klein-4b", Modality = img, DisplayName = "Flux.2 Klein 4B", Architecture = "single-stream DiT, flow-matching",
                Status = vp,
                CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Flux-2-Klein-4B", RepoPath = "split_files/diffusion_models/flux-2-klein-4b.safetensors",
                        TargetSubdir = "Stable-Diffusion/Flux2", Role = "transformer",
                        Sha256 = "ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343" },
                    SideModels.Qwen3_4B,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                // Flux.2 Klein 9B (step-distilled): BFL's single file, bf16, 18.2 GB; block-streamed on a card that cannot hold it. Licence:
                // FLUX Non-Commercial v2.1. Testing and research are allowed; production use, or serving it to end users, needs a paid BFL
                // licence, so it must not be hosted commercially. The repository is gated: accept the licence there and set a Hugging Face
                // token, or place the file yourself (the sha256 is BFL's). Comfy-Org's Flux-2-Klein-9B repack carries no transformer.
                Id = "flux2-klein-9b", Modality = img, DisplayName = "Flux.2 Klein 9B", Architecture = "FLUX.2 Klein DiT, flow-matching",
                Status = vp,
                CliDrivable = true,
                Assets =
                [
                    new() { Repo = "black-forest-labs/FLUX.2-klein-9B", RepoPath = "flux-2-klein-9b.safetensors",
                        Revision = "1498bcb8aaebb230bae82c34b02ecc4087beebac",
                        TargetSubdir = "Stable-Diffusion/Flux2", Role = "transformer",
                        Sha256 = "0975d6b77b5f510b99547d6724a208e36527df654e8f6134f59ece3f9f30da58" },
                    .. SideModels.Qwen3_8B_Fp8.Files,
                    SideModels.Flux2Vae,
                ],
            },
            new CatalogEntry
            {
                // Flux.2 Klein Base 9B, the build before distillation: 50 steps, true CFG 4. Same size, licence, gate and hosting limit as
                // flux2-klein-9b. Its tensors are named and shaped like the distilled file's, so this id (or "base" in the file name) is what
                // tells the engine to run it with guidance.
                Id = "flux2-klein-base-9b", Modality = img, DisplayName = "Flux.2 Klein Base 9B", Architecture = "FLUX.2 Klein DiT, flow-matching",
                Status = vp,
                CliDrivable = true,
                Assets =
                [
                    new() { Repo = "black-forest-labs/FLUX.2-klein-base-9B", RepoPath = "flux-2-klein-base-9b.safetensors",
                        Revision = "8e4154e4c94c6eb08644d0761d404e1c28d325c2",
                        TargetSubdir = "Stable-Diffusion/Flux2", Role = "transformer",
                        Sha256 = "4a54fad7f5f741b99eee217198daac20b8d8e515e2a1f5b064fd51cf074f95bd" },
                    .. SideModels.Qwen3_8B_Fp8.Files,
                    SideModels.Flux2Vae,
                ],
            },
            new CatalogEntry
            {
                // Iris-Z-small (speridlabs/iris-z): FLUX.2 Klein base 9B fine-tuned to generate images and depth, served by
                // Flux2Recipe's iris-z-small variant. Licence: FLUX non-commercial. Built and unit-tested; no real-weight run yet.
                Id = "iris-z-small", Modality = img, DisplayName = "Iris-Z-small", Architecture = "FLUX.2 DiT with a depth grid, flow-matching",
                Status = vp,
                CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    IrisZShard("small", 1, 4, "4b1fec0714cad8e0a76b2512b91fd21b7937879f80be11dc518817a8dfcbae2b"),
                    IrisZShard("small", 2, 4, "b402401fcf7dbe5e26d55d7a52abf72291636ed0be6b0f61fb95c0c085ffd2b1"),
                    IrisZShard("small", 3, 4, "148f4d1d65765f02ad0e2f4a1157ed3c749d798d5c789d10272c69fb2d55a7a1"),
                    IrisZShard("small", 4, 4, "5b93e5f0069dff96a5ffa23cdee666ad220fa8ef06d22142aaa54e5bfae51064"),
                    IrisZIndex("small"),
                    SideModels.IrisZSmallEmptyPrompt,
                    SideModels.Qwen3_8B_Fp4Mixed,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                // Iris-Z-big (speridlabs/iris-z): FLUX.2 Dev without its guidance embedding, fine-tuned the same way; 64 GB of
                // BF16 shards. Licence: FLUX non-commercial. Built only: nothing here has run it, and it has no quantized build.
                Id = "iris-z-big", Modality = img, DisplayName = "Iris-Z-big", Architecture = "FLUX.2 DiT with a depth grid, flow-matching",
                Status = st,
                CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    IrisZShard("big", 1, 14, "0aa1e4829170757e562e90c24e9459fce4b64660cf9851187e4fb0b4304dd5bc"),
                    IrisZShard("big", 2, 14, "20cd14a01c2bb3fa4767d8a98896d9cc3c2d796d3038e9f3ff826ad656a50272"),
                    IrisZShard("big", 3, 14, "a5dcdaa9cee58c9f3cd770a59f8aa03dd001898f26fd86257be00031bd5e6c6b"),
                    IrisZShard("big", 4, 14, "cb1a366403f756835f361e4d48010917152e14aea9c437b356c7849dedac7def"),
                    IrisZShard("big", 5, 14, "4dc2e4393cf2c565786d8ba3ad6074e0857fe860b7a72e1eab0514f358cb021e"),
                    IrisZShard("big", 6, 14, "a23bed96506b68314983ad42fd53310748b95569a163c7fb98f71b1d32725c3f"),
                    IrisZShard("big", 7, 14, "62b0257177a62706879ce03c5d659f069b874543c5488eddc37465914af4d85b"),
                    IrisZShard("big", 8, 14, "b22e7bb0c024e128db863573f367284d493aaadb0b20ae1a21cc08a608f9c5da"),
                    IrisZShard("big", 9, 14, "1ab1e350bc51356bce7ce1a6971d07f927a84e6ae8053ba963f4770477f88dd5"),
                    IrisZShard("big", 10, 14, "41173d42e6bdc6c41bc28354cdf774b3d12ae6296d52a7f4e6c993317a97f720"),
                    IrisZShard("big", 11, 14, "e93a598dd6c0351cf7a9153530f610ea780ace4a012a00f77b32a715580c2d7e"),
                    IrisZShard("big", 12, 14, "c3a1d10ec62125bbbedc34b96775334a60c4836191ec235a668247e7097bca51"),
                    IrisZShard("big", 13, 14, "ed89962d45d5f67c93948e024694acc8711b6c5ca95955b5f5f0f6f4c7249ff0"),
                    IrisZShard("big", 14, 14, "1bab9a78674130c8e7b07f478a1d8adf42f7f0add5dbd92d917de09d27691077"),
                    IrisZIndex("big"),
                    SideModels.IrisZBigEmptyPrompt,
                    SideModels.MistralSmallFlux2,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                // Open Vision Banana 4B, zero-shot averaged checkpoint (FunAILab/Open-Vision-Banana @ 558ea8a): FLUX.2 [klein] Base 4B
                // fine-tuned so a task prompt about a photo is answered with a painted image (segmentation, depth, normals, editing).
                // Served by Flux2Recipe's open-vision-banana-4b variant (reference edit, true CFG, 28 steps). fp32 shards (15.5 GB).
                // Licence: weights FLUX Non-Commercial (the release's own statement: "The released model weights are derived from FLUX.2
                // [klein] Base and are distributed under the FLUX Non-Commercial License ... Use of the weights, and of any output
                // produced with them, is subject to the terms of that license."); code Apache-2.0. Built and parity-tested on a tiny
                // diffusers fixture. One real-weight run on the RTX 3060 (2026-11-24): qualitative depth and normals; segmentation mIoU 0.779
                // over 40 COCO val2017 images (five object classes, our protocol; docs/Checklists/MODEL_STATUS_IMAGE.md).
                Id = "open-vision-banana-4b", Modality = img, DisplayName = "Open Vision Banana 4B", Architecture = "FLUX.2 Klein DiT, reference edit, flow-matching",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    OvbShard("OVB-4B-zeroshot", "final_models/4B/zeroshot/checkpoint-87500-95000-w25", 1, 2, "e0eb9850ca1be16a9e48f5d00dd5309c4d024c7592f56d61c33efdeb6a74a0a0"),
                    OvbShard("OVB-4B-zeroshot", "final_models/4B/zeroshot/checkpoint-87500-95000-w25", 2, 2, "4f55e02ea4862375e4250205ba9d83a0fb035f83475a7467f80ce9baa36c5e72"),
                    OvbIndex("OVB-4B-zeroshot", "final_models/4B/zeroshot/checkpoint-87500-95000-w25"),
                    OvbManifest("OVB-4B-zeroshot", "final_models/4B/zeroshot/checkpoint-87500-95000-w25", "23f143e93eaa8e34546a5033c8d0a3673082e3c2eb5053773a5c1e84a29b7164"),
                    SideModels.Qwen3_4B,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                // Open Vision Banana 9B, zero-shot averaged checkpoint: FLUX.2 [klein] Base 9B fine-tune; fp32 shards (36.3 GB). Same
                // licence terms as the 4B.
                Id = "open-vision-banana-9b", Modality = img, DisplayName = "Open Vision Banana 9B", Architecture = "FLUX.2 Klein DiT, reference edit, flow-matching",
                Status = vp,
                CliDrivable = false,
                Assets =
                [
                    OvbShard("OVB-9B-zeroshot", "final_models/9B/zeroshot/checkpoint-coco86750-w25", 1, 4, "88eba535a98b57af3196ff325cfaacb029e24cf6083dd6fe839cf6bdd7a65ae3"),
                    OvbShard("OVB-9B-zeroshot", "final_models/9B/zeroshot/checkpoint-coco86750-w25", 2, 4, "139c6462cbdd4d6b23728bb3dcc8f6ce8a53e610471160d3104daf986dc7c7c2"),
                    OvbShard("OVB-9B-zeroshot", "final_models/9B/zeroshot/checkpoint-coco86750-w25", 3, 4, "c68b36de4303583c63f6f9f5a0e8ad72e5d8c6e2399de00277afbc7b5fcfd078"),
                    OvbShard("OVB-9B-zeroshot", "final_models/9B/zeroshot/checkpoint-coco86750-w25", 4, 4, "f6cb6c2128fd06a8ad8aadd8c66bce362d387c61cb904097730a9743dd3a435a"),
                    OvbIndex("OVB-9B-zeroshot", "final_models/9B/zeroshot/checkpoint-coco86750-w25"),
                    OvbManifest("OVB-9B-zeroshot", "final_models/9B/zeroshot/checkpoint-coco86750-w25", "96deb0b2434892733ab7f3c19c0543611fe4606bc49e355b6738750e52c7b479"),
                    // The default build of SideModels.Qwen3_8B; ModelDownloader.MissingAssets lists another build while that one is in use.
                    .. SideModels.Qwen3_8B_Fp8.Files,
                    SideModels.Flux2Vae,
                ],
            },
            // FLUX.3 Klein. BFL's repository is gated: accept the FLUX Kommunity License on its page and set HF_TOKEN, or place the file
            // yourself (the sha256 is BFL's; docs/Research/FLUX3_KLEIN_ARCHITECTURE.md names an ungated copy with the same hashes).
            // Licence: non-commercial, plus commercial use of outputs below US$5M revenue with content filters or output review.
            // Both int8 files and both BF16 ones have run on CUDA, and `-m flux3` with the fp8 text encoder listed here, the one SwarmUI uses.
            // Vulkan has not, so the status stays validation-pending.
            new CatalogEntry
            {
                Id = "flux3", Modality = img, DisplayName = "FLUX.3 Klein", Architecture = "per-mode + joint DiT, 16-step flow map",
                Status = vp, CliDrivable = true, HuggingFaceRepo = "black-forest-labs/flux-3-image-klein-comfy",
                Assets = new ModelAsset[]
                {
                    new() { Repo = "black-forest-labs/flux-3-image-klein-comfy", RepoPath = "diffusion_models/flux3-image-klein-int8-convrot.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2" },
                    SideModels.Qwen3VL_4B,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                Id = "flux3-klein-base", Modality = img, DisplayName = "FLUX.3 Klein Base", Architecture = "per-mode + joint DiT, flow-matching",
                Status = vp, CliDrivable = true, HuggingFaceRepo = "black-forest-labs/flux-3-image-klein-comfy",
                Assets = new ModelAsset[]
                {
                    new() { Repo = "black-forest-labs/flux-3-image-klein-comfy", RepoPath = "diffusion_models/flux3-image-klein-base-int8-convrot.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "8949ecfc1bf3871b08be02cf43ec7276a4914e1a86eade6b5eb8f4204426bc92" },
                    SideModels.Qwen3VL_4B,
                    SideModels.Flux2Vae,
                },
            },
            // MiniMax-H3-Image (text-to-image). Three builds of one DiT, all sharing the H3 flat folder so the Qwen3-VL-32B
            // text encoder is downloaded once. The recipe finds the encoder and the image VAE as siblings of the DiT folder.
            // UNTESTED: nothing here has run on real weights. Status stays validation-pending until the GPU run passes.
            // Licence: minimax-h3-image-community-license-agreement (see README).
            new CatalogEntry
            {
                Id = "minimax-h3-image-bf16", Modality = img, DisplayName = "MiniMax-H3-Image (bf16, LoRA base)",
                Architecture = "H3 image DiT (audio-free) + Qwen3-VL-32B + 2D image VAE, 6-step stacked heads",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/MiniMax-H3-Image", RepoPath = "diffusion_models/minimax_h3_image_pruned_bf16.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/diffusion_models", Role = "transformer",
                        Sha256 = "a767f5325db019588b3491a93d80288d336c826a7aeb87bec67675e554367222" },
                    new() { Repo = "Comfy-Org/MiniMax-H3-Image", RepoPath = "vae/minimax_h3_image_vae_fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/vae", Role = "vae",
                        Sha256 = "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af" },
                    new() { Repo = "Comfy-Org/MiniMax-H3", RepoPath = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/text_encoders", Role = "text encoder",
                        Sha256 = "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6" },
                },
            },
            new CatalogEntry
            {
                // Default build: the int8 ConvRot transformer is provisional; confirm against bf16 on the GPU run.
                Id = "minimax-h3-image", Modality = img, DisplayName = "MiniMax-H3-Image (int8 ConvRot)",
                Architecture = "H3 image DiT (audio-free) + Qwen3-VL-32B + 2D image VAE, 6-step stacked heads",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/MiniMax-H3-Image", RepoPath = "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/diffusion_models", Role = "transformer",
                        Sha256 = "83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622" },
                    new() { Repo = "Comfy-Org/MiniMax-H3-Image", RepoPath = "vae/minimax_h3_image_vae_fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/vae", Role = "vae",
                        Sha256 = "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af" },
                    new() { Repo = "Comfy-Org/MiniMax-H3", RepoPath = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/text_encoders", Role = "text encoder",
                        Sha256 = "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6" },
                },
            },
            new CatalogEntry
            {
                Id = "minimax-h3-image-w4a8", Modality = img, DisplayName = "MiniMax-H3-Image (w4a8)",
                Architecture = "H3 image DiT (audio-free) + Qwen3-VL-32B + 2D image VAE, 6-step stacked heads",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/MiniMax-H3-Image", RepoPath = "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/diffusion_models", Role = "transformer",
                        Sha256 = "517cc19b85348386f4df7c806dce80d839d0899e7cdaa3e1dbb09de964381dbb" },
                    new() { Repo = "Comfy-Org/MiniMax-H3-Image", RepoPath = "vae/minimax_h3_image_vae_fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/vae", Role = "vae",
                        Sha256 = "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af" },
                    new() { Repo = "Comfy-Org/MiniMax-H3", RepoPath = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/text_encoders", Role = "text encoder",
                        Sha256 = "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6" },
                },
            },
            new CatalogEntry
            {
                // Bria Fibo 2.0 dev (text-to-image). Licence: CC-BY-NC-4.0, non-commercial; commercial use needs a Bria agreement.
                // Not real-weight verified. The transformer, text encoder and VAE are single files in Comfy-Org/Fibo-2.0, and the
                // hashes are the Hugging Face LFS object ids.
                Id = "fibo2-dev", Modality = img, DisplayName = "Fibo 2.0", Architecture = "Single-stream DiT (Qwen3-VL-4B), gist + injection",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Fibo-2.0", RepoPath = "diffusion_models/fibo2_dev_bf16.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "2a09866ff073cae9114f5fd93c0f530f84d41f74dc06e3d0c1372587bb3e9984" },
                    SideModels.Fibo2Qwen3VL4B,
                    SideModels.Fibo2Vae,
                },
            },
            new CatalogEntry
            {
                // Fibo 2.0 dev as Comfy-Org's int8_tensorwise + ConvRot 256 build (8.41 GB) with the matching int8
                // Qwen3-VL-4B encoder (4.86 GB). Same recipe: the loader keeps the packed linears on a backend with the int8 kernels and
                // widens them on the host elsewhere. Not real-weight verified. Licence: CC-BY-NC-4.0, non-commercial.
                Id = "fibo2-dev-int8", Modality = img, DisplayName = "Fibo 2.0 (int8 ConvRot)", Architecture = "Single-stream DiT (Qwen3-VL-4B), gist + injection",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Fibo-2.0", RepoPath = "diffusion_models/fibo2_dev_int8_convrot.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "063dd397395809fd22234c6bd32932cfcb22619f4d2282bdbf1dc58c406fe325" },
                    SideModels.Fibo2Qwen3VL4BInt8,
                    SideModels.Fibo2Vae,
                },
            },
            new CatalogEntry
            {
                // Fibo 2.0 edit-turbo as the int8_tensorwise + ConvRot 256 build (8.41 GB). The build is edit-only: Fibo2Recipe sends every request,
                // a text-to-image one included, down the reference-edit path (4 steps, guidance 1). The file name carries "edit", which the variant resolver reads.
                // Not real-weight verified. Licence: CC-BY-NC-4.0, non-commercial.
                Id = "fibo2-edit-turbo-int8", Modality = img, DisplayName = "Fibo 2.0 Edit Turbo (int8 ConvRot)", Architecture = "Single-stream DiT (Qwen3-VL-4B), gist + injection, 4-step distilled",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Fibo-2.0", RepoPath = "diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "1f6fa7c499191f405467123f655f11762661eaa5bd479d1da8f161398ef72c3b" },
                    SideModels.Fibo2Qwen3VL4BInt8,
                    SideModels.Fibo2Vae,
                },
            },
            DreamLite2("base", "61c29353a0789cee962cc7f5c8acc0d0420269f8f234eb456225fa635377cbc5"),
            DreamLite2("mobile", "f6c937379abffbf966cef8a56665aa27aa4d34a76ea6916d72f3aa2072e109c7"),

            // MOSS-Image (Apache-2.0) as Comfy-Org's single-file export: Base and SFT, each in bf16 and int8 ConvRot. The
            // side models are the ones MossImageRecipe falls back to when the checkpoint is not inside an OpenMOSS diffusers
            // folder: the bf16 Qwen3.5-9B (the Q8 GGUF's hidden states diverge), its tokenizer and the small-decoder VAE.
            // The file name's "sft" token picks the variant. Hashes are the LFS object ids at Comfy-Org/MOSS-Image @530a4c94f9.
            MossImage("moss-image", "MOSS-Image", "moss_image_base_bf16.safetensors",
                "cacd158728a1fb9e57c408a922b54752ec71fceb566b3821269927964e62b41f"),
            MossImage("moss-image-sft", "MOSS-Image SFT", "moss_image_sft_bf16.safetensors",
                "f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f"),
            MossImage("moss-image-int8", "MOSS-Image (int8 ConvRot)", "moss_image_base_int8_convrot.safetensors",
                "f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f"),
            MossImage("moss-image-sft-int8", "MOSS-Image SFT (int8 ConvRot)", "moss_image_sft_int8_convrot.safetensors",
                "b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f"),
            // Ovis-Image (AIDC-AI, 7B, Apache-2.0): Flux.1 blocks with gated MLPs over Qwen3-1.7B text rows (Ovis2.5 language tower).
            // The ungated Comfy-Org repack of AIDC-AI/Ovis-Image-7B; hashes are its LFS object ids. ValidationPending until a
            // real-weight image has been checked against the diffusers reference.
            new CatalogEntry
            {
                Id = "ovis-image", Modality = img, DisplayName = "Ovis-Image (T2I)", Architecture = "Flux-layout DiT, gated MLPs (Qwen3-1.7B text)",
                Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Ovis-Image", RepoPath = "split_files/diffusion_models/ovis_image_bf16.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "eb3d9e1b201412b3b527472cf82a2c5add6b5a40a37e94d99f11c381f18a9e2b" },
                    SideModels.OvisTextEncoder,
                    SideModels.FluxAe,
                },
            },
            new CatalogEntry
            {
                Id = "chroma", Modality = img, DisplayName = "Chroma", Architecture = "Flux-derivative DiT", Status = ok,
                // `hartsy image -m chroma` re-verified 2026-07-21: the terse prompt "an astronaut riding a horse"
                // reproducibly yields an off-prompt vintage/sepia rider-in-a-hat (weak compound-subject binding at
                // this family's default cfg, same class as AuraFlow) — needs an explicit compositional prompt
                // ("a photo of an astronaut sitting on top of a brown horse...") + a negative prompt + cfg~7 to
                // reliably bind both subjects. CliDrivable stays true because that combination IS coherent and
                // correct, not because the terse prompt works out of the box.
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Switched from silveroxides/Chroma1-HD-fp8-scaled (extremely slow host, ~2MB/s) to the
                    // Comfy-Org repack of the same fp8-mixed weights — verified byte-different but functionally
                    // identical output on this file. Local filename kept as "-final" for continuity with the old
                    // pin.
                    new() { Repo = "Comfy-Org/Chroma1-HD_repackaged", RepoPath = "split_files/diffusion_models/Chroma1-HD-fp8mixed.safetensors",
                        TargetSubdir = "Stable-Diffusion/Chroma", TargetName = "Chroma1-HD-fp8mixed-final.safetensors", Role = "transformer",
                        Sha256 = "a2928ca6075f308f4d5e2182e2b96120fa8ad270ec6ea9b1b5c724c85c49a575" },
                    SideModels.T5XxlEnconly,
                    SideModels.FluxAe,
                },
            },
            new CatalogEntry
            {
                Id = "chroma-radiance", Modality = img, DisplayName = "Chroma Radiance", Architecture = "Flux-derivative DiT", Status = ok,
                Assets = new ModelAsset[]
                {
                    // lodestones/Chroma-Radiance is gated; this is Comfy-Org's ungated repack of the same weights.
                    new() { Repo = "Comfy-Org/Chroma1-Radiance_Repackaged", RepoPath = "split_files/diffusion_models/chroma-radiance-x0.safetensors",
                        TargetSubdir = "Stable-Diffusion/ChromaRadiance", Role = "transformer",
                        Sha256 = "086e11d033ccd7470e67fa80e00a29902df2868cc84e16df0b48853be3a8672a" },
                    SideModels.T5XxlEnconly,
                    // No VAE — Chroma Radiance is pixel-space (NeRF-style decoder head baked into the transformer).
                },
            },
            new CatalogEntry
            {
                Id = "sd3", Modality = img, DisplayName = "Stable Diffusion 3", Architecture = "MMDiT (3 text encoders)", Status = ok,
                CliDrivable = true, // `hartsy image -m sd3` verified end-to-end 2026-07-20
                Assets = new ModelAsset[]
                {
                    // SD3.5 Medium, bundles CLIP-L/CLIP-G/T5-XXL/VAE all-in-one.
                    new() { Repo = "Comfy-Org/stable-diffusion-3.5-fp8", RepoPath = "sd3.5_medium_incl_clips_t5xxlfp8scaled.safetensors",
                        TargetSubdir = "Stable-Diffusion/SD3", Role = "transformer",
                        Sha256 = "1778e8857679042c176c21cd8a0da7b29bded68be018557477f84419df79bacf" },
                },
            },
            new CatalogEntry
            {
                Id = "qwen-image-2.1", Modality = img, DisplayName = "Qwen-Image 2.1", Architecture = "Single-stream DiT (Qwen3-VL-8B)", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // bf16, ~14 GB. The int8_convrot build in the same repo halves that and is the one ComfyUI's
                    // own template selects, but is not gated here yet.
                    new() { Repo = "Comfy-Org/Qwen-Image-2.1", RepoPath = "diffusion_models/qwen_image_2.1_bf16.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "89f4158d066cc33906a199fca85634f766892dd78f49b6698dabf187ac86c4bc" },
                    SideModels.Qwen3VL_8B_QwenImage21,
                    SideModels.QwenImage21Vae,
                },
            },
            new CatalogEntry
            {
                // The step-distilled Turbo transformer as a single fused bf16 file from Comfy-Org, the same layout as the base 2.1
                // build. The file name carries "turbo", which the variant resolver reads. Qwen's own diffusers release is two
                // shards with a split MLP, so it is not used here. Its text encoder and VAE are the Comfy-Org builds the base 2.1
                // entry uses.
                Id = "qwen-image-2.1-turbo", Modality = img, DisplayName = "Qwen-Image 2.1 Turbo", Architecture = "Single-stream DiT (Qwen3-VL-8B), 8-step distilled",
                Status = vp,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Qwen-Image-2.1", RepoPath = "diffusion_models/qwen_image_2.1_turbo_bf16.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "8b74237a7f505773e2c66726fa696444b4c704585c93a347cff9044937f7914a" },
                    SideModels.Qwen3VL_8B_QwenImage21,
                    SideModels.QwenImage21Vae,
                },
            },
            new CatalogEntry
            {
                Id = "qwen-image", Modality = img, DisplayName = "Qwen-Image", Architecture = "MMDiT (Qwen2.5-VL)", Status = ok,
                CliDrivable = true, // `hartsy image -m qwen-image` verified end-to-end 2026-07-21 (QuantStack
                // Q4_K_M GGUF; host-side load/convert of a 20B checkpoint is slow on this box — budget 15 min)
                Assets = new ModelAsset[]
                {
                    // Q4_K_M GGUF — fits 24GB where the ~40GB fp8 single-file does not.
                    new() { Repo = "QuantStack/Qwen-Image-GGUF", RepoPath = "Qwen_Image-Q4_K_M.gguf",
                        TargetSubdir = "Stable-Diffusion/QwenImage", Role = "transformer",
                        Sha256 = "645473886d7dbb0103f84c563c798f7b0867293d919752d4d6be6a432b0bc988" },
                    SideModels.Qwen2_5_VL_7B,
                    SideModels.QwenImageVae,
                },
            },
            new CatalogEntry
            {
                // Qwen-Image-Layered (Qwen, Apache-2.0 per the model card and the Comfy-Org repack's card): decomposes one image into RGBA
                // layers. The Qwen-Image DiT with a layer-3D RoPE and an is_rgb timestep embedding, a four-channel VAE, and Qwen-Image's
                // Qwen2.5-VL text encoder. The 20.5 GB fp8-mixed build is the default; the 40.9 GB bf16 build (sha256
                // 736a424a7abe52613b1fb4445cad3cd4603dc00055ad5ec790e3b8b1550290fd) is the same checkpoint unquantized.
                Id = "qwen-image-layered", Modality = img, DisplayName = "Qwen-Image-Layered", Architecture = "MMDiT (Qwen2.5-VL), RGBA layer decomposition", Status = vp,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Qwen-Image-Layered", RepoPath = "split_files/diffusion_models/qwen_image_layered_fp8mixed.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "e68c406b1bc08c97382a46dce6ed46699bc18a0f50422d97952ee4e8b63ad50a" },
                    SideModels.Qwen2_5_VL_7B,
                    SideModels.QwenImageLayeredVae,
                },
            },
            new CatalogEntry
            {
                Id = "hunyuan-image", Modality = img, DisplayName = "Hunyuan Image 2.1", Architecture = "17B MMDiT", Status = ok,
                CliDrivable = true, // `hartsy image -m hunyuan-image` verified end-to-end 2026-07-21 (1024x1024;
                // 2048x2048 still separately OOMs at VAE decode — see MODEL_STATUS_IMAGE.md). The former all-black
                // output was HunyuanImageTransformer's text stream overflowing F16 in the double-stream blocks
                // (fixed by keeping this model's block loop at F32 — see the Forward() comment).
                Assets = new ModelAsset[]
                {
                    // QuantStack's repo answers 401 without a token; calcuis's ungated Q4_K_M repack of tencent/HunyuanImage-2.1 replaces it.
                    new() { Repo = "calcuis/hunyuanimage-gguf", RepoPath = "hunyuanimage2.1-q4_k_m.gguf",
                        TargetSubdir = "Stable-Diffusion/HunyuanImage", Role = "transformer",
                        Sha256 = "a7fbc97ea816f7ab78694533dfa226fc1ed046e6da2c4242e05dd39af430b6c0" },
                    SideModels.Qwen25Vl7BHunyuan,
                    SideModels.HunyuanImageVae,
                    // Run only on quoted prompt text (the glyph stream); fetched on first use when not pulled here.
                    SideModels.ByT5SmallGlyphXl,
                },
            },
            new CatalogEntry
            {
                Id = "hidream", Modality = img, DisplayName = "HiDream i1", Architecture = "MMDiT (quad encoder + MoE)", Status = ok,
                CliDrivable = true, // `hartsy image -m hidream` verified end-to-end 2026-07-20
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/HiDream-I1_ComfyUI", RepoPath = "split_files/diffusion_models/hidream_i1_dev_fp8.safetensors",
                        TargetSubdir = "Stable-Diffusion/HiDream", Role = "transformer",
                        Sha256 = "9a372d7384d56e34a8cc7fd77a0fa3d26d6b75d82c7582fd5347e2fd9e6f8664" },
                    SideModels.HiDreamClipL,
                    SideModels.HiDreamClipG,
                    SideModels.T5XxlEnconly,
                    SideModels.Llama31_8B,
                    SideModels.FluxAe,
                },
            },
            new CatalogEntry
            {
                Id = "auraflow", Modality = img, DisplayName = "AuraFlow", Architecture = "MMDiT + single-DiT hybrid (Pile-T5-XL)", Status = ok,
                CliDrivable = true, // `hartsy image -m auraflow` verified end-to-end 2026-07-20/21 after fixing
                // AuraFlowRecipe to use SideModels.PileT5XlSpiece (was silently using the wrong embedded
                // Google-T5 vocab — see MODEL_STATUS_IMAGE.md)
                Assets = new ModelAsset[]
                {
                    // fp8_scaled bundles the transformer + Pile-T5-XL text encoder + AuraFlow VAE in one file.
                    new() { Repo = "calcuis/aura", RepoPath = "aura_flow_0.3_fp8_scaled.safetensors",
                        TargetSubdir = "Stable-Diffusion/AuraFlow", Role = "transformer",
                        Sha256 = "1870f8fb113db07f7b43bef85403fd7c7b57c1302603fe9e0bc1d48c3a7936fe" },
                    SideModels.PileT5XlSpiece,
                },
            },
            new CatalogEntry
            {
                // The original AlphaVLLM single-file uses fused attention.qkv keys Lumina2Transformer.LoadWeights
                // doesn't accept (needs split attn.to_q/k/v); the raw diffusers folder is 2 shards with no
                // multi-shard merge support in Lumina2CheckpointConverter (single-file loader only). Use
                // Comfy-Org's single-file bf16 repack instead — same split attn.to_q/k/v keys, one file.
                // Must be the REAL diffusers-format weights (Alpha-VLLM/Lumina-Image-2.0's transformer/ shards) —
                // Lumina2Transformer.LoadWeights needs split attn.to_q/k/v + time_caption_embed.* keys.
                // Comfy-Org's single-file repack (lumina_2_model_bf16.safetensors) ships the ORIGINAL AlphaVLLM
                // naming (t_embedder.*, no time_caption_embed prefix) despite this engine's own prior docstring
                // claiming otherwise — verified 2026-07-21 by inspecting its safetensors header directly; do not
                // reuse it here. Lumina2CheckpointConverter.LoadAndConvert now merges multi-shard diffusers
                // folders (detects a sibling *.safetensors.index.json), so the 2 raw shards work directly.
                Id = "lumina2", Modality = img, DisplayName = "Lumina 2.0", Architecture = "NextDiT (Gemma-2)", Status = ok,
                CliDrivable = true, // `hartsy image -m lumina2` verified end-to-end 2026-07-21 (after fixing the
                // wrong-repack pick + adding multi-shard merge support — see MODEL_STATUS_IMAGE.md)
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Alpha-VLLM/Lumina-Image-2.0", RepoPath = "transformer/config.json",
                        TargetSubdir = "Stable-Diffusion/Lumina2/transformer", Role = "config" },
                    new() { Repo = "Alpha-VLLM/Lumina-Image-2.0", RepoPath = "transformer/diffusion_pytorch_model.safetensors.index.json",
                        TargetSubdir = "Stable-Diffusion/Lumina2/transformer", Role = "config" },
                    new() { Repo = "Alpha-VLLM/Lumina-Image-2.0", RepoPath = "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                        TargetSubdir = "Stable-Diffusion/Lumina2/transformer", Role = "transformer",
                        Sha256 = "132b4d213fdd3cfc14333746fc3eb8bbe6358cd73c3bc95ac4ccec230b97dca3" },
                    new() { Repo = "Alpha-VLLM/Lumina-Image-2.0", RepoPath = "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                        TargetSubdir = "Stable-Diffusion/Lumina2/transformer", Role = "transformer",
                        Sha256 = "b9660a895cdedf3a023b131b9c655c32f7d0cd824d6b3f91f0810812bb592947" },
                    SideModels.Gemma2_2B,
                    SideModels.FluxAe,
                },
            },
            new CatalogEntry
            {
                Id = "ernie-image", Modality = img, DisplayName = "ERNIE-Image", Architecture = "single-stream DiT (Ministral-3B)", Status = ok,
                CliDrivable = true, // `hartsy image -m ernie-image` verified end-to-end 2026-07-21
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/ERNIE-Image", RepoPath = "diffusion_models/ernie-image.safetensors",
                        TargetSubdir = "Stable-Diffusion/ErnieImage", Role = "transformer",
                        Sha256 = "94a35abaa0899cccc34d2e37310abf74a0a714256526117bba782c7eb4eb91c7" },
                    SideModels.Ministral_3_3B,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                Id = "kandinsky5", Modality = img, DisplayName = "Kandinsky 5", Architecture = "DiT (Qwen2.5-VL + CLIP)", Status = ok,
                CliDrivable = true, // `hartsy image -m kandinsky5` verified end-to-end 2026-07-21
                Assets = new ModelAsset[]
                {
                    new() { Repo = "kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers", RepoPath = "transformer/diffusion_pytorch_model.safetensors",
                        TargetSubdir = "Stable-Diffusion/Kandinsky5Lite", TargetName = "kandinsky5_t2i_lite_transformer.safetensors", Role = "transformer",
                        Sha256 = "be7a9e1f002f3aded7bed95dfe664a762e66ce766876f137444aab13ba48b63f" },
                    SideModels.Qwen2_5_VL_7B,
                    SideModels.ClipL,
                    SideModels.FluxAe,
                },
            },
            new CatalogEntry
            {
                Id = "omnigen2", Modality = img, DisplayName = "OmniGen 2", Architecture = "MLLM-based DiT", Status = ok,
                CliDrivable = true, // `hartsy image -m omnigen2` verified end-to-end 2026-07-21
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Omnigen2_ComfyUI_repackaged", RepoPath = "split_files/diffusion_models/omnigen2_fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/OmniGen2", Role = "transformer",
                        Sha256 = "60dbde45107762d164bac463e1cf365e074b377fa843dc90cb2985fb211cd4de" },
                    SideModels.Qwen2_5_VL_3B,
                },
            },
            new CatalogEntry
            {
                Id = "ideogram4", Modality = img, DisplayName = "Ideogram 4", Architecture = "9.3B single-stream DiT", Status = ok,
                // Re-verified 2026-07-21: a bare {"high_level_description":"..."} (this comment's old example)
                // fails Ideogram4Dialect.Validate — it requires compositional_deconstruction.background (non-null)
                // and an elements array; the CLI feeds the prompt string verbatim (no in-process magic-prompt
                // expansion), so an incomplete JSON produces weak/off-schema conditioning. Full required shape:
                // {"high_level_description":"...","style_description":{"aesthetics":"...","lighting":"...",
                // "medium":"...","photo":"..."},"compositional_deconstruction":{"background":"...",
                // "elements":[{"type":"obj","desc":"..."},{"type":"obj","desc":"..."}]}} — confirmed correct output
                // with this full shape (clear astronaut in white spacesuit/helmet on a brown horse).
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Ideogram-4", RepoPath = "diffusion_models/ideogram4_fp8_scaled.safetensors",
                        TargetSubdir = "Stable-Diffusion/Ideogram4", Role = "transformer",
                        Sha256 = "49a946f1b0f8bcf5eab7d3b1ecc7b453c104e034cb1b592032745692724bd306" },
                    SideModels.Qwen3VL_8B,
                    SideModels.Ideogram4Unconditional,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                // Licence: Ideogram 4.6 Non-Commercial. Non-commercial use, or commercial use under US$1M total annual revenue; offering the
                // model to others through an API or hosted service needs a separate agreement with Ideogram, so there is no mirror here. The
                // repository is gated: accept its terms on Hugging Face and set a token, or place the file yourself.
                Id = Recipes.Image.Ideogram4Variants.CatalogId, Modality = img, DisplayName = "Ideogram 4.6 dev", Architecture = "9.3B single-stream DiT with reference images",
                Status = ModelStatus.ValidationPending, CliDrivable = true, HuggingFaceRepo = "ideogram-ai/Ideogram-4.6-dev-Comfy",
                Assets = new ModelAsset[]
                {
                    new() { Repo = "ideogram-ai/Ideogram-4.6-dev-Comfy", RepoPath = "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
                        TargetSubdir = "Stable-Diffusion/Ideogram4", Role = "transformer (gated)",
                        Sha256 = "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af" },
                    SideModels.Qwen3VL_8B_QwenImage21,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                // F-Lite ships as a diffusers folder (no single-file release) — every file is listed so the
                // full folder reconstitutes on disk; FLiteRecipe's ResolveFolderRoot walks up from any file
                // inside dit_model/text_encoder/vae to find the shared root.
                Id = "f-lite", Modality = img, DisplayName = "F-Lite", Architecture = "DiT (Qwen)", Status = ok,
                // Re-verified 2026-07-21: 1024x1024 (this family's native/documented default) reproducibly OOMs
                // on this 24GB 4090 — even in complete isolation with nothing else on the GPU, and even inside
                // the tiled-VAE-decode OOM-recovery path itself (CudaMemory.AllocateAsync inside VaeDecoder's
                // Conv2D). Contradicts the older "warm 61.5s, peak 23.8GB" bench note — that number leaves only
                // ~700MB headroom on a 24564MB card, which real-world CUDA context/allocator overhead eats into;
                // not reproducible here regardless of what else is running. 768x768 succeeds cleanly (clear
                // on-prompt astronaut-on-horse, no artifacts) — use --width 768 --height 768 until this gets a
                // real memory-budget pass (same class of issue as zeta-chroma's 1024 ceiling).
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Freepik/F-Lite", RepoPath = "model_index.json", TargetSubdir = "Stable-Diffusion/F-Lite", Role = "config" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "dit_model/config.json", TargetSubdir = "Stable-Diffusion/F-Lite/dit_model", Role = "config" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "dit_model/diffusion_pytorch_model-00001-of-00002.safetensors", TargetSubdir = "Stable-Diffusion/F-Lite/dit_model", Role = "transformer" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "dit_model/diffusion_pytorch_model-00002-of-00002.safetensors", TargetSubdir = "Stable-Diffusion/F-Lite/dit_model", Role = "transformer" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "dit_model/diffusion_pytorch_model.safetensors.index.json", TargetSubdir = "Stable-Diffusion/F-Lite/dit_model", Role = "config" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "text_encoder/config.json", TargetSubdir = "Stable-Diffusion/F-Lite/text_encoder", Role = "text encoder" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "text_encoder/model-00001-of-00002.safetensors", TargetSubdir = "Stable-Diffusion/F-Lite/text_encoder", Role = "text encoder" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "text_encoder/model-00002-of-00002.safetensors", TargetSubdir = "Stable-Diffusion/F-Lite/text_encoder", Role = "text encoder" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "text_encoder/model.safetensors.index.json", TargetSubdir = "Stable-Diffusion/F-Lite/text_encoder", Role = "config" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "tokenizer/special_tokens_map.json", TargetSubdir = "Stable-Diffusion/F-Lite/tokenizer", Role = "config" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "tokenizer/spiece.model", TargetSubdir = "Stable-Diffusion/F-Lite/tokenizer", Role = "tokenizer" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "tokenizer/tokenizer.json", TargetSubdir = "Stable-Diffusion/F-Lite/tokenizer", Role = "tokenizer" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "tokenizer/tokenizer_config.json", TargetSubdir = "Stable-Diffusion/F-Lite/tokenizer", Role = "config" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "vae/config.json", TargetSubdir = "Stable-Diffusion/F-Lite/vae", Role = "config" },
                    new() { Repo = "Freepik/F-Lite", RepoPath = "vae/diffusion_pytorch_model.safetensors", TargetSubdir = "Stable-Diffusion/F-Lite/vae", Role = "vae" },
                },
            },
            new CatalogEntry
            {
                // Ships as a folder (model.safetensors + llm_config.json + Qwen2 tokenizer files) — every file
                // listed so the full folder reconstitutes; LanceImageRecipe.ResolveLanceFolder walks up from
                // any file inside to find the shared root.
                Id = "lance-image", Modality = img, DisplayName = "Lance (Image)", Architecture = "unified multimodal DiT", Status = ok, // was stale `vp`; MODEL_STATUS_IMAGE.md already records ✅ backbone parity
                CliDrivable = true, // `hartsy image -m lance-image` verified end-to-end 2026-07-21
                Assets = new ModelAsset[]
                {
                    new() { Repo = "bytedance-research/Lance", RepoPath = "Lance_3B/model.safetensors",
                        TargetSubdir = "Stable-Diffusion/Lance/Lance_3B", Role = "transformer",
                        Sha256 = "a2cfed3992486699aa550c1ea9b3519bd19dde475a0992daf2249f2486b268a3" },
                    new() { Repo = "bytedance-research/Lance", RepoPath = "Lance_3B/llm_config.json", TargetSubdir = "Stable-Diffusion/Lance/Lance_3B", Role = "config" },
                    new() { Repo = "bytedance-research/Lance", RepoPath = "Lance_3B/generation_config.json", TargetSubdir = "Stable-Diffusion/Lance/Lance_3B", Role = "config" },
                    new() { Repo = "bytedance-research/Lance", RepoPath = "Lance_3B/tokenizer.json", TargetSubdir = "Stable-Diffusion/Lance/Lance_3B", Role = "tokenizer" },
                    new() { Repo = "bytedance-research/Lance", RepoPath = "Lance_3B/vocab.json", TargetSubdir = "Stable-Diffusion/Lance/Lance_3B", Role = "tokenizer" },
                    new() { Repo = "bytedance-research/Lance", RepoPath = "Lance_3B/merges.txt", TargetSubdir = "Stable-Diffusion/Lance/Lance_3B", Role = "tokenizer" },
                    SideModels.Wan22Vae,
                },
            },
            new CatalogEntry
            {
                // Licence: MIT (model card and repository LICENSE), ungated. Structural: the resolver, the catalog and the
                // CLI mapping exist; the recipe, pipeline and sampler are the next PR, so it is not CLI-drivable yet.
                Id = "ming-image", Modality = img, DisplayName = "Ming-Image 0.2 Design", Architecture = "Z-Image S3-DiT (Ling-mini-2.0 text encoder)",
                Status = ModelStatus.Structural, CliDrivable = false, HuggingFaceRepo = "inclusionAI/Ming-Image-0.2-Design",
                Assets = new ModelAsset[]
                {
                    SideModels.MingImageDit02DesignInt8,
                    SideModels.MingImageTextEncoder02Int8ConvRot,
                    SideModels.MingImageVae,
                },
            },
            new CatalogEntry
            {
                Id = "zimage", Modality = img, DisplayName = "Z-Image Turbo", Architecture = "NextDiT (Qwen3-4B)", Status = ok,
                CliDrivable = true, // `hartsy image -m zimage` verified end-to-end 2026-07-21
                Assets = new ModelAsset[]
                {
                    // TargetSubdir/TargetName point at where this actually landed locally (flat, renamed) rather than the HF repo's own Stable-Diffusion/ZImage/<repo filename> -- see #239 for the HF-side verification.
                    new() { Repo = "mcmonkey/swarm-models", RepoPath = "SwarmUI_Z-Image-Turbo-FP8Mix.safetensors",
                        TargetSubdir = "Stable-Diffusion", TargetName = "z-image-turbo.safetensors", Role = "transformer",
                        Sha256 = "ba92d3705131c8d9b05ca9c6fefe39444d4eb02db16c30aafa9fcf5f85230e06" },
                    SideModels.Qwen3_4B,
                    SideModels.FluxAe,
                },
            },
            new CatalogEntry
            {
                Id = "anima", Modality = img, DisplayName = "Anima", Architecture = "Cosmos-Predict2-2B (T=1)", Status = ok,
                CliDrivable = true, // `hartsy image -m anima --width 512 --height 512` verified end-to-end
                // 2026-07-21 (coherent anime-style output). NOTE: --width 1024 --height 1024 (the recipe's
                // own FamilyDefaults!) hung with zero denoise progress after 5 minutes — likely a real perf/
                // scaling gap at 1024, not investigated further here (out of scope for CLI/catalog wiring;
                // every prior verified run in MODEL_STATUS_IMAGE.md also used 512). Prefer 512 for now.
                Assets = new ModelAsset[]
                {
                    new() { Repo = "circlestone-labs/Anima", RepoPath = "split_files/diffusion_models/anima-base-v1.0.safetensors",
                        TargetSubdir = "Stable-Diffusion/Anima", Role = "transformer",
                        Sha256 = "bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e" },
                    SideModels.Qwen3_0_6B,
                    SideModels.QwenImageVae,
                },
            },
            new CatalogEntry
            {
                Id = "zeta-chroma", Modality = img, DisplayName = "Zeta-Chroma", Architecture = "Chroma-derivative DiT (Qwen3-4B)", Status = ok,
                CliDrivable = true, // `hartsy image -m zeta-chroma --width 768 --height 768` verified end-to-end
                // 2026-07-21. NOTE: --width 1024 --height 1024 (this recipe's own FamilyDefaults!) deterministically
                // VRAM-OOMs at step 49/50 on this 24GB GPU (same exact allocation size, twice) — pixel-space (no
                // VAE downsampling) activations are just too large at 1024 here. Prefer 768 on 24GB cards.
                Assets = new ModelAsset[]
                {
                    new() { Repo = "lodestones/Zeta-Chroma", RepoPath = "zeta-chroma-base-x0-pixel-no-dino.safetensors",
                        TargetSubdir = "Stable-Diffusion/ZetaChroma", Role = "transformer",
                        Sha256 = "f405438286b72d9541a761c7c6de987ab37fd76bb951f4171be0da318f54b914" },
                    SideModels.Qwen3_4B,
                    // No VAE — Zeta-Chroma is pixel-space like Chroma Radiance.
                },
            },
            new CatalogEntry
            {
                // Deliberately points at the EDIT checkpoint, not a "base" one: verified 2026-07-21 that the
                // edit transformer runs cleanly as plain T2I when no reference image is passed (same base
                // architecture, edit conditioning slots simply unused) — a genuine Base/Turbo fp8 file also
                // exists at this repo (boogu_image_base_fp8_scaled.safetensors) if a cleaner separation is
                // ever wanted, but this is what was actually verified end-to-end here.
                Id = "boogu", Modality = img, DisplayName = "Boogu Image", Architecture = "single-stream DiT (Qwen3-VL-8B + Flux VAE)", Status = ok,
                CliDrivable = true, // `hartsy image --model-path <edit-fp8-scaled> -m boogu` verified end-to-end
                // 2026-07-21; the local file's sha256 didn't byte-match this repo's current upload (~18MB size
                // delta — likely a re-save/version bump upstream), so Sha256 is left unpinned pending a fresh
                // download + re-verify rather than pin a hash that would reject a legitimate current download.
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Boogu-Image", RepoPath = "diffusion_models/boogu_image_edit_fp8_scaled.safetensors",
                        TargetSubdir = "Stable-Diffusion/Boogu", Role = "transformer" },
                    SideModels.Qwen3VL_8B,
                    SideModels.FluxAe,
                },
            },
            new CatalogEntry
            {
                Id = "lens", Modality = img, DisplayName = "Lens · Lens-Turbo", Architecture = "48-layer MoE DiT (Microsoft Lens)", Status = ok,
                CliDrivable = true, // `hartsy image -m lens` verified end-to-end 2026-07-21 (Turbo, 4 steps)
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/Lens", RepoPath = "diffusion_models/lens_turbo_bf16.safetensors",
                        TargetSubdir = "Stable-Diffusion/Lens", Role = "transformer",
                        Sha256 = "a9fc0e27261d9199d4e46e573a6b247f3cd94beec0241e61ae9eaee5ae9ef7c9" },
                    SideModels.LensGptOss20b,
                    SideModels.Flux2Vae,
                },
            },
            new CatalogEntry
            {
                Id = "krea2",
                Modality = img,
                DisplayName = "Krea 2 Turbo",
                Architecture = "Krea2 DiT (Qwen3-VL-4B + Qwen-Image VAE)",
                Status = ok,
                CliDrivable = true, // `hartsy image -m krea2` verified end-to-end 2026-07-20: transformer asset
                // resolved on disk, side models auto-resolved, coherent 1024x1024 photoreal fox output
                // Side models come straight from SideModels — the same SHA-256-pinned entries Krea2Recipe
                // downloads — so the catalog can never disagree with what the engine actually loads. Only the
                // transformer is spelled out here: it is the checkpoint itself and has no SideModels entry.
                Assets = new ModelAsset[]
                {
                    // TargetSubdir has a /Turbo segment: this repo also ships krea2_raw_* (a separate Base
                    // checkpoint under a sibling catalog id some day), so the turbo/raw split keeps them from
                    // landing in the same folder under the same ambiguous "which variant is this" name.
                    new() { Repo = "Comfy-Org/Krea-2", RepoPath = "diffusion_models/krea2_turbo_fp8_scaled.safetensors", TargetSubdir = "Stable-Diffusion/Krea2/Turbo", Role = "transformer",
                        Sha256 = "eb4dd8c612cfd10f64f25b057e6e6bbcb5737c94a7372177e456dbf7579502f1" },
                    SideModels.Qwen3VL_4B,
                    SideModels.QwenImageVae,
                },
            },
            // Mage-Flow (Microsoft, 4B NR-MMDiT). Reuses the Qwen-Image DiT (MageFlow preset) + Qwen3-VL-4B encoder;
            // bespoke 128-ch one-step MageVAE. Status ValidationPending — built + compiles but only GPU-verifiable
            // (~8.5B bf16; run an fp8/GGUF DiT via --model-path on a 12GB card). Official transformer is bf16.
            new CatalogEntry
            {
                Id = "mage-flow",
                Modality = img,
                DisplayName = "Mage-Flow (T2I)",
                Architecture = "NR-MMDiT dual-stream (Qwen3-VL-4B + MageVAE)",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "microsoft/Mage-Flow", RepoPath = "transformer/diffusion_pytorch_model.safetensors",
                        TargetSubdir = "Stable-Diffusion/MageFlow", Role = "transformer" },
                    SideModels.Qwen3VL_4B,
                    SideModels.MageVae,
                },
            },

            // LongCat-Image (Meituan, 6B). The Flux block structure with Qwen2.5-VL-7B conditioning: FluxTransformer (FluxConfig.LongCatImage),
            // the fp8 Qwen2.5-VL file Qwen-Image reads, and the Flux.1 VAE. Licence: Apache-2.0 on every Meituan repo and on Comfy-Org's
            // repack (HF card metadata, 2026-12-09); Qwen2.5-VL's own licence was not checked. The transformer is bf16 (12.5 GB), so a 12 GB
            // card streams its blocks. Pinned to Comfy-Org/LongCat-Image at d49457a3.
            new CatalogEntry
            {
                Id = "longcat-image",
                Modality = img,
                DisplayName = "LongCat-Image (T2I)",
                Architecture = "Flux-style DiT, 10 double + 20 single blocks (Qwen2.5-VL-7B + Flux VAE)",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/LongCat-Image", RepoPath = "split_files/diffusion_models/longcat_image_bf16.safetensors",
                        TargetSubdir = "Stable-Diffusion/LongCat-Image", Role = "transformer",
                        Sha256 = "7c83c314a3d879d43e5700072033256000f46a56900ae48b209a77ac1921488b" },
                    SideModels.Qwen25Vl7BHunyuan,
                    SideModels.FluxAe,
                },
            },

            // LongCat-Image-Edit and Edit-Turbo: the same DiT with reference editing (the image's VAE latents behind the target tokens and its
            // Qwen2.5-VL vision tokens in the prompt). Apache-2.0 like the base. Pinned to Comfy-Org/LongCat-Image at d49457a3.
            new CatalogEntry
            {
                Id = "longcat-image-edit",
                Modality = img,
                DisplayName = "LongCat-Image-Edit",
                Architecture = "Flux-style DiT, 10 double + 20 single blocks (Qwen2.5-VL-7B + Flux VAE), reference editing",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/LongCat-Image", RepoPath = "split_files/diffusion_models/longcat_image_edit_bf16.safetensors",
                        TargetSubdir = "Stable-Diffusion/LongCat-Image", Role = "transformer",
                        Sha256 = "8e65ba6ab2f6b323c1619347cd681e4ff78a017b608c82c7bf30f1d125925fab" },
                    SideModels.Qwen25Vl7BHunyuan,
                    SideModels.FluxAe,
                },
            },
            new CatalogEntry
            {
                Id = "longcat-image-edit-turbo",
                Modality = img,
                DisplayName = "LongCat-Image-Edit-Turbo",
                Architecture = "Flux-style DiT, 10 double + 20 single blocks (Qwen2.5-VL-7B + Flux VAE), reference editing, 8-step distilled",
                Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/LongCat-Image", RepoPath = "split_files/diffusion_models/longcat_image_edit_turbo_bf16.safetensors",
                        TargetSubdir = "Stable-Diffusion/LongCat-Image", Role = "transformer",
                        Sha256 = "985119e16854831d1f75d9d141ab4e5af4a643b35abc396593a95654e0b4cd3d" },
                    SideModels.Qwen25Vl7BHunyuan,
                    SideModels.FluxAe,
                },
            },

            // Transcription — repos/files below are exactly what SttCatalog's descriptors (src/HartsyInference.Engine/
            // Audio/Stt/SttCatalog.cs) already resolve; Assets here only drive the CLI's pre-download confirm prompt
            // (see ModelAcquisition.EnsureAudioAssetsPresent) — the real fetch always goes through the engine's own
            // AudioModelCache regardless, so a missed sidecar file just downloads silently during generation.
            E("whisper", stt, "Whisper (tiny → large-v3)", "encoder-decoder", ok, cli: true),
            new CatalogEntry
            {
                Id = "sheetsage2", Modality = stt, DisplayName = "SheetSage2 (audio → score)",
                Architecture = "Conformer encoder + score decoder", Status = ok,
                CliDrivable = true, // `hartsy transcribe -m sheetsage2` — writes ABC, not words; SttCatalog "sheetsage2"
                Assets = new ModelAsset[]
                {
                    // Cached under the YuE2 repo it ships in, so a machine that already generates with YuE2
                    // does not fetch a second copy. CC BY-NC 4.0.
                    new() { Repo = "Comfy-Org/YuE2", RepoPath = "audio_encoders/sheetsage2_bf16.safetensors", TargetSubdir = "Audio/SheetSage2", Role = "encoder-decoder", AudioCategory = "music" },
                },
            },
            E("moonshine", stt, "Moonshine", "encoder-decoder", ok, cli: true),
            new CatalogEntry
            {
                Id = "coheretranscribe", Modality = stt, DisplayName = "Cohere Transcribe 2 (2B)", Architecture = "Conformer encoder + decoder", Status = ok,
                // `hartsy transcribe -m coheretranscribe` (2B) or `-m coheretranscribe:nano`; 14 languages, Apache-2.0, pinned by commit and file digest.
                // Word timestamps (--timestamps, and aligning a known text with --align-text, which takes one 35 s chunk and assumes the text is in the audio) come from two alignment heads in the checkpoint; the model does not report the language it detected.
                // Verified 2026-12-16 (RTX 3060, exact GEMMs): 56/56 transcripts and every word time equal upstream's (except 5 ja/zh words one frame off) on 28 clips in 14 languages, a 62 s clip through two chunks equal to the word; see MODEL_STATUS_AUDIO.
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "CohereLabs/cohere-transcribe-2.0", Revision = "e7a14c47621a0b2f905fe22e42f601ac0e218201", RepoPath = "model.safetensors", TargetSubdir = "Audio/CohereTranscribe", Role = "encoder-decoder", Sha256 = "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30" },
                },
            },
            new CatalogEntry
            {
                Id = "coheretranscribenano", Modality = stt, DisplayName = "Cohere Transcribe 2 nano", Architecture = "Conformer encoder + decoder", Status = vp,
                // Stays ValidationPending: transcripts (28/28) and every stage including both alignment heads match upstream, but the nano's own word times were not compared with upstream's nano output.
                // The 0.9 GB sibling of coheretranscribe, with its own entry so that neither downloads the other. `-m coheretranscribe:nano` is the same model.
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "CohereLabs/cohere-transcribe-2.0-nano", Revision = "d99838e261282b5198596c33d7a106ca66230ff0", RepoPath = "model.safetensors", TargetSubdir = "Audio/CohereTranscribe/nano", Role = "encoder-decoder (nano)", Sha256 = "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14" },
                },
            },
            new CatalogEntry
            {
                Id = "distilwhisper", Modality = stt, DisplayName = "distil-whisper", Architecture = "encoder-decoder (distilled)", Status = ok,
                // Bare `-m distilwhisper` resolves to distil-large-v3.5 (same shape as v3 — the .5 is a
                // longer-trained release), recognized by WhisperPipeline.InferConfig since 2026-07-24.
                CliDrivable = true, // `hartsy transcribe -m distilwhisper` (or :v3/:v2/:medium/:small) — SttCatalog "distilwhisper"
                Assets = new ModelAsset[]
                {
                    new() { Repo = "distil-whisper/distil-large-v3", RepoPath = "model.safetensors", TargetSubdir = "Audio/DistilWhisper", Role = "encoder-decoder" },
                },
            },
            new CatalogEntry
            {
                Id = "moonshinestreaming", Modality = stt, DisplayName = "Moonshine (2nd-gen streaming)", Architecture = "sliding-window encoder-decoder", Status = ok,
                CliDrivable = true, // `hartsy transcribe -m moonshinestreaming` — SttCatalog "moonshinestreaming"; full-utterance batch, not true chunked streaming yet
                Assets = new ModelAsset[]
                {
                    new() { Repo = "UsefulSensors/moonshine-streaming-tiny", RepoPath = "model.safetensors", TargetSubdir = "Audio/MoonshineStreaming", Role = "encoder-decoder" },
                },
            },
            new CatalogEntry
            {
                Id = "kyutaistt", Modality = stt, DisplayName = "Kyutai STT (1B / 2.6B)", Architecture = "Helium LM + Mimi codec", Status = ok,
                CliDrivable = true, // `hartsy transcribe -m kyutaistt` — SttCatalog "kyutaistt"; input decoded at 24 kHz
                Assets = new ModelAsset[]
                {
                    new() { Repo = "kyutai/stt-1b-en_fr-trfs", RepoPath = "model.safetensors", TargetSubdir = "Audio/KyutaiStt", Role = "backbone + mimi codec" },
                    new() { Repo = "kyutai/stt-1b-en_fr", RepoPath = "tokenizer_en_fr_audio_8000.model", TargetSubdir = "Audio/KyutaiStt", Role = "tokenizer" },
                },
            },
            new CatalogEntry
            {
                Id = "whisperstreaming", Modality = stt, DisplayName = "Whisper Streaming (LocalAgreement-2)", Architecture = "encoder-decoder (streamed)", Status = ok,
                CliDrivable = true, // `hartsy transcribe -m whisperstreaming` — SttCatalog "whisperstreaming"; same weights as whisper, driven through the stabilizer
                Assets = new ModelAsset[]
                {
                    new() { Repo = "openai/whisper-base", RepoPath = "model.safetensors", TargetSubdir = "Audio/Whisper", Role = "encoder-decoder" },
                },
            },

            // Text-to-speech — repos/files below mirror TtsCatalog's descriptors (src/HartsyInference.Engine/Audio/
            // Tts/**); the gated-repo audit (memory audiolab-gated-repo-audit, 2026-07-16) already vetted every one
            // of these as non-gated or on a non-gated mirror. Clone-only models need `--reference <wav>` (some also
            // `--ref-text`); see SpeechCommand's help.
            E("piper", tts, "Piper (en_US-lessac-medium, …)", "VITS + espeak phonemes", ok, cli: true),
            new CatalogEntry
            {
                Id = "kokoro", Modality = tts, DisplayName = "Kokoro-82M", Architecture = "StyleTTS-family vocoder", Status = ok,
                CliDrivable = true, // `hartsy speak -m kokoro` — TtsCatalog "kokoro"; voice packs fetch per `--voice` (default af_heart)
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Hartsy/kokoro-82m-safetensors", RepoPath = "kokoro-82m.safetensors", TargetSubdir = "Audio/Kokoro", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                Id = "bark", Modality = tts, DisplayName = "Bark", Architecture = "GPT-style TTS", Status = ok,
                CliDrivable = true, // `hartsy speak -m bark` — TtsCatalog "bark" (3-stage GPT cascade + EnCodec 24 kHz)
                Assets = new ModelAsset[]
                {
                    new() { Repo = "suno/bark", RepoPath = "model.safetensors", TargetSubdir = "Audio/Bark", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                Id = "styletts2", Modality = tts, DisplayName = "StyleTTS2", Architecture = "style-diffusion TTS", Status = ok,
                CliDrivable = true, // `hartsy speak -m styletts2 --reference <wav>` — TtsCatalog "styletts2"; clone from a reference clip
                Assets = new ModelAsset[]
                {
                    new() { Repo = "yl4579/StyleTTS2-LibriTTS", RepoPath = "Models/LibriTTS/epochs_2nd_00020.pth", TargetSubdir = "Audio/StyleTts2", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                Id = "sparktts", Modality = tts, DisplayName = "Spark-TTS", Architecture = "Qwen2.5-0.5B LM + BiCodec", Status = ok,
                CliDrivable = true, // `hartsy speak -m sparktts` — TtsCatalog key is "sparktts" (no hyphen; AudioModelSelector matches the catalog Id literally, case-insensitive only); controllable mode (gender/speed), no cloning yet
                Assets = new ModelAsset[]
                {
                    new() { Repo = "SparkAudio/Spark-TTS-0.5B", RepoPath = "model.safetensors", TargetSubdir = "Audio/SparkTts", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                Id = "cosyvoice", Modality = tts, DisplayName = "CosyVoice 2", Architecture = "Qwen LM + OT-CFM flow", Status = ok,
                // Verified 2026-07-21: `--reference` ALONE (no --ref-text) produced garbled, non-word-correct output
                // ("And a tall fall, tear, tape, tape." for a plain test sentence) — CosyVoiceModel accepts an empty
                // RefText without throwing, but zero-shot quality clearly depends on it. With --ref-text set to the
                // reference clip's real transcript, output was word-perfect. Always pass both for this model.
                CliDrivable = true, // `hartsy speak -m cosyvoice --reference <wav> --ref-text "<transcript>"` — TtsCatalog "cosyvoice"; zero-shot clone, ref-text effectively required for quality
                Assets = new ModelAsset[]
                {
                    new() { Repo = "FunAudioLLM/CosyVoice2-0.5B", RepoPath = "llm.pt", TargetSubdir = "Audio/CosyVoice", Role = "transformer" },
                    new() { Repo = "FunAudioLLM/CosyVoice2-0.5B", RepoPath = "flow.pt", TargetSubdir = "Audio/CosyVoice", Role = "flow decoder" },
                    new() { Repo = "FunAudioLLM/CosyVoice2-0.5B", RepoPath = "hift.pt", TargetSubdir = "Audio/CosyVoice", Role = "vocoder" },
                    new() { Repo = "ResembleAI/chatterbox", RepoPath = "s3gen.safetensors", TargetSubdir = "Audio/CosyVoice", Role = "s3 tokenizer + CAM++" },
                },
            },
            new CatalogEntry
            {
                Id = "vibevoice", Modality = tts, DisplayName = "VibeVoice", Architecture = "diffusion TTS", Status = ok,
                CliDrivable = true, // `hartsy speak -m vibevoice --reference <wav>` — re-verified 2026-07-21: a
                // 2026-07-21 pass had flagged this BROKEN ("[Hindi]"/non-English babble via Whisper on the same
                // jfk.wav reference), but re-testing did NOT reproduce it — 3 independent prompts (short pangram,
                // long multi-sentence, and a third unrelated paragraph) with the same reference all transcribed
                // Whisper word-perfect (only trivial "a/the", "morning/evening"-class mishears). `git log` on the
                // VibeVoice sources shows no change since the 07-17 perf pass except a namespace rename — no
                // regression found. Root cause of the original failure is unknown (not reproduced, so not
                // diagnosable); treat as a one-off unless it recurs.
                Assets = new ModelAsset[]
                {
                    new() { Repo = "microsoft/VibeVoice-1.5B", RepoPath = "model-00001-of-00003.safetensors", TargetSubdir = "Audio/VibeVoice", Role = "transformer" },
                    new() { Repo = "microsoft/VibeVoice-1.5B", RepoPath = "model-00002-of-00003.safetensors", TargetSubdir = "Audio/VibeVoice", Role = "transformer" },
                    new() { Repo = "microsoft/VibeVoice-1.5B", RepoPath = "model-00003-of-00003.safetensors", TargetSubdir = "Audio/VibeVoice", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                Id = "vibevoice:realtime", Modality = tts, DisplayName = "VibeVoice-Realtime-0.5B", Architecture = "split-LM diffusion TTS", Status = ok,
                CliDrivable = true, // `hartsy speak -m vibevoice:realtime --reference <wav>` — single-speaker, low-latency
                // streaming variant, architecturally distinct from VibeVoice 1.5B/7B (split 4-layer text encoder +
                // 20-layer TTS backbone, binary EOS classifier, no lm_head at all). Zero-shot voice cloning from a
                // reference clip is a HartsyInference-side adaptation, not upstream's own mechanism — see
                // VibeVoiceStreamingPipeline's class doc.
                Assets = new ModelAsset[]
                {
                    new() { Repo = "microsoft/VibeVoice-Realtime-0.5B", RepoPath = "model.safetensors", TargetSubdir = "Audio/VibeVoiceRealtime", Role = "transformer" },
                    new() { Repo = "microsoft/VibeVoice-Realtime-0.5B", RepoPath = "config.json", TargetSubdir = "Audio/VibeVoiceRealtime", Role = "config" },
                },
            },
            new CatalogEntry
            {
                Id = "fishspeech", Modality = tts, DisplayName = "Fish-Speech 1.5", Architecture = "DualAR + tiktoken", Status = ok,
                CliDrivable = true, // `hartsy speak -m fishspeech` — TtsCatalog key is "fishspeech" (no hyphen); was "fish-speech" here before, which never resolved
                Assets = new ModelAsset[]
                {
                    new() { Repo = "fishaudio/fish-speech-1.5", RepoPath = "model.pth", TargetSubdir = "Audio/FishSpeech", Role = "transformer" },
                    new() { Repo = "fishaudio/fish-speech-1.5", RepoPath = "firefly-gan-vq-fsq-8x1024-21hz-generator.pth", TargetSubdir = "Audio/FishSpeech", Role = "codec" },
                },
            },
            new CatalogEntry
            {
                // Fish Audio S2 Pro: Dual-AR (36L slow + 4L fast over 10 codebooks) + ModifiedDAC decoder. Fish Audio
                // Research License (non-commercial). Components match the official code; one real-weight CPU run transcribed
                // word-exact (Whisper base.en). Reference-voice cloning needs the clip's exact transcript; one short live Swarm run (2026-10-06); no GPU run yet.
                Id = "fishaudio", Modality = tts, DisplayName = "Fish Audio S2 Pro", Architecture = "Dual-AR + ModifiedDAC", Status = vp,
                CliDrivable = true, // `hartsy speak -m fishaudio`
                Assets = new ModelAsset[]
                {
                    new() { Repo = "fishaudio/s2-pro", RepoPath = "model-00001-of-00002.safetensors", TargetSubdir = "Audio/FishAudioS2", Role = "transformer" },
                    new() { Repo = "fishaudio/s2-pro", RepoPath = "model-00002-of-00002.safetensors", TargetSubdir = "Audio/FishAudioS2", Role = "transformer" },
                    new() { Repo = "fishaudio/s2-pro", RepoPath = "model.safetensors.index.json", TargetSubdir = "Audio/FishAudioS2", Role = "config" },
                    new() { Repo = "fishaudio/s2-pro", RepoPath = "codec.pth", TargetSubdir = "Audio/FishAudioS2", Role = "codec" },
                    new() { Repo = "fishaudio/s2-pro", RepoPath = "tokenizer.json", TargetSubdir = "Audio/FishAudioS2", Role = "tokenizer" },
                },
            },
            new CatalogEntry
            {
                // Fish Audio Drama 3: Qwen3.5-MoE 35B-A3B + codebook tower over 10 codebooks + S2's ModifiedDAC. Fish Audio Community
                // License v1.0 (commercial use below USD 500k annual revenue; no Hosted Services; no voice imitation without consent).
                // `hartsy speak -m fishaudio-drama3` (FP8 experts → Q8_0), `:int4` (GPTQ → Q4_0), `:bf16`
                // / `:q8` / `:q6` / `:q5` / `:q4` re-quantize once into a disk cache. Matches the official fish_omni modules on a tiny
                // checkpoint; no real-weight or GPU run yet. The shards are read from the index on first use (their names are pinned
                // here once a run records them), and the codec comes from S2 Pro when the build does not ship one.
                Id = "fishaudio-drama3", Modality = tts, DisplayName = "Fish Audio Drama 3", Architecture = "Qwen3.5-MoE + codebook tower + ModifiedDAC",
                Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "fishaudio/drama-3", RepoPath = "model.safetensors.index.json", TargetSubdir = "Audio/FishAudioDrama3", Role = "transformer index" },
                    new() { Repo = "fishaudio/drama-3", RepoPath = "config.json", TargetSubdir = "Audio/FishAudioDrama3", Role = "config" },
                    new() { Repo = "fishaudio/drama-3", RepoPath = "tokenizer.json", TargetSubdir = "Audio/FishAudioDrama3", Role = "tokenizer" },
                    new() { Repo = "fishaudio/s2-pro", RepoPath = "codec.pth", TargetSubdir = "Audio/FishAudioS2", Role = "codec" },
                },
            },
            new CatalogEntry
            {
                // Haru-4B (higurashi-ai/Haru-4B @ 8d6e83bc): full-duplex speech-to-speech. A Qwen3.5-4B trunk reads the user's audio and its own
                // text and audio every 133 ms; the VibeVoice acoustic codec and a one-step MeanFlow head carry the audio. Pretrained base
                // model: no instructions, no tools. Weights and code Apache-2.0; the codec is the MIT VibeVoice tokenizer, whose card forbids
                // voice impersonation without recorded consent and real-time voice conversion. `hartsy duplex -m haru:q8` answers a recording
                // (`:q8`, `:q6`, `:q5`, `:q4` convert the language model once into a disk cache; native BF16 is 10.5 GB). Matches the upstream PyTorch
                // model on the CPU backend with the released weights; Q8_0 on the 3060 answers coherently (Whisper-checked), the K-quants did not.
                Id = "haru", Modality = tts, DisplayName = "Haru-4B", Architecture = "Qwen3.5-4B + VibeVoice codec + MeanFlow head (full duplex)",
                Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "higurashi-ai/Haru-4B", RepoPath = "config.json", TargetSubdir = "Audio/Haru", Role = "config", Sha256 = "ff29b2dab25780d33fe1ea8efc3d1364d31e7bef95b0b08514b935305ba2f427" },
                    new() { Repo = "higurashi-ai/Haru-4B", RepoPath = "tokenizer.json", TargetSubdir = "Audio/Haru", Role = "tokenizer", Sha256 = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523" },
                    new() { Repo = "higurashi-ai/Haru-4B", RepoPath = "model.safetensors", TargetSubdir = "Audio/Haru", Role = "weights", Sha256 = "ad2c3534ef6bd88525e22e5da3ac4fb739368406bf3b1c852cbafbade647c0fa" },
                },
            },
            new CatalogEntry
            {
                // Haru-122B A10B Preview (OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF @ 36b30b10): Haru's full-duplex speech-to-speech
                // model on a 48-layer Qwen3.5 mixture-of-experts trunk, a Japanese-pruned bank of 160 experts (or 192: `haru-122b:192e`) with a trained
                // router bias, the experts stored as GGUF NVFP4. Weights and code Apache-2.0; the codec is the MIT VibeVoice tokenizer, whose card forbids
                // voice impersonation without recorded consent and real-time voice conversion. The experts stay packed and mapped from the file and a
                // CUDA expert cache holds the ones routed most (about 53 GB on disk, 38 GiB of it experts); it needs a CUDA device and refuses any other
                // backend with the memory it would take. Matches the upstream PyTorch modules on a tiny checkpoint of the same structure (CPU, F32).
                Id = "haru-122b", Modality = tts, DisplayName = "Haru-122B A10B Preview", Architecture = "Qwen3.5-MoE 122B-A10B (NVFP4 experts) + VibeVoice codec + MeanFlow head (full duplex)",
                Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF", Revision = "36b30b108f1a864a13826b95a72dbe7d61132763", RepoPath = "config.json", TargetSubdir = "Audio/Haru122b", Role = "config", Sha256 = "0af8c11820138528b1b596f8dbf90f5b4e696f1343270e8869e6718c5ee1cbe0" },
                    new() { Repo = "OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF", Revision = "36b30b108f1a864a13826b95a72dbe7d61132763", RepoPath = "codec.safetensors", TargetSubdir = "Audio/Haru122b", Role = "codec", Sha256 = "18ba7d8e48034f7ffc5ecd91c95f1d1756d17bca4c0593644143ad556a3222f3" },
                    new() { Repo = "OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF", Revision = "36b30b108f1a864a13826b95a72dbe7d61132763", RepoPath = "160e/Haru-122B-A10B-Preview-NVFP4-audio.safetensors", TargetSubdir = "Audio/Haru122b", Role = "audio", Sha256 = "e1b7ab92cae51169d61e71d05f919a817dacd0eba6db3108a35b9951d2d76c78" },
                    new() { Repo = "OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF", Revision = "36b30b108f1a864a13826b95a72dbe7d61132763", RepoPath = "160e/Haru-122B-A10B-Preview-NVFP4-JA-160e-00002-of-00002.gguf", TargetSubdir = "Audio/Haru122b", Role = "weights", Sha256 = "0b3e955e8a32f82055085e7040cf7d6610b6305c58a6f17144482229319e94c0" },
                    new() { Repo = "OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF", Revision = "36b30b108f1a864a13826b95a72dbe7d61132763", RepoPath = "160e/Haru-122B-A10B-Preview-NVFP4-JA-160e-00001-of-00002.gguf", TargetSubdir = "Audio/Haru122b", Role = "weights", Sha256 = "ece22ef9bbd0bdb9eb664efc2d6c74c1b9bdb5daa295d54c4a76fbe133a752a0" },
                },
            },
            new CatalogEntry
            {
                // Breeze TTS 2 (BreezeBlue): T5Gemma2 text encoder + Qwen3 backbone + depth decoder + Qwen3-TTS-Tokenizer-12Hz
                // vocoder. Voice clone / design / direction. Research and non-commercial weights.
                Id = "breeze", Modality = tts, DisplayName = "Breeze TTS 2", Architecture = "T5Gemma2 + Qwen3 backbone + depth decoder", Status = st,
                CliDrivable = true, // `hartsy speak -m breeze`
                Assets = new ModelAsset[]
                {
                    new() { Repo = "BreezeBlue/Breeze-TTS-2", RepoPath = "model-00001-of-00002.safetensors", TargetSubdir = "Audio/BreezeTts2", Role = "transformer" },
                    new() { Repo = "BreezeBlue/Breeze-TTS-2", RepoPath = "model-00002-of-00002.safetensors", TargetSubdir = "Audio/BreezeTts2", Role = "transformer" },
                    new() { Repo = "BreezeBlue/Breeze-TTS-2", RepoPath = "model.safetensors.index.json", TargetSubdir = "Audio/BreezeTts2", Role = "config" },
                    new() { Repo = "BreezeBlue/Breeze-TTS-2", RepoPath = "audio_tokenizer/model.safetensors", TargetSubdir = "Audio/BreezeTts2", Role = "codec" },
                    new() { Repo = "BreezeBlue/Breeze-TTS-2", RepoPath = "audio_tokenizer/config.json", TargetSubdir = "Audio/BreezeTts2", Role = "config" },
                    new() { Repo = "BreezeBlue/Breeze-TTS-2", RepoPath = "tokenizer.json", TargetSubdir = "Audio/BreezeTts2", Role = "tokenizer" },
                },
            },
            new CatalogEntry
            {
                // Cloudflare Clef-Flash (Apache-2.0): Qwen3.5-9B backbone plus a joint schema head; text-only here (no image/video).
                // API: POST /v1/systemone. The release directory is the model path.
                Id = "clef-flash", Modality = Modality.Decision, DisplayName = "Clef-Flash (typed decisions)",
                Architecture = "Qwen3.5 hybrid backbone + joint schema head", Status = st, CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "model-00001-of-00004.safetensors", TargetSubdir = "Decision/clef-flash", Role = "transformer" },
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "model-00002-of-00004.safetensors", TargetSubdir = "Decision/clef-flash", Role = "transformer" },
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "model-00003-of-00004.safetensors", TargetSubdir = "Decision/clef-flash", Role = "transformer" },
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "model-00004-of-00004.safetensors", TargetSubdir = "Decision/clef-flash", Role = "transformer" },
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "model.safetensors.index.json", TargetSubdir = "Decision/clef-flash", Role = "config" },
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "joint_head.safetensors", TargetSubdir = "Decision/clef-flash", Role = "head" },
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "joint_head_config.json", TargetSubdir = "Decision/clef-flash", Role = "config" },
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "config.json", TargetSubdir = "Decision/clef-flash", Role = "config" },
                    new() { Repo = "Cloudflare/clef-flash", RepoPath = "tokenizer.json", TargetSubdir = "Decision/clef-flash", Role = "tokenizer" },
                },
            },
            new CatalogEntry
            {
                // NVIDIA Nemotron 3.5 Decision 8B NVFP4 (OpenMDW-1.1; LICENSE and NOTICE travel with the weights, derived from Nemotron-Labs-Diffusion-8B under the NVIDIA Nemotron
                // Open Model License, on Ministral-3-8B, Apache-2.0): a bidirectional Ministral-3 trunk (YaRN, is_causal false) that answers choice, score and boolean questions
                // with label probabilities, not text. API: POST /v1/systemone. The release directory is the model path; reads over 16,384 tokens are refused.
                Id = "nemotron-decision-8b", Modality = Modality.Decision, DisplayName = "Nemotron 3.5 Decision 8B NVFP4 (typed decisions; on the CPU it needs about 30 GB of free RAM)",
                Architecture = "bidirectional Ministral-3 trunk, FP8 + NVFP4, label readout", Status = st, CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", RepoPath = "model.safetensors", Revision = NemotronDecisionRevision, TargetSubdir = "Decision/Nemotron-Decision-8B-NVFP4", Role = "transformer",
                        Sha256 = "a2da22b9a29275b583ada99ddbf7022c9d8c142c37a917c53ad1d7fb4db2c443" },
                    new() { Repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", RepoPath = "config.json", Revision = NemotronDecisionRevision, TargetSubdir = "Decision/Nemotron-Decision-8B-NVFP4", Role = "config",
                        Sha256 = "3ee129cde6d52b14ac8c2f6b24604cefa72b5d2d3932ffdf1bc59797e214d194" },
                    new() { Repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", RepoPath = "decision.json", Revision = NemotronDecisionRevision, TargetSubdir = "Decision/Nemotron-Decision-8B-NVFP4", Role = "config",
                        Sha256 = "8bc641b0cb55b7417fe3837bb5ac9d66b017bd8b58241c5bbcd7e8b0165a9bdc" },
                    new() { Repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", RepoPath = "tokenizer.json", Revision = NemotronDecisionRevision, TargetSubdir = "Decision/Nemotron-Decision-8B-NVFP4", Role = "tokenizer",
                        Sha256 = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7" },
                    new() { Repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", RepoPath = "LICENSE", Revision = NemotronDecisionRevision, TargetSubdir = "Decision/Nemotron-Decision-8B-NVFP4", Role = "licence",
                        Sha256 = "2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df" },
                    new() { Repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", RepoPath = "NOTICE", Revision = NemotronDecisionRevision, TargetSubdir = "Decision/Nemotron-Decision-8B-NVFP4", Role = "licence",
                        Sha256 = "26947ba8f9a8b3c1195d8e29b90f5d62e19634c6b7441e9d0fe094257469842d" },
                },
            },
            new CatalogEntry
            {
                Id = "f5", Modality = tts, DisplayName = "F5-TTS", Architecture = "voice cloning, flow-matching DiT", Status = ok,
                CliDrivable = true, // `hartsy speak -m f5 --reference <wav> --ref-text "..."` — TtsCatalog key is "f5" (was "f5-tts" here before, which never resolved); clone-only, needs both
                Assets = new ModelAsset[]
                {
                    new() { Repo = "SWivid/F5-TTS", RepoPath = "F5TTS_Base/model_1200000.safetensors", TargetSubdir = "Audio/F5Tts", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                // `hartsy speak -m auk --reference <wav> "text"` (zero-shot clone) or `-m auk --instruction "<voice description>"
                // --duration <s> "text"`; `-m auk:flash` is the 4-step distilled DiT (nfe/cfg locked). Only Qwen2.5-Omni-3B
                // shards 1 and 2 are listed: the thinker text LM and audio tower are the only tensors AuK reads. LICENSE: the
                // Omni encoder is under the Qwen Research License (not Apache-2.0) — see Qwen/Qwen2.5-Omni-3B on the hub.
                Id = "auk", Modality = tts, DisplayName = "AuK / AuK-Flash", Architecture = "instruction flow-matching DiT + Qwen2.5-Omni encoder", Status = st,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "tencent/AuK", RepoPath = "auk_base.safetensors", TargetSubdir = "Audio/AuK", Role = "transformer",
                        Sha256 = "29c65c0c6045e8d8fb454019f99c9680508f553fc98fa143feaca3711d0b8614" },
                    new() { Repo = "tencent/AuK-Flash", RepoPath = "auk_flash.safetensors", TargetSubdir = "Audio/AuK", Role = "transformer (auk:flash)",
                        Sha256 = "9b3ec1400a9ebcc87ee540ebfad0aeeb08e4f210149e190b1469fd8eeb977fe4" },
                    new() { Repo = "tencent/AuK", RepoPath = "vae.safetensors", TargetSubdir = "Audio/AuK", Role = "vae",
                        Sha256 = "0f5857fd0d6b916d161c73fef433e0ccb42484a2dad3aa08e8a51975e29a0645" },
                    new() { Repo = "Qwen/Qwen2.5-Omni-3B", RepoPath = "model-00001-of-00003.safetensors", TargetSubdir = "Audio/AuK/Qwen2.5-Omni-3B",
                        Role = "text encoder (audio tower; Qwen Research License)",
                        Sha256 = "349972cebff443030e9e96e1e930d7230979c6961cf046fa29fc580e4bcf49a6" },
                    new() { Repo = "Qwen/Qwen2.5-Omni-3B", RepoPath = "model-00002-of-00003.safetensors", TargetSubdir = "Audio/AuK/Qwen2.5-Omni-3B",
                        Role = "text encoder (thinker LM; Qwen Research License)",
                        Sha256 = "b29a76dfefb3aa33a5bd0faa19c681d039a44de57223653ea0e933df728c6d8c" },
                    new() { Repo = "Qwen/Qwen2.5-Omni-3B", RepoPath = "model.safetensors.index.json", TargetSubdir = "Audio/AuK/Qwen2.5-Omni-3B", Role = "text encoder index",
                        Sha256 = "5b7629198e2ef80e37612a491d9bfd71639d2f212632d36d8ab086922e74e129" },
                    new() { Repo = "Qwen/Qwen2.5-Omni-3B", RepoPath = "tokenizer.json", TargetSubdir = "Audio/AuK/Qwen2.5-Omni-3B", Role = "tokenizer",
                        Sha256 = "8441917e39ae0244e06d704b95b3124795cec478e297f9afac39ba670d7e9d99" },
                },
            },
            new CatalogEntry
            {
                // IndexTTS 1.5 needs a reference voice; emotion controls belong to IndexTTS 2.
                Id = "indextts", Modality = tts, DisplayName = "IndexTTS-1.5", Architecture = "GPT-2 T2S + Conformer-Perceiver + BigVGAN-v2 (ECAPA d-vector conditioning)", Status = st,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = IndexTtsModel.Repo, RepoPath = IndexTtsModel.TokenizerFile, TargetSubdir = "Audio/IndexTts", Role = "tokenizer" },
                    new() { Repo = IndexTtsModel.Repo, RepoPath = IndexTtsModel.GptFile, TargetSubdir = "Audio/IndexTts", Role = "transformer" },
                    new() { Repo = IndexTtsModel.Repo, RepoPath = IndexTtsModel.BigVganFile, TargetSubdir = "Audio/IndexTts",
                        Role = "vocoder", AudioAlternativeRepoPaths = [IndexTtsModel.BigVganSafeTensorsFile] },
                },
            },
            new CatalogEntry
            {
                Id = "indextts2", Modality = tts, DisplayName = "IndexTTS-2.5 / IndexTTS-2.0", Architecture = "GPT-2 T2S (2.5: CAM++ conditioning, 2.0: Conformer+Perceiver) + S2Mel flow-matching DiT + BigVGAN-v2 22kHz", Status = st,
                CliDrivable = true, // `hartsy speak -m indextts2[:2.0] --reference <wav> "text"` — TtsCatalog "indextts2"; emotion via --emotion / --emotion-reference / --emotion-text
                Assets = new ModelAsset[]
                {
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "multilingual_zh_ja_yue_char_del.tiktoken", TargetSubdir = "Audio/IndexTts2", Role = "tokenizer" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "gpt.pth", TargetSubdir = "Audio/IndexTts2", Role = "transformer" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "s2mel.pth", TargetSubdir = "Audio/IndexTts2", Role = "flow-matching DiT" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "codec.pth", TargetSubdir = "Audio/IndexTts2", Role = "semantic codec (2x EnhancedCodec; decodes the GPT's codes)" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "wav2vec2bert_stats.pt", TargetSubdir = "Audio/IndexTts2", Role = "semantic feature normalization stats" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "feat1.pt", TargetSubdir = "Audio/IndexTts2", Role = "emotion exemplar bank 1" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "feat2.pt", TargetSubdir = "Audio/IndexTts2", Role = "emotion exemplar bank 2" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "qwen0.6bemo4-merge/config.json", TargetSubdir = "Audio/IndexTts2", Role = "text-emotion classifier config" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "qwen0.6bemo4-merge/model.safetensors", TargetSubdir = "Audio/IndexTts2", Role = "text-emotion classifier (Qwen3-0.6B)" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "qwen0.6bemo4-merge/tokenizer.json", TargetSubdir = "Audio/IndexTts2", Role = "text-emotion classifier tokenizer" },
                    new() { Repo = "IndexTeam/IndexTTS-2.5", RepoPath = "qwen0.6bemo4-merge/chat_template.jinja", TargetSubdir = "Audio/IndexTts2", Role = "text-emotion classifier chat template" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "bpe.model", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "tokenizer (indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "gpt.pth", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "transformer (indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "s2mel.pth", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "flow-matching DiT (indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "wav2vec2bert_stats.pt", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "semantic feature normalization stats (indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "feat1.pt", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "emotion exemplar bank 1 (indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "feat2.pt", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "emotion exemplar bank 2 (indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "qwen0.6bemo4-merge/config.json", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "text-emotion classifier config (indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "qwen0.6bemo4-merge/model.safetensors", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "text-emotion classifier (Qwen3-0.6B; indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "qwen0.6bemo4-merge/tokenizer.json", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "text-emotion classifier tokenizer (indextts2:2.0)" },
                    new() { Repo = "IndexTeam/IndexTTS-2", RepoPath = "qwen0.6bemo4-merge/chat_template.jinja", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "text-emotion classifier chat template (indextts2:2.0)" },
                    new() { Repo = "amphion/MaskGCT", RepoPath = "semantic_codec/model.safetensors", TargetSubdir = "Audio/IndexTts2/v2.0", Role = "semantic codec (RepCodec; indextts2:2.0)" },
                    new() { Repo = "facebook/w2v-bert-2.0", RepoPath = "model.safetensors", TargetSubdir = "Audio/IndexTts2/w2v-bert-2.0", Role = "semantic feature extractor" },
                    new() { Repo = "funasr/campplus", RepoPath = "campplus_cn_common.bin", TargetSubdir = "Audio/IndexTts2", Role = "speaker/style encoder" },
                    new() { Repo = "nvidia/bigvgan_v2_22khz_80band_256x", RepoPath = "bigvgan_generator.pt", TargetSubdir = "Audio/IndexTts2", Role = "vocoder" },
                },
            },
            new CatalogEntry
            {
                Id = "dia", Modality = tts, DisplayName = "Dia-1.6B (0626)", Architecture = "byte-level dialogue TTS + DAC codec", Status = ok,
                CliDrivable = true, // `hartsy speak -m dia "[S1] ... [S2] ..."` — TtsCatalog "dia"; needs the 0626 checkpoint (the original degenerates)
                Assets = new ModelAsset[]
                {
                    new() { Repo = "nari-labs/Dia-1.6B-0626", RepoPath = "pytorch_model.bin", TargetSubdir = "Audio/Dia", Role = "transformer" },
                    new() { Repo = "descript/descript-audio-codec", RepoPath = "weights.pth", TargetSubdir = "Audio/Dia", Role = "codec" },
                },
            },
            new CatalogEntry
            {
                Id = "orpheus", Modality = tts, DisplayName = "Orpheus", Architecture = "Llama-3.2-3B + SNAC 24 kHz", Status = ok,
                CliDrivable = true, // `hartsy speak -m orpheus` — TtsCatalog "orpheus"; non-gated mirror of the license-gated release
                Assets = new ModelAsset[]
                {
                    new() { Repo = "unsloth/orpheus-3b-0.1-ft", RepoPath = "model.safetensors", TargetSubdir = "Audio/Orpheus", Role = "transformer" },
                    new() { Repo = "hubertsiuzdak/snac_24khz", RepoPath = "pytorch_model.bin", TargetSubdir = "Audio/Orpheus", Role = "codec" },
                },
            },
            new CatalogEntry
            {
                Id = "csm", Modality = tts, DisplayName = "CSM-1B (Sesame)", Architecture = "dual-transformer + Mimi 24 kHz", Status = ok,
                CliDrivable = true, // `hartsy speak -m csm` — TtsCatalog "csm"; fixed 2026-07-21: the prior mirror
                // (nielsr/csm-1b) ships torchtune-style keys ("attn.q_proj", "sa_norm.scale") that never matched
                // CsmModel.LoadWeights, throwing KeyNotFoundException on "backbone.norm.weight". Switched to the
                // unsloth/csm-1b mirror (HF transformers-export key layout) + CsmWeightRemap to split its two
                // combined tensors (audio_embeddings, codebooks_head) into the per-codebook slices the loader reads.
                // Also bundles its own 32-codebook Mimi (codec_model.* keys) — used instead of a separate
                // kyutai/mimi download, which ships only 8 codebooks (a mismatch against CSM's 32-codebook decoder).
                Assets = new ModelAsset[]
                {
                    new() { Repo = "unsloth/csm-1b", RepoPath = "model.safetensors", TargetSubdir = "Audio/Csm", Role = "transformer + codec" },
                },
            },
            new CatalogEntry
            {
                Id = "neutts", Modality = tts, DisplayName = "NeuTTS Air", Architecture = "Qwen2.5-0.5B LM + NeuCodec", Status = ok,
                CliDrivable = true, // `hartsy speak -m neutts [--reference <wav>]` — TtsCatalog "neutts"; clone is optional (falls back to the default voice)
                Assets = new ModelAsset[]
                {
                    new() { Repo = "neuphonic/neutts-air", RepoPath = "model.safetensors", TargetSubdir = "Audio/NeuTts", Role = "transformer" },
                    new() { Repo = "neuphonic/neucodec", RepoPath = "model.safetensors", TargetSubdir = "Audio/NeuTts", Role = "codec" },
                },
            },
            new CatalogEntry
            {
                Id = "qwen3tts", Modality = tts, DisplayName = "Qwen3-TTS", Architecture = "12 Hz talker + MTP + codec", Status = ok,
                // Verified end-to-end 2026-07-21: Qwen3TtsModel.ResolveRepo/ResolveMode read the WHOLE variant
                // string, so a bare `-m qwen3tts` (variant = "qwen3tts", no "CustomVoice"/"VoiceDesign" substring)
                // resolves to the Base checkpoint's voice_clone mode and REQUIRES --reference. For the preset-speaker
                // or instruct-text modes, pass the variant explicitly.
                CliDrivable = true, // `hartsy speak -m qwen3tts:1.7B-CustomVoice` (preset speaker) or
                // `-m qwen3tts:1.7B-VoiceDesign` (instruct text) or `-m qwen3tts --reference <wav>` (Base/voice_clone,
                // the bare-id default) — TtsCatalog key is "qwen3tts" (no hyphen)
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", RepoPath = "model.safetensors", TargetSubdir = "Audio/Qwen3Tts", Role = "transformer" },
                    new() { Repo = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", RepoPath = "speech_tokenizer/model.safetensors", TargetSubdir = "Audio/Qwen3Tts", Role = "codec" },
                },
            },
            new CatalogEntry
            {
                Id = "chatterbox", Modality = tts, DisplayName = "Chatterbox", Architecture = "T3 LM + S3Gen (CosyVoice-derived)", Status = ok,
                CliDrivable = true, // `hartsy speak -m chatterbox [--reference <wav>] [--exaggeration N]` — TtsCatalog "chatterbox"; clone is optional
                Assets = new ModelAsset[]
                {
                    new() { Repo = "ResembleAI/chatterbox", RepoPath = "t3_cfg.safetensors", TargetSubdir = "Audio/Chatterbox", Role = "transformer" },
                    new() { Repo = "ResembleAI/chatterbox", RepoPath = "s3gen.safetensors", TargetSubdir = "Audio/Chatterbox", Role = "vocoder" },
                    new() { Repo = "ResembleAI/chatterbox", RepoPath = "conds.pt", TargetSubdir = "Audio/Chatterbox", Role = "default conditioning" },
                },
            },
            new CatalogEntry
            {
                Id = "kyutaitts", Modality = tts, DisplayName = "Kyutai TTS (1.6B en/fr)", Architecture = "DSM (Helium LM + Mimi)", Status = ok,
                CliDrivable = true, // `hartsy speak -m kyutaitts` — TtsCatalog key is "kyutaitts" (no hyphen); built-in voice embeds (kyutai/tts-voices), no --reference needed
                Assets = new ModelAsset[]
                {
                    new() { Repo = "kyutai/tts-1.6b-en_fr", RepoPath = "dsm_tts_1e68beda@240.safetensors", TargetSubdir = "Audio/KyutaiTts", Role = "transformer" },
                    new() { Repo = "kyutai/tts-1.6b-en_fr", RepoPath = "tokenizer-e351c8d8-checkpoint125.safetensors", TargetSubdir = "Audio/KyutaiTts", Role = "codec" },
                    new() { Repo = "kyutai/tts-1.6b-en_fr", RepoPath = "tokenizer_spm_8k_en_fr_audio.model", TargetSubdir = "Audio/KyutaiTts", Role = "tokenizer" },
                    new() { Repo = "kyutai/tts-voices", RepoPath = "voice-donations/0a67_enhanced.wav.1e68beda@240.safetensors", TargetSubdir = "Audio/KyutaiTts", Role = "voice" },
                },
            },
            new CatalogEntry
            {
                Id = "melotts", Modality = tts, DisplayName = "MeloTTS (English-v3)", Architecture = "BERT + VITS", Status = ok,
                CliDrivable = true, // `hartsy speak -m melotts` — TtsCatalog "melotts"
                Assets = new ModelAsset[]
                {
                    new() { Repo = "myshell-ai/MeloTTS-English-v3", RepoPath = "checkpoint.pth", TargetSubdir = "Audio/MeloTts", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                Id = "pockettts", Modality = tts, DisplayName = "PocketTTS", Architecture = "voice-KV-primed streaming flow-LM", Status = ok,
                CliDrivable = true, // `hartsy speak -m pockettts --voice alba` — TtsCatalog "pockettts"; voice is a built-in NAME (not a file); non-gated mirror
                Assets = new ModelAsset[]
                {
                    new() { Repo = "kyutai/pocket-tts-without-voice-cloning", RepoPath = "languages/english/model.safetensors", TargetSubdir = "Audio/PocketTts", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                Id = "zonos", Modality = tts, DisplayName = "Zonos-v0.1", Architecture = "transformer + ResNet293 speaker encoder", Status = ok,
                CliDrivable = true, // `hartsy speak -m zonos --reference <wav>` — TtsCatalog "zonos"; clone-only
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Zyphra/Zonos-v0.1-transformer", RepoPath = "model.safetensors", TargetSubdir = "Audio/Zonos", Role = "transformer" },
                    new() { Repo = "Zyphra/Zonos-v0.1-speaker-embedding", RepoPath = "ResNet293_SimAM_ASP_base.pt", TargetSubdir = "Audio/Zonos", Role = "speaker encoder" },
                    new() { Repo = "Zyphra/Zonos-v0.1-speaker-embedding", RepoPath = "ResNet293_SimAM_ASP_base_LDA-128.pt", TargetSubdir = "Audio/Zonos", Role = "speaker LDA" },
                    new() { Repo = "descript/descript-audio-codec", RepoPath = "weights.pth", TargetSubdir = "Audio/Zonos", Role = "codec" },
                },
            },
            new CatalogEntry
            {
                Id = "gptsovits", Modality = tts, DisplayName = "GPT-SoVITS v2", Architecture = "HuBERT + s1 GPT + s2 SoVITS", Status = ok,
                // Verified word-correct 2026-07-21 (whisper medium.en) with --reference + --ref-text; --ref-text is
                // REQUIRED (GptSoVitsModel throws InvalidOperationException without it — "needs the reference
                // transcript"), unlike CosyVoice where it's optional-but-recommended.
                CliDrivable = true, // `hartsy speak -m gptsovits --reference <wav> --ref-text "<transcript>"` — TtsCatalog key is "gptsovits" (no hyphen); clone-only, both required
                Assets = new ModelAsset[]
                {
                    new() { Repo = "lj1995/GPT-SoVITS", RepoPath = "gsv-v2final-pretrained/s2G2333k.pth", TargetSubdir = "Audio/GptSoVits", Role = "s2 SoVITS" },
                    new() { Repo = "lj1995/GPT-SoVITS", RepoPath = "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt", TargetSubdir = "Audio/GptSoVits", Role = "s1 GPT" },
                    new() { Repo = "lj1995/GPT-SoVITS", RepoPath = "chinese-hubert-base/pytorch_model.bin", TargetSubdir = "Audio/GptSoVits", Role = "HuBERT" },
                },
            },
            new CatalogEntry
            {
                Id = "zipvoice", Modality = tts, DisplayName = "ZipVoice", Architecture = "Zipformer flow-matching + Vocos", Status = ok,
                CliDrivable = true, // `hartsy speak -m zipvoice --reference <wav> --ref-text "..."` — TtsCatalog "zipvoice"; clone-only, needs both.
                // Slow today (~11 min / 10s clip on the 3060, no GPU-residency pass yet) — see MODEL_STATUS_AUDIO.md.
                Assets = new ModelAsset[]
                {
                    new() { Repo = "k2-fsa/ZipVoice", RepoPath = "zipvoice/model.safetensors", TargetSubdir = "Audio/ZipVoice", Role = "transformer" },
                },
            },

            // Music / audio generation — repos/files mirror MusicCatalog's descriptors (src/HartsyInference.Engine/
            // Audio/Music/**).
            E("musicgen", mus, "MusicGen", "transformer + EnCodec", ok, cli: true),
            new CatalogEntry
            {
                Id = "audiogen", Modality = mus, DisplayName = "AudioGen", Architecture = "MusicGen-arch + T5-large", Status = ok,
                CliDrivable = true, // `hartsy music -m audiogen "a dog barking"` — MusicCatalog "audiogen"; 16 kHz sound effects, not melodic music
                Assets = new ModelAsset[]
                {
                    new() { Repo = "facebook/audiogen-medium", RepoPath = "state_dict.bin", TargetSubdir = "Audio/AudioGen", Role = "transformer" },
                    new() { Repo = "facebook/audiogen-medium", RepoPath = "compression_state_dict.bin", TargetSubdir = "Audio/AudioGen", Role = "codec" },
                    new() { Repo = "google-t5/t5-large", RepoPath = "pytorch_model.bin", TargetSubdir = "Audio/AudioGen", Role = "text encoder" },
                },
            },
            // "acestep"/"yue" (no hyphen) — MusicCatalog keys are AudioWeightsCatalog.AceStepId/YueId; the
            // pre-existing "ace-step" spelling here never resolved (AudioModelSelector matches the catalog Id
            // literally). Unlike musicgen/audiogen/stableaudio/heartmula (self-download via AudioModelCache), these
            // two are the Engine's "registry-backed local-checkpoint families": they resolve their weights via
            // AudioWeightsCatalog + the STANDARD ModelDownloader/ModelAsset machinery (same as image models), landing
            // under Models/audio/music/{acestep,yue}/ — reusing AudioWeightsCatalog.AssetsFor directly here (like
            // SideModels for image entries) keeps this catalog and the Engine's own resolution in lockstep instead of
            // duplicating repo/file/sha data. Default variant shown ("turbo"/"en-cot") is just the CLI's pre-download
            // preview for the bare id — `id:variant` still resolves any other registered variant at generation time.
            new CatalogEntry
            {
                Id = "acestep", Modality = mus, DisplayName = "ACE-Step", Architecture = "flow-matching DiT", Status = ok,
                CliDrivable = true, // `hartsy music -m acestep` (turbo default) or `-m acestep:sft`/`:base`/`:xl-turbo`/…
                Assets = AudioWeightsCatalog.AssetsFor(AudioWeightsCatalog.AceStepId, "turbo"),
            },
            new CatalogEntry
            {
                Id = "yue", Modality = mus, DisplayName = "YuE", Architecture = "dual-stage Llama", Status = ok,
                // Verified 2026-07-21: YueMusicModel.LoadAsync has NO auto-download fallback of its own (unlike
                // AceStepMusicModel, which calls AudioWeightsCatalog.EnsureAsync internally) — without this Assets
                // list + the CLI's download-confirm flow, YuE was manual-placement-only ("YuE checkpoint folder not
                // found... place the m-a-p/YuE-s1-7B-anneal-* folder there"). This Assets list is what makes
                // `hartsy music -m yue` self-serving for the first time.
                CliDrivable = true, // `hartsy music -m yue` (en-cot default, ~12.5 GB) or `-m yue:en-icl`/`:zh-cot`/`:zh-icl`
                Assets = AudioWeightsCatalog.AssetsFor(AudioWeightsCatalog.YueId, "en-cot"),
            },
            new CatalogEntry
            {
                Id = "stableaudio", Modality = mus, DisplayName = "Stable Audio Open Small", Architecture = "latent diffusion (Oobleck VAE)", Status = vp,
                // Pending since the 2026-12-10 prompt fix until its output has been listened to; the 2026-07-20 SwarmUI run predates the fix.
                CliDrivable = true, // `hartsy music -m stableaudio` — MusicCatalog key is "stableaudio" (no hyphen)
            },
            new CatalogEntry
            {
                // Stable Audio Open 1.0: v-prediction EDM DiT with CFG, dpmpp-3m-sde, up to ~47.55 s of 44.1 kHz stereo.
                // `hartsy music -m stable-audio-open-1.0`. The file is stabilityai's own model.safetensors (DiT, Oobleck VAE,
                // timing conditioners), byte for byte, from Comfy-Org's ungated copy @3eb100708b; T5-base is a separate download.
                // Licence: Stability AI Community License (5 July 2024): research, non-commercial, and commercial use below
                // US$1M annual revenue with registration; above that, an enterprise licence. Redistribution keeps the notice and
                // "Powered by Stability AI".
                Id = "stable-audio-open-1.0", Modality = mus, DisplayName = "Stable Audio Open 1.0",
                Architecture = "latent diffusion (Oobleck VAE), v-prediction EDM + CFG", Status = ok, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/stable-audio-open-1.0", RepoPath = "stable-audio-open-1.0.safetensors",
                        TargetSubdir = "music", AudioCategory = "music", Role = "transformer",
                        Sha256 = "7b20458a071231aaf32613b6fbc7945f28f34dbba4f295bb49bad56f5f66b57e" },
                    new() { Repo = "google-t5/t5-base", RepoPath = "model.safetensors",
                        TargetSubdir = "music", AudioCategory = "music", Role = "text encoder",
                        Sha256 = "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4" },
                },
            },
            new CatalogEntry
            {
                // ControlFoley (Xiaomi, CC-BY-NC-4.0) text-to-audio at 44.1 kHz: DFN5B CLIP text features -> flow-matching DiT ->
                // VAE + BigVGAN v2. The 11 GB float32 network is preferred as controlfoley_bf16.safetensors when placed beside it.
                // Video and reference-audio conditioning are not wired. `hartsy music -m controlfoley "rain on a tin roof"`.
                Id = "controlfoley", Modality = mus, DisplayName = "ControlFoley (text-to-audio)", Architecture = "flow-matching DiT + VAE + BigVGAN v2",
                Status = st, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "YJX-Xiaomi/ControlFoley", RepoPath = "weights/controlfoley.pth", TargetSubdir = "Audio/ControlFoley", Role = "transformer" },
                    new() { Repo = "YJX-Xiaomi/ControlFoley", RepoPath = "ext_weights/v1-44.pth", TargetSubdir = "Audio/ControlFoley", Role = "vae" },
                    new() { Repo = "nvidia/bigvgan_v2_44khz_128band_512x", RepoPath = "bigvgan_generator.pt", TargetSubdir = "Audio/ControlFoley", Role = "vocoder" },
                    new() { Repo = "apple/DFN5B-CLIP-ViT-H-14-384", RepoPath = "open_clip_pytorch_model.bin", TargetSubdir = "Audio/ControlFoley", Role = "text encoder" },
                },
            },
            new CatalogEntry
            {
                Id = "heartmula", Modality = mus, DisplayName = "HeartMuLa (oss-3B)", Architecture = "CSM-LM + flow-match HeartCodec", Status = ok,
                CliDrivable = true, // `hartsy music -m heartmula` — MusicCatalog "heartmula"; 48 kHz, real-weight verified (see MODEL_STATUS_AUDIO.md)
            },
            new CatalogEntry
            {
                Id = "minimaxmusic3", Modality = mus, DisplayName = "MiniMax Music 3", Architecture = "Qwen3-8B + RVQ depth decoder + flow-match DiT + DAC vocoder", Status = ok,
                CliDrivable = true, // `hartsy music -m minimaxmusic3` (bf16, needs 24 GB) or `-m minimaxmusic3:q8`/`:q4` for smaller cards; 44.1 kHz stereo, lyrics in the prompt and the caption in --genre
            },
            new CatalogEntry
            {
                Id = "groovamusic", Modality = mus, DisplayName = "GroovaMusic Producer (academic research only)",
                Architecture = "Qwen2.5 + residual LM + patch flow + MSVAE", Status = vp, CliDrivable = true,
            },

            new CatalogEntry
            {
                Id = "yue2", Modality = mus, DisplayName = "YuE2", Architecture = "AR-NAR Mixture-of-Transformers (Qwen3 planner + flow-match acoustic stack + Oobleck VAE)", Status = ok,
                // `hartsy music -m yue2` — 48 kHz stereo, lyrics in the prompt and style tags in --genre. Shares no
                // architecture with "yue" above; the whole model (both stacks, the VAE and the tokenizer) is one
                // 7.8 GB Comfy-Org file, so there is no Assets list and no download-confirm step — the loader takes
                // a placed checkpoint under Models/audio/music/yue2/ before it reaches for the hub.
                CliDrivable = true,
            },

            new CatalogEntry
            {
                // The decoder `hartsy music -m yue2 --vae legacy` swaps in for the checkpoint's own; the loader fetches it itself the first time it is asked for (pinned commit and hash,
                // Audio.Yue2LegacyVae). A row of its own so it can be fetched ahead of time. Not a model to run: CliDrivable stays false. CC BY-NC 4.0.
                Id = "yue2-vae-legacy", Modality = mus, DisplayName = "YuE2 legacy VAE decoder (CC BY-NC 4.0)", Architecture = "Oobleck VAE", Status = ok,
                CliDrivable = false, HuggingFaceRepo = Audio.Yue2LegacyVae.Repo,
                Assets = new ModelAsset[]
                {
                    new()
                    {
                        Repo = Audio.Yue2LegacyVae.Repo, RepoPath = Audio.Yue2LegacyVae.FileName, Revision = Audio.Yue2LegacyVae.Revision, TargetSubdir = "Audio/YuE2-Vae-legacy",
                        Role = "vae", Sha256 = Audio.Yue2LegacyVae.Sha256, AudioCategory = Audio.Yue2LegacyVae.Category,
                    },
                },
            },
            new CatalogEntry
            {
                // `hartsy music -m acemusicflash "<lyrics or [Instrumental]>" -g "<description>"` — 48 kHz stereo, up to 600 s. Not ACE-Step: another
                // architecture and another licence. One ComfyUI file holds everything, so there is no Assets list; the loader takes a placed copy
                // under Models/audio/music/acemusicflash/ before it downloads the pinned one.
                Id = "acemusicflash", Modality = mus, DisplayName = "ACE Music V1 Flash", Architecture = "looped Qwen3.5 LM + Qwen3.5 flow stage + spectral decoder", Status = ok,
                CliDrivable = true, Licence = AceFlashPipeline.Licence,
            },

            // Voice conversion — VcCatalog (src/HartsyInference.Engine/Audio/Vc/**). Via `hartsy convert`.
            new CatalogEntry
            {
                Id = "openvoice", Modality = vc, DisplayName = "OpenVoice V2", Architecture = "tone-color transfer (Conv2d + GRU)", Status = ok,
                CliDrivable = true, // `hartsy convert <source.wav> -m openvoice --target <ref.wav>` — VcCatalog "openvoice"
                Assets = new ModelAsset[]
                {
                    new() { Repo = "myshell-ai/OpenVoiceV2", RepoPath = "converter/checkpoint.pth", TargetSubdir = "Audio/OpenVoice", Role = "transformer" },
                },
            },
            new CatalogEntry
            {
                Id = "rvc", Modality = vc, DisplayName = "RVC v2", Architecture = "ContentVec + YIN F0 + NSF-HiFiGAN", Status = ok,
                // No fixed weights repo: RVC re-voices toward a USER-TRAINED voice model placed at
                // Models/audio/clone/rvc/<name>.pth (or passed via --model-path) — there is nothing upstream to
                // catalog per se. The auto-downloadable pieces are the two shared encoders, already converted to safetensors on
                // the RVC v2 card on Hartsy, saved where VcCatalog reads them ({models}/audio). VcCatalog fetches the same files
                // on first use, and falls back to converting the upstream pickles when Hartsy cannot be reached.
                CliDrivable = true, // `hartsy convert <source.wav> -m rvc --model-path <voice.pth> [--pitch-shift N]` — VcCatalog "rvc"
                Assets = new ModelAsset[]
                {
                    new() { Repo = "lengyue233/content-vec-best", RepoPath = "pytorch_model.bin", TargetSubdir = "Audio", TargetName = "contentvec.safetensors",
                        Role = "content encoder (shared)", Url = Audio.VcCatalog.ContentVecHartsyUrl, Sha256 = Audio.VcCatalog.ContentVecHartsySha256 },
                    new() { Repo = "lj1995/VoiceConversionWebUI", RepoPath = "rmvpe.pt", TargetSubdir = "Audio", TargetName = "rmvpe.safetensors",
                        Role = "pitch extractor (shared)", Url = Audio.VcCatalog.RmvpeHartsyUrl, Sha256 = Audio.VcCatalog.RmvpeHartsySha256 },
                },
            },

            // Audio effects (FX) — FxCatalog (src/HartsyInference.Engine/Audio/Fx/**). Via `hartsy fx separate|enhance`.
            new CatalogEntry
            {
                Id = "resemble-enhance", Modality = fx, DisplayName = "Resemble-Enhance", Architecture = "denoiser + LCFM enhancer + UnivNet", Status = vp,
                // Re-investigated 2026-07-21: the DeepSpeed-checkpoint angle was a scope red herring —
                // PytorchPickleLoader already parses enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt fine
                // (909 real tensors, no reader change needed). The actual blocker: ResembleDenoiser/
                // ResembleIrmaeDecoder's assumed key layout (down/mid/up, conv1/norm1/conv2/norm2/downsample)
                // doesn't match the real checkpoint (encoder_blocks/middle_blocks/decoder_blocks, each pre_conv +
                // two PreactResBlocks of GroupNorm->GELU->Conv2d x2 — confirmed against the real
                // resemble_enhance/denoiser/unet.py + lcfm/irmae.py sources on GitHub). This is a genuine
                // forward-pass mismatch (module composition, not just names), so it needs those modules'
                // load/forward code rewritten to match — out of scope for this pass; deliberately left
                // ValidationPending/not-CliDrivable rather than half-fixing it. No Assets listed (nothing to
                // pre-fetch until the loader matches).
            },
            new CatalogEntry
            {
                Id = "deformer", Modality = fx, DisplayName = "DeFormer (12 stems)", Architecture = "band-split axial transformer",
                Status = ok, Licence = "CC-BY-NC-4.0", Features = CatalogFeatures.LocalDeviceSeparator, CliDrivable = true,
            },
            new CatalogEntry
            {
                Id = "demucs", Modality = fx, DisplayName = "Demucs (htdemucs)", Architecture = "hybrid transformer/conv separator", Status = ok,
                CliDrivable = true, // `hartsy fx separate <wav>` — fixed + verified 2026-07-21: not on HuggingFace
                // as a single-file checkpoint, so FxCatalog now auto-downloads the official Meta checkpoint
                // directly from dl.fbaipublicfiles.com (confirmed public, no auth). Verified real output: 4 stems
                // (drums/bass/other/vocals) on a real music clip, mutually distinct (pairwise sample corr
                // 0.007-0.14, i.e. not copies of each other or the mix) and non-silent. FxSeparateCommand always
                // forces the CPU backend (DemucsSpec's STFT/ISTFT has no CUDA/Vulkan implementation — CudaBackend
                // throws NotSupportedException) so the default invocation works without needing `-b cpu`.
                // `-m demucs:htdemucs_6s` (6 stems) is wired the same way but not individually run this pass.
                // `htdemucs_ft` stays --model-path-only: upstream ships it as a 4-checkpoint weight-averaged
                // ensemble, not a single 4-stem checkpoint.
            },
            new CatalogEntry
            {
                Id = "kim-vocal-2", Modality = fx, DisplayName = "Kim_Vocal_2 (vocal separator)", Architecture = "TFC-TDF-UNet (UVR MDX-Net) vocal separator", Status = ok,
                CliDrivable = true, // `hartsy fx separate <wav> -m kim-vocal-2`, and `hartsy video --driving-audio <wav> --separate-vocals`.
                Features = CatalogFeatures.MdxNetSeparator,
                // Weights: the vocal_separator/Kim_Vocal_2.onnx file of meituan-longcat/LongCat-Video-Avatar-1.6 (66,759,214 bytes, sha256 pinned in
                // FxCatalog), read straight from the .onnx by ModelAssets/Onnx. Licence: not stated by the file, the repo or UVR's model repository
                // (the UVR GUI code is MIT; nothing says the weights are), recorded as unknown (identity row: "other"). Runs on the CPU backend.
                // Matches audio-separator 0.30.2 and LongCat's separate_vocals on CPU F32 (docs/Checklists/PARITY_VERIFICATION.md).
            },

            new CatalogEntry
            {
                Id = "voice-isolator", Modality = fx, DisplayName = "Inworld Voice Isolator (offline)", Architecture = "Band-split dual-path attention and Mamba speech isolator, 48 kHz, 64M", Status = vp,
                Features = CatalogFeatures.VoiceIsolator,
                CliDrivable = true, // `hartsy fx separate <wav> -m voice-isolator` writes a `voice` and a `background` stem (mono, 48 kHz).
                // Weights: inworld/voice-isolator denoiser.safetensors (256,260,128 bytes, sha256 pinned in FxCatalog). Licence: Apache-2.0 for code and
                // weights; trained on Inworld first-party data plus VocalSet (CC BY 4.0), IndicVoices-R (CC BY 4.0) and VCTK (ODC-By 1.0), credited in the
                // upstream NOTICE. Matches the upstream PyTorch network on tiny random weights; real-weight parity pending (docs/Checklists/MODEL_STATUS_AUDIO.md).
            },
            new CatalogEntry
            {
                Id = "voice-isolator-realtime", Modality = fx, DisplayName = "Inworld Voice Isolator (realtime)", Architecture = "Causal band-split dual-path attention and Mamba speech isolator, 48 kHz, 58M, look-ahead 0/20/40 ms", Status = vp,
                Features = CatalogFeatures.VoiceIsolator,
                CliDrivable = true, // `hartsy fx separate <wav> -m voice-isolator-realtime` runs the causal stream over the clip (look-ahead 20 ms, about 63 ms latency).
                // Weights: inworld/voice-isolator denoiser_realtime.safetensors (232,780,800 bytes, sha256 pinned in FxCatalog); same licence as the offline model.
            },

            // Vision
            new CatalogEntry
            {
                Id = "clip", Modality = vis, DisplayName = "CLIP ViT-L/14", Architecture = "ViT dual-tower embeddings", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "openai/clip-vit-large-patch14", RepoPath = "model.safetensors",
                        TargetSubdir = "Vision/Clip", Role = "transformer",
                        Sha256 = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb" },
                },
            },
            new CatalogEntry
            {
                Id = "siglip", Modality = vis, DisplayName = "SigLIP (base, patch16-224)", Architecture = "ViT dual-tower embeddings", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "google/siglip-base-patch16-224", RepoPath = "model.safetensors",
                        TargetSubdir = "Vision/Siglip", Role = "transformer",
                        Sha256 = "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8" },
                },
            },
            new CatalogEntry
            {
                Id = "dinov2", Modality = vis, DisplayName = "DINOv2 (small)", Architecture = "ViT dense features", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "facebook/dinov2-small", RepoPath = "model.safetensors",
                        TargetSubdir = "Vision/Dinov2", Role = "transformer",
                        Sha256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1" },
                },
            },
            // DINOv3 ViT-L/16 is under the DINOv3 License (Meta, custom; not MIT or Apache-2.0) and gated on the hub.
            // Standalone image embeddings use the released 224 px grid. The 3D conditioner uses a separate 448 px grid.
            new CatalogEntry
            {
                Id = "dinov3-vitl16", Modality = vis, DisplayName = "DINOv3 ViT-L/16 (pretrain)",
                Architecture = "ViT-L/16 with RoPE, 4 storage tokens, LayerScale, GELU MLP", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "facebook/dinov3-vitl16-pretrain-lvd1689m", RepoPath = "model.safetensors",
                        TargetSubdir = "Vision/Dinov3", Role = "transformer",
                        Sha256 = "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179" },
                },
            },
            // YOLO8/11: raw Ultralytics .pt is a full pickled nn.Module object graph (not a flat state_dict) —
            // the engine's safe-subset pickle VM can't resolve it, and no pre-folded ungated safetensors mirror
            // was found on HF. CliDrivable stays false until either a pickle-VM extension or a found mirror
            // unblocks auto-download (see docs/Checklists/MODEL_STATUS_VISION.md).
            E("yolo8", vis, "YOLO8 (n → xl)", "object detection", vp),
            E("yolo11", vis, "YOLO11 (n → xl)", "object detection", vp),
            new CatalogEntry
            {
                Id = "rtdetr", Modality = vis, DisplayName = "RT-DETR (r18vd)", Architecture = "ResNet-18vd + hybrid encoder + deformable decoder", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "PekingU/rtdetr_r18vd", RepoPath = "model.safetensors",
                        TargetSubdir = "rtdetr", Role = "transformer",
                        Sha256 = "fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093" },
                },
            },
            new CatalogEntry
            {
                Id = "grounding-dino", Modality = vis, DisplayName = "Grounding DINO (tiny)", Architecture = "Swin-T + BERT + deformable cross-modal encoder/decoder", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "IDEA-Research/grounding-dino-tiny", RepoPath = "model.safetensors",
                        TargetSubdir = "grounding-dino", Role = "transformer",
                        Sha256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3" },
                    new() { Repo = "IDEA-Research/grounding-dino-tiny", RepoPath = "vocab.txt",
                        TargetSubdir = "grounding-dino", Role = "tokenizer",
                        Sha256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3" },
                },
            },
            new CatalogEntry
            {
                Id = "clipseg", Modality = vis, DisplayName = "ClipSeg (rd64-refined)", Architecture = "CLIP + lightweight segmentation decoder", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "CIDAS/clipseg-rd64-refined", RepoPath = "model.safetensors",
                        TargetSubdir = "clipseg", Role = "transformer",
                        Sha256 = "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55" },
                },
            },
            new CatalogEntry
            {
                Id = "sam", Modality = vis, DisplayName = "SAM 2 (hiera-tiny)", Architecture = "Hiera windowed-attn encoder + two-way mask decoder", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Flat Lightning-style state dict ({"model": {...}}) — confirmed via a raw pickle opcode dump
                    // (only OrderedDict + torch._utils._rebuild_tensor_v2 + FloatStorage), directly loadable by
                    // PytorchPickleLoader with no offline conversion, unlike the Ultralytics YOLO checkpoints.
                    new() { Repo = "facebook/sam2-hiera-tiny", RepoPath = "sam2_hiera_tiny.pt",
                        TargetSubdir = "sam2", Role = "transformer",
                        Sha256 = "65b50056e05bcb13694174f51bb6da89c894b57b75ccdf0ba6352c597c5d1125" },
                },
            },
            new CatalogEntry
            {
                // Upstream facebook/sam3 @ 0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc is gated (SAM License, license_name
                // sam-license). Non-gated mirror: ModelScope facebook/sam3 @ f8ee5d16d5c30d0e87b1d22cbd358ce97761df56, file
                // sam3.pt. The mirror file's checksum is not yet compared with the upstream sha256 below; the downloader
                // currently reads only Hugging Face repos, so the Repo below is the gated upstream and needs a token.
                Id = "sam3", Modality = vis, DisplayName = "SAM 3 (text-grounded)", Architecture = "ViT (RoPE, windowed) + CLIP text tower + DETR-style detector + mask head", Status = st,
                CliDrivable = true, // hartsy vision IMAGE -m sam3 -b cpu -p "red square"
                Assets = new ModelAsset[]
                {
                    new() { Repo = "facebook/sam3", RepoPath = "sam3.pt",
                        TargetSubdir = "sam3", Role = "transformer",
                        Sha256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e" },
                },
            },
            // "RetinaFace" was never actually built — the real, real-weight-verified face detector is a
            // YOLOv8-Face port (see MODEL_STATUS_VISION.md). Catalog id corrected to match; blocked on the same
            // pickle-graph issue as YOLO8/11 (every HF mirror checked 2026-07-22 — jaredthejelly/, arnabdhar/,
            // etc. — ships only the raw Ultralytics .pt, never a folded safetensors).
            E("yolov8-face", vis, "YOLOv8-Face + landmarks", "face detection + 5-pt landmarks", vp),
            // ArcFace: upstream (InsightFace buffalo_l) ships ONNX only — no HF mirror hosts a safetensors/flat
            // state_dict export either (checked 2026-07-22). The engine's loaders read safetensors and flat
            // pickle state_dicts, not ONNX graphs, so this needs an ONNX reader, not a pickle-VM extension.
            // Architecture is already real-weight parity-verified (corr 1.0) via the project's own offline
            // convert_arcface_onnx.py — that conversion just isn't something the Assets auto-download system
            // can perform, only a one-time local step (see MODEL_STATUS_VISION.md).
            E("arcface", vis, "ArcFace (IR-50, w600k_r50)", "face embedding", vp),
            new CatalogEntry
            {
                Id = "depth-anything", Modality = vis, DisplayName = "Depth-Anything-V2 (small)", Architecture = "DINOv2 backbone + DPT head", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "depth-anything/Depth-Anything-V2-Small", RepoPath = "depth_anything_v2_vits.pth",
                        TargetSubdir = "Vision/DepthAnything", Role = "transformer", Sha256 = null },
                },
            },
            // Depth Pro 2 metric depth: research-only weights (licence terms in DepthPro2Catalog), one row per size.
            DepthPro2Catalog.Small(),
            DepthPro2Catalog.Base(),
            DepthPro2Catalog.Large(),
            DepthPro2Catalog.HugePlus(),
            // Depth Anything 3: any-view depth and camera pose (SMALL, BASE) and single-image mono/metric large; Apache-2.0 only (licences in Da3Catalog).
            Da3Catalog.Small(),
            Da3Catalog.Base(),
            Da3Catalog.MonoLarge(),
            Da3Catalog.MetricLarge(),
            // Universal Brain: EEG encoder, research use, CC-BY-NC-4.0 non-commercial (licence and scope in UniversalBrainCatalog).
            UniversalBrainCatalog.Base(),
            // Magenta RealTime 3: live text-to-music, CC-BY-4.0 weights (credit and scope in MagentaRtCatalog).
            MagentaRtCatalog.Base(),
            new CatalogEntry
            {
                Id = "hed", Modality = vis, DisplayName = "HED (ControlNetHED soft-edge)", Architecture = "VGG16-style 5-block trunk", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "lllyasviel/Annotators", RepoPath = "ControlNetHED.pth",
                        TargetSubdir = "Vision/Annotators", Role = "transformer",
                        Sha256 = "5ca93762ffd68a29fee1af9d495bf6aab80ae86f08905fb35472a083a4c7a8fa" },
                },
            },
            new CatalogEntry
            {
                Id = "lineart", Modality = vis, DisplayName = "Lineart (sk_model realistic + sk_model2 coarse)", Architecture = "ResNet UNet generator", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "lllyasviel/Annotators", RepoPath = "sk_model.pth",
                        TargetSubdir = "Vision/Annotators", Role = "transformer",
                        Sha256 = "c686ced2a666b4850b4bb6ccf0748031c3eda9f822de73a34b8979970d90f0c6" },
                    new() { Repo = "lllyasviel/Annotators", RepoPath = "sk_model2.pth",
                        TargetSubdir = "Vision/Annotators", Role = "transformer-coarse",
                        Sha256 = "30a534781061f34e83bb9406b4335da4ff2616c95d22a585c1245aa8363e74e0" },
                },
            },
            new CatalogEntry
            {
                Id = "normalbae", Modality = vis, DisplayName = "NormalBAE (scannet NNET surface normals)", Architecture = "tf_efficientnet_b5_ap encoder + NNET decoder", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "lllyasviel/Annotators", RepoPath = "scannet.pt",
                        TargetSubdir = "Vision/Annotators", Role = "transformer",
                        Sha256 = "03dbf1600c51ee3d45c29f77b77bf1a3b7a24c3452dba62a4ae658f37330c209" },
                },
            },
            new CatalogEntry
            {
                Id = "upernet-seg", Modality = vis, DisplayName = "UperNet-Seg (ADE20K, ConvNeXt-Small)", Architecture = "ConvNeXt-Small + PSP/FPN head", Status = ok,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "openmmlab/upernet-convnext-small", RepoPath = "pytorch_model.bin",
                        TargetSubdir = "Vision/Annotators", TargetName = "upernet_convnext_small.bin", Role = "transformer",
                        Sha256 = "76c163aa531ab7edfb3a77bbcc039e340645aa0ffe2b0ffcfc68755f550c76ea" },
                },
            },
            // Was gated on HF when first added (real-weight parity-verified 2026-07-01, corr 1.00000000 vs upstream —
            // see MODEL_STATUS_VISION.md); as of 2026-09-09 briaai/RMBG-1.4 reports gated=false and this file pulls
            // without a token (hash-verified). Byte-identical ungated mirrors exist (camenduru/RMBG-1.4 among many)
            // should it be gated again.
            new CatalogEntry
            {
                Id = "rmbg", Modality = vis, DisplayName = "RMBG-1.4 (BriaRMBG / ISNet background removal)", Architecture = "U²-Net-style nested-U RSU encoder/decoder", Status = ok,
                CliDrivable = true,
                Features = CatalogFeatures.BackgroundRemoval,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "briaai/RMBG-1.4", RepoPath = "model.safetensors",
                        TargetSubdir = "Vision/Rmbg", Role = "transformer",
                        Sha256 = "46ef7fe46f2ae284d8f1aaa24bfa5fca5ef25a34e2c7caa890a0029eb100e87f" },
                },
            },
            .. BiRefNetCatalog.Rows(),

            // Bria RMBG 3.0 (background removal, image). Not a segmentation net: Fibo 2.0 (8B flow-matching DiT, Qwen3-VL-4B, FLUX.2 VAE)
            // tuned to draw an alpha matte as an edit of the source image in 4 steps, so it runs through Fibo2Recipe's edit path and
            // shares the Fibo 2.0 encoder and VAE assets. The transformer is Bria's own ungated ComfyUI repack briaai/RMBG-3.0-Comfy
            // @ 63880aa074782b09e7ae17184960dfd6de70ab85 (the original briaai/RMBG-3.0 is auto-gated); its safetensors header has
            // the same keys and shapes as the Comfy-Org Fibo 2.0 files. Hashes are the Hugging Face LFS object ids. Not real-weight
            // verified. Licence: CC BY-NC 4.0 (the repo LICENSE file; the Hub metadata says bria-fibo), non-commercial; the card says
            // "Commercial use requires a separate agreement with Bria AI." Bria's separate video model VRMBG-3.0 is manually gated
            // and not included.
            new CatalogEntry
            {
                Id = "rmbg3", Modality = vis, DisplayName = "Bria RMBG 3.0 (background removal)",
                Architecture = "Fibo 2.0 DiT edit, 4-step distilled (alpha matte)", Status = vp,
                CliDrivable = true,
                Features = CatalogFeatures.BackgroundRemoval | CatalogFeatures.AlphaMatte | CatalogFeatures.ReleasesGeneratorFirst,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "briaai/RMBG-3.0-Comfy", RepoPath = "diffusion_models/rmbg3_bf16.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "a5df048f799025510f29a743c0dca0d4f1362478ec00f6f7c86ee66d57b4e5d9" },
                    SideModels.Fibo2Qwen3VL4B,
                    SideModels.Fibo2Vae,
                },
            },
            // RMBG 3.0 as Bria's int8_tensorwise + ConvRot build (8.41 GB) with the matching int8 Qwen3-VL-4B encoder; same recipe and licence.
            new CatalogEntry
            {
                Id = "rmbg3-int8", Modality = vis, DisplayName = "Bria RMBG 3.0 (int8 ConvRot)",
                Architecture = "Fibo 2.0 DiT edit, 4-step distilled (alpha matte)", Status = vp,
                CliDrivable = true,
                Features = CatalogFeatures.BackgroundRemoval | CatalogFeatures.AlphaMatte | CatalogFeatures.ReleasesGeneratorFirst,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "briaai/RMBG-3.0-Comfy", RepoPath = "diffusion_models/rmbg3_int8_convrot.safetensors",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "bc29b9a87ed378596c5ca5bc0c5bdfaa8aabc8415d33f3c767f9a3cbd9fd566d" },
                    SideModels.Fibo2Qwen3VL4BInt8,
                    SideModels.Fibo2Vae,
                },
            },

            // Real-ESRGAN pixel-space super-resolution. The official release files live on GitHub, not HuggingFace;
            // these repos mirror them byte-for-byte — x4plus is the copy the ControlNet annotator bundle carries
            // (five independent HF uploads share its hash), anime6b's hash agrees across four uploads, x2plus is a
            // single-file mirror whose size matches the v0.2.1 release (67,061,725 bytes). All three are the
            // BasicSR .pth form (a params_ema envelope) that the pickle loader unwraps and RealEsrganConverter
            // normalizes; RrdbNet geometry is inferred from the keys at load.
            new CatalogEntry
            {
                Id = "real-esrgan-x4plus", Modality = vis, DisplayName = "Real-ESRGAN x4plus (general 4× upscaler)",
                Architecture = "RRDBNet (23 RRDB, 64 feat, 32 growth)", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "lllyasviel/Annotators", RepoPath = "RealESRGAN_x4plus.pth",
                        TargetSubdir = "Vision/Upscale", Role = "transformer",
                        Sha256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1" },
                },
            },
            new CatalogEntry
            {
                Id = "real-esrgan-x2plus", Modality = vis, DisplayName = "Real-ESRGAN x2plus (general 2× upscaler)",
                Architecture = "RRDBNet (23 RRDB, 64 feat, 32 growth, one upsample stage)", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "ishaansutaria35/RealESRGAN_x2plus", RepoPath = "RealESRGAN_x2plus.pth",
                        TargetSubdir = "Vision/Upscale", Role = "transformer",
                        Sha256 = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb" },
                },
            },
            new CatalogEntry
            {
                Id = "real-esrgan-anime6b", Modality = vis, DisplayName = "Real-ESRGAN x4plus anime 6B (4× upscaler for line art / anime)",
                Architecture = "RRDBNet (6 RRDB, 64 feat, 32 growth)", Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "ximso/RealESRGAN_x4plus_anime_6B", RepoPath = "RealESRGAN_x4plus_anime_6B.pth",
                        TargetSubdir = "Vision/Upscale", Role = "transformer",
                        Sha256 = "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da" },
                },
            },

            // Restoration (SeedVR2). Every variant that loads is listed, and the Restore Model choice runs the one picked.
            // Comfy-Org's repacks are the defaults: ComfyUI's own files, with the numz keys plus two conditioning tensors
            // the converter drops. numz's original fp16 files stay selectable. mxfp8 and nvfp4 widen to F16 at load, so they
            // run as the fp16 file does. int8 is not listed: the converter does not read its ConvRot layout yet.
            // The 7B mxfp8 and nvfp4 entries are not file-verified: they take the converter path the 3B files verified.
            // Every variant reads the shared VAE and embedding.
            // The default is ByteDance's official checkpoint: the Comfy-Org repack below is fp16 but not the same weights, and
            // scores 0.746 on the reference gate, against 0.9995 for this file. The engine casts it to fp16 on load.
            new CatalogEntry
            {
                Id = "seedvr2-3b", Modality = Modality.Restore, DisplayName = "SeedVR2-3B (ByteDance official)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets =
                [
                    new() { Repo = "ByteDance-Seed/SeedVR2-3B", RepoPath = "seedvr2_ema_3b.pth",
                        TargetSubdir = "diffusion_models", Role = "transformer",
                        Sha256 = "6bcc5ac59447e97b100477480aebb01be2ec724c8340bb83faae21f64848604b" },
                    SeedVr2Variants.Vae(),
                    SeedVr2Variants.Embeddings(),
                ],
            },
            new CatalogEntry
            {
                Id = "seedvr2-3b-comfy", Modality = Modality.Restore, DisplayName = "SeedVR2-3B (Comfy-Org fp16 repack)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_3b_fp16.safetensors", "98669fd2c06df5eca88baf68cd5c478775c8e61fc110e598c52b350145ea2660"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-3b-fp8", Modality = Modality.Restore, DisplayName = "SeedVR2-3B (Comfy-Org fp8)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_3b_fp8_e4m3fn.safetensors", "a0226eaa2c3e6f47ae5ce83225120f16479da890ced1a3bc32b1a14619787914"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-3b-mxfp8", Modality = Modality.Restore, DisplayName = "SeedVR2-3B (Comfy-Org mxfp8)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_3b_mxfp8.safetensors", "768623e3bfb1752b4d0668782751b5fead58b1bcb153f0b5e03a423095630297"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-3b-nvfp4", Modality = Modality.Restore, DisplayName = "SeedVR2-3B (Comfy-Org nvfp4)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_3b_nvfp4.safetensors", "c8dea38b04d43295621726e2cd371c0d2d001006169c113aea17950f2cb2e295"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-3b-numz", Modality = Modality.Restore, DisplayName = "SeedVR2-3B (numz original fp16)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets =
                [
                    new() { Repo = "numz/SeedVR2_comfyUI", RepoPath = "seedvr2_ema_3b_fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/SeedVR2", Role = "transformer",
                        Sha256 = "2fd0e03a3dad24e07086750360727ca437de4ecd456f769856e960ae93e2b304" },
                    SeedVr2Variants.Vae(),
                    SeedVr2Variants.Embeddings(),
                ],
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b", Modality = Modality.Restore, DisplayName = "SeedVR2-7B (Comfy-Org fp16)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_7b_fp16.safetensors", "2742ca6fee63bc5cc1773f426dd4b07b78cad27f51c9ea5cd42b035e6b592252"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b-fp8", Modality = Modality.Restore, DisplayName = "SeedVR2-7B (Comfy-Org fp8)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_7b_fp8_e4m3fn.safetensors", "5065e77d647dd553d9090a81e20d6de590d931a61df79d785e008433926ee418"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b-sharp", Modality = Modality.Restore, DisplayName = "SeedVR2-7B sharp (Comfy-Org fp16)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_7b_sharp_fp16.safetensors", "70823bca54b9c24eeb56e1c452697c7c2a430867e58db0e376c6e260f3a4489d"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b-sharp-fp8", Modality = Modality.Restore, DisplayName = "SeedVR2-7B sharp (Comfy-Org fp8)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_7b_sharp_fp8_e4m3fn.safetensors", "7602c5f70868d28e7730035e4e9d745b05d661c8f0a7eb758e63f9c8603596ef"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b-mxfp8", Modality = Modality.Restore, DisplayName = "SeedVR2-7B (Comfy-Org mxfp8)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_7b_mxfp8.safetensors", "b40804f47910d96c5089c728cc7ec8b57b956750eabb6397dc4e6e697477263d"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b-nvfp4", Modality = Modality.Restore, DisplayName = "SeedVR2-7B (Comfy-Org nvfp4)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_7b_nvfp4.safetensors", "cc4af1a7bd5377066496f393555478323e806fa21163bdbe3409451aface9b93"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b-sharp-mxfp8", Modality = Modality.Restore, DisplayName = "SeedVR2-7B sharp (Comfy-Org mxfp8)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_7b_sharp_mxfp8.safetensors", "0d621ec1561a11ca9b5f432ec6d4e09b263b61f4b83b0280552c8b4add030ec3"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b-sharp-nvfp4", Modality = Modality.Restore, DisplayName = "SeedVR2-7B sharp (Comfy-Org nvfp4)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets = SeedVr2Variants.ComfyOrg("seedvr2_7b_sharp_nvfp4.safetensors", "80d57af7722f5a5bd4c01d2ab2688f2bf05e552e59d3d3287257de709db10397"),
            },
            new CatalogEntry
            {
                Id = "seedvr2-7b-numz", Modality = Modality.Restore, DisplayName = "SeedVR2-7B (numz original fp16)",
                Architecture = "NaDiT (windowed MM-DiT) + s8c16t4 causal video VAE, one-step", Status = vp,
                CliDrivable = true,
                Assets =
                [
                    // Installs from the previous catalog saved this file under its numz name.
                    new() { Repo = "numz/SeedVR2_comfyUI", RepoPath = "seedvr2_ema_7b_fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/SeedVR2", TargetName = "seedvr2_7b_dit_f16.safetensors",
                        LegacyTargetNames = ["seedvr2_ema_7b_fp16.safetensors"], Role = "transformer",
                        Sha256 = "7b8241aa957606ab6cfb66edabc96d43234f9819c5392b44d2492d9f0b0bbe4a" },
                    SeedVr2Variants.Vae(),
                    SeedVr2Variants.Embeddings(),
                ],
            },

            // Video
            new CatalogEntry
            {
                Id = "ltx-video", Modality = vid, DisplayName = "LTX-Video", Architecture = "DiT + video VAE", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Single file bundles DiT + VAE; T5-XXL resolves as a side model (SideModels.T5XxlEnconly).
                    new() { Repo = "Lightricks/LTX-Video", RepoPath = "ltx-video-2b-v0.9.safetensors",
                        TargetSubdir = "Stable-Diffusion/LtxVideo", Role = "transformer",
                        Sha256 = "fb48c9fee3545631eeee6d039d45661a9ecc7a2eedf11cecd38ffca6eae0ae3b" },
                },
            },
            new CatalogEntry
            {
                Id = "wan", Modality = vid, DisplayName = "Wan 2.2 (T2V + I2V)", Architecture = "DiT + Wan VAE", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // TI2V-5B; umT5-XXL + the Wan2.2 VAE resolve as side models inside WanVideoRecipe.
                    new() { Repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", RepoPath = "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/Wan", Role = "transformer",
                        Sha256 = "456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e" },
                },
            },
            WanA14B("wan-22-t2v-a14b", "Wan 2.2 T2V A14B", "t2v",
                highSha: "cad711ae211c8b23455ec68cd6a190a33a3d874234a77eb57266d73f8f0e6c9f",
                lowSha: "e71b96d7c82e638694c5e7fb98fac4bfb0e4ddc5fbbb4b1df40da8f0f1278a97"),
            WanA14B("wan-22-i2v-a14b", "Wan 2.2 I2V A14B", "i2v",
                highSha: "6122e79d55e0f235698d11d657f3b196c5273c830da00b2b013c5a048d5e6a42",
                lowSha: "5471a457b6ac404202a5fbe6c11595a3d5641fc766b00f38763f72303fffc21e"),
            new CatalogEntry
            {
                Id = Recipes.Video.BerniniRecipe.Small13BId, Modality = vid, DisplayName = "Bernini-R 1.3B (video generation and editing)",
                Architecture = "Wan 2.1 DiT with in-context video and image tokens + Wan VAE", Status = vp, CliDrivable = true,
                HuggingFaceRepo = "Comfy-Org/Bernini-R",
                Assets = [BerniniAsset("wan2.1_bernini_1.3B_fp16.safetensors", "transformer",
                    "80fa7848325b948eb29c61b46af5c22a748b0b1f1d66039f6f56c5c77e9ed803")],
            },
            new CatalogEntry
            {
                Id = Recipes.Video.BerniniRecipe.A14BId, Modality = vid, DisplayName = "Bernini-R A14B (video generation and editing)",
                Architecture = "Wan 2.2 DiT pair (high/low-noise experts) with in-context video and image tokens + Wan VAE", Status = vp,
                CliDrivable = true, HuggingFaceRepo = "Comfy-Org/Bernini-R",
                Assets =
                [
                    BerniniAsset("wan2.2_bernini_r_high_noise_fp8_scaled.safetensors", "transformer",
                        "9ff3d7369da98f8eaf71045f7d0e99d5e344eea5e7dc934a930608786fe73f52"),
                    BerniniAsset("wan2.2_bernini_r_low_noise_fp8_scaled.safetensors", ModelAsset.LowNoiseExpertRole,
                        "ce35c070f345c91abe43d6bf29b0eccb8687e4026fadc0e0a70a73c9afb7bbb3"),
                ],
            },
            new CatalogEntry
            {
                Id = "lance-video", Modality = vid, DisplayName = "Lance (Video, T2V)", Architecture = "unified multimodal DiT", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Diffusers-style shard folder (ByteDance Lance_3B_Video); the Wan2.2 VAE resolves as a side
                    // model. Only the two files LanceVideoRecipe actually reads (the shard + tokenizer.json for the
                    // embedded byte-level BPE) — llm_config.json/vocab.json/merges.txt/generation_config.json ship
                    // in the repo but nothing in the loader path reads them.
                    new() { Repo = "bytedance-research/Lance", RepoPath = "Lance_3B_Video/model.safetensors",
                        TargetSubdir = "Stable-Diffusion/Lance/Lance_3B_Video", Role = "transformer",
                        Sha256 = "7f0550e1d1511b29a4740a67c1e18e176302a4ecb3177c8a5850ff5fe6447c25" },
                    new() { Repo = "bytedance-research/Lance", RepoPath = "Lance_3B_Video/tokenizer.json",
                        TargetSubdir = "Stable-Diffusion/Lance/Lance_3B_Video", Role = "tokenizer",
                        Sha256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539" },
                },
            },
            new CatalogEntry
            {
                Id = "kandinsky5-video", Modality = vid, DisplayName = "Kandinsky 5 Video", Architecture = "DiT (Qwen2.5-VL + CLIP)", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // T2V-Lite-5s diffusers folder: transformer/ + a bundled vae/ that IS the shared HunyuanVideo 3D
                    // VAE in diffusers naming (Kandinsky5CheckpointConverter.LoadHunyuanVideoVae); Qwen2.5-VL-7B +
                    // CLIP-L resolve as side models inside Kandinsky5VideoRecipe.
                    new() { Repo = "kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers", RepoPath = "transformer/diffusion_pytorch_model.safetensors",
                        TargetSubdir = "Stable-Diffusion/Kandinsky5/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers/transformer", Role = "transformer", Sha256 = "9bd1cb1e67d07de19458b9ad288b906815411c68dad7910d042ceb66f61f9f44" },
                    new() { Repo = "kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers", RepoPath = "vae/diffusion_pytorch_model.safetensors",
                        TargetSubdir = "Stable-Diffusion/Kandinsky5/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers/vae", Role = "vae", Sha256 = "7c68a6295f9034a88225fbafb1f3258291a08d57a1fdb938233fa57b1b8f4883" },
                },
            },
            new CatalogEntry
            {
                // Gated: yunyangge/MovieRoll asks for acceptance of its access conditions. The sha256 is the LFS object id from the repo's raw
                // pointer file (33,291,800,480 bytes, a full-precision DiT). The entry stays ValidationPending until a real-weight run validates it.
                Id = "movieroll", Modality = vid, DisplayName = "MovieRoll (distilled T2V)", Architecture = "HunyuanVideo-1.5 DiT + rolling KV sampler",
                Status = vp, CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "yunyangge/MovieRoll", RepoPath = "distilled/t2v/model.safetensors",
                        TargetSubdir = "Stable-Diffusion/MovieRoll/distilled-t2v", Role = "transformer",
                        Sha256 = "410694c3e24f6c5d3a53485fbebdfe8e9cc18165f103623eee21f6ff3b91b169" },
                },
            },
            new CatalogEntry
            {
                Id = "hunyuan-video", Modality = vid, DisplayName = "HunyuanVideo 13B (T2V)", Architecture = "MMDiT + 3D causal VAE", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Comfy-Org repacked bf16 DiT; LLaVA-Llama-3-8B + CLIP-L + the 3D VAE resolve as side models.
                    new() { Repo = "Comfy-Org/HunyuanVideo_repackaged", RepoPath = "split_files/diffusion_models/hunyuan_video_t2v_720p_bf16.safetensors",
                        TargetSubdir = "Stable-Diffusion/HunyuanVideo", Role = "transformer", Sha256 = "c6ff2d107f0fec571fe276ad847468404ed01855c28c0be8859c3b311daec52a" },
                },
            },
            new CatalogEntry
            {
                Id = "fastframes-s", Modality = vid, DisplayName = "FastFrames S (1.3B, text-to-video)", Architecture = "frame-wise causal Wan DiT + KV refiner + pixel decoder", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Apple's FastFrames-S companions plus the Causal Forcing++ generator they were trained with (Apache-2.0).
                    // The generator is a PyTorch pickle read through the safe subset reader; nothing in it is executed.
                    new() { Repo = "zhuhz22/Causal-Forcing", RepoPath = "causal-forcing++/framewise-2step.pt",
                        TargetSubdir = "FastFrames/fastframes-s", TargetName = "framewise-2step.pt", Role = "transformer",
                        Sha256 = "8f899a016dffb9539788fac82c6200e43ef6e23b6e61ec6b885bb507a760ce42" },
                    new() { Repo = "apple/FastFrames-S", RepoPath = "fastframes-s/kv_refiner.safetensors",
                        TargetSubdir = "FastFrames/fastframes-s", TargetName = "kv_refiner.safetensors", Role = "kv refiner",
                        Sha256 = "b4f36d00effd78a60435526dcc2b1a0e6bbed0f09621ee8ab4019460769a7bbb" },
                    new() { Repo = "apple/FastFrames-S", RepoPath = "fastframes-s/pixel_decoder.safetensors",
                        TargetSubdir = "FastFrames/fastframes-s", TargetName = "pixel_decoder.safetensors", Role = "pixel decoder",
                        Sha256 = "815682581f6376d2cdacc60568facf1bd979112091e4157fb6c00ae946b89b32" },
                },
            },
            new CatalogEntry
            {
                Id = "pixvid-t2v-1p3b-480p", Modality = vid, DisplayName = "PixVid 1.3B 480p (text-to-video)", Architecture = "pixel-space Wan2.1 DiT + convolutional pixel head", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Roblox's release (Apache-2.0), one folder per model. config.json names the model and its schedule shift, and the recipe
                    // reads it beside the weights: the world model in the same repo has the same tensor names.
                    new() { Repo = "Roblox/PixVid", RepoPath = "t2v-1p3b-480p/model-00001-of-00001.safetensors",
                        TargetSubdir = "PixVid/t2v-1p3b-480p", TargetName = "model-00001-of-00001.safetensors", Role = "transformer",
                        Sha256 = "1ebc26d63b466d5ad10124cad6cfa3523eab7e71468c9da8fc995a9f0ed0cba0" },
                    new() { Repo = "Roblox/PixVid", RepoPath = "t2v-1p3b-480p/config.json",
                        TargetSubdir = "PixVid/t2v-1p3b-480p", TargetName = "config.json", Role = "config",
                        Sha256 = "88cf3d9773b496fc2c61bcbcbcf9c6dd8b57cd2e37af7ccd2ce73d067bf112c6" },
                },
            },
            new CatalogEntry
            {
                Id = "pixvid-t2v-14b-480p", Modality = vid, DisplayName = "PixVid 14B 480p (text-to-video)", Architecture = "pixel-space Wan2.1 DiT + convolutional pixel head", Status = vp,
                CliDrivable = true,
                Assets = PixVidAssets("t2v-14b-480p", "3460ec61cdeff50e234090ad61a9f57a98c20aae734fcc24dcbb8de19a5dc063", "47cb7260163b14d46c8216cc1d26967aae40323ac4347347b94d6645d322747c",
                [
                    "75e7e672938c961028808c3d13f012ddca87ab38e20bdd7ea30f70f8a8c310ae",
                    "4c29a70b378f113c23e6c4de721fdeb1240e4c1a3f56ffc2ac81605b967a1fdc",
                    "9ac092e1a1ca046f0231f813f106059b6f20837112068cec0bba92eb446dc0ba",
                    "49ad43a4d534bd2ac63346fbb23916a818d40689bc8328e0ec34f9011ff33698",
                    "bc316cd77ff658522f0c8c9b2ee61c865b18833df43999227bc97bf8e4a6fc03",
                    "e8314cb9db85214d2606595f01422ce2f67c6c1df811cb64d1d11043376932a0",
                    "6c1ac33b0ec57a29b2bcfba239ee4225014ddc7048ad57ad71dca5201c040bf8",
                ]),
            },
            new CatalogEntry
            {
                Id = "pixvid-t2v-14b-960p", Modality = vid, DisplayName = "PixVid 14B 960p (text-to-video)", Architecture = "pixel-space Wan2.1 DiT + convolutional pixel head", Status = vp,
                CliDrivable = true,
                Assets = PixVidAssets("t2v-14b-960p", "750c37e00533d915c216e71002258dab90c409dd3432a92b521bf7dc5c6cb68e", "95b06afaeef409d0bcd996163129aef85a21b07ce2d32eab43ef3be0e512e39a",
                [
                    "dd22556d9178722d4e1cf0ebe2964f3625280a29932507caf127c5f8407a5582",
                    "ea7ae5bb5a5b1f00be08428b1f28c2b48e205999564cc183dd24c92b5b61395a",
                    "3101eae86454c1fff18972d747aadc96088076224d5ea4f344baf7b11e1c147a",
                    "b27cbc48a5e10f54681640849295ae9e031ef0496f97ef6fdffef9793a26a453",
                    "8c4615e6703a21c7e5cd0db62d03fe35e99963ff95d60d13d00f264129340cd2",
                    "f5467a9ca06b100499f59c72f528f88116f07ed2f5ecd0582cd282079dfc4de6",
                    "0b12b7a7732461e53cfe55a32a537937fd1ef78fc5f22ddbd7382d3a6164c364",
                ]),
            },
            new CatalogEntry
            {
                Id = "fastframes-l", Modality = vid, DisplayName = "FastFrames L (14B, text-to-video)", Architecture = "frame-wise causal Wan DiT + KV refiner + pixel decoder", Status = vp,
                // The frame KV cache is not streamed, so 81 frames need an 80 GB card (block streaming alone does not fit them). An 81-frame
                // clip ran through this CLI on an H100 80GB (docs/Checklists/PARITY_VERIFICATION.md).
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Apple's FastFrames-L, all three files.
                    new() { Repo = "apple/FastFrames-L", RepoPath = "fastframes-l/dit.safetensors",
                        TargetSubdir = "FastFrames/fastframes-l", TargetName = "dit.safetensors", Role = "transformer",
                        Sha256 = "cd0ec8980516663d623186fafe4b2a3ca9398e7ed29ccce1c65581640bef15de" },
                    new() { Repo = "apple/FastFrames-L", RepoPath = "fastframes-l/kv_refiner.safetensors",
                        TargetSubdir = "FastFrames/fastframes-l", TargetName = "kv_refiner.safetensors", Role = "kv refiner",
                        Sha256 = "841047b9226cf770ca19f99ef718edcb57db29c29ee58a64f9ae5dc1d6fbdf74" },
                    new() { Repo = "apple/FastFrames-L", RepoPath = "fastframes-l/pixel_decoder.safetensors",
                        TargetSubdir = "FastFrames/fastframes-l", TargetName = "pixel_decoder.safetensors", Role = "pixel decoder",
                        Sha256 = "75e6c99c358a3d8b87476add2c732b0853aef76279bae4c807a6157e95555f55" },
                },
            },
            new CatalogEntry
            {
                // LongCat-Video, the base family, from the upstream repo pinned to meituan-longcat/LongCat-Video @ 03b55529 (the F32 DiT, 54.3 GB;
                // shard sha256 are the HF tree's LFS oids; the index and config are git blobs and carry no hash here). Licence: MIT, as the model
                // card, the README's licence section and the LICENSE file state it. The base project page (meituan-longcat.github.io/LongCat-Video)
                // states no licence or use restriction; the academic-use-only statement and upstream issue #165 recorded on the avatar rows
                // concern the avatar releases. The distilled build is its own row (longcat-video-distilled, which carries cfg_step_lora); the refinement LoRA is not a row asset.
                Id = "longcat-video", Modality = vid, DisplayName = "LongCat-Video (text and image to video)",
                Architecture = "flow-matching DiT, 13.6B", Status = vp, CliDrivable = true,
                HuggingFaceRepo = "meituan-longcat/LongCat-Video",
                Assets =
                [
                    .. LongCatVideoDitAssets(),
                    // The text encoder and VAE are the engine's existing pinned side models, shared rather than fetched twice.
                    SideModels.Umt5Xxl,
                    SideModels.Wan21Vae,
                ],
            },
            new CatalogEntry
            {
                // LongCat-Video, the base family, from the upstream repo pinned to meituan-longcat/LongCat-Video @ 03b55529 (the F32 DiT, 54.3 GB;
                // shard sha256 are the HF tree's LFS oids; the index and config are git blobs and carry no hash here). Licence: MIT, as the model
                // card, the README's licence section and the LICENSE file state it. The base project page (meituan-longcat.github.io/LongCat-Video)
                // states no licence or use restriction; the academic-use-only statement and upstream issue #165 recorded on the avatar rows
                // concern the avatar releases. The distilled build is its own row (longcat-video-distilled, which carries cfg_step_lora); the refinement LoRA is not a row asset.
                Id = "longcat-video-distilled", Modality = vid, DisplayName = "LongCat-Video distilled (text and image to video, 16 steps)",
                Architecture = "flow-matching DiT, 13.6B", Status = vp, CliDrivable = true,
                HuggingFaceRepo = "meituan-longcat/LongCat-Video",
                Assets =
                [
                    .. LongCatVideoDitAssets(),
                    // The distilled path's LoRA: the recipe reads it from lora/ beside the checkpoint's dit/ folder and refuses to run without it.
                    new() { Repo = "meituan-longcat/LongCat-Video", RepoPath = "lora/cfg_step_lora.safetensors",
                        TargetSubdir = "LongCat/LongCat-Video/lora", TargetName = "cfg_step_lora.safetensors", Role = "lora",
                        Sha256 = "1a903b49d62571e343258211300668f4b8d375842388092781bd11e364ae65a9" },
                    // The text encoder and VAE are the engine's existing pinned side models, shared rather than fetched twice.
                    SideModels.Umt5Xxl,
                    SideModels.Wan21Vae,
                ],
            },
            new CatalogEntry
            {
                // LongCat-Video-Avatar 1.5 weights from the upstream repo, pinned to meituan-longcat/LongCat-Video-Avatar-1.5 @ 92016c71
                // (bf16 base_model; shard sha256 are the HF tree's LFS oids; index and config are git blobs and carry no hash here).
                // Licence conflict, recorded not resolved: MIT on the model card, "academic use only and commercial use is not permitted" on the
                // project page, upstream issue #165 unanswered. Likeness generation: the depicted person's consent is required.
                // The 1.5 layout is distilled (8 steps, guidance off); the recipe runs this row on that path by default, and a 1.6 request routes
                // to the 1.6 INT8 row (a row's settings must match its weights). The Whisper front end is not a row asset: the recipe reads the audio stack's cached copy
                // (stt/openai--whisper-large-v3 @ 06f233fe). TargetSubdir is LongCat/<row>, the family-folder convention (FastFrames/, Vision/,
                // LLM/), not the Comfy-style diffusion_models/ layout. The Hartsy-hosted repack is a later swap that needs the user's upload OK.
                Id = "longcat-avatar", Modality = vid, DisplayName = "LongCat-Video-Avatar 1.5 (speech and image to video, consent required)",
                Architecture = "flow-matching DiT with per-block audio cross-attention", Status = vp, CliDrivable = true,
                HuggingFaceRepo = "meituan-longcat/LongCat-Video-Avatar-1.5",
                Assets = new ModelAsset[]
                {
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model/diffusion_pytorch_model-00001-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model", Role = "transformer", Sha256 = "c6140bdeb791620f2caa1f7c4d931dd4499bbafd148acdd65f1cdc254bd45eb2" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model/diffusion_pytorch_model-00002-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model", Role = "transformer", Sha256 = "90f71c9038c3d5fc596cc2bb2fc74c598b289bc76f57096277a42ff5bc9c37d9" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model/diffusion_pytorch_model-00003-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model", Role = "transformer", Sha256 = "bf69617758bfb0a2ca73d97341725dada77cc5fd2f07d07806beac3ecc5e0e6a" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model/diffusion_pytorch_model-00004-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model", Role = "transformer", Sha256 = "0540804fa47d2558ddc88d19dcf4a58ff7739673ec4da56cb2b1c5623810c57c" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model/diffusion_pytorch_model-00005-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model", Role = "transformer", Sha256 = "91eedc26cf8a11a147cb0b29d640ccbd0c411c1b5f1949fad12003f48a9906c8" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model/diffusion_pytorch_model-00006-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model", Role = "transformer", Sha256 = "5fdb0fbff4bc75ea9bf1573c3551a974da4ab05b64b7cdd835a9b0d377374d1d" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model/diffusion_pytorch_model.safetensors.index.json",
                        TargetSubdir = "LongCat/avatar-1.5/base_model", Role = "config" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model/config.json",
                        TargetSubdir = "LongCat/avatar-1.5/base_model", Role = "config" },
                    // The distillation LoRA of the 8-step path.
                    LongCatAvatar15DmdLora(),
                    // The text encoder and VAE are the engine's existing pinned side models, shared rather than fetched twice.
                    SideModels.Umt5Xxl,
                    SideModels.Wan21Vae,
                },
            },
            new CatalogEntry
            {
                // LongCat-Video-Avatar 1.5, the per-row INT8 release (base_model_int8) of the same repo at 92016c71 (15,880,382,936 B across four
                // shards; shard sha256 are the HF tree's LFS oids; the index and configs are git blobs and carry no hash here). Same 8-step distilled
                // path and dmd_lora as the BF16 row, which it shares on disk. Licence conflict and consent as that row.
                Id = HartsyInference.Engine.Recipes.Video.LongCatAvatarVariants.Avatar15Int8FamilyId, Modality = vid,
                DisplayName = "LongCat-Video-Avatar 1.5 INT8 (speech and image to video, consent required)",
                Architecture = "flow-matching DiT with per-block audio cross-attention", Status = vp, CliDrivable = true,
                HuggingFaceRepo = "meituan-longcat/LongCat-Video-Avatar-1.5",
                Assets =
                [
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model_int8/quantized_model-00001-of-00004.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model_int8", Role = "transformer", Sha256 = "ccf575d8cdf8e762272e2d4e52ae1a7c0b5d1fa81e26dfa4592867de4dd9a4fd" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model_int8/quantized_model-00002-of-00004.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model_int8", Role = "transformer", Sha256 = "af6ddb737ad66d12fd5892adee568c14314143ebd4388d3ab9cc6065754b3688" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model_int8/quantized_model-00003-of-00004.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model_int8", Role = "transformer", Sha256 = "6a349b76592b4752c2967235af457824d8938e3514bad8e78cfa86009e8a9bf5" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model_int8/quantized_model-00004-of-00004.safetensors",
                        TargetSubdir = "LongCat/avatar-1.5/base_model_int8", Role = "transformer", Sha256 = "ab54b648a3f6a53946f07dd0a21441e2a8cb1aa8da17996b5f3f7f2e1370705b" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model_int8/quantized_model.safetensors.index.json",
                        TargetSubdir = "LongCat/avatar-1.5/base_model_int8", Role = "config" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model_int8/config.json",
                        TargetSubdir = "LongCat/avatar-1.5/base_model_int8", Role = "config" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.5", RepoPath = "base_model_int8/quantization_config.json",
                        TargetSubdir = "LongCat/avatar-1.5/base_model_int8", Role = "config" },
                    LongCatAvatar15DmdLora(),
                    // The text encoder and VAE are the engine's existing pinned side models, shared rather than fetched twice.
                    SideModels.Umt5Xxl,
                    SideModels.Wan21Vae,
                ],
            },
            new CatalogEntry
            {
                // LongCat-Video-Avatar 1.6, the per-row INT8 release (base_model_int8) from meituan-longcat/LongCat-Video-Avatar-1.6. The 1.6 build
                // runs the 8-step distilled path with its loraA (DMD) and loraB (OPSD) mixed per step (upstream --use_distill, mix_steps 4). The INT8 files share the
                // layout the 1.5 INT8 release uses (15,880,145,024 B across four shards); the loader reads the INT8 index and converts the weights.
                // Shards, index and configs are pinned by the HF tree (lfs oids; the index and config are git blobs and carry no hash here). Sizes in bytes.
                // Licence conflict as the 1.5 row: MIT on the model card, "academic use only and commercial use is not permitted" on the project page.
                // Likeness generation: the depicted person's consent is required. Routed by the id "longcat-avatar-1.6" (CLI: longcat-avatar:1.6).
                Id = HartsyInference.Engine.Recipes.Video.LongCatAvatarVariants.Avatar16FamilyId, Modality = vid, DisplayName = "LongCat-Video-Avatar 1.6 INT8 (speech and image to video, consent required)",
                Architecture = "flow-matching DiT with per-block audio cross-attention", Status = vp, CliDrivable = true,
                HuggingFaceRepo = "meituan-longcat/LongCat-Video-Avatar-1.6",
                Assets =
                [
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model_int8/quantized_model-00001-of-00004.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model_int8", Role = "transformer", Sha256 = "59bc93c0100bbeb2f1cd4fcb274e556270248beadbcd5ce3386a1b35070ed2b5" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model_int8/quantized_model-00002-of-00004.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model_int8", Role = "transformer", Sha256 = "2e132eb2b8277a8c34ed6ac1ff823af35e7105219e18f7f619b943d8144b06f4" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model_int8/quantized_model-00003-of-00004.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model_int8", Role = "transformer", Sha256 = "e382678dea3e8da14b9c0947381005b39268accba26df3aef0cb1b5e91852c2f" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model_int8/quantized_model-00004-of-00004.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model_int8", Role = "transformer", Sha256 = "69d819629f55e5a06c295dc03c55ba94b3557c885879802237ce593b74fb4df6" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model_int8/quantized_model.safetensors.index.json",
                        TargetSubdir = "LongCat/avatar-1.6/base_model_int8", Role = "config" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model_int8/config.json",
                        TargetSubdir = "LongCat/avatar-1.6/base_model_int8", Role = "config" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model_int8/quantization_config.json",
                        TargetSubdir = "LongCat/avatar-1.6/base_model_int8", Role = "config" },
                    .. LongCatAvatar16Loras(),
                    // The text encoder and VAE are the engine's existing pinned side models, shared with the 1.5 row.
                    SideModels.Umt5Xxl,
                    SideModels.Wan21Vae,
                ],
            },
            new CatalogEntry
            {
                // LongCat-Video-Avatar 1.6, the BF16 base_model of the same repo (31,706,008,384 B across six shards; shard sha256 are the HF tree's LFS
                // oids at acfc6282; the index and config are git blobs and carry no hash here). Same 8-step path and LoRA mix as the INT8 row,
                // whose LoRA files it shares on disk. Licence conflict and consent as the 1.5 row. Routed by its own id only.
                Id = HartsyInference.Engine.Recipes.Video.LongCatAvatarVariants.Avatar16Bf16FamilyId, Modality = vid,
                DisplayName = "LongCat-Video-Avatar 1.6 BF16 (speech and image to video, consent required)",
                Architecture = "flow-matching DiT with per-block audio cross-attention", Status = vp, CliDrivable = true,
                HuggingFaceRepo = "meituan-longcat/LongCat-Video-Avatar-1.6",
                Assets =
                [
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model/diffusion_pytorch_model-00001-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model", Role = "transformer", Sha256 = "bdda91efcb20fbd04bb329b6f069f68ff97e86054ddc7034bc2d55a297abf88e" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model/diffusion_pytorch_model-00002-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model", Role = "transformer", Sha256 = "a94566ecbb61caa2909b5de78fc542513d9093f90b49b6805aa99f3a9539234c" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model/diffusion_pytorch_model-00003-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model", Role = "transformer", Sha256 = "4af3d66b9789caf0a11f4e5cb19e3298655ea4673c975cb288a34a0399c032c5" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model/diffusion_pytorch_model-00004-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model", Role = "transformer", Sha256 = "311e2db9d5b89beae43bb97bd91fc44ca328c8711211b84112cc52f16ca3f7ac" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model/diffusion_pytorch_model-00005-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model", Role = "transformer", Sha256 = "c63a0f4c31c5860325a72b50bb0c60b05666be8a7646c53096b1b9e85ec9735b" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model/diffusion_pytorch_model-00006-of-00006.safetensors",
                        TargetSubdir = "LongCat/avatar-1.6/base_model", Role = "transformer", Sha256 = "aa524b4d584f8de9596b8e1b9ec3f59aa4feba6b3c54bb80292692e2698cf32c" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model/diffusion_pytorch_model.safetensors.index.json",
                        TargetSubdir = "LongCat/avatar-1.6/base_model", Role = "config" },
                    new() { Repo = "meituan-longcat/LongCat-Video-Avatar-1.6", RepoPath = "base_model/config.json",
                        TargetSubdir = "LongCat/avatar-1.6/base_model", Role = "config" },
                    .. LongCatAvatar16Loras(),
                    // The text encoder and VAE are the engine's existing pinned side models, shared with the other rows.
                    SideModels.Umt5Xxl,
                    SideModels.Wan21Vae,
                ],
            },
            new CatalogEntry
            {
                Id = "ltx-2", Modality = vid, DisplayName = "LTX-2.3 (22B, video + audio)", Architecture = "dual-stream DiT + video/audio VAE", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    // Kijai's transformer-only split (not Lightricks' ~29GB bundled file) so this reuses the
                    // video/audio VAE + text-projection + Gemma-3-12B side models the engine already resolves —
                    // avoids re-downloading ~25GB of duplicated side-model weights.
                    new() { Repo = "Kijai/LTX2.3_comfy", RepoPath = "diffusion_models/ltx-2.3-22b-dev_transformer_only_fp8_scaled.safetensors",
                        TargetSubdir = "Stable-Diffusion/LtxVideo2", TargetName = "ltx-2.3-22b-dev-fp8.safetensors", Role = "transformer",
                        Sha256 = "f0b8f92f8a33daf7e7f508878db6d6f25f9c8bc7b90fcb5650fb402a9d9e9f13" },
                },
            },
            // LTX-2.5. Only two config keys separate its DiT from 2.3 (ff_bias off, keyframes marker on), both
            // detected from the checkpoint, but it pairs with a Gemma 4 12B text tower rather than Gemma 3 and can
            // decode through either a conv VAE or the new diffusion decoder. No Assets yet: every published build is
            // bf16 (42 GB DiT, 26 GB text encoder) or an int8-convrot repack the engine cannot read, so there is no
            // pinned download that fits a 24 GB card. Point --model-path at a checkpoint until an fp8/GGUF pair lands.
            new CatalogEntry
            {
                Id = "ltx-2.5", Modality = vid, DisplayName = "LTX-2.5 (22B dev, video + audio)",
                Architecture = "dual-stream DiT + video/audio VAE + Gemma-4-12B", Status = vp, CliDrivable = true,
            },
            // Separate id because the distilled and dev checkpoints are byte-indistinguishable — same model_version,
            // same architecture config, same tensor keys. This id asks for the distilled contract explicitly; a
            // "distilled"-named checkpoint under the dev id routes here too (LtxVideo2Variants).
            new CatalogEntry
            {
                Id = "ltx-2.5-distilled", Modality = vid,
                DisplayName = "LTX-2.5 (22B distilled: 8-step + x2 upsample + 3-step refine)",
                Architecture = "dual-stream DiT + video/audio VAE + Gemma-4-12B", Status = vp, CliDrivable = true,
            },
            // Cosmos-Predict1 Video2World — discrete-token autoregressive video continuation (T5-11B cross-attn +
            // DV8x16x16 tokenizer + AR backbone). Engine-only; run via the sample invocation in VideoCommand help.
            E("cosmos-predict1-5b-v2w", vid, "Cosmos-Predict1 5B Video2World", "AR discrete-token transformer", vp),
            E("cosmos-predict1-13b-v2w", vid, "Cosmos-Predict1 13B Video2World", "AR discrete-token transformer", vp),
            new CatalogEntry
            {
                // The fp8 DiT is the production build: fully resident on a 24 GB card, against ~90 s/step for the
                // 66 GB bf16. LoRA is the one thing it cannot do — a merge has to rewrite weights in full precision —
                // so point --model-path at 'minimax_h3_fl2va_pruned_bf16.safetensors' (40 GB, same repo) for that.
                // Ref2VA is a SEPARATE checkpoint in this repo ('minimax_h3_ref2va_*'), not a mode of this one.
                Id = "minimax-h3", Modality = vid, DisplayName = "MiniMax-H3 (omni, video + stereo audio)",
                Architecture = "H3-Omni packed-token DiT + ViT3D video VAE + DAC/BigVGAN audio VAE", Status = vp,
                CliDrivable = true,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Comfy-Org/MiniMax-H3", RepoPath = "diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/diffusion_models", Role = "transformer",
                        Sha256 = "12944c1f7791637e7de12208aef04da82bd26b95271b1b47d817364315ade993" },
                    new() { Repo = "Comfy-Org/MiniMax-H3", RepoPath = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/text_encoders", Role = "text encoder",
                        Sha256 = "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6" },
                    new() { Repo = "Comfy-Org/MiniMax-H3", RepoPath = "vae/minimax_h3_video_vae_fp16.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/vae/MiniMaxH3", Role = "vae",
                        Sha256 = "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522" },
                    // Hash from the repo's own LFS metadata, unlike the three above: the copy staged on the dev box is
                    // the vendor MiniMaxAI original (a byte-different container of the same weights), so this one file
                    // has not been verified locally end-to-end.
                    new() { Repo = "Comfy-Org/MiniMax-H3", RepoPath = "vae/minimax_h3_audio_vae_fp32.safetensors",
                        TargetSubdir = "Stable-Diffusion/MiniMaxH3/flat/vae/MiniMaxH3", Role = "vae",
                        Sha256 = "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48" },
                },
            },

            // Duo v1 (inclusionAI): a LoRA on MiniMax-H3's Ref2VA DiT, driven chunk by chunk by a LoRA-tuned Qwen3-VL-32B. The DuoRecipe runs all three releases from supplied Intent rows (`hartsy video --duo-run-folder`; no Intent model, no ASR,
            // nothing verified on released weights). The assets are the Duo-specific LoRA files only: the user places the release's realization/backbone shards and codec/ VAEs (MiniMax-H3's own files) beside them in the release folder.
            // The distilled release ships the LoRA only: the causal release's backbone and codec files go beside it, and its run folder also holds the re-noise draws.
            // Licence: the MiniMax H3 Community License (repo LICENSE, Exhibit A). Its default terms grant rights only outside the EU, UK, Republic of Korea and United States (use and distribution), require the licence and NOTICE
            // beside any distributed file and a notice on modified files, bind recipients to the same restrictions (including no use of outputs to improve another model), and ask for "MiniMax H3" on a commercial UI and a
            // machine-generated disclosure on public outputs. The owner holds a separate MiniMax licence that allows hosting a repack; its terms are not recorded yet, so hosting stays off until they are written here.
            new CatalogEntry
            {
                Id = "duo-v1-distill", Modality = vid, DisplayName = "Duo 1.0 distill (full-duplex audio-video, 4 steps)",
                Architecture = "H3 Ref2VA DiT + rank-128 LoRA (DMD generator, shift 5.0); needs the causal release's backbone and codec files",
                Status = vp, CliDrivable = true, LoadsFromFolder = true, HuggingFaceRepo = "inclusionAI/Duo-1.0-distill",
                Assets = DuoLoraAssets("inclusionAI/Duo-1.0-distill", "duo-1.0-distill",
                    "4ca08a328ea6ecc19490bd16605164d07dd9d8dcd7d3b0774c4d9358349be10a",
                    "27b0188a15d7d52872db0005022c9737c3b128fdde9df360237aa0798a165bd4"),
            },
            new CatalogEntry
            {
                Id = "duo-v1-causal", Modality = vid, DisplayName = "Duo 1.0 causal base (full-duplex audio-video, 50 steps)",
                Architecture = "H3 Ref2VA DiT + rank-128 LoRA (causal student, shift 1.0); needs the release's backbone and codec files",
                Status = vp, CliDrivable = true, LoadsFromFolder = true, HuggingFaceRepo = "inclusionAI/Duo-1.0-causal-base",
                Assets = DuoLoraAssets("inclusionAI/Duo-1.0-causal-base", "duo-1.0-causal-base",
                    "e0a1e8802adb2fde9ddb6231056fca479a683014cad387ca39f8fc4f8f6cfd0e",
                    "36a14c91142a15321d0d1e40257afb8ab4ddf1c5eddbb8723eca18d83d0620e1"),
            },
            new CatalogEntry
            {
                Id = "duo-v1-2-causal", Modality = vid, DisplayName = "Duo 1.2 causal base (full-duplex audio-video, 50 steps)",
                Architecture = "H3 Ref2VA DiT + rank-128 LoRA (causal student, shift 1.0); needs the release's backbone and codec files",
                Status = vp, CliDrivable = true, LoadsFromFolder = true, HuggingFaceRepo = "inclusionAI/Duo-1.2-causal-base",
                Assets = DuoLoraAssets("inclusionAI/Duo-1.2-causal-base", "duo-1.2-causal-base",
                    "e0a1e8802adb2fde9ddb6231056fca479a683014cad387ca39f8fc4f8f6cfd0e",
                    "05332963e83056c3b3352329fdd55e84fb46881170f7889ddebf7ce7eede88a7"),
            },

            // 3D
            E("triposr", d3, "TripoSR", "triplane / NeRF", st, cli: true),
            E("hunyuan3d", d3, "Hunyuan3D-2 (Shape)", "Flux MMDiT + VecSet VAE", st, cli: true)
                with { Assets = Hunyuan3DAssets("Hunyuan3D-2", "hunyuan3d-dit-v2-0", "hunyuan3d", Hunyuan3DBaseWeightsSha, Hunyuan3DBaseConfigSha) },
            E("hunyuan3d-fast", d3, "Hunyuan3D-2 Fast", "guidance-distilled Flux MMDiT + VecSet VAE", st, cli: true)
                with { Assets = Hunyuan3DAssets("Hunyuan3D-2", "hunyuan3d-dit-v2-0-fast", "hunyuan3d-fast",
                    "fcf91f29922270b4cce5f266099b306c6e140f2a2382a81fc5e47752d4d41e85",
                    "705d55128ebced9fa35a310e6819a3c1de99483cccd5eda21a697e6b4e5dcce7") },
            E("hunyuan3d-turbo", d3, "Hunyuan3D-2 Turbo + FlashVDM", "step-distilled Flux MMDiT + FlashVDM turbo VAE", st, cli: true)
                with { Assets = [.. Hunyuan3DAssets("Hunyuan3D-2", "hunyuan3d-dit-v2-0-turbo", "hunyuan3d-turbo",
                    "5ee5a81e4df08a1c65b79910bf5b145a90376e526794f4607a4d5d068d62f269",
                    "4712421fe32d57c678be3be2b608acdb8871985f0b81646a883d136abc63feb7"), .. Hunyuan3DFlashVdmVaeAssets] },
            E("hunyuan3d-mv", d3, "Hunyuan3D-2mv (multiview)", "Flux MMDiT + VecSet VAE, four-view DINOv2 conditioning", st, cli: true)
                with { Assets = Hunyuan3DAssets("Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv", "hunyuan3d-mv",
                    "d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c",
                    "315fd5bf601d1d103130b9fda202f1bd28eda495e68ed1621bc823d5519c5e5b") },
            E("hunyuan3d-mini", d3, "Hunyuan3D-2mini (0.6B)", "8+16-block Flux MMDiT, 512 latents + VecSet VAE", st, cli: true)
                with { Assets = Hunyuan3DAssets("Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini", "hunyuan3d-mini",
                    "3cc66f3bea33e4062b7dbc875ffe1d70c4888914aec3e91b60f94e9bd01b522b",
                    "cabcba7f6115752c8fe5b370e12bf714936f70377a8a80f151872f76c2d64609") },
            E("hunyuan3d-paint", d3, "Hunyuan3D-2 Paint (albedo texturing)", "SD 2.1 zero-SNR UNet + multiview and reference attention, back-projected", st, cli: true)
                with { Assets = Hunyuan3DPaintAssets },
            E("hunyuan3d-paint21", d3, "Hunyuan3D-2.1 Paint (PBR texturing)", "SD 2.1 zero-SNR UNet + material, DINO and rotary multiview attention, back-projected", st, cli: true)
                with { Assets = Hunyuan3DPaint21Assets },
            E("hunyuan3d-omni", d3, "Hunyuan3D-Omni (controlled shape generation)", "Hunyuan3D-2.1 DiT with image plus point, voxel, bounding-box or pose control tokens, ShapeVAE decode", st, cli: true)
                with { Assets = Hunyuan3DOmniAssets, LoadsFromFolder = true },
            E("hunyuan3d-part", d3, "Hunyuan3D-Part P3-SAM (part segmentation)", "Sonata (PTv3) encoder + prompt-conditioned mask and IoU heads, auto-mask labelling", st, cli: true)
                with { Assets = Hunyuan3DPartAssets },
            E("hunyuan3d-xpart", d3, "Hunyuan3D-Part X-Part (part generation)", "P3-SAM boxes + Sonata/ShapeVAE conditioner + part flow DiT, a complete shape per part", st, cli: true)
                with { Assets = Hunyuan3DXPartAssets, LoadsFromFolder = true },
            E("trellis", d3, "TRELLIS (image-large)", "2-stage rectified flow + Gaussian splat", st, cli: true),
            E("cola3d", d3, "CoLa3D (scene decomposition)", "Utonia + TRELLIS.2 shape VAE + CoLa3D decomposer", st, cli: true),
            E("unirig", d3, "UniRig (auto-rigging)", "Michelangelo encoder + OPT skeleton decoder + point-transformer skinning", st, cli: true),
            Trellis2(),
            Pixal3D(),
            Idol(),
            IdolTurbo(),
            Budget3DIdol(),
            Budget3DIdolTurbo(),
            Sam3dObjects(),
            HairDeck(),

            // Interactive / world models
            E("hunyuan-gamecraft", act, "Hunyuan-GameCraft 1.0", "HunyuanVideo MM-DiT", st),
            E("matrix-game-3", act, "Matrix-Game 3.0", "5B (+28B MoE) memory-augmented", st),
            E("matrix-game-2", act, "Matrix-Game 2.0", "Wan2.1-lineage 1.8B", st),
            E("oasis", act, "Oasis-500m", "axial-attention DiT", vp, cli: true) with { World = OasisWorld },
            E("diamond", act, "DIAMOND (Atari-100k)", "EDM diffusion U-Net", vp, cli: true) with { World = DiamondWorld },
            E("sana-wm", act, "SANA-WM (stage 1)", "2.6B GDN/softmax camera DiT + LTX-2 VAE", vp, cli: true)
                with { World = SanaWmWorld, Assets = SanaWmAssets },
            E("sana-wm-streaming", act, "SANA-WM streaming", "chunk-causal distilled GDN/softmax camera DiT + causal LTX-2 VAE, optional chunk-causal LTX-2 refiner",
                vp, cli: true) with { World = SanaWmStreamingWorld },

            // Text embeddings — decoder-LLM-backed only (DecoderEmbeddingModel wraps the same verified
            // GgufLanguageModel/GenericTransformer GGUF pipeline chat models use). Not CLI-drivable yet: reachable
            // only via POST /v1/native/embeddings and the OpenAI-compat /v1/embeddings. BERT-family encoders
            // (bge/gte/nomic) are a separate, later scope — see EmbeddingService's class doc.
            new CatalogEntry
            {
                // Verified 2026-07-22 against a real transformers.AutoModel reference on the exact same token
                // ids: full 1024-dim cosine similarity = 1.000000 (see DecoderEmbeddingRealCheckpointTests).
                // f16, NOT the Q8_0 quant this repo also ships: Q8_0 hits a real, pre-existing gap where the CPU
                // backend's generic Linear/CastTo path can't dequantize block-quantized weights on its own
                // (throws "requires a dedicated dequantizer. Use GgufDequantizer instead.") — a broader Engine
                // limitation affecting quantized-GGUF inference on the CPU backend generally, not something
                // introduced by or specific to embeddings. Out of scope to fix here; f16 sidesteps it entirely.
                Id = "qwen3-embedding", Modality = emb, DisplayName = "Qwen3-Embedding-0.6B", Architecture = "Qwen3 decoder + last-token pooling",
                Status = ok, CliDrivable = false,
                Assets = new ModelAsset[]
                {
                    new() { Repo = "Qwen/Qwen3-Embedding-0.6B-GGUF", RepoPath = "Qwen3-Embedding-0.6B-f16.gguf",
                        TargetSubdir = "Embedding/qwen3-embedding", Role = "transformer",
                        Sha256 = "421a27e58d165478cc7acb984a688c2aa41404968b0203e7cd743ece44c54340" },
                },
            },
        ];
    }
}
