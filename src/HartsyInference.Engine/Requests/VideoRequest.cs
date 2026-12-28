using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes.Video;

namespace HartsyInference.Engine.Requests;

/// <summary>Native, transport-agnostic text/image-to-video request. Carries the common generation props plus the video-specific model selections, framing, trimming, and audio-track inputs the backend reads.</summary>
/// <remarks>Planning snapshots mutable collection membership but deliberately keeps media byte arrays zero-copy.
/// Callers must not modify their contents from the start of planning until generation completes; media is bound by
/// DTO and buffer reference plus length, not by a content hash.</remarks>
public sealed record VideoRequest
{
    /// <summary>The positive prompt.</summary>
    public required string Prompt { get; init; }

    /// <summary>The negative prompt, or null/empty for none.</summary>
    public string? NegativePrompt { get; init; }

    /// <summary>Output width in pixels; null uses the family's native training width.</summary>
    public int? Width { get; init; }

    /// <summary>Output height in pixels; null uses the family's native training height.</summary>
    public int? Height { get; init; }

    /// <summary>Number of denoising steps; null uses the family's officially recommended step count.</summary>
    public int? Steps { get; init; }

    /// <summary>Classifier-free guidance scale; null uses the family's officially recommended scale.</summary>
    public float? CfgScale { get; init; }

    /// <summary>Flow-match sigma shift; null uses the family's officially recommended shift.</summary>
    public float? FlowShift { get; init; }

    /// <summary>Audio-stream flow shift for joint audio/video models; null uses the detected profile's recommendation.</summary>
    public float? AudioFlowShift { get; init; }

    /// <summary>Sampler name; null uses the family's canonical solver. A family that cannot honor the named sampler refuses rather than silently substituting its own.</summary>
    public string? Sampler { get; init; }

    /// <summary>Sigma-schedule name, independent of <see cref="Sampler"/>; null keeps the family's own spacing. The two
    /// combine — a host sends them from separate dropdowns and the engine resolves them into one selection.</summary>
    public string? Scheduler { get; init; }

    /// <summary>RNG seed; negative means a random seed is chosen per request.</summary>
    public long Seed { get; init; } = -1;

    /// <summary>Optional start/init image for image-to-video.</summary>
    public ImageData? InitImage { get; init; }

    /// <summary>Primary video model id or local path; null uses the loaded model.</summary>
    public string? VideoModel { get; init; }

    /// <summary>Second (low-noise) expert model for dual-expert families (Wan 2.2 A14B); null for none.</summary>
    public string? VideoSwapModel { get; init; }

    /// <summary>Fraction (0..1) of steps run by the swap model (schedule tail); null uses the family's official boundary.</summary>
    public double? VideoSwapPercent { get; init; }

    /// <summary>Target output resolution label (e.g. "720p"); null uses width/height.</summary>
    public string? VideoResolution { get; init; }

    /// <summary>Output frames per second; null uses the family's native frame rate.</summary>
    public int? Fps { get; init; }

    /// <summary>Container/codec format label for encoding (e.g. "mp4", "webp"); null uses the default.</summary>
    public string? VideoFormat { get; init; }

    /// <summary>Whether to boomerang (forward then reverse) the output.</summary>
    public bool VideoBoomerang { get; init; }

    /// <summary>Optional explicit end frame the sequence should land on.</summary>
    public ImageData? VideoEndFrame { get; init; }

    /// <summary>Optional audio track (encoded bytes) to mux into the output.</summary>
    public AudioClip? VideoAudioInput { get; init; }

    /// <summary>Optional reference audio driving audio-conditioned video (e.g. speech-to-video).</summary>
    public AudioClip? VideoAudioReference { get; init; }

    /// <summary>Two people in the init image, each with their own speech (LongCat-Video-Avatar's multi-speaker mode); null otherwise. A request
    /// gives either this or <see cref="VideoAudioReference"/>, and a family without multi-speaker support refuses it at planning.</summary>
    public VideoSpeakers? Speakers { get; init; }

    /// <summary>Set by the engine's vocal pre-step: the separated speech as 16 kHz mono taken from the float stem, so a speech encoder does not
    /// decode the 16-bit <see cref="VideoAudioReference"/> and resample it a second way. Null outside that step.</summary>
    internal float[]? SeparatedSpeech16k { get; init; }

    /// <summary>Runs <see cref="VideoAudioReference"/> through the Kim_Vocal_2 vocal separator first and drives the video with the vocals
    /// alone (44.1 kHz stereo; the recipe decodes it to the rate it needs). Needs driving audio; a recipe without driving-audio support
    /// refuses the request as it does for the audio itself. Runs on the CPU before generation and can take minutes (logged, not reported
    /// through step progress); only the first clip-length of audio plus a second is separated when the frame total and fps are known. A
    /// soundtrack the recipe attaches from the driving clip is then the separated vocals, not the original mix. With
    /// <see cref="Speakers"/> each speaker's recording is separated on its own for the video to follow, and the soundtrack stays the mix
    /// of the recordings, as the reference's multi-speaker demo does.</summary>
    public bool SeparateDrivingVocals { get; init; }

    /// <summary>Reference images a reference-conditioned family should carry identity/style from; null for none. Distinct from <see cref="InitImage"/>, which pins an actual frame rather than describing subject matter.</summary>
    public IReadOnlyList<ImageData>? ReferenceImages { get; init; }

    /// <summary>Reference clips, each with its own optional soundtrack; null for none.</summary>
    public IReadOnlyList<ReferenceVideo>? ReferenceVideos { get; init; }

    /// <summary>Standalone reference audio clips, not tied to any reference video; null for none.</summary>
    public IReadOnlyList<AudioClip>? ReferenceAudios { get; init; }

    /// <summary>Reference-media canvas policy; null uses the detected checkpoint profile.</summary>
    public VideoReferenceSizing? ReferenceSizing { get; init; }

    /// <summary>Arbitrary target-relative visual and audio conditioning anchors; null for none.</summary>
    public IReadOnlyList<VideoGuide>? Guides { get; init; }

    /// <summary>Continuous video denoising mask and its preservation source; null for ordinary sampling.</summary>
    public VideoDenoiseMask? VideoDenoiseMask { get; init; }

    /// <summary>Continuous audio denoising mask and its preservation source; null for ordinary sampling.</summary>
    public AudioDenoiseMask? AudioDenoiseMask { get; init; }

    /// <summary>Preprocessed Fun ControlNet-Union streams; null for none.</summary>
    public IReadOnlyList<VideoControl>? Controls { get; init; }

    /// <summary>Caller policy for profiles carrying learned video sparse-attention gates.</summary>
    public SparseAttentionPolicy SparseAttentionPolicy { get; init; } = SparseAttentionPolicy.Auto;

    /// <summary>Driving motion video for character-animation families (Wan-Animate); null falls back to tiling <see cref="InitImage"/> across frames.</summary>
    public VideoClip? DrivingVideo { get; init; }

    /// <summary>The clip a continuation extends (LongCat-Video's video continuation, the base build only). The clip is stride-sampled to 15 fps; its
    /// last 13 sampled frames condition the generation. The result is the sampled clip followed by the generated frames after the 13-frame
    /// context: its size is the clip's own size, its frame rate is 15 fps, and its frame count is the sampled clip's count plus the recipe's
    /// frame count minus 13. Width and height must be unset, and fps must be unset or 15. Null for an ordinary generation.</summary>
    public VideoClip? VideoContinuation { get; init; }

    /// <summary>Pre-rendered pose/skeleton driving video; overrides auto-preprocessing for the pose branch.</summary>
    public VideoClip? DrivingPoseVideo { get; init; }

    /// <summary>Pre-cropped face-square driving video; overrides auto-preprocessing for the face branch.</summary>
    public VideoClip? DrivingFaceVideo { get; init; }

    /// <summary>Wan-Animate replacement mode: the background clip the character is composited into. The concat conditioning's generated frames carry this video instead of the mid-gray placeholder (ComfyUI <c>WanAnimateToVideo.background_video</c>).</summary>
    public VideoClip? DrivingBackgroundVideo { get; init; }

    /// <summary>Wan-Animate replacement mode: per-frame character mask (white = generate the character there, black = keep the background). A single-frame clip repeats over the whole video (ComfyUI <c>WanAnimateToVideo.character_mask</c>).</summary>
    public VideoClip? DrivingMaskVideo { get; init; }

    /// <summary>Auto-derive the pose skeleton and face crop from <see cref="DrivingVideo"/> (the format the checkpoint was trained on); off passes the raw clip to both branches.</summary>
    public bool DrivingAutoPreprocess { get; init; } = true;

    /// <summary>Wan-Animate chunked extension: total output frames, generated as successive <see cref="Frames"/>-long chunks each conditioned on the previous chunk's tail. Null (or ≤ <see cref="Frames"/>) generates one chunk. The driving video should be at least this long — a short one freezes on its last frame.</summary>
    public int? AnimateTotalFrames { get; init; }

    /// <summary>Frames of the previous chunk carried into the next as motion context (ComfyUI <c>continue_motion_max_frames</c>); snapped down onto the <c>4n+1</c> grid. Longer holds continuity better and costs that many re-rendered frames per chunk.</summary>
    public int AnimateContinueMotionFrames { get; init; } = 5;

    /// <summary>Wan-Animate chunked extension: strength (0..1) of the per-chunk colour correction — every chunk after the first is Lab mean/std-matched to the reference image so colour drift cannot compound through the carried-frame chain. Null = 1 (fully matched); 0 disables. Chunk 0 is never touched, so single-chunk generations are unaffected at any value.</summary>
    public double? AnimateColorCorrection { get; init; }

    /// <summary>Wan-Animate-2 only: scales the driving stream's attention values (ComfyUI <c>pose_strength</c>) — above 1 over-drives the motion, below 1 under-drives it. Null = 1.0, the trained behaviour. Wan-Animate (V1) has no such pathway and refuses a non-default value by name.</summary>
    public double? AnimatePoseStrength { get; init; }

    /// <summary>Wan-Animate-2 only: scales the reference-image slot's attention values (ComfyUI <c>reference_image_strength</c>) — the weight of the character identity image in every block. Null = 1.0, the trained behaviour. Wan-Animate (V1) has no such pathway and refuses a non-default value by name.</summary>
    public double? AnimateReferenceImageStrength { get; init; }

    /// <summary>Total frames to generate for text-to-video; null uses the family's native frame count.</summary>
    public int? Frames { get; init; }

    /// <summary>Total output frames for a long-form chain, generated as successive segments that each hold the
    /// previous segment's tail fixed while denoising only their own new frames. Null (or at or under what one
    /// generation already covers) generates once. MiniMax-H3 only.</summary>
    public int? ChainTotalFrames { get; init; }

    /// <summary>Frames of the previous segment carried into the next as fixed context; must be a <c>17k+5</c> length
    /// that is also a whole number of 40 Hz audio rows (39, 90, 141, …), so the protected head covers whole latent
    /// tokens and audio rows. Longer holds continuity better and costs that many re-denoised frames per segment.</summary>
    public int ChainContextFrames { get; init; } = MiniMaxH3ChainPlanner.DefaultContextFrames;

    /// <summary>Frames to trim from the start of the generated sequence.</summary>
    public int TrimVideoStartFrames { get; init; }

    /// <summary>Frames to trim from the end of the generated sequence.</summary>
    public int TrimVideoEndFrames { get; init; }

    /// <summary>Per-request swappable-component overrides; null keeps recipe defaults.</summary>
    public ComponentOverrides? Components { get; init; }

    /// <summary>LoRA stack to fuse; null for none.</summary>
    public LoraStack? Loras { get; init; }

    /// <summary>Arch-specific or host-registered params not named by the flat contract.</summary>
    public IReadOnlyDictionary<string, object> Extra { get; init; } = new Dictionary<string, object>();

    /// <summary>Optional request restrictions within the engine's memory policy.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Per-request VRAM lever overrides; null follows the backend's policy.</summary>
    public VramOverrides? Vram { get; init; }

    /// <summary>Per-request engine settings (profile + individual overrides); null keeps the machine's configuration.</summary>
    public RequestSettings? Settings { get; init; }
}
