using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Requests;

/// <summary>Native, transport-agnostic text-to-image request. Flat common props cover the everyday knobs; the nullable composition objects add LoRA/ControlNet/IP-Adapter/Refiner/img2img/inpaint/regional/variation-seed; and <see cref="Extra"/> carries arch-specific or host-registered params the flat contract does not name. Transports (HTTP, CLI, the SwarmUI backend) map their own inputs onto this — it is the single contract image generation accepts.</summary>
public sealed record ImageRequest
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

    /// <summary>Classifier-free guidance scale; null uses the family's officially recommended scale (1.0 for distilled models).</summary>
    public float? CfgScale { get; init; }

    /// <summary>Distilled guidance for a FLUX.1 Dev-family checkpoint, the FluxGuidance node's value. It is separate from
    /// <see cref="CfgScale"/> because Swarm sends CFG 1 for Flux; null uses the variant's default (3.5, or 30 for the OneReward
    /// fine-tune). Schnell has no guidance, so the value is ignored there.</summary>
    public float? FluxGuidance { get; init; }

    /// <summary>Diffusers-style true CFG for a FLUX.1 checkpoint: with a negative prompt, a second unconditional pass each step is
    /// combined at this scale. Null or at most 1 turns it off; it applies on top of <see cref="FluxGuidance"/>.</summary>
    public float? TrueCfgScale { get; init; }

    /// <summary>CFG-Rescale strength, 0..1; null/0 = off. Pulls a high-CFG guided prediction back toward the conditional's magnitude to reduce oversaturation/burnt highlights. Only consumed by recipes that wire it in (SDXL as of 2026-08-10); ignored elsewhere.</summary>
    public float? CfgRescale { get; init; }

    /// <summary>TCFG (Tangential Damping CFG) toggle; null/false = off. Filters the tangential component out of the unconditional prediction before the CFG combine (https://huggingface.co/papers/2503.18137). Composes with <see cref="CfgRescale"/>. Only consumed by recipes that wire it in (SDXL as of 2026-08-11); ignored elsewhere.</summary>
    public bool? Tcfg { get; init; }

    /// <summary>Seamless-tileable axis: <c>null</c>/<c>"false"</c> = off, <c>"true"</c> = both axes, <c>"X-Only"</c>/<c>"Y-Only"</c> = one axis. Same vocabulary as SwarmUI core's shared <c>SeamlessTileable</c> param. Only consumed by recipes that wire it in (SDXL as of 2026-08-11); ignored elsewhere.</summary>
    public string? SeamlessTiling { get; init; }

    /// <summary>SwarmUI's <c>ModelSpecificEnhancements</c> toggle, default on to match
    /// <c>UserInput.Get(T2IParamTypes.ModelSpecificEnhancements, true)</c>. Gates the per-family extras SwarmUI
    /// wires only when it is set — today, Krea 2's joint-attention token-weight patch
    /// (<c>WorkflowGenerator.cs:965-972</c>). Ignored by recipes that have no such extra.</summary>
    public bool ModelSpecificEnhancements { get; init; } = true;

    /// <summary>RNG seed; negative means a random seed is chosen per request.</summary>
    public long Seed { get; init; } = -1;

    /// <summary>CLIP-skip: number of final text-encoder layers to skip; null/0 = none.</summary>
    public int? ClipSkip { get; init; }

    /// <summary>Sampler name (e.g. "euler", "dpmpp_2m"); null uses the recipe default.</summary>
    public string? Sampler { get; init; }

    /// <summary>Scheduler / sigma schedule name; null uses the recipe default.</summary>
    public string? Scheduler { get; init; }

    /// <summary>Sigma-shift adjustment applied to the noise schedule; null uses the recipe default.</summary>
    public double? SigmaShift { get; init; }

    /// <summary>Fraction of the schedule (0..1) at which to stop early; null runs the full schedule.</summary>
    public double? EndStepsEarly { get; init; }

    /// <summary>InstructPix2Pix image-guidance CFG (second CFG term); null when not an ip2p model.</summary>
    public double? InstructPix2PixCfg { get; init; }

    /// <summary>Cut the subject out of the finished image: RMBG-1.4's matte lands in <see cref="ImageResult.Alpha"/> and the RGB pixels are left untouched, so the caller composites it wherever it likes. Runs after every other stage (refiner, segment refinement) and is family-independent — no recipe has to declare it.</summary>
    public bool? RemoveBackground { get; init; }

    /// <summary>Which matter <see cref="RemoveBackground"/> uses: <c>rmbg</c> (RMBG-1.4, the default when null), <c>rmbg3</c> or
    /// <c>rmbg3-int8</c> (Bria RMBG 3.0, an 8 B model that runs after the generating pipeline is released). Setting it without
    /// <see cref="RemoveBackground"/> is refused.</summary>
    public string? RemoveBackgroundModel { get; init; }

    /// <summary>Number of images to generate in one batch.</summary>
    public int Batch { get; init; } = 1;

    /// <summary>Per-request swappable-component overrides (VAE / text encoders); null keeps recipe defaults.</summary>
    public ComponentOverrides? Components { get; init; }

    /// <summary>LoRA stack to fuse; null for none.</summary>
    public LoraStack? Loras { get; init; }

    /// <summary>ControlNet conditioning layers; null/empty for none.</summary>
    public IReadOnlyList<ControlNetConditioning>? ControlNets { get; init; }

    /// <summary>Image-prompt (IP-Adapter / Redux / FaceID) conditioning; null for none.</summary>
    public IpAdapter? IpAdapter { get; init; }

    /// <summary>Second-pass refiner; null for none.</summary>
    public Refiner? Refiner { get; init; }

    /// <summary>Image-to-image init; null for pure text-to-image.</summary>
    public Img2Img? Img2Img { get; init; }

    /// <summary>Extra reference images for a reference-edit family, in presentation order after <see cref="Img2Img"/>'s init image; null/empty for none. Distinct from <see cref="IpAdapter"/>: these are VAE-encoded in-context references the denoiser attends to directly, not cross-attention image-prompt conditioning, and a prompt that says "the first image" / "the second image" is addressing this order.</summary>
    public IReadOnlyList<ImageData>? ReferenceImages { get; init; }

    /// <summary>Inpaint mask; null for none.</summary>
    public Inpaint? Inpaint { get; init; }

    /// <summary>Recomposite masked results through the soft mask instead of SwarmUI's default hard threshold.</summary>
    public bool MaskCompositeUnthresholded { get; init; }

    /// <summary>Regional / segment prompting; null for none.</summary>
    public Regional? Regional { get; init; }

    /// <summary>Variation-seed blending; null for none.</summary>
    public VariationSeed? VariationSeed { get; init; }

    /// <summary>Arch-specific or host-registered params not named by the flat contract (keys are host-defined).</summary>
    public IReadOnlyDictionary<string, object> Extra { get; init; } = new Dictionary<string, object>();

    /// <summary>Optional request restrictions within the engine's memory policy.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Per-request VRAM lever overrides; null follows the backend's policy.</summary>
    public VramOverrides? Vram { get; init; }

    /// <summary>Per-request engine settings (profile + individual overrides); null keeps the machine's configuration.</summary>
    public RequestSettings? Settings { get; init; }
}
