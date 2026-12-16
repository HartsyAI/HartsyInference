using System.ComponentModel;
using System.Globalization;
using HartsyInference.Cli.Infra;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Generates an image from a prompt with any registered diffusion family, saving a PNG.</summary>
public sealed class ImageCommand : Command<ImageCommand.Settings>
{
    /// <summary>Options for <c>hartsy image</c> (inherits the shared multi-GPU placement flags).</summary>
    public sealed class Settings : PlacementCliSettings
    {
        /// <summary>The positive prompt.</summary>
        [CommandArgument(0, "<prompt>")]
        [Description("The image prompt.")]
        public string Prompt { get; init; } = "";

        /// <summary>Model id (catalog) or path. Optional when <c>--model-path</c> is given.</summary>
        [CommandOption("-m|--model")]
        [Description("Catalog model id (sdxl, flux1, zimage, chroma, qwen-image, krea2, boogu, lens, longcat-image, ...) or a local path. Optional when --model-path is given.")]
        public string Model { get; init; } = "";

        /// <summary>Path to a diffusion checkpoint in any registered family's layout.</summary>
        [CommandOption("--model-path")]
        [Description("Path to a .safetensors/.gguf diffusion checkpoint of any registered family; pair it with -m <family> when the layout is ambiguous.")]
        public string? ModelPath { get; init; }

        /// <summary>Turns off the per-family extras SwarmUI gates on <c>ModelSpecificEnhancements</c>.</summary>
        [CommandOption("--no-model-enhancements")]
        [Description("Disable the per-family extras SwarmUI gates on its ModelSpecificEnhancements toggle (Krea 2's joint-attention prompt-weight patch). Default: enabled, matching SwarmUI.")]
        public bool NoModelEnhancements { get; init; }

        /// <summary>LoRAs to merge into the denoiser; families that don't declare LoRA support refuse them.</summary>
        [CommandOption("--lora")]
        [Description("LoRA to merge, by name or path; repeat for more. Merges into fp8 checkpoints too — the target weight is dequantized, merged, and requantized.")]
        public string[]? Loras { get; init; }

        /// <summary>Per-LoRA strengths, positionally matched to --lora; missing entries default to 1.0.</summary>
        [CommandOption("--lora-weight")]
        [Description("Strength for the same-position --lora (default 1.0).")]
        public double[]? LoraWeights { get; init; }

        /// <summary>Compute backend selector.</summary>
        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan.")]
        public string Backend { get; init; } = "auto";

        /// <summary>Negative prompt.</summary>
        [CommandOption("-n|--negative")]
        [Description("Negative prompt.")]
        public string Negative { get; init; } = "";

        /// <summary>Image width in pixels; unset uses the family's native width.</summary>
        [CommandOption("--width")]
        [Description("Image width in pixels (default: the model family's native width).")]
        public int? Width { get; init; }

        /// <summary>Image height in pixels; unset uses the family's native height.</summary>
        [CommandOption("--height")]
        [Description("Image height in pixels (default: the model family's native height).")]
        public int? Height { get; init; }

        /// <summary>Number of denoising steps; unset uses the family's officially recommended count.</summary>
        [CommandOption("--steps")]
        [Description("Number of denoising steps (default: the model family's recommended count).")]
        public int? Steps { get; init; }

        /// <summary>Classifier-free guidance scale; unset uses the family's officially recommended scale.</summary>
        [CommandOption("--cfg")]
        [Description("Guidance scale (default: the model family's recommended scale; 1.0 for distilled/turbo models).")]
        public float? Cfg { get; init; }

        /// <summary>Distilled guidance for a FLUX.1 Dev-family checkpoint; unset uses the variant's default.</summary>
        [CommandOption("--flux-guidance")]
        [Description("Distilled guidance for FLUX.1 Dev-family checkpoints (default 3.5; 30 for OneReward). Not CFG; unused by Schnell.")]
        public float? FluxGuidance { get; init; }

        /// <summary>Diffusers-style true CFG for FLUX.1; needs a negative prompt and runs a second pass per step.</summary>
        [CommandOption("--true-cfg")]
        [Description("True CFG for FLUX.1 (diffusers true_cfg_scale): needs --negative and runs two passes per step. Default off.")]
        public float? TrueCfg { get; init; }

        /// <summary>Sampler name; unset uses the family's canonical sampler.</summary>
        [CommandOption("--sampler")]
        [Description("Sampler name, e.g. euler, ddim, dpmpp_2m, lcm (default: the model family's sampler).")]
        public string? Sampler { get; init; }

        /// <summary>Scheduler / sigma-schedule name; unset uses the family's canonical schedule.</summary>
        [CommandOption("--scheduler")]
        [Description("Scheduler / sigma-schedule name (default: the model family's schedule).")]
        public string? Scheduler { get; init; }

        /// <summary>Flow-match sigma shift; unset uses the family's trained shift. Flux.2 and Krea 2 read it as mu (shift = exp(mu)), as SwarmUI does.</summary>
        [CommandOption("--sigma-shift")]
        [Description("Flow-match sigma shift (default: the model family's trained shift). On Flux.2 and Krea 2 it is mu, so 0 means shift 1.")]
        public double? SigmaShift { get; init; }

        /// <summary>Per-run VRAM posture; unset follows the engine's own (the vram.lowVram environment).</summary>
        [CommandOption("--vram-mode")]
        [Description("VRAM posture for THIS run: Performance (never stream, fail instead), Auto, Balanced, Aggressive (always stream) or Maximum. Unset follows the engine default. A model that cannot honour it says so in the log rather than ignoring it.")]
        public string? VramMode { get; init; }

        /// <summary>RNG seed; &lt; 0 randomizes.</summary>
        [CommandOption("--seed")]
        [Description("RNG seed; negative randomizes.")]
        public int Seed { get; init; } = -1;

        /// <summary>Init image for image-to-image; unset runs pure text-to-image.</summary>
        [CommandOption("--init-image")]
        [Description("Path to a PNG/BMP init image; turns the run into image-to-image. Only families whose recipe declares img2img accept it.")]
        public string? InitImage { get; init; }

        /// <summary>Denoise strength over the init image; unset uses the engine's default.</summary>
        [CommandOption("--creativity")]
        [Description("How much of the init image to overwrite, 0..1 (0 keeps it, 1 ignores it). Requires --init-image.")]
        public double? Creativity { get; init; }

        /// <summary>How the family should consume the init image; unset lets the family decide.</summary>
        [CommandOption("--init-image-mode")]
        [Description("How to consume --init-image: denoise (strength-based img2img), reference (in-context edit), or auto.")]
        public string? InitImageMode { get; init; }

        /// <summary>The Iris-Z task.</summary>
        [CommandOption("--iris-task")]
        [Description("Iris-Z task: image (prompt to image), rgbd (prompt to image + depth.png), depth (--init-image photo to its "
            + "depth map) or paint (--init-image depth map to an image). Default: depth with --init-image, image without.")]
        public string? IrisTask { get; init; }

        /// <summary>How an Iris-Z depth result is rendered.</summary>
        [CommandOption("--iris-depth-format")]
        [Description("Iris-Z depth output: colours (default; near red, far blue), depth (grey, bright is far) or disparity.")]
        public string? IrisDepthFormat { get; init; }

        /// <summary>How an Iris-Z paint input encodes depth.</summary>
        [CommandOption("--iris-input-depth-format")]
        [Description("Iris-Z paint input: depth (default, bright is far) or disparity (bright is near).")]
        public string? IrisInputDepthFormat { get; init; }

        /// <summary>Working size of the Iris-Z depth and paint tasks.</summary>
        [CommandOption("--iris-resolution")]
        [Description("Iris-Z depth/paint working size: 512 or 1024. Default: 1024 for paint; for depth, 512 under 0.5 MP.")]
        public int? IrisResolution { get; init; }

        /// <summary>Sampling steps of the Iris-Z depth task.</summary>
        [CommandOption("--iris-depth-steps")]
        [Description("Iris-Z depth sampling steps (default 4); --steps applies to generation only.")]
        public int? IrisDepthSteps { get; init; }

        /// <summary>Seeds the Iris-Z depth task combines.</summary>
        [CommandOption("--iris-depth-seeds")]
        [Description("Iris-Z depth: how many seeds to combine (default 1).")]
        public int? IrisDepthSeeds { get; init; }

        /// <summary>Returns the joint depth of an Iris-Z rgbd run.</summary>
        [CommandOption("--iris-joint-depth")]
        [Description("Iris-Z rgbd: true returns the jointly generated depth instead of re-estimating it from the image.")]
        public string? IrisJointDepth { get; init; }

        /// <summary>Extra reference images for an edit family, in the order the prompt refers to them.</summary>
        [CommandOption("--reference-image")]
        [Description("Path to an extra reference image for an edit family; repeatable. The init image is the first reference.")]
        public string[]? ReferenceImages { get; init; }

        /// <summary>Whether an edit restores the pixels it did not change.</summary>
        [CommandOption("--snapback")]
        [Description("on (default): an edit restores the pixels it did not change from the first reference; off: the raw output. Ideogram 4.6 only.")]
        public string? Snapback { get; init; }

        /// <summary>The folder of the magic prompt adapter that expands the prompt first.</summary>
        [CommandOption("--magic-prompt")]
        [Description("Expand the prompt into a JSON caption first, with the magic_prompt_lora folder of an Ideogram 4.6 repository. Ideogram 4.6 only. Loads the 8B text encoder as a language model for each image, so the run takes longer.")]
        public string? MagicPrompt { get; init; }

        /// <summary>How edit references attend: cached keys/values (on) or in the live sequence (off).</summary>
        [CommandOption("--reference-kv-cache")]
        [Description("on (default): references attend through cached keys/values, ai-toolkit's kv_cache default; off: they ride "
            + "in the sequence, for a LoRA trained with kv_cache: false. MOSS-Image only.")]
        public string? ReferenceKvCache { get; init; }

        /// <summary>Pixel budget of each reference's VAE copy.</summary>
        [CommandOption("--reference-max-pixels")]
        [Description("Pixel budget each reference is scaled down to before the VAE (default 1048576; 0 keeps its size). MOSS-Image only.")]
        public int? ReferenceMaxPixels { get; init; }

        /// <summary>Pixel budget of each reference's vision-tower copy.</summary>
        [CommandOption("--reference-vision-pixels")]
        [Description("Pixel budget each reference is scaled down to for the text encoder's vision tower (default 147456 = 384²). MOSS-Image only.")]
        public int? ReferenceVisionPixels { get; init; }

        /// <summary>The edit layout the reference LoRA was trained with.</summary>
        [CommandOption("--reference-layout")]
        [Description("ostris (default): ai-toolkit's edit layout, up to three labelled references. colorize: the sorryhyun/moss-image-colorize "
            + "layout, one page cover-fit to the size, between the image and the text (defaults to 30 steps on er_sde). MOSS-Image only.")]
        public string? ReferenceLayout { get; init; }

        /// <summary>The colorize layout's reference scale.</summary>
        [CommandOption("--reference-scale")]
        [Description("Colorize layout only: the page's VAE copy is the size divided by this per side (default 2, the trained scale).")]
        public int? ReferenceScale { get; init; }

        /// <summary>Rewrites the prompt with the family's prompt upsampler first.</summary>
        [CommandOption("--prompt-upsampler")]
        [Description("Rewrite the prompt into a full caption first: 'default' for the family's upsampler under the models root, or its folder. "
            + "FLUX.3 only; BFL recommends it for every prompt that is not already a caption. It loads before the image model and leaves before "
            + "it, so every run pays for both loads, and the first run also converts the weights.")]
        public string? PromptUpsampler { get; init; }

        /// <summary>The precision the prompt upsampler loads at.</summary>
        [CommandOption("--prompt-upsampler-precision")]
        [Description("native, q8_0, q6_k, q5_k or q4_k. The default is the widest that fits the device.")]
        public string? PromptUpsamplerPrecision { get; init; }

        /// <summary>The reference adapter a reference request uses (a file name in the LoRA folders).</summary>
        [CommandOption("--reference-adapter")]
        [Description("Reference adapter file for Anima: a name in the LoRA folders. Empty (the default) is the released v2 adapter, "
            + "fetched on first use when side-model autofetch is on. Used with --reference-image.")]
        public string? ReferenceAdapter { get; init; }

        /// <summary>The adapter's strength, the gate's scale on it.</summary>
        [CommandOption("--reference-strength")]
        [Description("Anima: the adapter's LoRA strength, 0 to 4 (default 1). At 0 the reference still joins, without the LoRA; send no references to leave it out.")]
        public float? ReferenceAdapterStrength { get; init; }

        /// <summary>The reference guidance scale.</summary>
        [CommandOption("--reference-guidance")]
        [Description("Anima: the reference's guidance, 0 to 20 (default 4.5). 1 costs no extra model call; higher pushes toward the reference.")]
        public float? ReferenceGuidance { get; init; }

        /// <summary>The correction after the reference combine.</summary>
        [CommandOption("--reference-correction")]
        [Description("Anima: the correction after the reference combine: apg (default), rescale or none.")]
        public string? ReferenceCorrection { get; init; }

        /// <summary>The rescale blend.</summary>
        [CommandOption("--reference-rescale-phi")]
        [Description("Anima: the rescale correction's blend, 0 to 1 (default 0.5). Used with --reference-correction rescale.")]
        public float? ReferenceRescalePhi { get; init; }

        /// <summary>The first denoising fraction with reference guidance.</summary>
        [CommandOption("--reference-start")]
        [Description("Anima: the first fraction of the denoising with extra reference guidance, 0 to 1 (default 0).")]
        public float? ReferenceStart { get; init; }

        /// <summary>The last denoising fraction with reference guidance.</summary>
        [CommandOption("--reference-end")]
        [Description("Anima: the last fraction of the denoising with extra reference guidance, 0 to 1 (default 1).")]
        public float? ReferenceEnd { get; init; }

        /// <summary>What steps outside the window do.</summary>
        [CommandOption("--reference-outside")]
        [Description("Anima: keep (default; the reference stays in both branches outside the window) or drop (plain CFG on the base outside it).")]
        public string? ReferenceOutside { get; init; }

        /// <summary>VAE override.</summary>
        [CommandOption("--vae")]
        [Description("Path or name of a VAE to use instead of the family's default.")]
        public string? Vae { get; init; }

        /// <summary>Text-encoder override: the Ling encoder for Ming-Image, the Qwen encoder for other families.</summary>
        [CommandOption("--text-encoder")]
        [Description("Path or name of the text encoder to use instead of the family's default. For Ming-Image (the catalog id, or a "
            + "raw --model-path whose header identifies it) this is the Ling-mini-2.0 encoder file. For other families it is the Qwen "
            + "text encoder (MOSS-Image: a Qwen3.5-9B safetensors, folder or GGUF).")]
        public string? TextEncoder { get; init; }

        /// <summary>Vision tower for a text encoder whose file has none.</summary>
        [CommandOption("--vision-encoder")]
        [Description("Safetensors (or folder) holding the text encoder's vision tower (visual.* keys), when the encoder file "
            + "has none; needed for reference images.")]
        public string? VisionEncoder { get; init; }

        /// <summary>Image-guidance (InstructPix2Pix) scale for dual-CFG edit models; unset uses the family default.</summary>
        [CommandOption("--ip2p-cfg")]
        [Description("Image-guidance scale for dual-CFG edit models (OmniGen2 default 2.0, Boogu default 1.0). Requires --init-image on an edit family.")]
        public double? Ip2pCfg { get; init; }

        /// <summary>Inpaint mask; white regenerates, black preserves.</summary>
        [CommandOption("--mask")]
        [Description("Path to a PNG/BMP inpaint mask (white = regenerate, black = preserve). Requires --init-image.")]
        public string? Mask { get; init; }

        /// <summary>Mask dilation in pixels.</summary>
        [CommandOption("--mask-grow")]
        [Description("Grow the mask by this many pixels before use.")]
        public int? MaskGrow { get; init; }

        /// <summary>Mask blur in pixels, for a softer inpaint transition.</summary>
        [CommandOption("--mask-blur")]
        [Description("Blur the mask by this many pixels for a softer transition.")]
        public int? MaskBlur { get; init; }

        /// <summary>"Inpaint only masked": generate at full resolution over just the masked region.</summary>
        [CommandOption("--mask-shrink-grow")]
        [Description("Inpaint only masked: crop to the mask's bounds grown by this many pixels, generate there at full resolution, and composite back. 0 disables.")]
        public int? MaskShrinkGrow { get; init; }

        /// <summary>FLUX.1 Redux style model (projector) id or path; requires --prompt-image.</summary>
        [CommandOption("--style-model")]
        [Description("FLUX.1 Redux style model id or path (searched under style_models); requires --prompt-image. Flux only.")]
        public string? StyleModel { get; init; }

        /// <summary>Style reference image for the Redux image-prompt slot.</summary>
        [CommandOption("--prompt-image")]
        [Description("Path to the style reference image consumed by --style-model (first image is encoded, matching ComfyUI).")]
        public string[]? PromptImages { get; init; }

        /// <summary>Redux token multiplier.</summary>
        [CommandOption("--redux-multiply")]
        [Description("Redux style-token multiplier (default 1.0).")]
        public double? ReduxMultiply { get; init; }

        /// <summary>Redux merge strength 0..1.</summary>
        [CommandOption("--redux-merge")]
        [Description("Redux merge strength 0..1 (default 1.0; low values like 0.1 recommended).")]
        public double? ReduxMerge { get; init; }

        /// <summary>Schedule fraction at which Redux starts applying.</summary>
        [CommandOption("--redux-apply-start")]
        [Description("Fraction of the schedule before which Redux is not applied (default 0).")]
        public double? ReduxApplyStart { get; init; }

        /// <summary>Blocks the unconditional branch skips (two-pass skip-layer guidance).</summary>
        [CommandOption("--slg-uncond-layers")]
        [Description("Comma-separated blocks (0-indexed) the unconditional branch skips; 'none' turns it off. MOSS-Image only (default 22).")]
        public string? SlgUncondLayers { get; init; }

        /// <summary>Blocks the three-pass skip-layer guidance branch skips.</summary>
        [CommandOption("--slg-layers")]
        [Description("Comma-separated blocks (0-indexed) an extra conditional branch skips for three-pass skip-layer guidance; needs --slg-scale. MOSS-Image only.")]
        public string? SlgLayers { get; init; }

        /// <summary>Weight of the three-pass skip-layer guidance term.</summary>
        [CommandOption("--slg-scale")]
        [Description("Three-pass skip-layer guidance scale (OpenMOSS suggests 3 with --slg-start 0.01). MOSS-Image only.")]
        public double? SlgScale { get; init; }

        /// <summary>Fraction of the steps where skip-layer guidance starts.</summary>
        [CommandOption("--slg-start")]
        [Description("Fraction of the steps where skip-layer guidance starts (default 0).")]
        public double? SlgStart { get; init; }

        /// <summary>Fraction of the steps where skip-layer guidance stops.</summary>
        [CommandOption("--slg-stop")]
        [Description("Fraction of the steps where skip-layer guidance stops, exclusive (default 1).")]
        public double? SlgStop { get; init; }

        /// <summary>Qwen-Image-Layered: how many RGBA layers to decompose the --init-image into.</summary>
        [CommandOption("--layers")]
        [Description("Qwen-Image-Layered: number of RGBA layers to decompose --init-image into (default 4). Layers are written as layer-00.png (bottom) onward beside the composite.")]
        public int? Layers { get; init; }

        /// <summary>Qwen-Image-Layered: turn off the guided-prediction normalization.</summary>
        [CommandOption("--no-layer-cfg-normalize")]
        [Description("Qwen-Image-Layered: turn off cfg_normalize (on by default, as in the model card's example; it rescales the guided prediction to the conditional's per-token norm).")]
        public bool NoLayerCfgNormalize { get; init; }

        /// <summary>Qwen-Image-Layered: resolution bucket.</summary>
        [CommandOption("--layer-resolution")]
        [Description("Qwen-Image-Layered: working resolution bucket, 640 (default, recommended) or 1024; the size follows the input image's aspect ratio.")]
        public int? LayerResolution { get; init; }

        /// <summary>Directory to save the image to.</summary>
        /// <summary>Cut the subject out of the finished image with RMBG-1.4, saving a PNG with a real alpha channel.</summary>
        [CommandOption("--remove-background")]
        [Description("Cut the subject out with RMBG-1.4 after generation; the saved PNG carries a real alpha channel.")]
        public bool RemoveBackground { get; init; }

        [CommandOption("--remove-background-model")]
        [Description("Matter for --remove-background: rmbg (RMBG-1.4, default), rmbg3 or rmbg3-int8 (Bria RMBG 3.0, non-commercial). "
            + "RMBG 3.0 runs after the generator is released, so each image reloads both models unless the VRAM policy keeps them.")]
        public string? RemoveBackgroundModel { get; init; }

        [CommandOption("-o|--output")]
        [Description("Directory to save the image (defaults to the output root).")]
        public string? Output { get; init; }

        /// <summary>Optional path continuously overwritten with the latest latent preview PNG.</summary>
        [CommandOption("--preview-output")]
        [Description("Write the latest denoise preview to this PNG path as generation runs.")]
        public string? PreviewOutput { get; init; }

        /// <summary>Suppress progress output.</summary>
        [CommandOption("-q|--quiet")]
        [Description("Suppress progress output.")]
        public bool Quiet { get; init; }
    }

    /// <summary>Copies the reference options into the parameter bag the dispatch reads. Every reference option is bound here: one that is
    /// declared but not bound never reaches the engine, and the engine silently applies its default.</summary>
    internal static void BindReference(ParamState parameters, Settings settings)
    {
        if (settings.ReferenceImages is { Length: > 0 })
        {
            parameters.Put("reference-images", string.Join('\n', settings.ReferenceImages));
        }
        parameters.PutIfSet("iris-task", settings.IrisTask);
        parameters.PutIfSet("iris-depth-format", settings.IrisDepthFormat);
        parameters.PutIfSet("iris-input-depth-format", settings.IrisInputDepthFormat);
        parameters.PutIfSet("iris-resolution", settings.IrisResolution);
        parameters.PutIfSet("iris-depth-steps", settings.IrisDepthSteps);
        parameters.PutIfSet("iris-depth-seeds", settings.IrisDepthSeeds);
        parameters.PutIfSet("iris-joint-depth", settings.IrisJointDepth);
        parameters.PutIfSet("prompt-upsampler", settings.PromptUpsampler);
        parameters.PutIfSet("prompt-upsampler-precision", settings.PromptUpsamplerPrecision);
        parameters.PutIfSet("snapback", settings.Snapback);
        parameters.PutIfSet("magic-prompt", settings.MagicPrompt);
        parameters.PutIfSet("reference-kv-cache", settings.ReferenceKvCache);
        parameters.PutIfSet("reference-max-pixels", settings.ReferenceMaxPixels);
        parameters.PutIfSet("reference-vision-pixels", settings.ReferenceVisionPixels);
        parameters.PutIfSet("reference-layout", settings.ReferenceLayout);
        parameters.PutIfSet("reference-scale", settings.ReferenceScale);
        parameters.PutIfSet("reference-adapter", settings.ReferenceAdapter);
        parameters.PutIfSet("reference-strength", settings.ReferenceAdapterStrength);
        parameters.PutIfSet("reference-guidance", settings.ReferenceGuidance);
        parameters.PutIfSet("reference-correction", settings.ReferenceCorrection);
        parameters.PutIfSet("reference-rescale-phi", settings.ReferenceRescalePhi);
        parameters.PutIfSet("reference-start", settings.ReferenceStart);
        parameters.PutIfSet("reference-end", settings.ReferenceEnd);
        parameters.PutIfSet("reference-outside", settings.ReferenceOutside);
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireNonEmpty(settings.Prompt, "A prompt is required.", out int exitCode))
            return exitCode;

        if (!CommandRunner.RequireModelOrPath(settings.Model, settings.ModelPath, "--model", "--model-path", out exitCode))
            return exitCode;

        if (!CommandRunner.RequireFilePath(settings.PreviewOutput, "--preview-output", out exitCode))
            return exitCode;

        // Only flags the user actually passed are forwarded; anything omitted stays unset so the engine applies the
        // resolved family's official defaults instead of a generic guess.
        ParamState parameters = new ParamState(Modality.Image) { Backend = settings.Backend, Model = settings.Model, OutputDir = settings.Output };
        parameters.Put("negative", settings.Negative);
        parameters.PutIfSet("width", settings.Width);
        parameters.PutIfSet("height", settings.Height);
        parameters.PutIfSet("steps", settings.Steps);
        parameters.PutIfSet("cfg", settings.Cfg);
        parameters.PutIfSet("flux-guidance", settings.FluxGuidance);
        parameters.PutIfSet("true-cfg", settings.TrueCfg);
        parameters.PutIfSet("sampler", settings.Sampler);
        parameters.PutIfSet("scheduler", settings.Scheduler);
        parameters.PutIfSet("sigma-shift", settings.SigmaShift);
        parameters.PutIfSet("vram-mode", settings.VramMode);
        parameters.PutIfSet("init-image", settings.InitImage);
        parameters.PutIfSet("creativity", settings.Creativity);
        parameters.PutIfSet("init-image-mode", settings.InitImageMode);
        BindReference(parameters, settings);
        parameters.PutIfSet("vae", settings.Vae);
        parameters.PutIfSet("text-encoder", settings.TextEncoder);
        parameters.PutIfSet("vision-encoder", settings.VisionEncoder);
        parameters.PutIfSet("ip2p-cfg", settings.Ip2pCfg);
        parameters.PutIfSet("mask", settings.Mask);
        parameters.PutIfSet("mask-grow", settings.MaskGrow);
        parameters.PutIfSet("mask-blur", settings.MaskBlur);
        parameters.PutIfSet("mask-shrink-grow", settings.MaskShrinkGrow);
        parameters.PutIfSet("style-model", settings.StyleModel);
        if (settings.PromptImages is { Length: > 0 })
        {
            parameters.Put("prompt-images", string.Join('\n', settings.PromptImages));
        }
        parameters.PutIfSet("redux-multiply", settings.ReduxMultiply);
        parameters.PutIfSet("redux-merge", settings.ReduxMerge);
        parameters.PutIfSet("redux-apply-start", settings.ReduxApplyStart);
        parameters.PutIfSet("slg-uncond-layers", settings.SlgUncondLayers);
        parameters.PutIfSet("slg-layers", settings.SlgLayers);
        parameters.PutIfSet("slg-scale", settings.SlgScale);
        parameters.PutIfSet("slg-start", settings.SlgStart);
        parameters.PutIfSet("slg-stop", settings.SlgStop);
        parameters.PutIfSet("layers", settings.Layers);
        parameters.PutIfSet("layer-resolution", settings.LayerResolution);
        if (settings.NoLayerCfgNormalize)
        {
            parameters.Put("no-layer-cfg-normalize", "true");
        }
        parameters.PutIfSet("preview-output", settings.PreviewOutput);
        if (settings.RemoveBackground || !string.IsNullOrWhiteSpace(settings.RemoveBackgroundModel))
        {
            parameters.Put("remove-background", "true");
        }
        parameters.PutIfSet("remove-background-model", settings.RemoveBackgroundModel);
        if (settings.NoModelEnhancements)
        {
            parameters.Put("no-model-enhancements", "true");
        }
        if (settings.Loras is { Length: > 0 })
        {
            parameters.Put("loras", string.Join('\n', settings.Loras));
            parameters.Put("lora-weights", string.Join('\n',
                settings.Loras.Select((_, i) => (settings.LoraWeights is not null && i < settings.LoraWeights.Length
                    ? settings.LoraWeights[i] : 1.0).ToString(CultureInfo.InvariantCulture))));
        }
        parameters.Put("seed", settings.Seed.ToString(CultureInfo.InvariantCulture));

        ModelSpec spec = ModelResolver.Resolve(settings.Model, settings.ModelPath, Modality.Image);
        string label = CommandRunner.ResolveLabel(spec, settings.Model, settings.ModelPath);

        (int? gpu, EngineOptions? engineOptions) = PlacementCli.Build(settings, settings.Backend,
            HartsyInference.Engine.Modality.Image, PlacementCli.TryModelBytes(settings.Model));
        return CommandRunner.Run(Modality.Image, spec, settings.Prompt, parameters, settings.Backend, settings.Quiet,
            settings.Output, label, showResponseRule: false, gpu, engineOptions);
    }
}
