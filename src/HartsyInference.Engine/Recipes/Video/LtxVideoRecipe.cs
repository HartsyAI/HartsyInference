using HartsyInference.ModelAssets.Checkpoints;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video.Pipelines;

using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>LTX-Video recipe (Lightricks; catalog slug "ltx-video", SwarmUI compat class <c>lightricks-ltx-video</c>). Targets the single-file checkpoints that bundle DiT + VAE — the variant (0.9 2B base, 0.9.5 2B with the timestep-conditioned VAE, 0.9.7/0.9.8 13B) is detected from the DiT layer count and the VAE key shape. Lifted from the SwarmUI backend's <c>LtxVideoLoader</c>; the one side model is plain T5-XXL (<see cref="SideModels.T5XxlEnconly"/> — LTX uses standard T5, not Wan's umT5).</summary>
public sealed class LtxVideoRecipe : IVideoRecipe
{
    /// <summary>LTX's T5 context length (diffusers uses 128 tokens).</summary>
    internal const int TokenLength = 128;

    /// <summary>Upstream's default negative prompt (Lightricks/LTX-Video <c>ltx_video/inference.py</c>, <c>negative_prompt</c> field).</summary>
    internal const string DefaultNegativePrompt = "worst quality, inconsistent motion, blurry, jittery, distorted";

    /// <inheritdoc/>
    public string Name => "ltx-video";

    /// <inheritdoc/>
    /// <remarks>The guide does not name LTX-Video 1's encoder; it is the T5 this recipe constructs.</remarks>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "video", Encoders = ["t5"], Format = "text", Negative = "separate", Supports = [],
        Guide = "docs/prompting/ltx-video.md",
    };

    /// <inheritdoc/>
    public bool Matches(string familyId) =>
        string.Equals(familyId, "ltx-video", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, "lightricks-ltx-video", StringComparison.OrdinalIgnoreCase);

    /// <summary>LTX-Video's sampling settings: 50 steps at guidance 3.0 (<c>LtxVideoConfig.NumInferenceSteps</c>/<c>GuidanceScale</c>),
    /// 768x512, 97 frames @ 24 fps. Size, frames and fps are SwarmUI's (<c>Video Model Support.md</c>, LTXV: 768x512, 97 frames,
    /// trained at 24 fps; core class <c>lightricks-ltx-video</c> is 768x512).</summary>
    public VideoDefaults Defaults { get; } = new VideoDefaults
    {
        Revision = 2, Steps = 50, CfgScale = 3.0f, Width = 768, Height = 512, Frames = 97, Fps = 24,
    };

    /// <inheritdoc/>
    public VideoConstraints Constraints { get; } = new VideoConstraints { Frames = FrameGrid.StepPlusOne(new LtxVideoConfig().VaeTemporalCompression, FrameNormalization.SnapNearest) };

    /// <summary>Family-level default. <see cref="VideoFeatures.Lora"/> (added 2026-08-20) is checkpoint-independent — it merges into the DiT, which every variant has — so unlike <see cref="VideoFeatures.InitImage"/> it is NOT narrowed by <see cref="SupportsFor"/>. InitImage stays variant-gated there: only the base 0.9 (non-timestep-VAE, non-13B) checkpoint has a VAE encoder built for its config.</summary>
    public VideoFeatures Supports => VideoFeatures.Lora;

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: LTX 0.9/0.9.5/13B condition on a plain
    /// T5-XXL whose ComfyUI tokenizer does not disable weights, so they survive tokenization and the blend runs
    /// on the encoder OUTPUT. (LTX-2 is a different stack and is CondScale — see its own recipe.)</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting =>
        Diffusion.Prompting.PromptWeightingMode.ComfyBlend;

    /// <summary>Tier 3.4: <see cref="Models.Vae.LtxVideoVaeEncoder"/> was built and real-weight verified ONLY against the base 0.9 VAE config (encoder_causal=true, plain-strided downsamplers, unchanged channel width per stage until the post-downsample resnet). 0.9.5/13B use a different config (timestep-conditioned VAE, different block widths) the encoder has never been constructed against — declaring <c>InitImage</c> there would be exactly the "advertises conditioning it silently drops or crashes on" class of bug 0.2 fixed for Wan's <c>EndFrame</c> over-claim. Cheap header-only peek (<see cref="CheckpointProbe"/>) mirrors the SAME detection <see cref="Construct"/> runs against the real converted weights, so this stays in sync without a full weight load on every capability check.</summary>
    public VideoFeatures SupportsFor(string? checkpointPath)
    {
        if (string.IsNullOrWhiteSpace(checkpointPath))
        {
            return Supports;
        }
        try
        {
            IReadOnlySet<string> keys = CheckpointProbe.Read(checkpointPath).Keys;
            if (keys.Count == 0)
            {
                return Supports;
            }
            int maxBlock = MaxTransformerBlockIndex(keys);
            string nameLc = Path.GetFileName(checkpointPath).ToLowerInvariant();
            bool is13B = maxBlock >= 28 || nameLc.Contains("13b", StringComparison.Ordinal)
                || nameLc.Contains("0.9.7", StringComparison.Ordinal) || nameLc.Contains("0.9.8", StringComparison.Ordinal);
            bool timestepVae = is13B || LtxVideoCheckpointConverter.IsTimestepVae(keys) || nameLc.Contains("0.9.5", StringComparison.Ordinal);
            return !is13B && !timestepVae ? VideoFeatures.InitImage | Supports : Supports;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            Logs.Warning($"[LtxVideoRecipe] Could not peek '{checkpointPath}' for variant-aware features; using family defaults. {ex.Message}");
            return Supports;
        }
    }

    /// <inheritdoc/>
    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.ComponentPlacement;

    public IVideoRecipePipeline Construct(RecipeContext context)
    {
        // TODO(E-IMG-4/5): LoRA, image-to-video conditioning, and a VideoRequest.Components T5 override are deferred —
        // this is the vanilla single-file text-to-video path with the canonical T5-XXL side model.
        string t5Path = ModelDownloader.EnsureSideModelAsync(SideModels.T5XxlEnconly, onProgress: null, context.Cancel).GetAwaiter().GetResult();
        // One container for either format, folding fp8/int8 companions before the converter sees them.
        // IDisposable rather than SafeTensorsLoader because the container owns the mapping whatever the format.
        CheckpointSource ckptSource = CheckpointSource.Open(context.CheckpointPath);
        LtxVideoCheckpointConverter.ConvertedWeights conv = LtxVideoCheckpointConverter.Convert(
            new Dictionary<string, Tensor>(ckptSource.Weights, StringComparer.Ordinal));
        List<IDisposable> loaders = new List<IDisposable> { ckptSource };
        try
        {
            if (conv.Transformer.Count == 0)
            {
                throw new InvalidOperationException($"LTX checkpoint '{context.CheckpointPath}' has no recognized transformer weights after conversion.");
            }
            if (conv.Vae.Count == 0)
            {
                throw new InvalidOperationException(
                    $"LTX checkpoint '{context.CheckpointPath}' has no bundled VAE weights — a full single-file LTX-Video checkpoint (DiT + VAE) is required.");
            }
            Logs.Info($"[LtxVideoRecipe] Converted {conv.Transformer.Count} DiT keys, {conv.Vae.Count} VAE keys.");

            int maxBlock = MaxTransformerBlockIndex(conv.Transformer.Keys);
            string nameLc = Path.GetFileName(context.CheckpointPath).ToLowerInvariant();
            bool is13B = maxBlock >= 28 || nameLc.Contains("13b", StringComparison.Ordinal)
                || nameLc.Contains("0.9.7", StringComparison.Ordinal) || nameLc.Contains("0.9.8", StringComparison.Ordinal);
            bool timestepVae = is13B || LtxVideoCheckpointConverter.IsTimestepVae(ckptSource.Weights.Keys) || nameLc.Contains("0.9.5", StringComparison.Ordinal);
            LtxVideoConfig config = is13B ? LtxVideoConfig.V097 : timestepVae ? LtxVideoConfig.V095 : LtxVideoConfig.V09;
            Logs.Info($"[LtxVideoRecipe] Variant: {(is13B ? "0.9.7/13B" : timestepVae ? "0.9.5" : "0.9")} ({maxBlock + 1} DiT layers, {(timestepVae ? "timestep-conditioned" : "base")} VAE).");

            LtxVideoTransformer transformer = new LtxVideoTransformer(config);
            // Merge any requested LoRAs BEFORE LoadWeights — device caches are identity-keyed, so merging
            // after would leave layers serving the pre-merge tensors (the Sd3Recipe ordering rule).
            MergedLoraStack? loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = conv.Transformer },
                "LtxVideoRecipe");
            transformer.LoadWeights(conv.Transformer);
            Dictionary<string, Tensor> vaeWeightsF32 = VaePrecisionHelper.CastVaeWeights(conv.Vae, DType.F32);
            LtxVideoVaeDecoder vae = timestepVae
                ? new LtxVideoVaeDecoder(blockOutChannels: [256, 512, 1024], spatioTemporalScaling: [true, true, true],
                    layersPerBlock: [5, 5, 5, 5], patchSize: 4, isCausal: false, timestepConditioned: true,
                    upsampleFactor: [2, 2, 2], upsampleResidual: [true, true, true])
                : new LtxVideoVaeDecoder();
            vae.LoadWeights(vaeWeightsF32);

            // Tier 3.4 I2V: encoder only for base 0.9 (SupportsFor gates this the same way — see its doc). Built
            // from the SAME converted+cast VAE weights the decoder loaded, matching the round-trip test this was
            // real-weight verified against.
            LtxVideoVaeEncoder? vaeEncoder = null;
            if (!is13B && !timestepVae)
            {
                vaeEncoder = new LtxVideoVaeEncoder();
                vaeEncoder.LoadWeights(vaeWeightsF32);
            }

            // 13B fp8 weights stay fp8-resident (~13 GB); caching their F16 casts would roughly double VRAM and OOM a
            // 24 GB card — dequant transiently per GEMM instead (the verified 13B recipe, matching the Wan fp8 path).
            if (is13B)
            {
                RecipeBackendFlags.DisableCacheWeightCasts(context, "LtxVideoRecipe");
            }

            SafeTensorsLoader t5Loader = new SafeTensorsLoader();
            t5Loader.Load(t5Path);
            loaders.Add(t5Loader);
            Dictionary<string, Tensor> t5Weights = VideoRecipeUtils.StripPrefix(t5Loader.GetAllTensors(), "text_encoders.t5xxl.transformer.");
            if (t5Weights.Count == 0)
            {
                throw new InvalidOperationException($"T5 model file '{t5Path}' has no usable T5 tensors.");
            }
            T5TextEncoder t5 = new T5TextEncoder(T5TextEncoderConfig.Xxl);
            t5.LoadWeights(t5Weights);
            T5Tokenizer tokenizer = new T5Tokenizer(maxLength: TokenLength);

            LtxVideoPipeline pipeline = new LtxVideoPipeline(context.Backend, transformer, vae, config)
            {
                VaeBackend = context.VaeBackendOrDefault,
            };
            Logs.Info($"[LtxVideoRecipe] LTX-Video ready ({(vaeEncoder is null ? "text-to-video only" : "text-to-video + image-to-video")}).");
            return new LtxVideoRecipePipeline(context.Backend, context.TextEncoderBackendOrDefault, context.VaeBackendOrDefault,
                pipeline, config, tokenizer, t5, transformer, vaeEncoder, loaders, loraStack);
        }
        catch (Exception ex)
        {
            Logs.Error("[LtxVideoRecipe] Construction failed.", ex);
            foreach (IDisposable loader in loaders)
            {
                loader.Dispose();
            }
            throw;
        }
    }

    /// <summary>Highest <c>transformer_blocks.{i}</c> index across the converted DiT keys (−1 if none) — tells the 48-layer 13B (0.9.7/0.9.8) apart from the 28-layer 2B (0.9/0.9.5).</summary>
    private static int MaxTransformerBlockIndex(IEnumerable<string> keys)
    {
        const string Token = "transformer_blocks.";
        int max = -1;
        foreach (string key in keys)
        {
            int at = key.IndexOf(Token, StringComparison.Ordinal);
            if (at < 0)
            {
                continue;
            }
            int start = at + Token.Length, end = start;
            while (end < key.Length && char.IsDigit(key[end]))
            {
                end++;
            }
            if (end > start)
            {
                max = Math.Max(max, int.Parse(key.AsSpan(start, end - start), System.Globalization.CultureInfo.InvariantCulture));
            }
        }
        return max;
    }
}
