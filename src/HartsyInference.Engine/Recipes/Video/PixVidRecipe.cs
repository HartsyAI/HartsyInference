using HartsyInference.Core.Imaging;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Roblox PixVid text to video: a Wan2.1 transformer that predicts pixels through a convolutional head, with Wan's umT5-XXL and no
/// VAE. The release's <c>config.json</c> beside the weights picks the schedule and tells the text-to-video models from the world model.</summary>
/// <remarks>The transformer runs in the engine's precision for Wan (F32 residual stream); upstream runs BF16, and its rounding of σ there makes
/// its first step a no-op, which this schedule does not reproduce.</remarks>
public sealed class PixVidRecipe : IVideoRecipe
{
    private const string FamilyId = "pixvid";
    private const string TextToVideoPrefix = "pixvid-t2v";

    /// <summary>The playback rate of upstream's demo; the model itself takes no frame rate.</summary>
    internal const int OutputFps = 16;

    /// <summary>The clip length every released model was trained on.</summary>
    internal const int MaxFrames = 21;

    /// <summary>umT5-XXL's hidden width.</summary>
    internal const int TextDim = 4096;

    /// <summary>Upstream's <c>float32(0.999)</c>, the schedule's first σ before the shift.</summary>
    internal const double SigmaMax = 0.999f;

    /// <inheritdoc/>
    public string Name => FamilyId;

    /// <inheritdoc/>
    public bool Matches(string familyId) =>
        string.Equals(familyId, FamilyId, StringComparison.OrdinalIgnoreCase)
        || familyId.StartsWith(TextToVideoPrefix, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new() { Kind = "video", Encoders = ["t5"], Format = "text", Negative = "separate", Supports = [] };

    /// <inheritdoc/>
    /// <remarks>Upstream's call: 50 Euler steps at guidance 4 on 21 frames of 480x832. The shift stays unset, because it comes from the
    /// release's config.</remarks>
    public VideoDefaults Defaults { get; } = new()
    {
        Steps = 50, CfgScale = 4f, Width = 832, Height = 480, Frames = MaxFrames, Fps = OutputFps,
    };

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => PixVidVariants.Catalog;

    /// <inheritdoc/>
    /// <remarks>The 960p model was trained on 960x1664 clips only.</remarks>
    public VideoDefaults DefaultsFor(ResolvedModelVariant? variant) =>
        variant?.Is(PixVidVariants.P960) == true ? Defaults with { Width = 1664, Height = 960 } : Defaults;

    /// <inheritdoc/>
    /// <remarks>A token frame is one video frame, so every count up to the trained length is on the grid.</remarks>
    public VideoConstraints Constraints { get; } = new() { Frames = FrameGrid.StepPlusOne(1, FrameNormalization.SnapNearest, MaxFrames) };

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports =>
        MemoryCapabilities.BlockStreaming | MemoryCapabilities.Chunking | MemoryCapabilities.PhaseUnload
        | MemoryCapabilities.ComponentPlacement | MemoryCapabilities.TextEncoderOnly;

    /// <inheritdoc/>
    public bool RefusesUnhonouredPlacements => true;

    /// <inheritdoc/>
    public SamplingCapabilities.SamplingSupport SamplingSupportFor(string familyId, ResolvedModelVariant? variant) =>
        SamplingCapabilities.ForVideo(FamilyId);

    /// <inheritdoc/>
    public IVideoRecipePipeline Construct(RecipeContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        // Read first, so a wrong release or a missing file fails before the text encoder is resolved and perhaps downloaded.
        PixVidRelease release = PixVidRelease.ReadBeside(context.CheckpointPath);
        bool localEncoder = File.Exists(ModelDownloader.TargetPath(SideModels.Umt5Xxl));
        string umt5Path = ModelDownloader.EnsureSideModelAsync(SideModels.Umt5Xxl, onProgress: null, context.Cancel).GetAwaiter().GetResult();
        // A newly fetched encoder could not have been part of the pre-construction claim.
        using MemoryReservation? lateEncoder = !localEncoder && FastFramesEncoder.Read(umt5Path) is { } encoder
            ? MemoryReservation.AcquireHost(HostMemoryReading.Read(),
                encoder.ThroughPrompt(context.TextEncoderBackendOrDefault.Device.IsCpu), context.Cancel) : null;
        List<IDisposable> loaders = [];
        try
        {
            CheckpointSource source = CheckpointSource.OpenShards(HfCheckpointDirectory.CheckpointFiles(context.CheckpointPath),
                CheckpointOpenOptions.ForResidentNvfp4(context.TransformerBackends));
            loaders.Add(source);
            Dictionary<string, Tensor> weights = WanVideoCheckpointConverter.Convert(source.Weights, source.Header.Metadata).Transformer;
            WanVideoConfig dit = WanConfigDetector.Detect(weights);
            if (!dit.PredictsPixels)
                throw new InvalidOperationException($"'{context.CheckpointPath}' has no pixel head; it is not a PixVid checkpoint.");
            loaders.Add(QuantizedWeightPolicy.PrepareForBackends(weights, context.TransformerBackends));

            // The blocks compute in F32, so keeping the converted weights would hold twice the checkpoint beside it, in the memory the head needs.
            RecipeBackendFlags.DisableCacheWeightCasts(context, "PixVidRecipe");

            ConvPixelHead head = new(dit.InnerDim, ConvPixelHeadWeights.FromCheckpoint(weights));
            loaders.Add(head);
            WanVideoTransformer transformer = new(dit) { OutputHead = head };
            loaders.Add(transformer);
            transformer.LoadWeights(weights);
            (T5TextEncoder umt5, T5Tokenizer tokenizer) = VideoRecipeUtils.LoadUmt5(umt5Path, loaders);
            loaders.Add(tokenizer);

            PixelVideoPipeline pipeline = new(context.Backend, transformer, dit, ConfigFor(release, weights));
            Logs.Info($"[PixVidRecipe] {release.Name} ready ({dit.NumLayers} layers, inner {dit.InnerDim}, shift {release.Shift}).");
            return new PixVidRecipePipeline(context.Backend, context.TextEncoderBackendOrDefault, pipeline, release, dit.PatchSize.H, umt5, tokenizer, loaders);
        }
        catch (Exception ex)
        {
            Logs.Error("[PixVidRecipe] Construction failed.", ex);
            foreach (IDisposable loader in loaders) loader.Dispose();
            throw;
        }
    }

    /// <summary>The pipeline's config from the release and the colour statistics and calibration stored with the weights. The release's pooling
    /// multiplies the calibration.</summary>
    internal static PixelVideoConfig ConfigFor(PixVidRelease release, IReadOnlyDictionary<string, Tensor> weights) =>
        new(release.Name, new SnrCalibration(release.Pool).Compose(new SnrCalibration(weights["lift.scale"].AsReadOnlySpan<float>()[0])),
            new OkLabNormalization(weights["lift.mean"].AsReadOnlySpan<float>(), weights["lift.std"].AsReadOnlySpan<float>()),
            release.Shift, SigmaMax, release.SigmaFloor);

    /// <summary>The umT5 tokens of a prompt, padded to 512: SwarmUI's tags come off without leaving weight syntax in the text, then upstream's
    /// cleaning (<see cref="PythonTextClean.PromptClean"/>) runs.</summary>
    internal static int[] Tokenize(T5Tokenizer tokenizer, string? prompt) =>
        tokenizer.Encode(PythonTextClean.PromptClean(PromptTagFlattening.Flatten(prompt, weightsAsParens: false)));
}
