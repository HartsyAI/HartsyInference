using System.Diagnostics;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.TextEncoders;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>MovieRoll (Tencent, distilled text-to-video) recipe. The checkpoint is the distilled T2V DiT of <c>yunyangge/MovieRoll</c> (HunyuanVideo-1.5's
/// 8.3B architecture, streamed block by block through MovieRoll's rolling sampler). Its text side is the reference's: Qwen2.5-VL-7B through the video
/// chat template with the crop measured from the tokenised prompt, and Glyph-ByT5-small on the quoted text only. The VAE is the HunyuanVideo-1.5 VAE the
/// reference loads. The distilled chain runs five steps with no classifier-free guidance, context noise 0.15, and the full-history block count 6.
/// Construction is not validated against real weights yet: the DiT is gated, so its catalog entry is <c>ValidationPending</c> and carries no pin.</summary>
public sealed class MovieRollRecipe : IVideoRecipe, IVideoDeviceCheck
{
    /// <summary>Latent frames of each emitted chunk after the first, and the first chunk's <c>1 + ChunkFrames</c> (upstream <c>check_and_get_chunk_sizes</c>).</summary>
    internal const int ChunkFrames = 4;
    internal const int FirstChunkFrames = 5;

    /// <summary>Full-history block count (upstream <c>full_history_block_num</c>): the first six blocks keep the whole clip.</summary>
    internal const int FullHistoryBlocks = 6;

    /// <summary>Context noise of the distilled chain (<c>context_noise</c> in the reference's <c>DISTILLED</c> profile).</summary>
    internal const float ContextNoise = 0.15f;

    /// <summary>KV recompute trigger and recent-chunk count (the reference's <c>COMMON</c> profile).</summary>
    internal const int KvRecomputeThreshold = 18;
    internal const int KvRecomputeRecentK = 3;

    /// <summary>The distilled chain's denoising steps (<c>denoising_step_list</c>) and timestep shift; the window is one chunk per step.</summary>
    internal static readonly int[] DenoisingSteps = [1000, 800, 600, 400, 200];
    internal const double TimestepShift = 5.0;

    /// <inheritdoc/>
    public string Name => "movieroll";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "video", Encoders = ["vlm", "t5"], Format = "text", Negative = "none", Supports = [],
    };

    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, "movieroll", StringComparison.OrdinalIgnoreCase);

    /// <summary>The distilled chain's settings: five steps, no guidance, 480 x 864, 81 frames (five chunks) at 24 fps. The size and frame count are the
    /// reference's <c>COMMON</c> profile (<c>_HEIGHT</c>, <c>_WIDTH</c>, <c>video_fps</c>); the frame count is one of the 16n+1 counts the sampler emits.</summary>
    public VideoDefaults Defaults { get; } = new VideoDefaults { Revision = 1, Steps = DenoisingSteps.Length, CfgScale = 1f, Width = 864, Height = 480, Frames = 81, Fps = 24 };

    /// <summary>Frames are 16n+1: four pixel frames per latent frame after the first, and a first chunk of five latent frames, so n emitted chunks give
    /// <c>4·(4n+1−1)+1 = 16n+1</c> pixel frames.</summary>
    /// <remarks>The grid starts at 17 (the smallest count with a chunk), so a request below it snaps up instead of failing in the pipeline.</remarks>
    public VideoConstraints Constraints { get; } = new VideoConstraints { Frames = new FrameGrid(4 * ChunkFrames, 4 * ChunkFrames + 1, FrameNormalization.SnapNearest) };

    /// <inheritdoc/>
    public VideoFeatures Supports => VideoFeatures.None;

    /// <inheritdoc/>
    /// <remarks>The reference applies no weighting to the prompt tokens; the byT5 stream reads only quoted text.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting => Diffusion.Prompting.PromptWeightingMode.None;

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming;

    /// <inheritdoc/>
    /// <remarks>The DiT is held as F16 copies made on the host: BF16 on every backend, the released FP32 on CUDA. A CPU run keeps the FP32
    /// mapped, which this, written for the GPU path that streams, counts as copied.</remarks>
    public HostMemoryModel? DescribeHostMemory => new()
    {
        DenoiserCopiedAs = stored => stored == DType.BF16 || stored == DType.F32 ? DType.F16 : stored,
    };

    /// <inheritdoc/>
    public bool RefusesUnhonouredPlacements => true;

    /// <inheritdoc/>
    /// <remarks>Judged on the card's size only: a model still cached when the request is planned may be evicted before the load, which then checks the
    /// free memory too (<see cref="Construct"/>).</remarks>
    string? IVideoDeviceCheck.DeviceRefusal(IBackend backend, string checkpointPath)
    {
        if (!File.Exists(checkpointPath)) return null;
        return MovieRollDitFit.Refusal(backend, () => CheckpointHeader.Read(checkpointPath).Descriptors.Values, checkFree: false);
    }

    /// <summary>Why the checkpoint's tensors cannot run: a quantized (FP8 or INT8) DiT has no load path here, so only FP32 and BF16 (and the F16 cast
    /// of them) are accepted. Null when every dtype is one of those.</summary>
    public static string? QuantRefusal(IEnumerable<DType> dtypes)
    {
        foreach (DType dtype in dtypes)
        {
            if (dtype != DType.F32 && dtype != DType.BF16 && dtype != DType.F16)
                return $"MovieRoll has no load path for {dtype} weights; use the FP32 or BF16 release. Quantized (FP8 or INT8) checkpoints are not in scope.";
        }
        return null;
    }

    /// <summary>Why a request's LoRA adapters cannot run: the MovieRoll recipe has no adapter path, so any entry is refused. Null without adapters.</summary>
    public static string? LoraRefusal(bool hasAdapters) =>
        hasAdapters ? "MovieRoll does not support LoRA adapters; remove Loras from the request." : null;

    /// <summary>The source dtypes the DiT casts to F16 at load on this backend. BF16 is cast on every backend, as before; FP32 (the released file's
    /// dtype) is cast on CUDA only, because the F16 path for FP32 weights is proven there and not on the CPU backend, which keeps them.</summary>
    public static IReadOnlyList<DType> DitHalfCastSources(IBackend backend) =>
        backend is HartsyInference.Cuda.CudaBackend ? [DType.BF16, DType.F32] : [DType.BF16];

    /// <summary>The rolling sampler's options for a clip of <paramref name="chunks"/> output chunks: the distilled chain, no guidance. The chunks that drain the queue
    /// after the last real chunk have that chunk's size (upstream <c>chunk_sizes[-1]</c>): four latent frames, except in a one-chunk clip, whose only chunk is
    /// the first of five.</summary>
    internal static MovieRollSamplerOptions SamplerOptions(int chunks) => new()
    {
        ChunkFrames = ChunkFrames,
        FirstChunkFrames = FirstChunkFrames,
        TailChunkFrames = chunks == 1 ? FirstChunkFrames : ChunkFrames,
        NumChunks = chunks,
        FullHistoryBlocks = FullHistoryBlocks,
        ContextNoise = ContextNoise,
        KvRecomputeEnabled = true,
        KvRecomputeThreshold = KvRecomputeThreshold,
        KvRecomputeRecentK = KvRecomputeRecentK,
        // The distilled chain has no classifier-free guidance: a null Cfg is the no-CFG path.
        Cfg = null,
    };

    /// <summary>Use the same window, cache and decode geometry for a header forecast and the generation gate.
    /// This does not establish a complete profile for the optional glyph encoder or the text prompt.</summary>
    internal (long Denoiser, long Decode) Workspaces(MemoryEstimateRequest request, string? kvSetting)
    {
        int frames = Constraints.Frames.Normalize(request.Frames ?? Defaults.Frames)!.Value;
        int chunks = (frames - 1) / (4 * ChunkFrames);
        int height = VideoRecipeUtils.SnapToMultiple(request.Height, 16) / 16;
        int width = VideoRecipeUtils.SnapToMultiple(request.Width, 16) / 16;
        HunyuanVideo15Config dit = HunyuanVideo15Config.Full;
        using HunyuanVideo15Vae vae = new(HunyuanVideo15VaeConfig.Default);
        int latents = SamplerOptions(chunks).OutputLatentFrames;
        HunyuanVideo15VaeShuffle.RequireFrameAttention(vae.Config.BlockOutChannels[^1], latents, checked(height * width));
        // At the first recompute the maximum history has been reached. Further chunks repeat
        // the same window. Bound the schedule allocation even for arbitrarily long previews.
        int saturated = Math.Max(KvRecomputeThreshold + 1, DenoisingSteps.Length);
        MovieRollSamplerOptions options = SamplerOptions(Math.Min(saturated, chunks));
        // Auto can keep F32 on a roomy card. A smaller explicit cap cannot assume it will narrow.
        DType kv = string.Equals(kvSetting, MovieRollMemoryPlan.KvF16, StringComparison.OrdinalIgnoreCase) ? DType.F16 : DType.F32;
        MovieRollMemoryPlan.Estimate sampler = MovieRollMemoryPlan.Plan(options, DenoisingSteps.Length, dit.NumBlocks,
            height, width, dit.HiddenSize, dit.MlpDim, kv);
        MovieRollDecodePlan decode = MovieRollDecodePlan.For(vae, 0, height, width, latents);
        return (sampler.HeadroomBytes, decode.MinimumBytes);
    }

    /// <summary>Whether the DiT's block attention may narrow to F16: <c>numerics.movieRollAttentionF16</c> (on by default) on CUDA only. CPU and Vulkan keep the F32 attention whatever the knob says.</summary>
    internal static bool AttentionF16For(bool cuda) => cuda && EngineKnobs.MovieRollAttentionF16.Value;

    /// <summary>Builds the DiT from an open checkpoint: its blocks are converted and cast from the mapped file as the forward reaches them when the knob
    /// <c>numerics.movieRollStreamBlocks</c> is on and the backend has a streaming cache (<paramref name="streamLoader"/> is then the loader), otherwise the
    /// whole F16 DiT is converted and held (the released F32 weights stay F32 when <paramref name="halfCast"/> is false). Everything the DiT keeps is added to <paramref name="loaders"/>. The caller has already refused a backend that cannot hold it.</summary>
    internal static HunyuanVideo15Dit LoadDit(IBackend backend, CheckpointSource ditSource, HunyuanVideo15Config config, List<IDisposable> loaders,
        out HunyuanVideo15BlockLoader? streamLoader, bool halfCast = true)
    {
        // A parity run holds the released F32 weights as they are (halfCast false); the product casts them to F16 on CUDA.
        IReadOnlyList<DType> castSources = halfCast ? DitHalfCastSources(backend) : [];
        streamLoader = null;
        HunyuanVideo15Dit dit = new(config) { AllowF16Attention = AttentionF16For(backend is HartsyInference.Cuda.CudaBackend) };
        if (EngineKnobs.MovieRollStreamBlocks.Value && backend.StreamingCache is not null)
        {
            // Streamed load: the DiT's blocks are converted and cast from the mapped checkpoint as the forward reaches them, so the host holds one
            // block's F16 weights rather than the whole DiT. Same converter and cast as below, so the outputs are the same bits.
            string? streamQuant = QuantRefusal(ditSource.Weights.Values.Select(weight => weight.DType));
            if (streamQuant is not null) throw new NotSupportedException(streamQuant);
            HunyuanVideo15BlockLoader blockLoader = HunyuanVideo15BlockLoader.FromCheckpoint(dit, config, backend, ditSource, castSources);
            loaders.Add(blockLoader);
            blockLoader.LoadShared();
            dit.LoadBlock = blockLoader.LoadBlock;
            dit.UnloadBlock = blockLoader.UnloadBlock;
            streamLoader = blockLoader;
            return dit;
        }

        Dictionary<string, Tensor> ditWeights = HunyuanVideo15CheckpointConverter.Convert(
            new Dictionary<string, Tensor>(ditSource.Weights, StringComparer.Ordinal), config.NumBlocks, config.HiddenSize);
        string? quant = QuantRefusal(ditWeights.Values.Select(weight => weight.DType));
        if (quant is not null) throw new NotSupportedException(quant);
        if (ditWeights.Count == 0)
            throw new InvalidOperationException($"MovieRoll checkpoint '{ditSource.Path}' has no recognized DiT weights after conversion.");
        // F16 for the native F16 GEMM: BF16 on every backend, FP32 (the released file) on CUDA only.
        Dictionary<string, Tensor> ditF16 = VaePrecisionHelper.CastWeights(ditWeights, castSources, DType.F16);
        // The converter's copies are released here, except those the DiT keeps as they are (a backend that casts nothing): the split
        // attention weights were F32 copies the cast replaced, and they were held until the process ended before this change.
        HashSet<Tensor> mapped = new(ditSource.Weights.Values, ReferenceEqualityComparer.Instance);
        HashSet<Tensor> converted = new(ditWeights.Values, ReferenceEqualityComparer.Instance);
        HashSet<Tensor> kept = new(ditF16.Values, ReferenceEqualityComparer.Instance);
        foreach (Tensor tensor in converted)
        {
            if (mapped.Contains(tensor)) continue;
            if (kept.Contains(tensor)) loaders.Add(tensor);
            else tensor.Dispose();
        }
        foreach (Tensor copy in ditF16.Values)
        {
            if (!mapped.Contains(copy) && !converted.Contains(copy)) loaders.Add(copy);
        }
        dit.LoadWeights(ditF16);
        return dit;
    }

    /// <inheritdoc/>
    public IVideoRecipePipeline Construct(RecipeContext context)
    {
        // A text-encoder or VAE placement on another device is reported and run on the primary backend, as every recipe that does not honour it does.
        UnhonouredBackends.Refuse(context, "MovieRoll", warn: false);

        List<IDisposable> loaders = new List<IDisposable>();
        HunyuanVideo15Dit? dit = null;
        HunyuanVideo15Vae? vae = null;
        LlamaStyleEncoder? llama = null;
        HunyuanVideo15BlockLoader? streamLoader = null;
        long loadStart = Stopwatch.GetTimestamp();
        try
        {
            Logs.Info($"[MovieRollRecipe] Loading + converting DiT: {Path.GetFileName(context.CheckpointPath)}.");
            // The converted DiT weights can alias the container's memory, so the container lives as long as the pipeline.
            CheckpointSource ditSource = CheckpointSource.Open(context.CheckpointPath);
            loaders.Add(ditSource);
            HunyuanVideo15Config config = HunyuanVideo15Config.Full;
            // Refused before anything is converted, copied or uploaded: a backend without streaming holds the whole DiT at its checkpoint dtype,
            // sized from the header's inventory against the device's free memory and its size.
            string? fit = MovieRollDitFit.Refusal(context.Backend, () => ditSource.Header.Descriptors.Values, checkFree: true);
            if (fit is not null) throw new NotSupportedException(fit);
            RecipeBackendFlags.DisableCacheWeightCasts(context, "MovieRollRecipe");
            dit = LoadDit(context.Backend, ditSource, config, loaders, out streamLoader, halfCast: !EngineKnobs.MovieRollF32Weights.Value);

            string vaePath = ModelDownloader.EnsureSideModelAsync(SideModels.MovieRollVae, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            // The VAE stays fp32. Its layers make their own F32 copies of the weights, so an F16 cast would save nothing and only lose precision.
            // The container is released as soon as the layers have copied it: the VAE holds no reference into the mapped file after LoadWeights.
            using (SafeTensorsLoader vaeLoader = new SafeTensorsLoader())
            {
                vaeLoader.Load(vaePath);
                vae = new HunyuanVideo15Vae(HunyuanVideo15VaeConfig.Default);
                vae.LoadWeights(vaeLoader.GetAllTensors());
            }

            HunyuanImageQwenTextEncoder qwen;
            (llama, qwen) = HunyuanTextEncoders.LoadQwen25Vl(context, loaders);

            // The glyph encoder loads on the first prompt that quotes text, as the HunyuanImage recipe does.
            Func<CancellationToken, (T5TextEncoder, IDisposable)> glyphFactory = HunyuanTextEncoders.LoadGlyphByt5;

            // The window is one chunk per denoising step (the DMD rollout requires window == len(denoising_step_list)).
            MovieRollPipeline pipeline = new MovieRollPipeline(context.Backend, dit!, vae!,
                MovieRollSchedule.Distilled(DenoisingSteps, windowSize: DenoisingSteps.Length, TimestepShift))
            {
                ConstrainFree = MemoryDeviceInventory.ConstrainFree,
            };
            Logs.Info($"[MovieRollRecipe] MovieRoll ready (distilled text-to-video) after {Stopwatch.GetElapsedTime(loadStart).TotalSeconds:F1} s.");
            return new MovieRollRecipePipeline(context.Backend, pipeline, dit!, vae!, llama!, qwen, new Qwen2Tokenizer(), glyphFactory, loaders, streamLoader);
        }
        catch (Exception ex)
        {
            Logs.Error("[MovieRollRecipe] Construction failed.", ex);
            // Everything built so far, in the order it was built, so a failed construction leaves no weights resident.
            new CompositeDisposable([llama, vae, dit, .. loaders]).Dispose();
            throw;
        }
    }
}
