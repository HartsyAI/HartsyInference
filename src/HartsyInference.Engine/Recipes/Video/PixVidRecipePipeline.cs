using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>A constructed PixVid text-to-video pipeline driven from a native <see cref="VideoRequest"/>: one umT5 pass over the prompt pair,
/// then the pixel-space denoise. Owns every component and disposes them with the loaders it was given.</summary>
public sealed class PixVidRecipePipeline : IVideoRecipePipeline
{
    // Room for the encoder's activations over two contexts of 512 tokens, beside its weights.
    internal const long EncoderActivationBytes = 1L << 30;

    /// <summary>A pinned policy or explicit keep-models setting takes precedence over automatic phase eviction.</summary>
    internal static bool RequiresDenoiserRetention(VramPolicy policy) =>
        VramLevers.KeepResident(policy)
        && (policy.KeepResident == LeverState.On || KnobStore.SourceOf(EngineKnobs.KeepModels.Id) != "default");

    private readonly IBackend _backend;
    private readonly IBackend _textBackend;
    private readonly PixelVideoPipeline _pipeline;
    private readonly PixVidRelease _release;
    private readonly int _patch;
    private readonly T5TextEncoder _umt5;
    private readonly T5Tokenizer _tokenizer;
    private readonly List<IDisposable> _loaders;
    private bool _disposed;

    /// <summary>Takes ownership of <paramref name="loaders"/>, which must hold every component the pipeline uses.</summary>
    internal PixVidRecipePipeline(IBackend backend, IBackend textBackend, PixelVideoPipeline pipeline, PixVidRelease release, int patch,
        T5TextEncoder umt5, T5Tokenizer tokenizer, List<IDisposable> loaders)
    {
        _backend = backend;
        _textBackend = textBackend;
        _pipeline = pipeline;
        _release = release;
        _patch = patch;
        _umt5 = umt5;
        _tokenizer = tokenizer;
        _loaders = loaders;
    }

    /// <inheritdoc/>
    public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(settings);
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancel.ThrowIfCancellationRequested();
        CheckSize(settings, _release, _patch);

        (Tensor prompt, Tensor negative) = EncodePrompts(request.Prompt, request.NegativePrompt, request.Memory, cancel);
        using (prompt)
        using (negative)
        {
            VideoGenerationRequest inner = new()
            {
                Prompt = request.Prompt,
                NegativePrompt = request.NegativePrompt ?? "",
                Width = settings.Width,
                Height = settings.Height,
                NumFrames = settings.Frames,
                Steps = settings.Steps,
                CfgScale = settings.CfgScale,
                FlowShift = settings.FlowShift,
                Seed = RecipeRequestMapper.MapSeed(settings.Seed),
                Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
            };
            byte[][] frames = _pipeline.Generate(prompt, negative, inner, RecipeProgressAdapter.Create(progress, cancel), cancel);
            return VideoRecipeUtils.ToResult(frames, settings.Width, settings.Height, request);
        }
    }

    /// <summary>Refuses a size the patches do not cover, before the text encoder runs, and says when a size is not the trained one.</summary>
    internal static void CheckSize(VideoEffectiveSettings settings, PixVidRelease release, int patch)
    {
        if (settings.Width % patch != 0 || settings.Height % patch != 0)
        {
            throw new NotSupportedException(
                $"{release.Name} needs a width and height that are multiples of {patch}; the request asked for {settings.Width}x{settings.Height}.");
        }
        if (settings.Width != release.Width || settings.Height != release.Height || settings.Frames != release.Frames)
        {
            Logs.Warning($"[PixVidRecipePipeline] {release.Name} was released for {release.Frames} frames of {release.Width}x{release.Height} only; "
                + $"{settings.Frames} frames of {settings.Width}x{settings.Height} may look worse.");
        }
    }

    /// <summary>The umT5 features of the prompt pair, padded rows zeroed. Without a negative prompt upstream's own is used.</summary>
    private (Tensor Prompt, Tensor Negative) EncodePrompts(string prompt, string? negative, MemoryPolicy? memory, CancellationToken cancel)
    {
        string negativeText = string.IsNullOrWhiteSpace(negative) ? WanVideoRecipe.DefaultNegativePrompt : negative;
        int[] promptTokens = PixVidRecipe.Tokenize(_tokenizer, prompt), negativeTokens = PixVidRecipe.Tokenize(_tokenizer, negativeText);
        // Construction's claim is gone. Both rows use one set of cached position biases.
        long missing = FastFramesEncoder.PromptClaim(_umt5, _textBackend.Device.IsCpu);
        using MemoryReservation? reservation = missing > 0
            ? MemoryReservation.AcquireHost(HostMemoryReading.Read(), missing, cancel) : null;
        bool shared = ReferenceEquals(_textBackend, _backend);
        using MemoryReservation? preload = ReservePreload(_textBackend, _umt5.EnumerateWeights(),
            shared ? _pipeline.MakeRoom : null, memory, cancel,
            shared && _backend.Device.IsGpu && memory?.VramLimitBytes is not null ? _pipeline.DenoiserBytes : 0,
            _pipeline.ReleaseDenoiser);
        Tensor[] pair = VideoRecipeUtils.EncodeUmT5PromptBatch(_textBackend, _umt5, PixVidRecipe.TextDim,
            WanVideoRecipe.TokenLength, zeroPaddedRows: true, [promptTokens, negativeTokens], preload: true);
        return (pair[0], pair[1]);
    }

    /// <summary>Recheck the actual encoder device after freeing a retained denoiser, including on warm runs.
    /// A capped generation already holds the working allowance in ReserveActivations.</summary>
    internal static MemoryReservation? ReservePreload(IBackend backend, IEnumerable<Tensor> weights,
        Action<long>? makeRoom, MemoryPolicy? memory, CancellationToken cancel,
        long denoiserBytes = 0, Action? releaseDenoiser = null)
    {
        cancel.ThrowIfCancellationRequested();
        if (!backend.Device.IsGpu) return null;
        long missing = 0, phase = EncoderActivationBytes;
        foreach (Tensor weight in weights)
        {
            long bytes = weight.DType.ComputeByteCount(weight.ElementCount);
            phase = checked(phase + bytes);
            if (!backend.IsWeightResident(weight)) missing = checked(missing + bytes);
        }
        bool capped = memory?.VramLimitBytes is not null || memory?.VramReserveBytes is not null;
        bool keep = memory?.Retention == "keep" || RequiresDenoiserRetention(VramPolicyRegistry.Resolve(backend));
        // A live cap covers all weights, including those already reflected in the free reading.
        if (memory?.VramLimitBytes is long limit)
        {
            long peak = checked(phase + (keep && makeRoom is not null ? denoiserBytes : 0));
            if (peak > limit)
                throw new OutOfVramException(MemoryReservation.LimitReason("PixVid umT5 and retained weights", peak, limit), peak, limit);
            if (makeRoom is not null && denoiserBytes > limit - phase)
            {
                ArgumentNullException.ThrowIfNull(releaseDenoiser);
                releaseDenoiser();
            }
        }
        if (!capped || !keep) makeRoom?.Invoke(checked(missing + EncoderActivationBytes + (memory?.VramReserveBytes ?? 0)));
        long required = checked(missing + (capped ? 0 : EncoderActivationBytes));
        long? Room() => makeRoom is null ? RecipeMemoryAdmission.SecondaryRoom(backend).Room
            : RecipeMemoryAdmission.DeviceRoom(backend, memory ?? new(), 0);
        long? room = Room();
        if (MemoryReservation.Available(backend.DeviceKey, room) < required)
        {
            backend.TrimMemoryPool();
            room = Room();
        }
        if (room is null && capped)
            throw new NotSupportedException($"Cannot verify the PixVid umT5 VRAM budget on {backend.DeviceKey} without free memory telemetry.");
        return MemoryReservation.Acquire([new MemoryClaim(backend.DeviceKey, required, room)], cancel);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        IDisposable?[] parts = [_pipeline, .. _loaders];
        _loaders.Clear();
        new CompositeDisposable(parts).Dispose();
    }
}
