using System.Diagnostics;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>A constructed MovieRoll pipeline driven against the native <see cref="VideoRequest"/>. The prompt's Qwen features are the reference's chat
/// template with the crop measured from the tokenised prompt; its glyph text, if any, goes through Glyph-ByT5-small (loaded on the first quoted prompt).
/// Each request runs the rolling sampler over the latent grid and decodes the result. Takes ownership of every disposable it is given.</summary>
public sealed class MovieRollRecipePipeline(IBackend backend, MovieRollPipeline pipeline, HunyuanVideo15Dit dit, HunyuanVideo15Vae vae, LlamaStyleEncoder llama,
    HunyuanImageQwenTextEncoder qwen, Qwen2Tokenizer tokenizer,
    Func<CancellationToken, (T5TextEncoder Encoder, IDisposable Loader)> glyphFactory, List<IDisposable> loaders,
    HunyuanVideo15BlockLoader? blockLoader = null) : IVideoRecipePipeline
{
    private readonly object _glyphLock = new();
    private readonly ResidentWeights _llamaResidency = new(backend, () => llama.EnumerateWeights());
    private T5TextEncoder? _glyph;
    private ResidentWeights? _glyphResidency;
    private IDisposable? _glyphLoader;

    /// <inheritdoc/>
    public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel) => Generate(request, settings, progress, cancel, null);

    /// <summary>Transfers this run's denoising claim to the decoder. A direct caller has no earlier claim.</summary>
    internal VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel, MemoryReservation? denoising)
    {
        cancel.ThrowIfCancellationRequested();
        string? lora = MovieRollRecipe.LoraRefusal(request.Loras is { Entries.Count: > 0 });
        if (lora is not null) throw new NotSupportedException(lora);
        (int width, int height) = VideoRecipeUtils.ResolveResolution(settings, multiple: 16);
        int frames = settings.Frames;
        // Frames are 16n+1 (the constraints snap them); the sampler emits n chunks: a first of five latent frames and n-1 of four.
        if (frames < 17 || (frames - 1) % 16 != 0)
            throw new ArgumentException($"MovieRoll generates 16n+1 frames; got {frames}.", nameof(settings));
        int chunks = (frames - 1) / 16;
        int latentHeight = height / 16;
        int latentWidth = width / 16;

        MovieRollSamplerOptions options = MovieRollRecipe.SamplerOptions(chunks) with
        {
            DecodeLimitBytes = request.Memory?.VramLimitBytes,
            ReserveDecode = (plan, room) => ReserveDecode(backend.DeviceKey, plan, room, denoising, cancel),
        };
        // A clip whose decode cannot fit the device is refused here, before the text encode and the sampling, not after minutes of both.
        pipeline.RequireDecodeFits(latentHeight, latentWidth, options);

        // An unset seed draws a fresh one, and the log line records it so the run can be repeated.
        long seed = RecipeRequestMapper.MapSeed(request.Seed) ?? Random.Shared.Next();
        Tensor? text = null;
        Tensor? glyphFeatures = null;
        try
        {
            string prompt = request.Prompt;
            (int[] ids, int crop) = HunyuanVideo15Prompt.Tokenize(tokenizer, prompt);
            // The text encoder needs the room for the sampling run, so its weights are released even when the profile keeps models resident.
            long textStart = Stopwatch.GetTimestamp();
            _llamaResidency.Preload();
            try
            {
                text = qwen.EncodeCropped(backend, ids, crop);
            }
            finally
            {
                backend.Sync();
                _llamaResidency.Release(force: true);
            }

            glyphFeatures = EncodeGlyphText(prompt, cancel);
            Logs.Info($"[MovieRollRecipePipeline] Text encoding took {Stopwatch.GetElapsedTime(textStart).TotalSeconds:F1} s.");
            if (EngineKnobs.MovieRollDumpText.Value is { Length: > 0 } dumpPath) DumpTextFeatures(dumpPath, text, glyphFeatures);

            Func<int, Tensor> noise = SeededNoise(seed, HunyuanVideo15Config.Full.LatentChannels, latentHeight, latentWidth);
            long generateStart = Stopwatch.GetTimestamp();
            using Tensor rgb = pipeline.Generate(options, text, glyphFeatures, null, null, latentHeight, latentWidth, noise);
            Logs.Info($"[MovieRollRecipePipeline] Sampling and decode took {Stopwatch.GetElapsedTime(generateStart).TotalSeconds:F1} s.{BlockLoadReport()}");

            byte[][] decoded = VideoRgbFrames.ExtractAllFrames(rgb);
            int w = (int)rgb.Shape[4], h = (int)rgb.Shape[3];
            Logs.Info($"[MovieRollRecipePipeline] Generated {decoded.Length} frames {w}x{h} (seed {seed}).");
            return VideoRecipeUtils.ToResult(decoded, w, h, request);
        }
        catch (Exception ex)
        {
            Logs.Error("[MovieRollRecipePipeline] Generation failed.", ex);
            throw;
        }
        finally
        {
            text?.Dispose();
            glyphFeatures?.Dispose();
        }
    }

    /// <summary>Choose a chunk against net device room and keep its peak pending until upload and decode.</summary>
    internal static MovieRollDecodeLease ReserveDecode(string device, MovieRollDecodePlan plan, long room,
        MemoryReservation? denoising, CancellationToken cancel)
    {
        int chunk = 0;
        MemoryReservation claim = MemoryReservation.NextDevicePhase(denoising, device, room, available =>
        {
            chunk = plan.RequireChunk(available, device);
            return plan.BytesFor(chunk);
        }, cancel);
        return new MovieRollDecodeLease(chunk, claim, uploaded => claim.Materialized(device, Math.Min(plan.Weights, uploaded)));
    }

    /// <summary>Writes the run's text features (<c>qwen</c>, and <c>byt5</c> when the prompt has glyph text) to <paramref name="path"/> as safetensors
    /// (<c>diagnostics.movieRollDumpText</c>): the reference's text encoders cannot run on the boxes that time it, so it reads these.</summary>
    private static unsafe void DumpTextFeatures(string path, Tensor qwenFeatures, Tensor? byt5Features)
    {
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal);
        List<Tensor> copies = [];
        try
        {
            foreach ((string name, Tensor? source) in new (string, Tensor?)[] { ("qwen", qwenFeatures), ("byt5", byt5Features) })
            {
                if (source is null) continue;
                long bytes = Tensor.ComputeByteSize(source.Shape, source.DType);
                Tensor copy = new(source.Shape, source.DType);
                copies.Add(copy);
                Buffer.MemoryCopy(source.DataPointer, copy.DataPointer, bytes, bytes);
                tensors[name] = copy;
            }
            string? directory = Path.GetDirectoryName(Path.GetFullPath(path));
            if (!string.IsNullOrEmpty(directory)) Directory.CreateDirectory(directory);
            SafeTensorsWriter.Save(path, tensors);
            Logs.Info($"[MovieRollRecipePipeline] Wrote the text features ({string.Join(", ", tensors.Select(pair => $"{pair.Key} {pair.Value.Shape} {pair.Value.DType}"))}) to {path}.");
        }
        finally
        {
            foreach (Tensor copy in copies) copy.Dispose();
        }
    }

    /// <summary>The block loader's totals, as a suffix for the timing line; empty when the DiT's blocks are not streamed from the checkpoint.</summary>
    private string BlockLoadReport() => blockLoader is null ? ""
        : $" Block loads {blockLoader.BlockLoads}: read {blockLoader.ReadTime.TotalSeconds:F1} s ({blockLoader.BytesRead / (1L << 30)} GiB), "
        + $"convert {blockLoader.ConvertTime.TotalSeconds:F1} s, upload {blockLoader.UploadTime.TotalSeconds:F1} s.";

    /// <summary>The glyph text's ByT5 features, or null when the prompt quotes nothing (the DiT then sees no byT5 rows, as the reference).</summary>
    private Tensor? EncodeGlyphText(string prompt, CancellationToken cancel)
    {
        int[]? tokens = HunyuanVideo15Prompt.GlyphTokenIds(prompt);
        if (tokens is null) return null;
        lock (_glyphLock)
        {
            if (_glyph is null)
            {
                (T5TextEncoder encoder, IDisposable loader) = glyphFactory(cancel);
                _glyph = encoder;
                _glyphResidency = new ResidentWeights(backend, () => encoder.EnumerateWeights());
                _glyphLoader = loader;
            }
        }
        _glyphResidency!.Preload();
        try
        {
            return _glyph!.Encode(backend, [tokens]);
        }
        finally
        {
            backend.Sync();
            _glyphResidency.Release(force: true);
        }
    }

    /// <summary>Draws the sampler's noise from one generator seeded once, as the reference does: each draw (a chunk's noise or a context-noise pass)
    /// continues the same stream, so a seed reproduces the reference's noise sequence and a request is reproducible.</summary>
    private static Func<int, Tensor> SeededNoise(long seed, int channels, int height, int width)
    {
        TorchCompatibleNoise.Stream stream = new(seed);
        return frames => stream.Randn(new TensorShape([1L, channels, frames, height, width]));
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        // The pipeline and the DiT go before the containers and the DiT's F16 copies, which the DiT's weights may still reference until it is gone.
        new CompositeDisposable([pipeline, vae, dit, llama, _glyph, _glyphLoader, .. loaders]).Dispose();
    }
}
