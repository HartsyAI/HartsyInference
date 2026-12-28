using System.Runtime.ExceptionServices;
using HartsyInference.Audio.Io;
using HartsyInference.Core.Backends;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Vision.Clip;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Shared plumbing every lifted video recipe needs: the SwarmUI-side helpers (<c>RgbToImage</c>, <c>VideoParamResolver</c>, <c>VaePrecisionHelper</c>, <c>ControlVideoDecoder</c>, <c>AudioDecoder</c>, <c>WanModelVariants.PeekKeys</c>) rewritten against the Engine's native <see cref="VideoRequest"/> types.</summary>
internal static class VideoRecipeUtils
{
    /// <summary>Snaps a dimension to the nearest multiple of the model's VAE spatial compression (never below one multiple).</summary>
    internal static int SnapToMultiple(int value, int multiple)
    {
        int snapped = (int)Math.Round(value / (double)multiple) * multiple;
        return Math.Max(multiple, snapped);
    }

    /// <summary>Pixel-size multiple a patchified latent DiT needs: an odd latent grid makes <c>Unpatchify</c> emit one fewer row/column than the scheduler's step expects.</summary>
    internal static int PatchAlignedMultiple(int vaeSpatialCompression, (int T, int H, int W) patchSize) =>
        vaeSpatialCompression * Math.Max(patchSize.H, patchSize.W);

    /// <summary>Snaps the request's width/height to <paramref name="multiple"/>, logging when the geometry moved.</summary>
    internal static (int Width, int Height) ResolveResolution(VideoEffectiveSettings settings, int multiple)
    {
        int requestedWidth = settings.Width;
        int requestedHeight = settings.Height;
        int width = SnapToMultiple(requestedWidth, multiple);
        int height = SnapToMultiple(requestedHeight, multiple);
        if (width != requestedWidth || height != requestedHeight)
        {
            Logs.Info($"[VideoRecipe] Resolution {requestedWidth}x{requestedHeight} rounded to {width}x{height} (model requires multiples of {multiple}).");
        }
        return (width, height);
    }

    /// <summary>Image-to-video geometry: fits the init image's aspect into the model's standard pixel budget ("Image Aspect, Model Res" — the SwarmUI default), or takes the image's own size when the request asks for "Image". Everything snaps to <paramref name="multiple"/>.</summary>
    internal static (int Width, int Height) ResolveI2VResolution(VideoRequest request, VideoEffectiveSettings settings,
        int imageWidth, int imageHeight, int multiple) =>
        ResolveI2VResolution(request.VideoResolution, settings.Width, settings.Height, imageWidth, imageHeight, multiple);

    /// <summary>Shared by the executor and the checkpoint forecast, without constructing a dummy image.</summary>
    internal static (int Width, int Height) ResolveI2VResolution(string? mode, int requestedWidth, int requestedHeight,
        int imageWidth, int imageHeight, int multiple)
    {
        if (string.Equals(mode, "Image", StringComparison.OrdinalIgnoreCase))
        {
            return (SnapToMultiple(imageWidth, multiple), SnapToMultiple(imageHeight, multiple));
        }
        if (string.Equals(mode, "Model Preferred", StringComparison.OrdinalIgnoreCase))
        {
            return (SnapToMultiple(requestedWidth, multiple), SnapToMultiple(requestedHeight, multiple));
        }
        long budget = (long)SnapToMultiple(requestedWidth, multiple) * SnapToMultiple(requestedHeight, multiple);
        double aspect = imageHeight <= 0 ? 1.0 : imageWidth / (double)imageHeight;
        int fitH = (int)Math.Round(Math.Sqrt(budget / aspect));
        int fitW = (int)Math.Round(fitH * aspect);
        return (SnapToMultiple(fitW, multiple), SnapToMultiple(fitH, multiple));
    }

    /// <summary>Frame-edited result for a silent family; <paramref name="audio"/> attaches a soundtrack meant to be heard, <paramref name="fps"/> pins a pipeline-determined playback rate (e.g. a decoded driving clip's).</summary>
    internal static VideoGenerationResult ToResult(byte[][] frames, int width, int height, VideoRequest request,
        AudioBuffer? audio = null, int? fps = null) =>
        new VideoGenerationResult { Frames = ToVideoFrames(frames, width, height, request), Audio = audio, Fps = fps };

    /// <summary>Applies the request's trim + boomerang frame edits and wraps the raw interleaved-RGB frames as the Engine's <see cref="VideoFrame"/> contract (mirrors the extension's <c>VideoOutputEncoder.ApplyFrameEdits</c>).</summary>
    internal static IReadOnlyList<VideoFrame> ToVideoFrames(byte[][] frames, int width, int height, VideoRequest request)
    {
        byte[][] edited = frames;
        int trimStart = Math.Max(0, request.TrimVideoStartFrames);
        int trimEnd = Math.Max(0, request.TrimVideoEndFrames);
        if (trimStart > 0 || trimEnd > 0)
        {
            int keep = edited.Length - trimStart - trimEnd;
            if (keep < 1)
            {
                throw new InvalidOperationException(
                    $"Trim start/end frames ({trimStart}/{trimEnd}) would remove all {edited.Length} generated frames.");
            }
            edited = edited[trimStart..(trimStart + keep)];
        }
        if (request.VideoBoomerang && edited.Length > 2)
        {
            byte[][] looped = new byte[edited.Length * 2 - 2][];
            edited.CopyTo(looped, 0);
            for (int i = 1; i < edited.Length - 1; i++)
            {
                looped[edited.Length + i - 1] = edited[edited.Length - 1 - i];
            }
            edited = looped;
        }
        List<VideoFrame> result = new List<VideoFrame>(edited.Length);
        for (int i = 0; i < edited.Length; i++)
        {
            result.Add(new VideoFrame { Rgb = edited[i], Width = width, Height = height, Index = i });
        }
        return result;
    }

    /// <summary>Fits an RGB24 guide onto a target canvas with the request's explicit aspect-ratio policy.</summary>
    internal static byte[] FitGuideFrame(
        ImageData image, int width, int height, VideoGuideFitMode fitMode) => fitMode switch
    {
        VideoGuideFitMode.Stretch => ResizeRgb24(image, width, height),
        VideoGuideFitMode.Contain => LetterboxRgb24(image, width, height),
        VideoGuideFitMode.Cover => CoverRgb24(image, width, height),
        _ => throw new ArgumentOutOfRangeException(nameof(fitMode), fitMode, "Unknown video-guide fit mode."),
    };

    /// <summary>Aspect-preserving resize onto a black <paramref name="width"/>×<paramref name="height"/> canvas — Wan2.2's <c>padding_resize</c>. The stretching <see cref="ResizeRgb24"/> squashes a portrait reference into a square job, so the identity conditioning sees a distorted face.</summary>
    internal static byte[] LetterboxRgb24(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        float scale = MathF.Min(width / (float)image.Width, height / (float)image.Height);
        int innerW = Math.Max(1, (int)MathF.Round(image.Width * scale));
        int innerH = Math.Max(1, (int)MathF.Round(image.Height * scale));
        if (innerW == width && innerH == height)
        {
            return ResizeRgb24(image, width, height);
        }
        byte[] inner = ResizeRgb24(image, innerW, innerH);
        byte[] canvas = new byte[(long)width * height * 3];   // zero = black pad
        int offX = (width - innerW) / 2, offY = (height - innerH) / 2;
        for (int y = 0; y < innerH; y++)
        {
            Array.Copy(inner, (long)y * innerW * 3, canvas, ((long)(y + offY) * width + offX) * 3, (long)innerW * 3);
        }
        return canvas;
    }

    /// <summary>Aspect-preserving resize that fills the target canvas, cropping equal margins from the long axis.</summary>
    internal static byte[] CoverRgb24(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width), $"Target size must be positive; got {width}x{height}.");
        }
        float scale = MathF.Max(width / (float)image.Width, height / (float)image.Height);
        int resizedWidth = Math.Max(width, (int)MathF.Ceiling(image.Width * scale));
        int resizedHeight = Math.Max(height, (int)MathF.Ceiling(image.Height * scale));
        byte[] resized = ResizeRgb24(image, resizedWidth, resizedHeight);
        int offsetX = (resizedWidth - width) / 2;
        int offsetY = (resizedHeight - height) / 2;
        byte[] output = new byte[checked(width * height * 3)];
        for (int y = 0; y < height; y++)
        {
            Array.Copy(resized, ((long)(y + offsetY) * resizedWidth + offsetX) * 3,
                output, (long)y * width * 3, (long)width * 3);
        }
        return output;
    }

    /// <summary>Colour-matches every frame of a continuation chunk to the static reference image's Lab stats in place, so drift cannot compound through the carried-frame chain. Chunk 0 is never touched — single-chunk generations stay byte-identical — and <paramref name="strength"/> &lt;= 0 is a no-op.</summary>
    internal static void CorrectContinuationChunk(byte[][] frames, int width, int height, int chunkIndex,
        in VideoColorMatch.LabStats referenceStats, float strength)
    {
        ArgumentNullException.ThrowIfNull(frames);
        if (chunkIndex <= 0 || strength <= 0f)
        {
            return;
        }
        foreach (byte[] frame in frames)
        {
            VideoColorMatch.MatchToReference(frame, width, height, referenceStats, strength);
        }
    }

    /// <summary>Bilinear-resamples an <see cref="ImageData"/> to interleaved HWC RGB24 at the target size (the extension's <c>RgbToImage.ToHwcRgbResized</c>).</summary>
    internal static byte[] ResizeRgb24(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width), $"Target size must be positive; got {width}x{height}.");
        }
        byte[] src = image.Rgb;
        int srcW = image.Width, srcH = image.Height;
        if (src.Length < (long)srcW * srcH * 3)
        {
            throw new InvalidOperationException($"Init image has {src.Length} bytes, expected {(long)srcW * srcH * 3} for {srcW}x{srcH} RGB24.");
        }
        byte[] dst = new byte[(long)width * height * 3];
        double xRatio = srcW / (double)width;
        double yRatio = srcH / (double)height;
        for (int y = 0; y < height; y++)
        {
            double sy = Math.Min(srcH - 1.0, Math.Max(0.0, (y + 0.5) * yRatio - 0.5));
            int y0 = (int)sy;
            int y1 = Math.Min(srcH - 1, y0 + 1);
            double fy = sy - y0;
            for (int x = 0; x < width; x++)
            {
                double sx = Math.Min(srcW - 1.0, Math.Max(0.0, (x + 0.5) * xRatio - 0.5));
                int x0 = (int)sx;
                int x1 = Math.Min(srcW - 1, x0 + 1);
                double fx = sx - x0;
                for (int c = 0; c < 3; c++)
                {
                    double p00 = src[(y0 * srcW + x0) * 3 + c];
                    double p01 = src[(y0 * srcW + x1) * 3 + c];
                    double p10 = src[(y1 * srcW + x0) * 3 + c];
                    double p11 = src[(y1 * srcW + x1) * 3 + c];
                    double top = p00 + (p01 - p00) * fx;
                    double bottom = p10 + (p11 - p10) * fx;
                    dst[(y * width + x) * 3 + c] = (byte)Math.Clamp(Math.Round(top + (bottom - top) * fy), 0, 255);
                }
            }
        }
        return dst;
    }

    /// <summary>Tiles one interleaved-RGB24 still into the <c>[1, 3, T, H, W]</c> clip tensor in [-1, 1] the Wan control/driving entry points take (the still branch of the extension's <c>ControlVideoDecoder</c>).</summary>
    internal static Tensor TileRgbToClip(byte[] rgb24, int width, int height, int numFrames)
    {
        byte[][] frames = new byte[numFrames][];
        for (int f = 0; f < numFrames; f++)
        {
            frames[f] = rgb24;
        }
        return PackRgbFramesToClip(frames, width, height);
    }

    /// <summary>Packs interleaved-RGB24 frames into the <c>[1, 3, T, H, W]</c> clip tensor in [-1, 1] (the video branch of the extension's <c>ControlVideoDecoder.DecodeControlClip</c>).</summary>
    internal static unsafe Tensor PackRgbFramesToClip(IReadOnlyList<byte[]> frames, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(frames);
        int numFrames = frames.Count;
        if (numFrames < 1)
        {
            throw new ArgumentException("At least one frame is required.", nameof(frames));
        }
        long perFrame = (long)height * width;
        Tensor clip = new Tensor(new TensorShape([1L, 3, numFrames, height, width]), DType.F32);
        float* p = (float*)clip.DataPointer;
        for (int f = 0; f < numFrames; f++)
        {
            byte[] src = frames[f];
            if (src.Length != perFrame * 3)
            {
                clip.Dispose();
                throw new InvalidOperationException(
                    $"Clip frame {f} has {src.Length} bytes, expected {perFrame * 3} for {width}x{height}.");
            }
            for (long pix = 0; pix < perFrame; pix++)
            {
                for (int c = 0; c < 3; c++)
                {
                    p[((long)c * numFrames + f) * perFrame + pix] = src[pix * 3 + c] / 127.5f - 1f;
                }
            }
        }
        return clip;
    }

    /// <summary>Packs one interleaved-RGB24 still into the <c>[1, 3, 1, H, W]</c> reference tensor in [-1, 1].</summary>
    internal static Tensor RgbToReferenceTensor(byte[] rgb24, int width, int height) => TileRgbToClip(rgb24, width, height, 1);

    /// <summary>Strips a Comfy wrapper prefix (e.g. <c>text_encoders.t5xxl.transformer.</c>) from a standalone text-encoder safetensors file, passing unprefixed keys through.</summary>
    internal static Dictionary<string, Tensor> StripPrefix(IReadOnlyDictionary<string, Tensor> raw, string prefix) =>
        Features.LoaderPrefixUtils.StripPrefixes(raw, [prefix]);

    /// <summary>CLIP-ViT-H image conditioning for the Wan family: preprocess to 224², encode hidden states, drop the batch axis, and materialize to host. Weights are preloaded and freed around the single encode, so the encoder costs VRAM only for its duration.</summary>
    internal static Tensor EncodeClipVision(IBackend backend, ClipVisionEncoder clipVision, byte[] rgb24, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(clipVision);
        backend.PreloadWeights(clipVision.EnumerateWeights());
        ClipImagePreprocessor preprocessor = new ClipImagePreprocessor(imageSize: 224);
        Tensor pixels = preprocessor.Preprocess(rgb24, width, height);
        Tensor batched = clipVision.EncodeHiddenStates(backend, pixels);
        pixels.Dispose();
        backend.Sync();
        backend.FreeWeights(clipVision.EnumerateWeights());
        Tensor dropped = DropBatch(batched);
        batched.Dispose();
        Tensor host = HostCopy(dropped);
        dropped.Dispose();
        return host;
    }

    /// <summary>Batched umT5 encode for the Wan family: every context in one encode, sliced back apart, pad rows zeroed, then the encoder's weights freed.
    /// The slice and zero passes are host loops, so the returned embeddings are host-materialized: that is the cross-device boundary when
    /// <paramref name="backend"/> is a separate text-encoder backend, and it must not be optimized away.</summary>
    internal static Tensor[] EncodeWanPromptBatch(IBackend backend, T5TextEncoder umt5, int textDim, params int[][] tokenSets) =>
        EncodeUmT5PromptBatch(backend, umt5, textDim, WanVideoRecipe.TokenLength, zeroPaddedRows: true, tokenSets);

    /// <summary>The umT5 batch encode with the padded positions kept as the encoder produced them, for LongCat: its DiT zeroes and attends the
    /// padded rows itself. Each token set must be exactly <paramref name="tokenLength"/> long, as the tokenizer produces.</summary>
    internal static Tensor[] EncodeUmT5PromptBatchKeepingPadding(IBackend backend, T5TextEncoder umt5, int textDim, int tokenLength,
        params int[][] tokenSets) =>
        EncodeUmT5PromptBatch(backend, umt5, textDim, tokenLength, zeroPaddedRows: false, tokenSets);

    /// <summary>The shared batched umT5 encode. Throws if a token set is not <paramref name="tokenLength"/> long: the slice that
    /// follows is an unchecked copy, so a shorter or longer set would read the wrong rows. With <paramref name="preload"/>,
    /// upload and release run on the same text backend even when a partial upload fails.</summary>
    internal static Tensor[] EncodeUmT5PromptBatch(IBackend backend, T5TextEncoder umt5, int textDim, int tokenLength, bool zeroPaddedRows,
        int[][] tokenSets, bool preload = false)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(umt5);
        ArgumentNullException.ThrowIfNull(tokenSets);
        for (int i = 0; i < tokenSets.Length; i++)
        {
            ArgumentNullException.ThrowIfNull(tokenSets[i]);
            if (tokenSets[i].Length != tokenLength)
                throw new ArgumentException($"Token set {i} has {tokenSets[i].Length} tokens; the batch slices {tokenLength} per context.", nameof(tokenSets));
        }
        int[][] masks = new int[tokenSets.Length][];
        for (int i = 0; i < tokenSets.Length; i++)
        {
            masks[i] = T5Tokenizer.CreateAttentionMask(tokenSets[i]);
        }
        Tensor[] embeds = new Tensor[tokenSets.Length];
        Tensor? batch = null;
        ExceptionDispatchInfo? failure = null;
        try
        {
            if (preload) backend.PreloadWeights(umt5.EnumerateWeights());
            batch = umt5.Encode(backend, tokenSets, masks);
            for (int i = 0; i < tokenSets.Length; i++)
            {
                embeds[i] = CfgHelper.SliceBatchElement(batch, i, tokenLength, textDim);
            }
            if (zeroPaddedRows)
            {
                for (int i = 0; i < tokenSets.Length; i++)
                {
                    // Wan cross-attends every context row with no text mask; its reference zero-pads.
                    EncoderPaddingRows.Zero(embeds[i], masks[i]);
                }
            }
        }
        catch (Exception error)
        {
            failure = ExceptionDispatchInfo.Capture(error);
        }
        // This may be a secondary GPU. The engine's primary-device cleanup cannot release these weights.
        // Attempt every release and preserve the first failure, including a synchronization or free error.
        if (batch is not null) Cleanup(batch.Dispose);
        Cleanup(backend.Sync);
        Cleanup(() => backend.FreeWeights(umt5.EnumerateWeights()));
        if (failure is { } original)
        {
            foreach (Tensor? embed in embeds)
                if (embed is not null) Cleanup(embed.Dispose);
            original.Throw();
        }
        return embeds;

        void Cleanup(Action release)
        {
            try { release(); }
            catch (Exception error) { failure ??= ExceptionDispatchInfo.Capture(error); }
        }
    }

    /// <summary>Two-context form of <see cref="EncodeWanPromptBatch"/> — the plain positive/negative CFG pair.</summary>
    internal static (Tensor Prompt, Tensor Negative) EncodeWanPrompts(IBackend backend, T5TextEncoder umt5, int textDim, int[] promptTokens, int[] negTokens)
    {
        Tensor[] embeds = EncodeWanPromptBatch(backend, umt5, textDim, promptTokens, negTokens);
        return (embeds[0], embeds[1]);
    }

    /// <summary>Three-context form of <see cref="EncodeWanPromptBatch"/> — Wan-Animate-2 also carries the driving stream's own prompt.</summary>
    internal static (Tensor Prompt, Tensor Negative, Tensor Driving) EncodeWanPrompts(
        IBackend backend, T5TextEncoder umt5, int textDim, int[] promptTokens, int[] negTokens, int[] drivingTokens)
    {
        Tensor[] embeds = EncodeWanPromptBatch(backend, umt5, textDim, promptTokens, negTokens, drivingTokens);
        return (embeds[0], embeds[1], embeds[2]);
    }

    /// <summary>Tokenizes a Wan-family prompt pair and applies SwarmUI's <see cref="PromptWeightingMode.ComfyBlend"/>
    /// to whichever of them carries an emphasis, returning the conditioning the denoise loop consumes.</summary>
    /// <remarks><para>The blend needs the SAME encoder run on the empty prompt, identical in shape. That is free
    /// here because umT5 pads to a fixed window, so the empty encode matches any prompt's — a family whose
    /// conditioning length tracked the prompt could not reuse one baseline like this.</para>
    /// <para>An unweighted prompt stays on the original single-batch encode, so its output is unchanged. It still
    /// goes through the spans rather than the raw string, because the grammar has to come off the text whether or
    /// not it does anything: <c>(red:1.0)</c> weighs 1, but its parens are not part of the prompt.</para></remarks>
    internal static (Tensor Prompt, Tensor Negative) EncodeWeightedWanPrompts(
        IBackend backend, T5TextEncoder umt5, T5Tokenizer tokenizer, int textDim, string prompt, string negative)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        (int[] promptTokens, float[]? promptWeights) = TokenizeWeightedWan(tokenizer, CleanAndParse(prompt));
        (int[] negTokens, float[]? negativeWeights) = TokenizeWeightedWan(tokenizer, CleanAndParse(negative));
        if (promptWeights is null && negativeWeights is null)
        {
            return EncodeWanPrompts(backend, umt5, textDim, promptTokens, negTokens);
        }
        (Tensor promptEmbeds, Tensor negEmbeds, Tensor emptyEmbeds) =
            EncodeWanPrompts(backend, umt5, textDim, promptTokens, negTokens, tokenizer.Encode(""));
        using (emptyEmbeds)
        {
            BlendWan(backend, ref promptEmbeds, emptyEmbeds, promptWeights);
            BlendWan(backend, ref negEmbeds, emptyEmbeds, negativeWeights);
        }
        return (promptEmbeds, negEmbeds);
    }

    /// <summary>Three-stream form for Wan-Animate-2, whose driving clip carries its own prompt. Each stream is
    /// its own leaf and is weighted independently, which is what SwarmUI's <c>encode_leaves</c> does.</summary>
    internal static (Tensor Prompt, Tensor Negative, Tensor Driving) EncodeWeightedWanPrompts(
        IBackend backend, T5TextEncoder umt5, T5Tokenizer tokenizer, int textDim,
        string prompt, string negative, string driving)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        (int[] promptTokens, float[]? promptWeights) = TokenizeWeightedWan(tokenizer, CleanAndParse(prompt));
        (int[] negTokens, float[]? negativeWeights) = TokenizeWeightedWan(tokenizer, CleanAndParse(negative));
        (int[] drivingTokens, float[]? drivingWeights) = TokenizeWeightedWan(tokenizer, CleanAndParse(driving));
        if (promptWeights is null && negativeWeights is null && drivingWeights is null)
        {
            return EncodeWanPrompts(backend, umt5, textDim, promptTokens, negTokens, drivingTokens);
        }
        // The empty baseline rides the SAME batch rather than a second pass, because it has to share the padding
        // and the layer selection exactly.
        Tensor[] embeds = EncodeWanPromptBatch(
            backend, umt5, textDim, promptTokens, negTokens, drivingTokens, tokenizer.Encode(""));
        Tensor promptEmbeds = embeds[0], negEmbeds = embeds[1], drivingEmbeds = embeds[2];
        using (embeds[3])
        {
            BlendWan(backend, ref promptEmbeds, embeds[3], promptWeights);
            BlendWan(backend, ref negEmbeds, embeds[3], negativeWeights);
            BlendWan(backend, ref drivingEmbeds, embeds[3], drivingWeights);
        }
        return (promptEmbeds, negEmbeds, drivingEmbeds);
    }

    /// <summary>Upstream's <c>prompt_clean</c> (ftfy, HTML unescape, whitespace collapse) on the whole prompt, then the
    /// emphasis grammar taken only from the characters the user typed: a bracket the cleaning makes (full-width
    /// <c>（</c>, <c>&amp;#40;</c>) stays text, as it does upstream.</summary>
    internal static IReadOnlyList<WeightedSpan> CleanAndParse(string prompt) =>
        PromptWeightingAfterCleaning.Parse(prompt, PythonTextClean.PromptClean);

    /// <summary>The family's token/weight pairing, shared with every other T5-conditioned recipe.</summary>
    internal static (int[] Tokens, float[]? Weights) TokenizeWeightedWan(
        T5Tokenizer tokenizer, IReadOnlyList<WeightedSpan> spans) =>
        Features.T5WeightedConditioning.TokenizeSpans(tokenizer, spans);

    /// <summary>Replaces <paramref name="embeds"/> with its blend toward the empty encode, when there is one.</summary>
    internal static void BlendWan(IBackend backend, ref Tensor embeds, Tensor empty, float[]? weights) =>
        Features.T5WeightedConditioning.Blend(backend, ref embeds, empty, weights);

    /// <summary>Loads the Wan family's umT5-XXL text encoder with its fp8 scale companions folded in, plus the matching 512-token tokenizer; the loader is registered in <paramref name="loaders"/> because it owns the weights' mmap.</summary>
    internal static (T5TextEncoder Encoder, T5Tokenizer Tokenizer) LoadUmt5(string umt5Path, List<IDisposable> loaders)
    {
        ArgumentNullException.ThrowIfNull(loaders);
        SafeTensorsLoader umt5Loader = new SafeTensorsLoader();
        loaders.Add(umt5Loader);
        umt5Loader.Load(umt5Path);
        Dictionary<string, Tensor> umt5Weights = CheckpointConvertUtils.ApplyFp8ScaledDequant(umt5Loader.GetAllTensors());
        T5TextEncoder umt5 = new T5TextEncoder(T5TextEncoderConfig.Umt5Xxl);
        // Register before widening the embedding and norms so a partial load also releases its private storage.
        loaders.Add(umt5);
        umt5.LoadWeights(umt5Weights);
        // Wan, FastFrames and LongCat tokenize with the Hugging Face tokenizer.json of umT5 (no byte fallback).
        return (umt5, T5Tokenizer.CreateUmt5(WanVideoRecipe.TokenLength, SentencePieceIdOptions.HuggingFaceFast));
    }

    /// <summary>Loads the Wan VAE at F32 (the precision this family's decode is validated at) and builds the matching decoder/encoder pair — the z=16 Wan2.1 modules when <paramref name="isWan21"/>, else the z=48 Wan2.2 ones. Both halves share one weight dict, so the encoder costs no extra load.</summary>
    /// <param name="decodeDtype">Compute dtype of the Wan 2.2 decoder; the Wan 2.1 decoder runs F32 unless
    /// <paramref name="wan21DecodeDtype"/> says otherwise, and both encoders run F32.</param>
    /// <param name="wan21DecodeDtype">Compute dtype of the Wan 2.1 decoder; null is F32, the precision the plain Wan family was validated at.</param>
    internal static (IWanVaeDecoder Decoder, IWanVaeEncoder Encoder) LoadWanVae(string vaePath, bool isWan21, List<IDisposable> loaders,
        DType? decodeDtype = null, DType? wan21DecodeDtype = null)
    {
        ArgumentNullException.ThrowIfNull(loaders);
        (Dictionary<string, Tensor> vaeWeightsRaw, CheckpointSource vaeSource) = LanceCheckpointConverter.LoadVae(vaePath);
        loaders.Add(vaeSource);
        Dictionary<string, Tensor> vaeWeights = TensorCasts.EnsureF32(vaeWeightsRaw, loaders);
        if (isWan21)
        {
            Wan21VaeDecoder wan21Decoder = new Wan21VaeDecoder(computeDtype: wan21DecodeDtype);
            wan21Decoder.LoadWeights(vaeWeights);
            Wan21VaeEncoder wan21Encoder = new Wan21VaeEncoder();
            wan21Encoder.LoadWeights(vaeWeights);
            return (wan21Decoder, wan21Encoder);
        }
        Wan22VaeDecoder wan22Decoder = new Wan22VaeDecoder(computeDtype: decodeDtype);
        wan22Decoder.LoadWeights(vaeWeights);
        Wan22VaeEncoder wan22Encoder = new Wan22VaeEncoder();
        wan22Encoder.LoadWeights(vaeWeights);
        return (wan22Decoder, wan22Encoder);
    }

    /// <summary>Fresh host-materialized F32 copy of a device-produced tensor (call after <c>backend.Sync()</c>) — the cross-generation cache form that survives per-step activation sweeps and re-faults to device on use.</summary>
    internal static unsafe Tensor HostCopy(Tensor x)
    {
        Tensor o = new Tensor(x.Shape, DType.F32);
        long bytes = x.Shape.ElementCount * 4;
        Buffer.MemoryCopy((void*)x.DataPointer, (void*)o.DataPointer, bytes, bytes);
        return o;
    }

    /// <summary>Copies a <c>[1, seq, dim]</c> tensor to <c>[seq, dim]</c> (the Wan pipelines' image-embeds shape).</summary>
    internal static unsafe Tensor DropBatch(Tensor x)
    {
        int seq = (int)x.Shape[1], dim = (int)x.Shape[2];
        Tensor o = new Tensor(new TensorShape(seq, dim), DType.F32);
        long bytes = (long)seq * dim * 4;
        Buffer.MemoryCopy((float*)x.DataPointer, (float*)o.DataPointer, bytes, bytes);
        return o;
    }

    /// <summary>The driving speech as mono 16 kHz: the vocal pre-step's own waveform when the request carries one, else <paramref name="speech"/> decoded.</summary>
    internal static float[] DrivingSpeech16k(VideoRequest request, AudioClip speech) => request.SeparatedSpeech16k ?? DecodeMono16k(speech);

    /// <summary>Decodes an <see cref="AudioClip"/> to mono 16 kHz float samples (the extension's <c>AudioDecoder.DecodeMono16k</c>). Only RIFF/WAVE is decodable in-engine — the ffmpeg transcode the extension used for compressed containers is host-side, so anything else is refused rather than silently mis-read.</summary>
    internal static float[] DecodeMono16k(AudioClip clip)
    {
        ArgumentNullException.ThrowIfNull(clip);
        try
        {
            using MemoryStream stream = new MemoryStream(clip.Data, writable: false);
            WavFile.DecodedAudio decoded = WavFile.Read(stream);
            float[] mono = decoded.ToMono();
            return decoded.SampleRate == 16_000 ? mono : Resampler.Create(decoded.SampleRate, 16_000).Resample(mono);
        }
        catch (Exception ex)
        {
            Logs.Error($"[VideoRecipe] Failed to decode the driving audio clip (format hint '{clip.Format ?? "none"}'); the Engine decodes RIFF/WAVE PCM only.", ex);
            throw;
        }
    }
}
