using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Video;
using HartsyInference.Video.Encoding;
using VideoFrame = HartsyInference.Engine.Requests.VideoFrame;

namespace HartsyInference.Engine.Services;

/// <summary>Offline Loxi-Edit reference replacement. Reserve the caller-owned backend for the whole call.
/// Supply a local snapshot, including replace.npz, and an engine-owned scratch directory for the temporary source.</summary>
public sealed class LoxiEditService
{
    private readonly IBackend _backend;
    private readonly string _directory;
    private readonly string _scratch;
    private readonly FfmpegProcessDecoder? _decoder;
    private int _busy;

    /// <summary>Configure a pinned local snapshot and the FFmpeg tools used for probing and streaming RGB input.</summary>
    public LoxiEditService(IBackend backend, string directory, string scratch, FfmpegProcessDecoder? decoder = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentException.ThrowIfNullOrWhiteSpace(scratch);
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _directory = Path.GetFullPath(directory);
        _scratch = Path.GetFullPath(scratch);
        _decoder = decoder;
    }

    /// <summary>Stream silent RGB frames to a synchronous consumer in order. Supply one RGB image and a constant-rate
    /// YUV420p driving clip. Outputs are provisional until success. Discard them on cancellation or failure.</summary>
    public async Task<LoxiEditResult> EditAsync(VideoRequest request, Action<VideoFrame> write, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(write);
        cancel.ThrowIfCancellationRequested();
        if (request.DrivingVideo?.Data is not { Length: > 0 } data || request.ReferenceImages is not [ImageData image])
            throw new ArgumentException("Supply one reference and a driving clip.", nameof(request));
        if (Interlocked.Exchange(ref _busy, 1) != 0)
            throw new InvalidOperationException("A Loxi edit is already in progress.");
        try
        {
            string source = Path.Combine(_scratch, $"loxi-{Guid.NewGuid():N}.mp4");
            Directory.CreateDirectory(_scratch);
            try
            {
                await File.WriteAllBytesAsync(source, data, cancel).ConfigureAwait(false);
                FfmpegProcessDecoder decoder = _decoder ?? await FfmpegRuntime.DecoderAsync(cancel).ConfigureAwait(false);
                await decoder.ProbeEditSourceAsync(source, cancel).ConfigureAwait(false);
                FfmpegProcessDecoder.StreamInfo info = await decoder.ProbeStreamAsync(source, cancel).ConfigureAwait(false);
                using LoxiEditFiles files = new(_directory);
                LoxiEditHashes hashes = await files.InspectAsync(cancel).ConfigureAwait(false);
                (LoxiEditPlan? plan, VideoPlanIssue? error) = LoxiEditPlan.Resolve(request, info, hashes);
                if (plan is null) throw new InvalidDataException($"{error!.Code}: {error.Message}");
                int seed = RecipeRequestMapper.MapSeed(request.Seed) ?? RandomNumberGenerator.GetInt32(int.MaxValue);
                await using IAsyncEnumerator<ReadOnlyMemory<byte>> frames = decoder
                    .StreamFramesAsync(source, info.Width, info.Height, cancel).GetAsyncEnumerator(cancel);
                // Keep the synchronous denoiser and consumer on one worker. No producer runs ahead of the current group.
                await Task.Run(() => Render(plan, files, seed, image, info, frames, write, cancel), cancel).ConfigureAwait(false);
                return new LoxiEditResult(plan.Width, plan.Height, plan.Fps, plan.Frames, plan.TrailingFrames, seed);
            }
            finally
            {
                File.Delete(source);
            }
        }
        finally
        {
            Volatile.Write(ref _busy, 0);
        }
    }

    internal static byte[] Fit(ImageData image, int width, int height, bool pad)
    {
        if (image.Width == width && image.Height == height) return image.Rgb;
        double horizontal = (double)width / image.Width;
        double vertical = (double)height / image.Height;
        double scale = pad ? Math.Min(horizontal, vertical) : Math.Max(horizontal, vertical);
        int w = Math.Max(1, checked((int)Math.Round(image.Width * scale)));
        int h = Math.Max(1, checked((int)Math.Round(image.Height * scale)));
        if ((long)w * h > 4096 * 2160)
            throw new NotSupportedException("The intermediate Loxi resize exceeds 4K. Crop the source first.");
        byte[] scaled = FeatureImaging.ResizeRgb24BicubicPil(image, w, h);
        if (!pad)
        {
            ImageData resized = new() { Rgb = scaled, Width = w, Height = h };
            return FeatureImaging.CropRgb24(resized, (w - width) / 2, (h - height) / 2, width, height).Rgb;
        }
        byte[] result = new byte[checked(width * height * 3)];
        Array.Fill(result, byte.MaxValue);
        int left = (width - w) / 2;
        int top = (height - h) / 2;
        for (int row = 0; row < h; row++)
        {
            Buffer.BlockCopy(scaled, row * w * 3, result, ((top + row) * width + left) * 3, w * 3);
        }
        return result;
    }

    private void Render(LoxiEditPlan plan, LoxiEditFiles files, int seed, ImageData image, FfmpegProcessDecoder.StreamInfo info,
        IAsyncEnumerator<ReadOnlyMemory<byte>> frames, Action<VideoFrame> write, CancellationToken cancel)
    {
        int width = plan.Width;
        int height = plan.Height;
        byte[] padded = Fit(image, width, height, pad: true);
        using Tensor reference = VideoRecipeUtils.PackRgbFramesToClip([padded], width, height);
        LoxiEditModels models = new(_backend, files);
        models.Run(plan, reference, seed, Read, Write, cancel);

        Tensor Read(int start, int count)
        {
            byte[][] group = new byte[count][];
            for (int i = 0; i < count; i++)
            {
                cancel.ThrowIfCancellationRequested();
                if (!frames.MoveNextAsync().AsTask().GetAwaiter().GetResult())
                    throw new EndOfStreamException($"Missing driving frame {start + i}.");
                ImageData input = new() { Width = info.Width, Height = info.Height, Rgb = frames.Current.ToArray() };
                group[i] = Fit(input, width, height, pad: false);
            }
            return VideoRecipeUtils.PackRgbFramesToClip(group, width, height);
        }

        void Write(int start, Tensor rgb)
        {
            _backend.Sync();
            for (int i = 0; i < rgb.Shape[2]; i++)
            {
                cancel.ThrowIfCancellationRequested();
                byte[] pixels = VideoRgbFrames.ExtractFrame(rgb, i);
                write(new VideoFrame { Index = start + i, Width = width, Height = height, Rgb = pixels });
            }
        }
    }
}
