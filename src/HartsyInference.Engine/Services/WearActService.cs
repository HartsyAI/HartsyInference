using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine.Services;

/// <summary>Local WearAct garment editing with an owner-supplied original checkpoint and Wan 2.2 side models.</summary>
public sealed class WearActService
{
    private readonly IBackend _backend;
    private readonly string _checkpointPath;
    private readonly string _vaePath;
    private readonly string _umt5Path;
    private readonly string _scratch;
    private readonly FfmpegProcessDecoder? _decoder;
    private int _busy;

    /// <summary>Configure local files and temporary storage. Reserve the caller-owned backend while an edit runs.</summary>
    public WearActService(IBackend backend, string checkpointPath, string vaePath, string umt5Path, string scratch,
        FfmpegProcessDecoder? decoder = null)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _checkpointPath = Path.GetFullPath(checkpointPath);
        _vaePath = Path.GetFullPath(vaePath);
        _umt5Path = Path.GetFullPath(umt5Path);
        _scratch = Path.GetFullPath(scratch);
        _decoder = decoder;
    }

    /// <summary>Emit edited RGB24 frames in order. Discard emitted frames if the call fails or is cancelled.</summary>
    public async Task<WearActResult> EditAsync(VideoRequest request, Action<VideoFrame> write,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(write);
        cancel.ThrowIfCancellationRequested();
        if (request.DrivingVideo?.Data is not { Length: > 0 } data)
            throw new ArgumentException("Supply the driving clip.", nameof(request));

        request = request with { ReferenceImages = request.ReferenceImages?.ToArray() };
        if (Interlocked.Exchange(ref _busy, 1) != 0)
            throw new InvalidOperationException("A WearAct edit is already in progress.");
        try
        {
            Directory.CreateDirectory(_scratch);
            string source = Path.Combine(_scratch, $"wearact-{Guid.NewGuid():N}.mp4");
            try
            {
                await File.WriteAllBytesAsync(source, data, cancel).ConfigureAwait(false);
                FfmpegProcessDecoder decoder = _decoder ?? await FfmpegRuntime.DecoderAsync(cancel).ConfigureAwait(false);
                await decoder.ProbeEditSourceAsync(source, cancel).ConfigureAwait(false);
                FfmpegProcessDecoder.StreamInfo info = await decoder.ProbeStreamAsync(source, cancel).ConfigureAwait(false);
                WearActPlan plan = WearActPlan.Resolve(request, info);
                using FileStream checkpoint = File.OpenRead(_checkpointPath);
                using FileStream vae = File.OpenRead(_vaePath);
                using FileStream umt5 = File.OpenRead(_umt5Path);
                string hash = await VideoCheckpointHashCache.GetSha256Async(checkpoint.Name, cancel).ConfigureAwait(false);
                if (!string.Equals(hash, WearActPlan.CheckpointSha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Supply the original WearAct-480p model.safetensors checkpoint.");

                using Tensor clip = await ReadClipAsync(decoder, source, info, plan, cancel).ConfigureAwait(false);
                int seed = RecipeRequestMapper.MapSeed(request.Seed) ?? RandomNumberGenerator.GetInt32(int.MaxValue);
                WearActModels models = new(_backend, checkpoint.Name, vae.Name, umt5.Name);
                await Task.Run(() => models.Run(plan, request.Prompt, request.ReferenceImages!, clip, seed, write, cancel),
                    cancel).ConfigureAwait(false);
                return new WearActResult(plan.Width, plan.Height, plan.Fps, plan.Frames, seed);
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

    private static async Task<Tensor> ReadClipAsync(FfmpegProcessDecoder decoder, string source,
        FfmpegProcessDecoder.StreamInfo info, WearActPlan plan, CancellationToken cancel)
    {
        byte[][] frames = new byte[plan.PaddedFrames][];
        int written = 0;
        await foreach (ReadOnlyMemory<byte> frame in decoder.StreamFramesAsync(source, info.Width, info.Height, cancel)
            .ConfigureAwait(false))
        {
            ImageData image = new() { Width = info.Width, Height = info.Height, Rgb = frame.ToArray() };
            frames[written++] = WearActImagePreprocessing.FitDriver(image, plan.Width, plan.Height);
            if (written == plan.Frames) break;
        }

        if (written != plan.Frames)
            throw new EndOfStreamException($"WearAct source ended at frame {written} of {plan.Frames}.");
        Array.Fill(frames, frames[written - 1], written, plan.PaddedFrames - written);
        return VideoRecipeUtils.PackRgbFramesToClip(frames, plan.Width, plan.Height);
    }
}
