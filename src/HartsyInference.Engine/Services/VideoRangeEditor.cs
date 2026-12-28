using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine.Services;

/// <summary>Edits only a selection. The planned request sees the extracted source and all later references in their original order.</summary>
internal static class VideoRangeEditor
{
    internal static void Validate(VideoRequest request, VideoEditRange range)
    {
        if (!double.IsFinite(range.StartSeconds) || !double.IsFinite(range.EndSeconds)
            || range.StartSeconds < 0 || range.StartSeconds >= range.EndSeconds)
            throw new ArgumentException("Select a finite range with a nonnegative start before its end.", nameof(range));
        if (request.ReferenceVideos is not { Count: > 0 } || request.ReferenceVideos[0].Video.Data.Length == 0)
            throw new ArgumentException("Attach the video to edit first.", nameof(request));
        if (request.InitImage is not null || request.DrivingVideo is not null || request.VideoBoomerang
            || request.TrimVideoStartFrames != 0 || request.TrimVideoEndFrames != 0 || request.VideoAudioInput is not null)
            throw new ArgumentException("Range edits use prompt references and the original timeline. Remove init, driving, trim, boomerang and audio overrides.", nameof(request));
    }

    internal static async Task<VideoClip> EditAsync(IVideoService service, ModelSpec spec, VideoRequest request,
        VideoEditRange range, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        Validate(request, range);
        if (service is not IVideoPlanningService planner)
            throw new NotSupportedException("Editing requires a video service with planning support.");
        VideoPlan initial = await planner.PlanAsync(spec, request, cancel).ConfigureAwait(false);
        initial.ThrowIfInvalid();
        if (initial.Recipe.FamilyId is not (BerniniRecipe.FamilyId or BerniniRecipe.Small13BId or BerniniRecipe.A14BId)
            && initial.Recipe.VariantId != BerniniRecipe.FamilyId)
            throw new NotSupportedException("Select a Bernini-R checkpoint to edit a video range.");
        int fps = initial.EffectiveSettings.Fps;
        double seconds = range.EndSeconds - range.StartSeconds;
        if (seconds * fps < 1 || seconds * fps > initial.EffectiveSettings.Frames)
            throw new ArgumentException("The selection must fit within the configured frame count and cover at least one frame.", nameof(range));

        return await RenderAsync(request, range, fps, async selection =>
        {
            VideoPlan plan = await planner.PlanAsync(spec, selection, cancel).ConfigureAwait(false);
            plan.ThrowIfInvalid();
            if (plan.Recipe != initial.Recipe || plan.EffectiveSettings.Fps != fps)
                throw new InvalidOperationException("The selected model or frame rate changed while preparing the edit.");
            return await service.GenerateAsync(plan, selection, progress, cancel).ConfigureAwait(false);
        }, cancel).ConfigureAwait(false);
    }

    internal static async Task<VideoClip> RenderAsync(VideoRequest request, VideoEditRange range, int fps,
        Func<VideoRequest, Task<VideoGenerationResult>> generate, CancellationToken cancel)
    {
        ReferenceVideo[] videos = request.ReferenceVideos!.ToArray();
        DirectoryInfo dir = Directory.CreateTempSubdirectory("hartsy-edit-");
        string source = Path.Combine(dir.FullName, "source.bin");
        string cut = Path.Combine(dir.FullName, "selection.mkv");
        string patch = Path.Combine(dir.FullName, "patch.rgb");
        string output = Path.Combine(dir.FullName, "edited.mp4");
        try
        {
            await File.WriteAllBytesAsync(source, videos[0].Video.Data, cancel).ConfigureAwait(false);
            FfmpegProcessDecoder codec = await FfmpegRuntime.DecoderAsync(cancel).ConfigureAwait(false);
            FfmpegProcessDecoder.EditSource info = await codec.ProbeEditSourceAsync(source, cancel).ConfigureAwait(false);
            if (range.EndSeconds > info.DurationSeconds + 0.000001)
                throw new ArgumentException("The edit ends after the source video.", nameof(range));
            if (range.PreserveAudio)
                await codec.ValidateEditAudioAsync(source, Path.Combine(dir.FullName, "audio-check.mp4"), cancel).ConfigureAwait(false);
            await codec.ExtractEditAsync(source, cut, range.StartSeconds, range.EndSeconds, fps, cancel).ConfigureAwait(false);
            videos[0] = new ReferenceVideo { Video = new VideoClip { Data = await File.ReadAllBytesAsync(cut, cancel).ConfigureAwait(false), Format = "mkv" } };
            cancel.ThrowIfCancellationRequested();
            VideoGenerationResult result = await generate(request with { ReferenceVideos = videos }).ConfigureAwait(false);
            if (result.Frames.Count == 0) throw new InvalidDataException("The model returned no frames.");
            VideoFrame first = result.Frames[0];
            await using (FileStream raw = File.Create(patch))
            {
                foreach (VideoFrame frame in result.Frames)
                {
                    if (frame.Width != first.Width || frame.Height != first.Height || frame.Rgb.Length != checked(first.Width * first.Height * 3))
                        throw new InvalidDataException("Every generated frame must have the same RGB dimensions.");
                    await raw.WriteAsync(frame.Rgb, cancel).ConfigureAwait(false);
                }
            }
            await codec.AssembleEditAsync(source, info, patch, first.Width, first.Height, result.Frames.Count,
                range.StartSeconds, range.EndSeconds, range.PreserveAudio, output, cancel).ConfigureAwait(false);
            if (new FileInfo(output).Length > Array.MaxLength)
                throw new InvalidDataException("The edited MP4 exceeds the in-memory clip limit.");
            return new VideoClip { Data = await File.ReadAllBytesAsync(output, cancel).ConfigureAwait(false), Format = "mp4" };
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }
}
