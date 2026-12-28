using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Engine.Requests;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine.Planning;

/// <summary>Validated dimensions and frame mapping for the original WearAct 480p checkpoint.</summary>
internal sealed record WearActPlan(int Width, int Height, int Frames, double Fps, int Blocks, int PaddedFrames)
{
    internal const string CheckpointSha256 = "a6b70792b44a83b48ee7de91f9b7d9a691422ee9937ef38ac93e391b2a2224a0";

    // The Wan encoder currently materializes the padded source clip in one pass.
    private const long MaxFramePixels = 8_388_608;
    private const long MaxOutputPixels = 480L * 864;

    internal static WearActPlan Resolve(VideoRequest request, FfmpegProcessDecoder.StreamInfo source)
    {
        if (request.ReferenceImages is not { Count: >= 1 and <= 8 } images)
            throw new ArgumentException("WearAct needs one to eight garment images.", nameof(request));
        foreach (ImageData image in images)
        {
            if (image is null || image.Width <= 0 || image.Height <= 0 || image.Alpha is not null ||
                (long)image.Width * image.Height > int.MaxValue / 3 ||
                image.Rgb?.Length != (long)image.Width * image.Height * 3)
                throw new ArgumentException("WearAct garment images must be RGB24 without masks.", nameof(request));
        }

        if (source.Width <= 0 || source.Height <= 0 || !double.IsFinite(source.Fps) || source.Fps <= 0)
            throw new InvalidDataException("WearAct needs a readable driving clip with valid dimensions and frame rate.");
        if (request != new VideoRequest
            {
                ReferenceImages = request.ReferenceImages, DrivingVideo = request.DrivingVideo,
                Prompt = request.Prompt, Width = request.Width, Height = request.Height,
                Frames = request.Frames, Seed = request.Seed, Extra = request.Extra,
            } || request.Extra is not { Count: 0 })
            throw new ArgumentException("WearAct supports the prompt, garments, driving clip, size, frames and seed.", nameof(request));
        if (string.IsNullOrWhiteSpace(request.Prompt))
            throw new ArgumentException("Describe the garment edit in the prompt.", nameof(request));

        int frames = request.Frames ?? source.FrameCount;
        if (frames < 1 || frames > source.FrameCount)
            throw new ArgumentException("Choose a frame count within the driving clip.", nameof(request));
        int width = request.Width ?? source.Width / 32 * 32;
        int height = request.Height ?? source.Height / 32 * 32;
        long area = (long)width * height;
        if (width < 32 || height < 32 || (width | height) % 32 != 0 || area > MaxOutputPixels)
            throw new ArgumentException("Choose a WearAct 480p output size on a 32-pixel grid.", nameof(request));

        WearActBlock first = new(frames, images.Count, 0);
        WearActBlock last = new(frames, images.Count, first.BlockCount - 1);
        long paddedFrames = (long)last.FrameStart + last.InputFrames;
        if (paddedFrames > MaxFramePixels / area)
            throw new ArgumentException("The WearAct source exceeds the whole-clip VAE limit. Reduce frames or resolution.", nameof(request));
        return new WearActPlan(width, height, frames, source.Fps, first.BlockCount, (int)paddedFrames);
    }
}
