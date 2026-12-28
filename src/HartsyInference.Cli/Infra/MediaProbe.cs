using HartsyInference.Engine;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Cli.Infra;

/// <summary>Reads media dimensions via <c>ffprobe</c> (video or still image) — used by <c>hartsy restore --scale</c> to compute the target area before dispatch.</summary>
public static class MediaProbe
{
    /// <summary>Returns (width, height) of the first video/image stream.</summary>
    public static (int Width, int Height) Dimensions(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Input not found: {path}");
        FfmpegRuntime.Tools tools = FfmpegRuntime.ResolveAsync(FfmpegRuntime.Operation.Probe).GetAwaiter().GetResult();
        return new FfmpegProcessDecoder(ffprobePath: tools.Ffprobe!.Path).DimensionsAsync(path).GetAwaiter().GetResult();
    }
}
