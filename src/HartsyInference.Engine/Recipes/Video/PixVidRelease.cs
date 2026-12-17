using System.Text.Json;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The fields of a PixVid release's <c>config.json</c> a text-to-video run needs. The tensors do not say them: the world model has the
/// text-to-video model's tensor names, and the schedule shift is nowhere else.</summary>
/// <param name="Pool">The side of the pixel squares whose mean the noise calibration is for: 2 on the 960p model. Upstream pools nothing;
/// the value only multiplies the calibration scale.</param>
internal sealed record PixVidRelease(string Name, double Shift, float SigmaFloor, int Width, int Height, int Frames, int Pool = 1)
{
    /// <summary>The file beside the weights.</summary>
    internal const string FileName = "config.json";

    private const string TextToVideoType = "pixvid-t2v";

    /// <summary>Reads the config beside <paramref name="checkpointPath"/>.</summary>
    /// <exception cref="FileNotFoundException">There is no config beside the weights.</exception>
    /// <exception cref="NotSupportedException">The release is not a text-to-video model this engine runs.</exception>
    internal static PixVidRelease ReadBeside(string checkpointPath)
    {
        string folder = (Directory.Exists(checkpointPath) ? checkpointPath : Path.GetDirectoryName(Path.GetFullPath(checkpointPath)))
            ?? throw new ArgumentException($"The checkpoint path '{checkpointPath}' has no folder.", nameof(checkpointPath));
        string path = Path.Combine(folder, FileName);
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"PixVid needs the release's '{FileName}' beside the weights: it names the model and its schedule. "
                + "Download it from the same folder of Roblox/PixVid.", path);
        }
        try
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
            return Parse(document.RootElement);
        }
        catch (Exception malformed) when (malformed is JsonException or KeyNotFoundException or InvalidOperationException or FormatException)
        {
            throw new InvalidDataException($"'{path}' is not a PixVid release config: {malformed.Message}", malformed);
        }
    }

    private static PixVidRelease Parse(JsonElement root)
    {
        string type = root.GetProperty("model_type").GetString() ?? "";
        string name = root.GetProperty("model_name").GetString() ?? type;
        if (type != TextToVideoType)
        {
            throw new NotSupportedException(type == "pixvid-world-model"
                ? $"'{name}' is PixVid's camera-controlled world model. This recipe runs the text-to-video models only."
                : $"'{name}' has the model type '{type}'; this recipe runs '{TextToVideoType}' only.");
        }
        JsonElement config = root.GetProperty("config");
        int pool = config.GetProperty("pool").GetInt32();
        if (pool < 1)
        {
            throw new FormatException($"'pool' is {pool}, and it must be at least 1.");
        }
        return new PixVidRelease(name, config.GetProperty("shift").GetDouble(), config.GetProperty("sigma_min").GetSingle(),
            config.GetProperty("width").GetInt32(), config.GetProperty("height").GetInt32(), config.GetProperty("num_frames").GetInt32(), pool);
    }
}
