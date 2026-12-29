using System.Text;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Registry;

namespace HartsyInference.Engine.Recipes;

/// <summary>File identities behind the names in an image recipe key, sampled without reading weight data.</summary>
internal readonly record struct ImageRecipeVersion(string Checkpoint, string Dependencies)
{
    /// <summary>Tracks the primary checkpoint, effective LoRAs and explicitly selected side files.</summary>
    internal static ImageRecipeVersion Capture(string path, ImageRequest? request, string? referenceAdapter)
    {
        string checkpoint = Stamp(path);
        if (request?.Loras is null && request?.Components is null && string.IsNullOrEmpty(referenceAdapter))
            return new(checkpoint, "");

        StringBuilder files = new();
        if (request?.Loras?.Entries is { } entries)
        {
            foreach (LoraEntry entry in entries)
            {
                if (!LoraResolver.IsNoOp(entry)) files.Append(Stamp(LoraResolver.FindFile(entry.Model)));
            }
        }
        if (!string.IsNullOrWhiteSpace(referenceAdapter))
            files.Append(Stamp(ModelFileLocator.Find(referenceAdapter, "Lora")));
        if (request?.Components is { } components)
        {
            files.Append(Stamp(ModelFileLocator.Find(components.Vae, "VAE", "vae")));
            files.Append(Stamp(Directory.Exists(components.Qwen) ? components.Qwen
                : ModelFileLocator.Find(components.Qwen, "text_encoders", "clip", "LLM")));
            files.Append(Stamp(components.T5Xxl)).Append(Stamp(components.ClipL)).Append(Stamp(components.ClipG))
                .Append(Stamp(components.ClipVision)).Append(Stamp(components.TextEncoderVision))
                .Append(Stamp(components.Llama)).Append(Stamp(components.Gemma)).Append(Stamp(components.Ling));
        }
        return new(checkpoint, files.ToString());
    }

    /// <summary>Refuses to publish a pipeline built while one of its files was replaced.</summary>
    internal void RequireUnchanged(string path, ImageRequest? request, string? referenceAdapter)
    {
        if (this != Capture(path, request, referenceAdapter))
            throw new InvalidOperationException("Image checkpoint or side file changed during loading. Retry the request.");
    }

    private static string Stamp(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return "-";
        if (File.Exists(path)) return FileStamp(path);
        if (!Directory.Exists(path)) return "-";

        string target = FileSystemPathIdentity.Identity(path);
        StringBuilder directory = new($"dir:{target.Length}:{target};");
        ModelLayout layout;
        try
        {
            layout = ModelLayoutResolver.Resolve(path);
        }
        catch (InvalidOperationException)
        {
            // Some recipes accept a custom directory without a safetensors layout. Leave validation to the loader.
            return directory.ToString();
        }
        foreach (string file in layout.SafeTensorsFiles.Order(StringComparer.Ordinal))
            directory.Append(FileStamp(file));
        return directory.Append(';').ToString();
    }

    private static string FileStamp(string path)
    {
        VisionCheckpointStamp stamp = VisionCheckpointStamp.Read(path);
        string target = OperatingSystem.IsWindows() ? stamp.Target.ToUpperInvariant() : stamp.Target;
        return FormattableString.Invariant($"{target.Length}:{target}:{stamp.Length}:{stamp.Written.Ticks};");
    }
}
