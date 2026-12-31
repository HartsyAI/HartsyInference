using System.Text;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Registry;

namespace HartsyInference.Engine.Recipes;

/// <summary>File identities behind the names in an image recipe key, sampled without reading weight data.</summary>
internal readonly record struct ImageRecipeVersion(string Checkpoint, string Dependencies)
{
    /// <summary>Tracks the primary checkpoint, effective LoRAs and explicitly selected side files.</summary>
    internal static ImageRecipeVersion Capture(string path, ImageRequest? request, string? referenceAdapter,
        IArchitectureRecipe? recipe = null)
    {
        string checkpoint = PipelineStamp(path, recipe);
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
            files.Append(CheckpointStamp(Directory.Exists(components.Qwen) ? components.Qwen
                : ModelFileLocator.Find(components.Qwen, "text_encoders", "clip", "LLM")));
            files.Append(ComponentStamp(components.T5Xxl)).Append(ComponentStamp(components.ClipL)).Append(ComponentStamp(components.ClipG))
                .Append(ComponentStamp(components.ClipVision)).Append(ComponentStamp(components.TextEncoderVision))
                .Append(ComponentStamp(components.Llama)).Append(ComponentStamp(components.Gemma)).Append(ComponentStamp(components.Ling));
        }
        return new(checkpoint, files.ToString());
    }

    /// <summary>Refuses to publish a pipeline built while one of its files was replaced.</summary>
    internal void RequireUnchanged(string path, ImageRequest? request, string? referenceAdapter,
        IArchitectureRecipe? recipe = null)
    {
        if (this != Capture(path, request, referenceAdapter, recipe))
            throw new InvalidOperationException("Image checkpoint or side file changed during loading. Retry the request.");
    }

    /// <summary>Only recipes that load from an ancestor should depend on its files. A nested MOSS transformer
    /// still selects its own shards, while F-Lite always loads all containers in its three component folders.</summary>
    private static string PipelineStamp(string path, IArchitectureRecipe? recipe)
    {
        if (recipe is FLiteRecipe && FLiteRecipe.PipelineRoot(path) is string folder)
        {
            StringBuilder files = new("f-lite;");
            foreach (string component in FLiteRecipe.ComponentFolders)
            {
                foreach (string file in CheckpointConvertUtils.DiscoverContainerFiles(Path.Combine(folder, component)))
                    files.Append(FileStamp(file));
            }
            return files.ToString();
        }
        if (recipe is DreamLite2Recipe)
        {
            (string pipeline, string model) = DreamLite2Recipe.ResolvePaths(path);
            return "dreamlite2;" + FileStamp(model) + Stamp(Path.Combine(pipeline, "tokenizer", "tokenizer.json"))
                + Stamp(Path.Combine(pipeline, "text_encoder", "model.safetensors"))
                + Stamp(Path.Combine(pipeline, "text_encoder", "config.json"))
                + Stamp(Path.Combine(pipeline, "vae", "diffusion_pytorch_model.safetensors"));
        }
        if (recipe is MossImageRecipe && MossImageRecipe.PipelineRoot(path) is string root)
        {
            string selected = MossImageRecipe.TransformerPath(path, root);
            StringBuilder files = new("moss-image;");
            foreach (string file in HfCheckpointDirectory.CheckpointFiles(selected))
                files.Append(FileStamp(file));
            AppendMetadata(files, Directory.Exists(selected) ? selected : Path.GetDirectoryName(Path.GetFullPath(selected))!);
            files.Append(Stamp(Path.Combine(root, MossImageRecipe.TokenizerFolder, HfCheckpointDirectory.TokenizerFileName)));
            // Keep checkpoint identity independent of overrides. Different variants can share the loaded base.
            files.Append(CheckpointStamp(Path.Combine(root, MossImageRecipe.TextEncoderFolder)));
            files.Append(CheckpointStamp(Path.Combine(root, MossImageRecipe.VaeFolder)));
            return files.ToString();
        }
        return CheckpointStamp(path);
    }

    private static string Stamp(string? path) => File.Exists(path) ? FileStamp(path) : "-";

    // An explicit vision-tower file stands alone. Selecting a directory loads its shards and its configuration.
    private static string ComponentStamp(string? path) => Directory.Exists(path) ? CheckpointStamp(path) : Stamp(path);

    private static string CheckpointStamp(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return "-";
        bool directory = Directory.Exists(path);
        if (!directory && !File.Exists(path)) return "-";
        if (!directory && !path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)) return FileStamp(path);

        string folder = directory ? Path.GetFullPath(path) : Path.GetDirectoryName(Path.GetFullPath(path))!;
        // A pipeline opened via its transformer (or any shard of it) can also load the adjacent VAE, encoder and tokenizer.
        string? root = Path.GetFileName(Path.TrimEndingDirectorySeparator(folder)) == "transformer"
            ? Directory.GetParent(folder)?.FullName : null;
        if (!directory && root is null)
        {
            IReadOnlyList<string> parts = HfCheckpointDirectory.CheckpointFiles(path);
            if (parts.Count == 1) return FileStamp(path);
            StringBuilder shards = new();
            foreach (string part in parts) shards.Append(FileStamp(part));
            AppendMetadata(shards, folder);
            return shards.Append(';').ToString();
        }

        folder = root ?? folder;
        string target = FileSystemPathIdentity.Identity(folder);
        StringBuilder files = new($"dir:{target.Length}:{target};");
        AppendMetadata(files, folder);
        files.Append(Stamp(Path.Combine(folder, "tokenizer", HfCheckpointDirectory.TokenizerFileName)));
        ModelLayout layout;
        try
        {
            layout = ModelLayoutResolver.Resolve(folder);
        }
        catch (InvalidOperationException)
        {
            // Some recipes accept a custom directory without a safetensors layout. Leave validation to the loader.
            return files.ToString();
        }
        foreach (string file in layout.SafeTensorsFiles.Order(StringComparer.Ordinal))
            files.Append(FileStamp(file));
        foreach (string? component in layout.SafeTensorsFiles.Select(Path.GetDirectoryName).Distinct(FileSystemPathIdentity.Comparer))
        {
            if (component is not null && !FileSystemPathIdentity.Comparer.Equals(folder, component))
                AppendMetadata(files, component);
        }
        return files.Append(';').ToString();
    }

    private static void AppendMetadata(StringBuilder files, string folder)
    {
        files.Append(Stamp(Path.Combine(folder, HfCheckpointDirectory.ConfigFileName)));
        files.Append(Stamp(Path.Combine(folder, HfCheckpointDirectory.TokenizerFileName)));
        foreach (string index in Directory.EnumerateFiles(folder, "*.safetensors.index.json").Order(StringComparer.Ordinal))
            files.Append(FileStamp(index));
    }

    private static string FileStamp(string path)
    {
        VisionCheckpointStamp stamp = VisionCheckpointStamp.Read(path);
        string target = OperatingSystem.IsWindows() ? stamp.Target.ToUpperInvariant() : stamp.Target;
        return FormattableString.Invariant($"{target.Length}:{target}:{stamp.Length}:{stamp.Written.Ticks};");
    }
}
