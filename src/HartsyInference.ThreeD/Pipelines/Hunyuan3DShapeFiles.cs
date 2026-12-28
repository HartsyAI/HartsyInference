using HartsyInference.ThreeD.Models.Hunyuan3D;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>Checkpoint selection shared by shape admission and loading. Resolution never opens a weight mapping.</summary>
internal sealed record Hunyuan3DShapeFiles(string[] Files, string ConfigPath, string? VaeFile, string? VaeConfigPath)
{
    internal static Hunyuan3DShapeFiles Resolve(string modelPath, string? flashVdmVaeDir = null)
    {
        string[] files = Directory.Exists(modelPath)
            ? Directory.GetFiles(modelPath, "*.safetensors", SearchOption.AllDirectories) : [modelPath];
        if (files.Length == 0)
            throw new FileNotFoundException($"No .safetensors found under '{modelPath}'.");
        // The first shard selects the config. A later shard replaces an earlier tensor with the same key.
        Array.Sort(files, StringComparer.Ordinal);
        string config = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(files[0]))!, "config.yaml");
        if (flashVdmVaeDir is null) return new(files, config, null, null);

        string vaeConfig = Path.Combine(flashVdmVaeDir, "config.yaml");
        string vaeFile = Path.Combine(flashVdmVaeDir, "model.fp16.safetensors");
        if (!File.Exists(vaeConfig) || !File.Exists(vaeFile))
            throw new FileNotFoundException($"FlashVDM needs the turbo VAE (config.yaml and model.fp16.safetensors) in '{flashVdmVaeDir}'.");
        return new(files, config, vaeFile, vaeConfig);
    }

    internal Hunyuan3DConfig ReadConfig() => File.Exists(ConfigPath)
        ? Hunyuan3DConfigFile.Parse(File.ReadAllText(ConfigPath)) : Hunyuan3DConfig.Hunyuan3D2;

    internal Hunyuan3DConfig ReadVaeConfig(Hunyuan3DConfig config) => VaeConfigPath is null
        ? config : Hunyuan3DConfigFile.ParseVae(File.ReadAllText(VaeConfigPath), config);
}
