using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

/// <summary>The resolved files a decision loader reads. A release directory can also hold unrelated exports.</summary>
internal readonly record struct DecisionCheckpointFile(string? Source, VisionCheckpointStamp? Stamp, string? Contract)
{
    /// <summary>Captures a GGUF or the selected release's metadata and ordered shards without reading model weights.</summary>
    internal static DecisionCheckpointFile[] Capture(string path)
    {
        if (DecisionService.IsGguf(path)) return [Read(path)];

        string config = Path.Combine(path, "config.json");
        DecisionCheckpointFile architecture = Read(config, contract: true);
        List<DecisionCheckpointFile> files = [architecture];
        if (IsNemotron(architecture.Contract))
        {
            files.Add(Read(Path.Combine(path, "decision.json"), contract: true));
            files.Add(Read(Path.Combine(path, "tokenizer.json")));
            files.Add(Read(Path.Combine(path, "model.safetensors")));
        }
        else if (Directory.Exists(path))
        {
            files.Add(Read(Path.Combine(path, "joint_head.safetensors")));
            files.Add(Read(Path.Combine(path, "joint_head_config.json"), contract: true));
            if (ClefDecisionPipeline.IsQwen4Release(path))
            {
                files.Add(Read(Path.Combine(path, "tiktoken.model")));
                files.Add(Read(Path.Combine(path, "tokenizer_config.json"), contract: true));
                string index = Path.Combine(path, "model.safetensors.index.json");
                files.Add(Read(index, contract: true));
                // With no index, Qwen4 builds the map from every safetensors header in the directory.
                IEnumerable<string> shards = File.Exists(index)
                    ? Qwen4ReferenceModel.ReadWeightMap(path).Values.Distinct(StringComparer.Ordinal)
                    : Directory.EnumerateFiles(path, "*.safetensors");
                foreach (string shard in shards.Order(StringComparer.Ordinal))
                    files.Add(Read(Path.Combine(path, shard)));
            }
            else
            {
                files.Add(Read(Path.Combine(path, "tokenizer.json")));
                foreach (string shard in Directory.EnumerateFiles(path, "model-*.safetensors").Order(StringComparer.Ordinal))
                    files.Add(Read(shard));
            }
        }
        return [.. files];
    }

    /// <summary>Uses the loader's declared architecture, even if the folder also contains Clef files.</summary>
    internal static bool IsNemotron(string? config) => config is not null
        && HfCheckpointDirectory.ReadArchitectures(config).Contains(NemotronDecisionConfig.Architecture, StringComparer.Ordinal);

    private static DecisionCheckpointFile Read(string file, bool contract = false)
    {
        // Let the loader report missing files with its usual model-specific error.
        if (!File.Exists(file)) return default;
        VisionCheckpointStamp stamp = VisionCheckpointStamp.Read(file);
        string? contents = contract ? File.ReadAllText(file) : null;
        if (OperatingSystem.IsWindows())
        {
            file = file.ToUpperInvariant();
            stamp = stamp with { Target = stamp.Target.ToUpperInvariant() };
        }
        return new(file, stamp, contents);
    }
}
