using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Configuration;
using Xunit;

namespace HartsyInference.Audio.Tests.VibeVoice;

public sealed class VibeVoicePackageTests
{
    [Fact]
    public async Task PrefersTheLocalCheckpointEvenWithAnIncompleteShardSet()
    {
        string repo = $"hartsy-tests/vibevoice-{Guid.NewGuid():N}";
        string folder = AudioModelCache.GetRepoDirectory(repo, "tts");
        string shard = Path.Combine(folder, "model-00001-of-00003.safetensors");
        string single = Path.Combine(folder, "model.safetensors");
        string config = Path.Combine(folder, "config.json");
        try
        {
            using IDisposable offline = DownloadPermission.LocalOnly();
            File.WriteAllText(shard, "existing shard");
            File.WriteAllText(config, "{}");
            Assert.Equal(["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
                "model-00003-of-00003.safetensors", "model.safetensors.index.json", "config.json"],
                VibeVoicePipeline.FilesFor(repo).Select(file => file.Name));

            File.WriteAllText(single, "packaged checkpoint");
            IReadOnlyList<AudioModelFile> files = VibeVoicePipeline.FilesFor(repo);
            Assert.Equal(["model.safetensors", "config.json"], files.Select(file => file.Name));
            IReadOnlyDictionary<string, string> paths = await AudioModelCache.FetchAllAsync(repo, files, "tts");
            Assert.Equal(single, paths["model.safetensors"]);
            Assert.Equal(config, paths["config.json"]);
            Assert.Equal(2, paths.Count);
        }
        finally
        {
            File.Delete(single);
            File.Delete(config);
            File.Delete(shard);
            Directory.Delete(folder);
        }
    }
}
