using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Audio.Music;

public sealed class GroovaMusicModelTests
{
    [Fact]
    public void LocalSelectorAppliesProducerDefaultsAndChecksDuration()
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "groovamusic", Modality = Modality.Music, LocalPath = "groova/model.safetensors" };
        MusicRequest request = new() { Genre = "slow ambient", Prompt = "" };
        engine.Music.Validate(spec, request);
        MusicRequest filled = MusicRecipeRegistry.Resolve("groovamusic")!.Defaults.Apply(request);
        Assert.Equal(40, filled.InferSteps);
        Assert.Equal(1.5, filled.CfgScale);
        Assert.Equal(30, filled.Duration);
        Assert.ThrowsAny<ArgumentException>(() => engine.Music.Validate(spec, request with { Duration = 401 }));
        Assert.ThrowsAny<ArgumentException>(() => engine.Music.Validate(spec, request with { InferSteps = 0 }));
        Assert.ThrowsAny<ArgumentException>(() => engine.Music.Validate(spec, request with { CfgScale = double.NaN }));
    }

    [Fact]
    public void FormatKeepsStyleAndLyricsInSeparateSpans()
    {
        using JsonDocument config = JsonDocument.Parse("""
            {"style_start_token":10,"style_end_token":11,"lyrics_start_token":12,"lyrics_end_token":13,"audio_start_token":14}
            """);
        int[] Encode(string input) => input switch { "style" => [1, 2], "words" => [3], "wrapped" => [12, 3, 13], "[Instrumental]" => [4], _ => [] };
        Assert.Equal([10, 1, 2, 11, 12, 3, 13, 14], GroovaMusicModel.Prefix(config.RootElement, "style", "words", Encode));
        Assert.Equal([10, 11, 12, 3, 13, 14], GroovaMusicModel.Prefix(config.RootElement, null, "wrapped", Encode));
        Assert.Equal([10, 11, 12, 4, 13, 14], GroovaMusicModel.Prefix(config.RootElement, null, "", Encode));
    }

    [Fact]
    public async Task MissingCheckpointFailsLocallyAndCancellationWinsBeforeFileAccess()
    {
        using CpuBackend cpu = new();
        MusicLoadContext context = new() { Backend = cpu };
        MusicModelDescriptor descriptor = MusicCatalog.Resolve("groovamusic");
        Assert.False(descriptor.ManagesOwnWeights);
        string root = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        string file = Path.Combine(root, "groova", "model.safetensors");
        AudioModelSelector selector = new("groovamusic", "groovamusic", root);
        Assert.Equal(descriptor.CacheKey(selector), descriptor.CacheKey(selector with { LocalPath = file }));
        FileNotFoundException error = await Assert.ThrowsAsync<FileNotFoundException>(
            () => descriptor.LoadAsync(context, selector, CancellationToken.None));
        Assert.Equal(file, error.FileName);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => descriptor.LoadAsync(context, selector, new CancellationToken(true)));
    }
}
