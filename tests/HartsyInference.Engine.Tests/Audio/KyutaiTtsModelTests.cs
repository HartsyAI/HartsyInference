using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Kyutai;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class KyutaiTtsModelTests
{
    [Fact]
    public void SlowSpeechHasRoomForTheFinalWordAndDelayedAudio()
    {
        KyutaiTextScheduler.Entry word = new([10], "word", 1);
        KyutaiTextScheduler.Entry[] entries = [.. Enumerable.Repeat(word, 9), new([.. Enumerable.Repeat(11, 12)], "long", 12)];
        KyutaiTextScheduler scheduler = new(secondStreamAhead: 2, maxPadding: 8, initialPadding: 2);
        KyutaiTextScheduler.State state = scheduler.NewState(entries);
        int budget = KyutaiTtsModel.FrameBudget(entries);
        for (int step = 0; step < budget && state.EndStep is null; step++)
        {
            scheduler.Process(step, state, KyutaiTextScheduler.Pad, out _);
        }
        Assert.NotNull(state.EndStep);
        Assert.Equal(state.EndStep.Value + 1 + 16 + 4, budget);
        Assert.Equal(499, KyutaiTtsModel.FrameBudget(Enumerable.Repeat(word, 100)));
    }

    [Fact]
    public async Task KyutaiTtsPrefetchIncludesTheDefaultVoiceBeforeTheBackbone()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        TtsModelDescriptor model = KyutaiTtsModel.Descriptor;
        IReadOnlyList<AudioModelFile> files = await model.ResolveFiles!(model.ResolveRepo(""), default);
        Assert.Collection(files,
            tokenizer => Assert.Equal("tokenizer_spm_8k_en_fr_audio.model", tokenizer.Name),
            codec => Assert.Equal("tokenizer-e351c8d8-checkpoint125.safetensors", codec.Name),
            voice =>
            {
                Assert.Equal("kyutai/tts-voices", voice.Repo);
                Assert.Equal("voice-donations/0a67_enhanced.wav.1e68beda@240.safetensors", voice.Name);
            },
            checkpoint => Assert.Equal("dsm_tts_1e68beda@240.safetensors", checkpoint.Name));
        Assert.All(files, file => Assert.True(file.Required));
    }

    [Fact]
    public async Task CatalogAndPrefetchAgreeOnEveryRequiredAsset()
    {
        TtsModelDescriptor model = KyutaiTtsModel.Descriptor;
        string repo = model.ResolveRepo("");
        IReadOnlyList<AudioModelFile> files = await model.ResolveFiles!(repo, default);
        CatalogEntry entry = ModelCatalog.Find("kyutaitts")!;
        Assert.Equal(files.Count, entry.Assets.Count);
        foreach (AudioModelFile file in files)
        {
            Assert.Single(entry.Assets, asset => asset.Repo == (file.Repo ?? repo) && asset.RepoPath == file.Name);
        }
    }
}
