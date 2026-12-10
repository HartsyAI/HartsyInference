using HartsyInference.Audio.Cache;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The catalog's claims about the two Stable Audio Open models. Open 1.0's checkpoint holds no text encoder, so a download without T5-base looks complete and cannot load.</summary>
public sealed class StableAudioCatalogTests
{
    private const string Id = "stable-audio-open-1.0";
    private static readonly ModelSpec Spec = new() { Requested = Id, Modality = Modality.Music };

    /// <summary>A status moves together with its row in MODEL_STATUS_AUDIO.md. Both models match the official code; only Open 1.0 has
    /// passed the listening check music needs.</summary>
    [Theory]
    [InlineData(Id, ModelStatus.Verified)]
    [InlineData("stableaudio", ModelStatus.ValidationPending)]
    public void TheStatusMatchesTheEvidence(string id, ModelStatus status) =>
        Assert.Equal(status, ModelCatalog.All.Single(e => e.Id == id).Status);

    [Fact]
    public async Task ThePrefetchNamesT5BaseAndTheCheckpointLast()
    {
        IReadOnlyList<AudioModelFile> files = await MusicCatalog.Resolve(Id).ResolveFiles!(AudioModelSelector.Parse(Spec), CancellationToken.None);

        // The last file marks the model as installed, so the checkpoint comes after the text encoder.
        Assert.Equal([("google-t5/t5-base", "model.safetensors"), (StableAudioMusicModel.Open1Repo, StableAudioMusicModel.Open1File)],
            files.Select(static f => (f.Repo ?? StableAudioMusicModel.Open1Repo, f.Name)));
        Assert.All(files, static f => Assert.True(f.Required));
    }

    [Fact]
    public async Task TheCatalogDownloadsTheSameFilesPinnedIntoTheMusicCache()
    {
        IReadOnlyList<AudioModelFile> files = await MusicCatalog.Resolve(Id).ResolveFiles!(AudioModelSelector.Parse(Spec), CancellationToken.None);
        CatalogEntry entry = ModelCatalog.All.Single(static e => e.Id == Id);

        Assert.Equal(files.Select(static f => (f.Repo ?? StableAudioMusicModel.Open1Repo) + "/" + f.Name).Order(StringComparer.Ordinal),
            entry.Assets.Select(static a => a.Repo + "/" + a.RepoPath).Order(StringComparer.Ordinal));
        Assert.All(entry.Assets, static a => Assert.Equal(("music", 64), (a.AudioCategory, a.Sha256!.Length)));
    }
}
