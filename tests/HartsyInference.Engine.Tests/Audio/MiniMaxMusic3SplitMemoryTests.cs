using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Backends;
using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class MiniMaxMusic3SplitMemoryTests
{
    [Fact]
    public void AutomaticSplitFindsClosestBoundaryThatFitsBothDevices()
    {
        Assert.Equal(21, MiniMaxMusic3MusicModel.SelectFeasibleCut(36, 25, cut => cut >= 19 && cut <= 21));
        Assert.Equal(27, MiniMaxMusic3MusicModel.SelectFeasibleCut(36, 25, cut => cut >= 27 && cut <= 29));
        Assert.Equal(-1, MiniMaxMusic3MusicModel.SelectFeasibleCut(36, 25, _ => false));
    }

    [Fact]
    public void RefusesUnknownAndInsufficientMemoryBeforeUpload()
    {
        const long gib = 1L << 30;
        Assert.Throws<OutOfVramException>(() => MiniMaxMusic3MusicModel.VerifyDeviceBudget(0, 0, gib, "unknown"));
        Assert.Throws<OutOfVramException>(() => MiniMaxMusic3MusicModel.VerifyDeviceBudget(5 * gib, 12 * gib, 2 * gib, "secondary"));
        MiniMaxMusic3MusicModel.VerifyDeviceBudget(10 * gib, 12 * gib, 2 * gib, "secondary");
    }

    [Fact]
    public void ModelsWithoutLayerShardingRetainSingleDeviceAdmission()
    {
        using InferenceEngine engine = new("cpu", new EngineOptions
        {
            Placement = new PlacementConfig { ShardDevices = ["cpu", "cuda:99"] },
        });
        // A loader that does not split must not even create the second backend; it needs the ordinary
        // single-device footprint and eviction path, not the split model's unestimated job.
        MusicLoadContext music = ((MusicService)engine.Music).BuildLoadContext(
            engine.Backend, new MusicRequest { Prompt = "test" }, supportsLayerSharding: false);
        TtsLoadContext speech = ((SpeechService)engine.Speech).BuildLoadContext(engine.Backend, supportsLayerSharding: false);
        Assert.False(music.IsSharded);
        Assert.False(speech.IsSharded);
        Assert.True(MiniMaxMusic3MusicModel.Descriptor.SupportsLayerSharding);
        Assert.True(YueMusicModel.Descriptor.SupportsLayerSharding);
        Assert.True(CosyVoiceModel.Descriptor.SupportsLayerSharding);
        Assert.False(Yue2MusicModel.Descriptor.SupportsLayerSharding);
    }
}
