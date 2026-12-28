using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Tests.SpectroStream;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Audio.LiveMusic;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>Magenta RT 3 through the engine's live music service on the tiny depthformer and codec: the request reaches the session, the
/// stream equals a session built by hand, changes land between frames, and an engine release closes the stream.</summary>
[Trait("Category", "Unit")]
public sealed class MagentaRtLiveMusicTests : IDisposable
{
    private readonly MagentaTinySessionRun _run = new();
    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-live-music-").FullName;

    public void Dispose()
    {
        _run.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    private static ModelSpec Spec(string? path) => new() { Requested = "magenta-rt3", Modality = Modality.LiveMusic, LocalPath = path };

    /// <summary>Loads the tiny model for any folder, as the real family loads the real one.</summary>
    private sealed class TinyFamily(MagentaTinySessionRun run) : ILiveMusicModelFamily
    {
        public int Loads { get; private set; }

        public bool Handles(ModelSpec spec) => true;

        public string ResolveFolder(ModelSpec spec) => spec.LocalPath!;

        public long EstimateWeightBytes(string folder) => 0;

        public ILiveMusicRunner Load(string folder, IBackend backend, AudioHostWindow window, LiveMusicDeviceWindow? device = null)
        {
            Loads++;
            MagentaDepthformer model = run.Tiny.Model(widen: false);
            SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny with { RvqTruncation = 4 },
                SpectroStreamFixtures.TinyWeights);
            backend.PreloadWeights([.. model.EnumerateWeights(), .. decoder.EnumerateWeights()]);
            return new MagentaRtLiveMusicRunner(model, decoder, musicCocaDirectory: null,
                MagentaTinySessionRun.Options(seed: 0) with { Style = null });
        }
    }

    private static float[] Frames(ILiveMusicSession session, int frames)
    {
        float[] audio = new float[frames * session.FrameSamples * session.Channels];
        session.Generate(frames, audio);
        return audio;
    }

    [Fact]
    public async Task TheStream_EqualsTheSessionBuiltByHand_WithTheRequestsSeedSamplingAndStyle()
    {
        using InferenceEngine engine = new("cpu");
        LiveMusicService service = new(engine, new TinyFamily(_run));
        LiveMusicRequest request = new() { StyleTokens = [4, 5, 6], Seed = 7, Temperature = 0.8f, TopK = 5 };

        using ILiveMusicSession stream = await service.OpenAsync(Spec(_folder), request);
        float[] streamed = Frames(stream, 6);

        MagentaRtSessionOptions options = MagentaTinySessionRun.Options(seed: 7, style: [4, 5, 6]) with { Temperature = 0.8f, TopK = 5 };
        MagentaTinySessionRun.Output expected = _run.Run(new CpuBackend(), options, 6, chunk: 1);
        Assert.Equal((_run.Decoder.Config.AudioChannels, _run.Decoder.Config.SampleRate), (stream.Channels, stream.SampleRate));
        Assert.Equal(6, stream.FramesGenerated);
        Assert.Equal(expected.Audio, streamed);
    }

    [Fact]
    public async Task StyleAndSamplingChanges_LandAtTheNextFrame_AsOnTheSessionItself()
    {
        using InferenceEngine engine = new("cpu");
        LiveMusicService service = new(engine, new TinyFamily(_run));
        using ILiveMusicSession stream = await service.OpenAsync(Spec(_folder), new LiveMusicRequest { StyleTokens = [1, 2, 3], Seed = 3 });
        float[] first = Frames(stream, 3);
        stream.SetStyleTokens([3, 2, 1]);
        stream.SetSampling(0f, 4);
        float[] second = Frames(stream, 3);

        MagentaTinySessionRun.Output expected = _run.Run(new CpuBackend(), MagentaTinySessionRun.Options(seed: 3, style: [1, 2, 3]), 6,
            chunk: 3, between: (session, frames) =>
            {
                if (frames == 3)
                {
                    session.SetStyle([3, 2, 1]);
                    session.SetSampling(0f, 4);
                }
            });
        float[] both = [.. first, .. second];
        Assert.Equal(expected.Audio, both);
    }

    [Fact]
    public async Task ASecondStream_ReusesTheLoadedModel()
    {
        using InferenceEngine engine = new("cpu");
        TinyFamily family = new(_run);
        LiveMusicService service = new(engine, family);
        using (ILiveMusicSession a = await service.OpenAsync(Spec(_folder), new LiveMusicRequest()))
        {
            Frames(a, 1);
        }
        using ILiveMusicSession b = await service.OpenAsync(Spec(_folder), new LiveMusicRequest());
        Frames(b, 1);
        Assert.Equal(1, family.Loads);
    }

    [Fact]
    public async Task AnEngineRelease_ClosesTheStream()
    {
        using InferenceEngine engine = new("cpu");
        LiveMusicService service = new(engine, new TinyFamily(_run));
        ILiveMusicSession stream = await service.OpenAsync(Spec(_folder), new LiveMusicRequest { StyleTokens = [1, 2, 3] });
        Frames(stream, 1);
        engine.AudioRuntime.UnloadAll();
        Assert.Throws<ObjectDisposedException>(() => Frames(stream, 1));
        Assert.Throws<ObjectDisposedException>(() => stream.SetStyleTokens(null));
        stream.Dispose();
    }

    [Fact]
    public async Task ATextStyle_IsRefusedByAModelWithoutMusicCoca()
    {
        using InferenceEngine engine = new("cpu");
        LiveMusicService service = new(engine, new TinyFamily(_run));
        await Assert.ThrowsAsync<NotSupportedException>(() => service.OpenAsync(Spec(_folder), new LiveMusicRequest { Prompt = "disco funk" }));
        using ILiveMusicSession stream = await service.OpenAsync(Spec(_folder), new LiveMusicRequest());
        Assert.Throws<NotSupportedException>(() => stream.SetStyle("disco funk"));
    }

    [Fact]
    public void TheMagentaFamily_FindsTheFolderFromTheCheckpointFile_AndNamesWhatIsMissing()
    {
        MagentaRtLiveMusicFamily family = new();
        string checkpoint = Path.Combine(_folder, "checkpoints", "mrt3_base.safetensors");
        string decoder = Path.Combine(_folder, "resources", "spectrostream", "decoder.safetensors");
        Directory.CreateDirectory(Path.GetDirectoryName(checkpoint)!);
        File.WriteAllBytes(checkpoint, [0]);

        HartsyInferenceException missing = Assert.Throws<HartsyInferenceException>(() => family.ResolveFolder(Spec(_folder)));
        Assert.Contains("decoder.safetensors", missing.Message);

        Directory.CreateDirectory(Path.GetDirectoryName(decoder)!);
        File.WriteAllBytes(decoder, [0, 0]);
        Assert.Equal(Path.GetFullPath(_folder), family.ResolveFolder(Spec(checkpoint)));
        Assert.Equal(Path.GetFullPath(_folder), family.ResolveFolder(Spec(_folder)));
        Assert.Equal(3, family.EstimateWeightBytes(_folder));
        Assert.Throws<HartsyInferenceException>(() => family.ResolveFolder(Spec(null)));
    }
}
