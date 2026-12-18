using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>The real Magenta RT 3 through the engine on CUDA, as the CLI and the WebSocket route open it: the model folder resolves, text
/// styles become upstream's golden style tokens (MusicCoCa with the mapper at seed 0), and a style change mid-stream gives valid audio.
/// <c>MAGENTA_RT3_DIR</c> names the google/magenta-realtime-3 folder.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MagentaRtLiveMusicRealWeightsTests(ITestOutputHelper log)
{
    // Upstream's tests/test_musiccoca.py, with the mapper at seed 0.
    private static readonly int[] DiscoFunk = [660, 1016, 208, 530, 589, 702, 376, 54, 203, 444, 36, 246];
    private static readonly int[] JazzPianoTrio = [555, 333, 237, 468, 451, 244, 82, 624, 719, 466, 168, 601];

    [CudaRealWeightsFact("MAGENTA_RT3_DIR")]
    public async Task Cuda_TheEngineStream_TakesTextStylesAsUpstreamTokensAndChangesThemWhileItPlays()
    {
        string root = RealWeightsFactAttribute.Resource("MAGENTA_RT3_DIR");
        using InferenceEngine engine = new("cuda");
        ModelSpec spec = ModelResolver.Resolve("magenta-rt3", root, Modality.LiveMusic);
        using ILiveMusicSession stream = await engine.LiveMusic.OpenAsync(spec, new LiveMusicRequest { Prompt = "disco funk" });

        int perFrame = stream.FrameSamples * stream.Channels;
        float[] audio = new float[50 * perFrame];
        stream.Generate(25, audio.AsSpan(0, 25 * perFrame));
        IReadOnlyList<int> jazz = stream.SetStyle("a jazz piano trio");
        stream.Generate(25, audio.AsSpan(25 * perFrame));
        IReadOnlyList<int> disco = stream.SetStyle("disco funk");
        log.WriteLine($"jazz [{string.Join(',', jazz)}], disco [{string.Join(',', disco)}], {stream.FramesGenerated} frames");

        Assert.Equal(JazzPianoTrio, jazz);
        Assert.Equal(DiscoFunk, disco);
        Assert.Equal(50, stream.FramesGenerated);
        Assert.Equal((48000, 2, 1920), (stream.SampleRate, stream.Channels, stream.FrameSamples));
        Assert.All(audio, s => Assert.True(float.IsFinite(s) && MathF.Abs(s) <= 1f));
        Assert.True(audio.Skip(perFrame).Any(s => s != 0f), "the stream is silent");
    }
}
