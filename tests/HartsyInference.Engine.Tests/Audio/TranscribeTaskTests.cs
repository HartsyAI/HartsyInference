using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>A transcription-only runner must never supply a transcript in place of a requested translation.</summary>
public sealed class TranscribeTaskTests
{
    private static ModelSpec Spec(string selector) => new() { Requested = selector, Modality = Modality.Transcribe };

    [Theory]
    [InlineData("moonshine:tiny", "Moonshine")]
    [InlineData("MOONSHINE:custom/repo", "Moonshine")]
    [InlineData("moonshinestreaming:small", "Moonshine Streaming")]
    [InlineData("kyutaistt:1b", "Kyutai STT")]
    [InlineData("kyutaistt:2.6b", "Kyutai STT")]
    public async Task TranslationIsRefusedBeforeBackendInitializationOrAudioDecode(string selector, string name)
    {
        using InferenceEngine engine = new("cuda:61331");
        AudioRequest request = new() { Audio = new AudioClip { Data = [] }, Translate = true };
        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() => engine.Transcribe.RunAsync(Spec(selector), request));
        Assert.Equal("request", error.ParamName);
        Assert.Contains(name, error.Message);
        Assert.Contains("cannot translate", error.Message);
    }

    [Theory]
    [InlineData("moonshine:base")]
    [InlineData("moonshinestreaming:tiny")]
    [InlineData("kyutaistt:1b")]
    public async Task RefusingTranslationLeavesTheResidentTranscriberUsable(string selector)
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = Spec(selector);
        int calls = 0;
        SttRunner runner = new((_, _, request) =>
        {
            Assert.False(request.Translate);
            calls++;
            return "spoken";
        });
        await engine.AudioRuntime.Stt.GetOrLoadAsync(TranscribeService.ResolveTarget(spec).Repo,
            _ => Task.FromResult<ISttRunner>(runner), CancellationToken.None);
        float[] pcm = new float[1600];
        AudioRequest request = new()
        {
            Audio = new AudioClip { Data = AudioClipCodec.EncodeWav(pcm, null, 16_000), Format = "wav" },
        };
        AudioRequest translated = request with { Translate = true };
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Transcribe.RunAsync(spec, translated));
        Assert.Equal("spoken", (await engine.Transcribe.RunAsync(spec, request)).Text);
        using ITranscriberLease lease = await engine.Transcribe.OpenTranscriberAsync(spec);
        Assert.Throws<ArgumentException>("options", () => lease.Transcribe(pcm, 16_000, translated));
        Assert.Throws<ArgumentException>("options", () => lease.TranscribeWords(pcm, 16_000, translated));
        Assert.Equal("spoken", lease.Transcribe(pcm, 16_000, request));
        Assert.Equal(2, calls);
    }

    [Theory]
    [InlineData("whisper:tiny")]
    [InlineData("whisperstreaming:base")]
    public async Task MultilingualWhisperStillReceivesTheTranslationRequest(string selector)
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = Spec(selector);
        SttRunner runner = new((_, _, request) => request.Translate ? "translated" : "spoken");
        await engine.AudioRuntime.Stt.GetOrLoadAsync(TranscribeService.ResolveTarget(spec).Repo,
            _ => Task.FromResult<ISttRunner>(runner), CancellationToken.None);
        float[] pcm = new float[1600];
        AudioRequest request = new()
        {
            Audio = new AudioClip { Data = AudioClipCodec.EncodeWav(pcm, null, 16_000), Format = "wav" },
            Translate = true,
        };
        Assert.Equal("translated", (await engine.Transcribe.RunAsync(spec, request)).Text);
        using ITranscriberLease lease = await engine.Transcribe.OpenTranscriberAsync(spec);
        Assert.Equal("translated", lease.Transcribe(pcm, 16_000, request));
    }
}
