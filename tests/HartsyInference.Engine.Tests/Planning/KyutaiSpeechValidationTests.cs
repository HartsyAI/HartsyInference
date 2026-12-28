using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Client-visible errors at the speech inventory boundary, with no files, models or devices.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class KyutaiSpeechValidationTests
{
    private static readonly ModelSpec Spec = new() { Modality = Modality.Speech, Requested = "kyutaitts" };
    private static readonly SpeechRequest Work = new() { Text = "Private fixture utterance." };
    private const string LocalPath = @"C:\private\speaker.safetensors";

    [Theory]
    [InlineData("cpu", "../speaker.wav")]
    [InlineData("cpu", "voice-donations/bad\0name.wav")]
    [InlineData("cuda:61331", LocalPath)]
    public async Task InvalidVoiceIsRejectedBeforeInventoryOrBackendCreation(string backend, string voice)
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new(backend);
        engine.SpeechInternal.KyutaiInventory = () => throw new InvalidOperationException("Unexpected inventory read");
        SpeechRequest request = Work with { Voice = voice };
        ArgumentException invalid = Assert.Throws<ArgumentException>(() => engine.Speech.Validate(Spec, request));
        Assert.DoesNotContain(voice, invalid.Message);
        await Assert.ThrowsAsync<ArgumentException>(() => engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Voice = voice }));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Speech.SynthesizeAsync(Spec, request));
        Assert.Throws<ArgumentException>(() => engine.Speech.SynthesizeStreamAsync(Spec, request));
    }

    [Theory]
    [InlineData("header")]
    [InlineData("voice")]
    [InlineData("tokenizer")]
    public async Task UnreadableInventoryYieldsUnknownAndRefusesBeforeAllocationWithoutLeakingInput(string source)
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = static () => new HostMemoryReading(1000, 0, 0) };
        engine.SpeechInternal.KyutaiInventory = () => source == "header"
            ? throw new HartsyInferenceException(LocalPath) : new KyutaiTtsHostProfile(400, 200, 200, 0, 0);
        engine.SpeechInternal.KyutaiVoiceBytes = _ => source == "voice" ? throw new InvalidDataException(LocalPath) : 2048;
        engine.SpeechInternal.KyutaiFrameBudget = text => source == "tokenizer" ? throw new IOException(text) : 32;
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { SpeechText = Work.Text });
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Null(fit.Audio);
        Assert.Contains("Kyutai", fit.Reason);
        Assert.DoesNotContain(LocalPath, fit.Reason);
        Assert.DoesNotContain(Work.Text, fit.Reason);
        HartsyInferenceException failure = await Assert.ThrowsAnyAsync<HartsyInferenceException>(() =>
            engine.Speech.SynthesizeAsync(Spec, Work));
        Assert.Equal(fit.Reason, failure.Message);
        Assert.DoesNotContain(LocalPath, failure.ToString());
        Assert.DoesNotContain(Work.Text, failure.ToString());
        HartsyInferenceException streaming = await Assert.ThrowsAnyAsync<HartsyInferenceException>(async () =>
        {
            await foreach (AudioChunk _ in engine.Speech.SynthesizeStreamAsync(Spec, Work)) Assert.Fail("Unexpected audio");
        });
        Assert.Equal(fit.Reason, streaming.Message);
        HartsyInferenceException capped = Assert.ThrowsAny<HartsyInferenceException>(() =>
            engine.Speech.Validate(Spec, Work with { Memory = new() { RamLimit = "1" } }));
        Assert.Equal(fit.Reason, capped.Message);
        Assert.True(engine.AudioRuntime.Tts.IsEmpty);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task CancellationRefusalsAndRunnerFailuresAreNotInventoryErrors()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu");
        engine.SpeechInternal.KyutaiInventory = () => throw new OperationCanceledException();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.MemoryEstimation.AssessAsync(Spec, new(1, 1)));
        OutOfHostMemoryException refused = new("host pressure", 300, 1000, 299);
        engine.SpeechInternal.KyutaiInventory = () => throw refused;
        Assert.Same(refused, await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Speech.SynthesizeAsync(Spec, Work)));

        InvalidDataException broken = new("injected synthesis failure");
        await engine.AudioRuntime.Tts.GetOrLoadAsync("kyutai/tts-1.6b-en_fr",
            _ => Task.FromResult<ITtsRunner>(new TtsRunner(24000, (_, _) => throw broken)), CancellationToken.None);
        using ISynthesizerLease lease = await engine.Speech.OpenSynthesizerAsync(Spec);
        Assert.Throws<ArgumentException>(() => lease.Synthesize(Work.Text, Work with { Voice = LocalPath }));
        Assert.Same(broken, Assert.Throws<InvalidDataException>(() => lease.Synthesize(Work.Text, Work)));
        Assert.Same(broken, await Assert.ThrowsAsync<InvalidDataException>(() => engine.Speech.SynthesizeAsync(Spec, Work)));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }
}
