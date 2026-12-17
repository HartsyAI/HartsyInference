using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>A timed decode hands back the transcript's own text beside its spans, so text the spans cannot spell (punctuation, a word that found no frames)
/// is not lost between the model and the result, silence is not decoded twice, and a request that is cancelled stops between chunks.</summary>
public sealed class TimedTextBesideSpansTests
{
    private static SttSegment Word(string text, double start, double end) => new() { Text = text, Start = start, End = end, IsWord = true };

    private static AudioRequest Words(float[]? samples = null) => new()
    {
        Audio = new AudioClip { Data = AudioClipCodec.EncodeWav(samples ?? new float[16_000], null, 16_000), Format = "wav" },
        WordTimestamps = true,
        Language = "en",
    };

    private static ModelSpec Cohere() => new() { Requested = "coheretranscribe", Modality = Modality.Transcribe };

    [Fact]
    public void ARunnerWithTimedText_ReturnsItsOwnText_NotTheJoinedSpans()
    {
        CpuBackend backend = new();
        SttRunner runner = new((_, _, _) => "plain")
        {
            TimedWithText = (_, _, _, _) => ("¿Qué tal? Bien.", [Word("¿Qué", 0, 0.3), Word(" tal?", 0.3, 0.6)]),
        };
        (string? Text, IReadOnlyList<SttSegment> Segments)? decoded = runner.TranscribeTimedWithText(backend, [], Words());
        Assert.Equal("¿Qué tal? Bien.", decoded!.Value.Text);
        Assert.Equal(2, decoded.Value.Segments.Count);
    }

    [Fact]
    public void ARunnerWithoutIt_JoinsTheSpans_AndHasNoTextOfItsOwnForNoSpans()
    {
        CpuBackend backend = new();
        SttRunner runner = new((_, _, _) => "plain") { Timed = (_, _, _) => [Word("Hello", 0, 0.4), Word(" world", 0.4, 0.9)] };
        Assert.Equal("Hello world", runner.TranscribeTimedWithText(backend, [], Words())!.Value.Text);
        SttRunner none = new((_, _, _) => "plain") { Timed = (_, _, _) => [] };
        Assert.Null(none.TranscribeTimedWithText(backend, [], Words())!.Value.Text);
        Assert.Null(new SttRunner((_, _, _) => "plain").TranscribeTimedWithText(backend, [], Words()));
    }

    /// <summary>Seeds the engine's STT cache with a runner under the Cohere repo's key, so the service runs on it without loading weights.</summary>
    private static async Task<InferenceEngine> EngineWith(ISttRunner runner)
    {
        InferenceEngine engine = new("cpu");
        await engine.AudioRuntime.Stt.GetOrLoadAsync(CohereAsrPipeline.FullRepo, _ => Task.FromResult(runner), CancellationToken.None);
        return engine;
    }

    [Fact]
    public async Task SilenceOnATimedRequest_IsDecodedOnce_AndKeepsTheModelsEmptyText()
    {
        int plain = 0, timed = 0;
        SttRunner runner = new((_, _, _) =>
        {
            plain++;
            return "invented";
        })
        {
            TimedWithText = (_, _, _, _) =>
            {
                timed++;
                return (string.Empty, []);
            },
        };
        using InferenceEngine engine = await EngineWith(runner);
        TranscriptResult result = await engine.Transcribe.RunAsync(Cohere(), Words());
        Assert.Equal(string.Empty, result.Text);
        Assert.Equal((1, 0), (timed, plain));
    }

    [Fact]
    public async Task ARunnerWithNoSpansAndNoText_StillFallsBackToThePlainDecode_AsWhisperDoes()
    {
        int plain = 0;
        SttRunner runner = new((_, _, _) =>
        {
            plain++;
            return "spoken";
        })
        {
            Timed = (_, _, _) => [],
        };
        using InferenceEngine engine = await EngineWith(runner);
        TranscriptResult result = await engine.Transcribe.RunAsync(Cohere(), Words());
        Assert.Equal("spoken", result.Text);
        Assert.Equal(1, plain);
    }

    [Fact]
    public async Task ACancelledTimedRequest_StopsBeforeTheNextChunk()
    {
        using CancellationTokenSource source = new();
        int chunksDecoded = 0;
        SttRunner runner = new((_, _, _) => "plain")
        {
            // Two chunks: the request is cancelled while the first is decoded, so the second must not be.
            TimedWithText = (_, _, _, token) =>
            {
                for (int chunk = 0; chunk < 2; chunk++)
                {
                    token.ThrowIfCancellationRequested();
                    chunksDecoded++;
                    source.Cancel();
                }
                return ("done", [Word("done", 0, 1)]);
            },
        };
        using InferenceEngine engine = await EngineWith(runner);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Transcribe.RunAsync(Cohere(), Words(), source.Token));
        Assert.Equal(1, chunksDecoded);
    }
}
