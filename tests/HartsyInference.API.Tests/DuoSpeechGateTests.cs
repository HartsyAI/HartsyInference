using HartsyInference.API.Endpoints;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Tests.Duo;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>The recogniser in the shared open mapping (the HTTP open and the live open's session both pass through it): a Whisper id stays an id
/// when its files are under the models root, a folder is confined under the root and resolved in place, and the engine choice reaches the engine
/// request. Refusals carry the engine resolver's messages and no server path.</summary>
[Collection("ModelsRootKnob")]
public sealed class DuoSpeechGateTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"duo-gate-{Guid.NewGuid():N}");

    public DuoSpeechGateTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, "release"));
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public void AWhisperIdUnderTheModelsRoot_StaysAnId_AndTheEngineChoiceReachesTheRequest()
    {
        Files(Path.Combine(_root, "audio", "stt", "openai--whisper-base"), "vocab.json", "merges.txt", "config.json", "model.safetensors");
        NativeDuoOpenRequest open = Request("whisper:base", "Whisper");

        Assert.Null(DuoConversationGate.Confine(open));
        Assert.Equal("whisper:base", open.SpeechModel);
        DuoConversationRequest request = DuoEndpoints.ToRequest(open);
        Assert.Equal("whisper:base", request.SpeechModel);
        Assert.Equal("Whisper", request.SpeechEngine);
    }

    [Fact]
    public void AFolder_IsResolvedUnderTheModelsRoot_ForEitherEngine()
    {
        Files(Path.Combine(_root, "stt", "mine"), "vocab.json", "merges.txt", "config.json", "model.safetensors");
        NativeDuoOpenRequest whisper = Request("stt/mine", null);
        Assert.Null(DuoConversationGate.Confine(whisper));
        Assert.Equal(Path.Combine(_root, "stt", "mine"), whisper.SpeechModel);

        Files(Path.Combine(_root, "Duo", "speech", "recognizer"), "config.json");
        Files(Path.Combine(_root, "Duo", "speech", "forced-aligner"), "config.json");
        NativeDuoOpenRequest qwen = Request(Path.Combine(_root, "Duo", "speech"), "qwen3-asr");
        Assert.Null(DuoConversationGate.Confine(qwen));
        Assert.Equal("qwen3-asr", DuoEndpoints.ToRequest(qwen).SpeechEngine);
    }

    [Theory]
    [InlineData("whisper:base", null, 404, "speechModel: Whisper model 'whisper:base' is not on disk")]
    [InlineData("../outside", null, 400, "outside the models root")]
    [InlineData(@"whisper:a/..\..\..\x", null, 400, "does not name a Whisper repo folder")]
    [InlineData("release", "qwen3-asr", 404, "speechModel: The speech folder has no recognizer/config.json")]
    [InlineData("release", null, 404, "speechModel: The Whisper model folder has no vocab.json")]
    [InlineData("whisper:base", "deepspeech", 400, "speechEngine: Unknown speech engine 'deepspeech'")]
    [InlineData(null, "qwen3-asr", 400, "speechEngine needs speechModel")]
    public async Task Refusals_CarryTheResolversMessage_AndNoServerPath(string? speech, string? engine, int status, string expected)
    {
        IResult? refused = DuoConversationGate.Confine(Request(speech, engine));
        Assert.NotNull(refused);
        ServiceCollection services = new();
        services.AddLogging();
        DefaultHttpContext context = new() { RequestServices = services.BuildServiceProvider() };
        context.Response.Body = new MemoryStream();
        await refused.ExecuteAsync(context);
        context.Response.Body.Position = 0;
        string text = await new StreamReader(context.Response.Body).ReadToEndAsync();
        Assert.Equal(status, context.Response.StatusCode);
        Assert.Contains(expected, text, StringComparison.Ordinal);
        Assert.DoesNotContain(_root.Replace("\\", "\\\\", StringComparison.Ordinal), text, StringComparison.Ordinal);
        Assert.DoesNotContain(_root, text, StringComparison.Ordinal);
    }

    private static NativeDuoOpenRequest Request(string? speech, string? engine) => new()
    {
        Model = DuoConversationRelease.Family, ModelPath = "release", Description = "d",
        Portrait = Convert.ToBase64String(PngEncoder.Encode(DuoConversationRelease.Portrait().Rgb, 48, 80)), SpeechModel = speech, SpeechEngine = engine,
    };

    private static void Files(string folder, params string[] names)
    {
        Directory.CreateDirectory(folder);
        foreach (string name in names)
        {
            File.WriteAllText(Path.Combine(folder, name), "");
        }
    }
}
