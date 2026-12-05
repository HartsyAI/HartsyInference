using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Services;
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
        DuoSpeechFolders.Whisper(Path.Combine(_root, "audio", "stt", "openai--whisper-base"));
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
        DuoSpeechFolders.Whisper(Path.Combine(_root, "stt", "mine"));
        NativeDuoOpenRequest whisper = Request("stt/mine", null);
        Assert.Null(DuoConversationGate.Confine(whisper));
        Assert.Equal(Path.Combine(_root, "stt", "mine"), whisper.SpeechModel);

        DuoSpeechFolders.Speech(Path.Combine(_root, "Duo", "speech"));
        NativeDuoOpenRequest qwen = Request(Path.Combine(_root, "Duo", "speech"), "qwen3-asr");
        Assert.Null(DuoConversationGate.Confine(qwen));
        Assert.Equal("qwen3-asr", DuoEndpoints.ToRequest(qwen).SpeechEngine);
    }

    [Theory]
    [InlineData("whisper:base", null, 404, "speechModel: Whisper model 'whisper:base' is not on disk")]
    [InlineData("../outside", null, 400, "outside the models root")]
    [InlineData(@"whisper:a/..\..\..\x", null, 400, "does not name a Whisper repo folder")]
    [InlineData("release", "qwen3-asr", 404, "speechModel: The speech folder has no recognizer/config.json")]
    [InlineData("whisper:junk", null, 400, "speechModel: Speech model 'whisper:junk' names no whisper size")]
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

    private static NativeDuoOpenRequest Request(string? speech, string? engine, string? device = null) => new()
    {
        Model = DuoConversationRelease.Family, ModelPath = "release", Description = "d",
        Portrait = Convert.ToBase64String(PngEncoder.Encode(DuoConversationRelease.Portrait().Rgb, 48, 80)), SpeechModel = speech, SpeechEngine = engine,
        SpeechDevice = device,
    };

    /// <summary><c>speechDevice</c> reaches the engine request when the resolver takes it; one that is not a device, one for Whisper and one without
    /// a model are 400s carrying the resolver's (and the CLI's) message.</summary>
    [Fact]
    public async Task ASpeechDevice_ReachesTheRequest_OrIsRefusedWithTheResolversMessage()
    {
        string speech = DuoSpeechFolders.Speech(Path.Combine(_root, "Duo", "speech"));
        NativeDuoOpenRequest placed = Request(speech, "qwen3-asr", "1,cpu");
        Assert.Null(DuoConversationGate.Confine(placed));
        Assert.Equal("1,cpu", DuoEndpoints.ToRequest(placed).SpeechDevice);

        DuoSpeechFolders.Whisper(Path.Combine(_root, "stt", "mine"));
        foreach ((string? model, string? engine, string device, string expected) in new (string?, string?, string, string)[]
        {
            (speech, "qwen3-asr", "gpu1", $"speechDevice: {DuoSpeechSelection.Refusal("qwen3-asr", speech, "gpu1")}"),
            ("stt/mine", null, "1", $"speechDevice: {DuoSpeechSelection.Refusal(null, Path.Combine(_root, "stt", "mine"), "1")}"),
            (null, null, "1", "speechDevice needs speechModel, the recogniser it places."),
        })
        {
            (int status, string text) = await Answer(DuoConversationGate.Confine(Request(model, engine, device))!);
            Assert.Equal(400, status);
            Assert.Contains(expected, Strings(JsonDocument.Parse(text).RootElement));
        }
    }

    /// <summary>A blank engine is the default, so it needs no model.</summary>
    [Fact]
    public void ABlankEngineWithoutAModel_IsTheDefault() => Assert.Null(DuoConversationGate.Confine(Request(null, " ")));

    /// <summary>A reference that is neither an id nor a folder under the root gets the CLI's and the engine's own message.</summary>
    [Theory]
    [InlineData("whispr:base", null)]
    [InlineData("no-such-folder", "qwen3-asr")]
    public async Task ANonFolderReference_GetsTheEnginesMessage(string speech, string? engine)
    {
        (int status, string text) = await Answer(DuoConversationGate.Confine(Request(speech, engine))!);
        Assert.Equal(400, status);
        Assert.Contains($"speechModel: {DuoSpeechSelection.NotFoundRefusal(engine, speech)}", Strings(JsonDocument.Parse(text).RootElement));
    }

    /// <summary>Client paths that leave the models root, or are no path, are refused before anything is looked up.</summary>
    [Theory]
    [InlineData("outside")]
    [InlineData("drive")]
    [InlineData("nul")]
    public async Task PathsOutsideTheRootOrNoPath_AreRefused(string kind)
    {
        string speech = kind switch
        {
            "outside" => Path.GetFullPath(Path.Combine(_root, "..", "elsewhere")),
            "drive" => OperatingSystem.IsWindows() ? @"Z:\models\whisper" : "/models/whisper",
            _ => "audio/stt/a\0b",
        };
        (int status, string text) = await Answer(DuoConversationGate.Confine(Request(speech, null))!);
        Assert.Equal(400, status);
        Assert.True(text.Contains("outside the models root", StringComparison.Ordinal) || text.Contains("is not a valid path", StringComparison.Ordinal),
            text);
        Assert.DoesNotContain(_root.Replace("\\", "\\\\", StringComparison.Ordinal), text, StringComparison.Ordinal);
    }

    private static IEnumerable<string> Strings(JsonElement element) => element.ValueKind switch
    {
        JsonValueKind.String => [element.GetString()!],
        JsonValueKind.Object => element.EnumerateObject().SelectMany(p => Strings(p.Value)),
        JsonValueKind.Array => element.EnumerateArray().SelectMany(Strings),
        _ => [],
    };

    private static async Task<(int Status, string Text)> Answer(IResult result)
    {
        ServiceCollection services = new();
        services.AddLogging();
        DefaultHttpContext context = new() { RequestServices = services.BuildServiceProvider() };
        context.Response.Body = new MemoryStream();
        await result.ExecuteAsync(context);
        context.Response.Body.Position = 0;
        return (context.Response.StatusCode, await new StreamReader(context.Response.Body).ReadToEndAsync());
    }
}
