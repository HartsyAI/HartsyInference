using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Tests.Duo;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>The Duo conversation routes over HTTP on the CPU with the tiny release (real tiny Intent, synthetic DiT, fake decoders) under the models
/// root: open, push a typed turn, pull chunks with their frames and audio, end with the last block, and the refusals and races (a voice clip, paths
/// outside the models root, an unknown session, a busy session, the session cap, an idle sweep and a DELETE during a call, a memory plan that does
/// not
/// fit).</summary>
// The models root is process-global: this class shares the "ModelsRootKnob" collection with every other test that sets it, so they never overlap.
[Collection("ModelsRootKnob")]
public sealed class DuoConversationRouteTests : IAsyncLifetime
{
    private readonly DuoConversationRelease _release = new();
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
        KnobStore.Set(EngineKnobs.ModelsRoot, _release.Fixture.Root);
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromSeconds(300) };
    }

    public async Task DisposeAsync()
    {
        _http?.Dispose();
        if (_app is not null)
        {
            await _app.DisposeAsync();
        }
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        _release.Dispose();
    }

    private DuoSessionRegistry Registry => _app!.Services.GetRequiredService<DuoSessionRegistry>();

    [Fact]
    public async Task OpenPushPullEnd_OverHttp()
    {
        string id = await OpenSession();
        // Nothing pushed yet: the conversation waits.
        Assert.Equal(HttpStatusCode.NoContent, (await _http.PostAsync($"/v1/native/duo/sessions/{id}/next", null)).StatusCode);
        HttpResponseMessage pushed = await _http.PostAsJsonAsync($"/v1/native/duo/sessions/{id}/turns", new { at = 0.0, text = "hi there" });
        Assert.Equal(HttpStatusCode.OK, pushed.StatusCode);

        using JsonDocument first = await Pull(id);
        Assert.Equal(0, first.RootElement.GetProperty("index").GetInt32());
        Assert.Equal(JsonValueKind.Null, first.RootElement.GetProperty("video").ValueKind);
        using JsonDocument second = await Pull(id);
        JsonElement video = second.RootElement.GetProperty("video");
        Assert.Equal(17, video.GetProperty("frames").GetArrayLength());
        Assert.Equal(DuoReleaseFixture.Size, video.GetProperty("width").GetInt32());
        JsonElement audio = second.RootElement.GetProperty("audio");
        Assert.Equal(0, audio.GetProperty("block").GetInt32());
        // Block 0 keeps 22,667 samples of each channel in a 16-bit stereo WAV.
        Assert.Equal(22_667 * 2 * 2, Convert.FromBase64String(audio.GetProperty("wav").GetString()!).Length - 44);
        Assert.True(second.RootElement.GetProperty("timings").GetProperty("endToEndMs").GetDouble() > 0);

        HttpResponseMessage ended = await _http.PostAsync($"/v1/native/duo/sessions/{id}/end", null);
        using JsonDocument end = JsonDocument.Parse(await ended.Content.ReadAsStringAsync());
        Assert.Equal(HttpStatusCode.OK, ended.StatusCode);
        Assert.Equal(1, end.RootElement.GetProperty("video").GetProperty("blocks")[0].GetInt32());
        Assert.Equal(1, end.RootElement.GetProperty("audio").GetProperty("block").GetInt32());
        Assert.Equal(HttpStatusCode.NotFound, (await _http.DeleteAsync($"/v1/native/duo/sessions/{id}")).StatusCode);
    }

    /// <summary>A call while another holds the session is a 409 and leaves it open (an /end refused this way does not close it); the idle sweep
    /// never closes a session with a call in flight; a DELETE waits for the call, then closes, and a second DELETE is a 404.</summary>
    [Fact]
    public async Task BusySession_RefusesCallsSurvivesTheSweepAndClosesAfterTheCall()
    {
        string id = await OpenSession();
        DuoSessionEntry entry = Registry.Get(id)!;
        await entry.Gate.WaitAsync();
        Assert.Equal(HttpStatusCode.Conflict, (await _http.PostAsync($"/v1/native/duo/sessions/{id}/next", null)).StatusCode);
        Assert.Equal(HttpStatusCode.Conflict, (await _http.PostAsync($"/v1/native/duo/sessions/{id}/end", null)).StatusCode);
        Registry.Sweep(DateTime.UtcNow.AddDays(1));
        Assert.NotNull(Registry.Get(id));

        Task<HttpResponseMessage> deleting = _http.DeleteAsync($"/v1/native/duo/sessions/{id}");
        await Task.Delay(300);
        Assert.False(deleting.IsCompleted);
        entry.Gate.Release();
        Assert.Equal(HttpStatusCode.OK, (await deleting).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await _http.DeleteAsync($"/v1/native/duo/sessions/{id}")).StatusCode);
        Registry.Sweep(DateTime.UtcNow.AddDays(1));
    }

    /// <summary>The server holds one conversation by default: a second open is a 429 until the first closes.</summary>
    [Fact]
    public async Task SecondConversation_IsA429UntilTheFirstCloses()
    {
        string id = await OpenSession();
        HttpResponseMessage refused = await _http.PostAsJsonAsync("/v1/native/duo/sessions", Open());
        Assert.Equal(HttpStatusCode.TooManyRequests, refused.StatusCode);
        Assert.Contains("rate_limit_error", await refused.Content.ReadAsStringAsync(), StringComparison.Ordinal);
        Assert.Equal(HttpStatusCode.OK, (await _http.DeleteAsync($"/v1/native/duo/sessions/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await _http.DeleteAsync($"/v1/native/duo/sessions/{id}")).StatusCode);
        string again = await OpenSession();
        await _http.DeleteAsync($"/v1/native/duo/sessions/{again}");
    }

    [Fact]
    public async Task Refusals_AreClearAndNameNoServerPath()
    {
        await AssertRefused(Open(voice: true), HttpStatusCode.BadRequest, "Duo v1 has no voice input");
        await AssertRefused(Open(modelPath: "../elsewhere"), HttpStatusCode.BadRequest, "outside the models root");
        await AssertRefused(Open(modelPath: Path.GetTempPath()), HttpStatusCode.BadRequest, "outside the models root");
        await AssertRefused(Open(intentQuantCache: "../cache.gguf"), HttpStatusCode.BadRequest, "intentQuantCache");
        // An id is looked up under the models root only, and never fetched: missing, it is a 404 naming the folder relative to the root.
        await AssertRefused(Open(speechModel: "whisper:base"), HttpStatusCode.NotFound, "audio/stt/openai--whisper-base under the models root");
        await AssertRefused(Open(speechModel: "../elsewhere"), HttpStatusCode.BadRequest, "outside the models root");
        await AssertRefused(Open(speechModel: "whisper:base", speechEngine: "deepspeech"), HttpStatusCode.BadRequest, "Unknown speech engine");
        await AssertRefused(Open(speechEngine: "qwen3-asr"), HttpStatusCode.BadRequest, "speechEngine needs speechModel");
        await AssertRefused(Open(speechModel: "release", speechEngine: "qwen3-asr"), HttpStatusCode.NotFound, "no recognizer/config.json");
        await AssertRefused(Open(intentDevices: ["cpu; rm"]), HttpStatusCode.BadRequest, "is not a device");
        await AssertRefused(Open(maxIntentTokens: 262_144), HttpStatusCode.BadRequest, "MaxIntentTokens");
        Assert.Equal(HttpStatusCode.NotFound, (await _http.PostAsync("/v1/native/duo/sessions/nope/next", null)).StatusCode);

        string id = await OpenSession();
        HttpResponseMessage spoken = await _http.PostAsJsonAsync($"/v1/native/duo/sessions/{id}/turns",
            new { at = 0.0, audio = new { data = Convert.ToBase64String(Wav(0.5)) } });
        string text = await spoken.Content.ReadAsStringAsync();
        Assert.Equal(HttpStatusCode.BadRequest, spoken.StatusCode);
        Assert.Contains("without a speech recogniser", text, StringComparison.Ordinal);
        HttpResponseMessage tooLong = await _http.PostAsJsonAsync($"/v1/native/duo/sessions/{id}/turns",
            new { at = 0.0, text = new string('a', DuoUserTurn.MaxTextCharacters + 1) });
        Assert.Equal(HttpStatusCode.BadRequest, tooLong.StatusCode);
        await _http.DeleteAsync($"/v1/native/duo/sessions/{id}");
    }

    /// <summary>A memory plan that does not fit is a 422 in the repo's problem types, its message starting with its code and carrying the plan's
    /// figures; the CPU reports no memory figure, so the mapping is checked on the refusal itself.</summary>
    [Fact]
    public async Task AMemoryPlanThatDoesNotFitIsA422()
    {
        IResult result = DuoEndpoints.Map(new DuoMemoryPlanException("The Duo conversation does not fit cuda:0: ..."));
        DefaultHttpContext context = new() { RequestServices = _app!.Services };
        context.Response.Body = new MemoryStream();
        await result.ExecuteAsync(context);
        context.Response.Body.Position = 0;
        string text = await new StreamReader(context.Response.Body).ReadToEndAsync();
        Assert.Equal(StatusCodes.Status422UnprocessableEntity, context.Response.StatusCode);
        Assert.Contains("invalid_request_error", text, StringComparison.Ordinal);
        Assert.Contains($"{DuoEndpoints.MemoryRefusalCode}: The Duo conversation does not fit cuda:0", text, StringComparison.Ordinal);
    }

    private async Task AssertRefused(object body, HttpStatusCode status, string reason)
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/duo/sessions", body);
        string text = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == status, $"{response.StatusCode}: {text}");
        Assert.Contains(reason, text, StringComparison.Ordinal);
        Assert.DoesNotContain(_release.Fixture.Root, text, StringComparison.Ordinal);
    }

    private async Task<string> OpenSession()
    {
        HttpResponseMessage opened = await _http.PostAsJsonAsync("/v1/native/duo/sessions", Open());
        string body = await opened.Content.ReadAsStringAsync();
        Assert.True(opened.StatusCode == HttpStatusCode.OK, $"{opened.StatusCode}: {body}");
        Assert.Contains("Realization on", body, StringComparison.Ordinal);
        return JsonDocument.Parse(body).RootElement.GetProperty("sessionId").GetString()!;
    }

    private async Task<JsonDocument> Pull(string id)
    {
        HttpResponseMessage response = await _http.PostAsync($"/v1/native/duo/sessions/{id}/next", null);
        string text = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == HttpStatusCode.OK, $"{response.StatusCode}: {text}");
        return JsonDocument.Parse(text);
    }

    /// <summary>A 16 kHz mono 16-bit WAV of silence.</summary>
    private static byte[] Wav(double seconds) =>
        Engine.Audio.AudioClipCodec.EncodeWav(new float[(int)(seconds * 16_000)], null, 16_000);

    private static object Open(bool voice = false, string modelPath = "release", string? intentQuantCache = null, string? speechModel = null,
        string[]? intentDevices = null, int maxIntentTokens = 4096, string? speechEngine = null) => new
    {
        model = DuoConversationRelease.Family,
        modelPath,
        portrait = Convert.ToBase64String(PngEncoder.Encode(DuoConversationRelease.Portrait().Rgb, 48, 80)),
        description = "A tiny test assistant.",
        width = DuoReleaseFixture.Size,
        height = DuoReleaseFixture.Size,
        steps = DuoReleaseFixture.Steps,
        maxNewTokens = 3,
        maxIntentTokens,
        intentQuantCache,
        speechModel,
        speechEngine,
        intentDevices,
        voice = voice ? new { data = Convert.ToBase64String([1, 2, 3]) } : null,
    };
}
