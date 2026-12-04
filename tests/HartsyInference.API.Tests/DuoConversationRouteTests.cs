using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using HartsyInference.API.Endpoints;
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

/// <summary>The Duo conversation routes over HTTP on the CPU with the tiny release (real tiny Intent, synthetic DiT, fake decoders): open, push a
/// typed turn, pull chunks with their frames and audio, end with the last block, and the refusals (a voice clip, an unknown session, a memory plan
/// that does not fit).</summary>
public sealed class DuoConversationRouteTests : IAsyncLifetime
{
    private readonly DuoConversationRelease _release = new();
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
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
        if (_app is not null) await _app.DisposeAsync();
        _release.Dispose();
    }

    [Fact]
    public async Task OpenPushPullEnd_OverHttp()
    {
        HttpResponseMessage opened = await _http.PostAsJsonAsync("/v1/native/duo/sessions", Open());
        string body = await opened.Content.ReadAsStringAsync();
        Assert.True(opened.StatusCode == HttpStatusCode.OK, $"{opened.StatusCode}: {body}");
        string id = JsonDocument.Parse(body).RootElement.GetProperty("sessionId").GetString()!;
        Assert.Contains("Realization on", body, StringComparison.Ordinal);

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

    [Fact]
    public async Task AVoiceClipIsA400NamingWhy()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/duo/sessions", Open(voice: true));
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("Duo v1 has no voice input", await response.Content.ReadAsStringAsync(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task AnUnknownSessionIsA404()
    {
        Assert.Equal(HttpStatusCode.NotFound, (await _http.PostAsync("/v1/native/duo/sessions/nope/next", null)).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound,
            (await _http.PostAsJsonAsync("/v1/native/duo/sessions/nope/turns", new { at = 0.0, text = "hi" })).StatusCode);
    }

    /// <summary>A memory plan that does not fit is a 422 of its own problem type carrying the plan's message; the CPU reports no memory figure, so
    /// the mapping is checked on the refusal itself.</summary>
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
        Assert.Contains(DuoEndpoints.MemoryProblemType, text, StringComparison.Ordinal);
        Assert.Contains("does not fit cuda:0", text, StringComparison.Ordinal);
    }

    private async Task<JsonDocument> Pull(string id)
    {
        HttpResponseMessage response = await _http.PostAsync($"/v1/native/duo/sessions/{id}/next", null);
        string text = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == HttpStatusCode.OK, $"{response.StatusCode}: {text}");
        return JsonDocument.Parse(text);
    }

    private object Open(bool voice = false) => new
    {
        model = DuoConversationRelease.Family,
        modelPath = _release.Release,
        portrait = Convert.ToBase64String(PngEncoder.Encode(DuoConversationRelease.Portrait().Rgb, 48, 80)),
        description = "A tiny test assistant.",
        width = DuoReleaseFixture.Size,
        height = DuoReleaseFixture.Size,
        steps = DuoReleaseFixture.Steps,
        maxNewTokens = 3,
        maxIntentTokens = 4096,
        voice = voice ? new { data = Convert.ToBase64String([1, 2, 3]) } : null,
    };
}
