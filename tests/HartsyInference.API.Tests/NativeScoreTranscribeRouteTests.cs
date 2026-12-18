using System.Net;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>The cover, instrumental and score-transcription fields on the native music routes: they arrive in the request, and a wrong combination is the client's to fix
/// (a 400), a refused family or device a 501, never a 500.</summary>
public sealed class NativeScoreTranscribeRouteTests : IAsyncLifetime
{
    private readonly string _folder = Directory.CreateTempSubdirectory("score-route").FullName;
    private WebApplication? _app;
    private HttpClient _http = null!;
    private string _model = null!;

    public async Task InitializeAsync()
    {
        _model = Path.Combine(_folder, "not-a-model.safetensors");
        await File.WriteAllTextAsync(_model, "not a model");
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(2) };
    }

    public async Task DisposeAsync()
    {
        _http?.Dispose();
        if (_app is not null) await _app.DisposeAsync();
        Directory.Delete(_folder, recursive: true);
    }

    private const string Cover = """{"data":"AQIDBA==","format":"wav"}""";

    [Theory]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"","instrumental":true,"yue2Cot":"off"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/score", "yue2", """{"prompt":"","instrumental":true,"yue2Cot":"off"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/stream", "yue2", """{"prompt":"","instrumental":true,"yue2Cot":"off"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/budget", "yue2", """{"prompt":"","instrumental":true,"yue2Abc":"not a score"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"","genre":"pop","cover":{"data":"AQIDBA==","format":"wav"},"yue2Abc":"X:1"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"","genre":"pop","cover":{"data":"AQIDBA==","format":"wav"},"yue2Cot":"off"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"","genre":"pop","cover":{"data":"AQIDBA==","format":"wav"}}""", HttpStatusCode.NotImplemented)]
    [InlineData("/v1/native/music/score", "yue2", """{"prompt":"","genre":"pop","cover":{"data":"AQIDBA==","format":"wav"}}""", HttpStatusCode.NotImplemented)]
    [InlineData("/v1/native/music", "musicgen", """{"prompt":"a song","instrumental":true}""", HttpStatusCode.NotImplemented)]
    public async Task AWrongCombinationIsAnswered_BeforeAnyModelLoads(string route, string model, string request, HttpStatusCode status)
    {
        using StringContent body = new($$"""{"model":"{{model}}","modelPath":{{System.Text.Json.JsonSerializer.Serialize(_model)}},"request":{{request}}}""",
            System.Text.Encoding.UTF8, "application/json");

        HttpResponseMessage response = await _http.PostAsync(route, body);

        string text = await response.Content.ReadAsStringAsync();
        Assert.True(status == response.StatusCode, $"{route}: {(int)response.StatusCode} {text}");
    }

    [Theory]
    [InlineData("whisper", HttpStatusCode.NotImplemented)]
    [InlineData("sheetsage2", HttpStatusCode.NotImplemented)]
    public async Task TheScoreRouteRefusesASpeechModelAndACpuBeforeAnythingLoads(string model, HttpStatusCode status)
    {
        using StringContent body = new("{\"model\":\"" + model + "\",\"request\":{\"audio\":" + Cover + "}}", System.Text.Encoding.UTF8, "application/json");

        HttpResponseMessage response = await _http.PostAsync("/v1/native/transcribe/score", body);

        string text = await response.Content.ReadAsStringAsync();
        Assert.True(status == response.StatusCode, $"{(int)response.StatusCode} {text}");
        Assert.Contains(model == "whisper" ? "not music" : "needs a GPU", text.Replace("transcribes speech, ", "").Replace("speech, not music", "not music"));
    }
}
