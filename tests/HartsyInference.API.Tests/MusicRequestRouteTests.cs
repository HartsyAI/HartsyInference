using System.Net;
using System.Net.Http.Json;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>A music request the family cannot run is the client's to fix, and is answered before any model loads: the spec points at a file that is no model.</summary>
public sealed class MusicRequestRouteTests : IAsyncLifetime
{
    private readonly string _folder = Directory.CreateTempSubdirectory("music-route").FullName;
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync
    private string _model = null!;      // set in InitializeAsync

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

    [Theory]
    [InlineData(-1, 1, 1)]
    [InlineData(1, 0, 1)]
    [InlineData(1, 1, 2)]
    public async Task InvalidMusicGeometryIsRejectedBeforeTheRunner(int duration, int cfgScale, int batch)
    {
        MusicService music = Assert.IsType<MusicService>(_app!.Services.GetRequiredService<IInferenceEngine>().Music);
        int loads = 0;
        music.RunnerLoader = (_, _, _, _) =>
        {
            Interlocked.Increment(ref loads);
            throw new InvalidOperationException("Preview tried to open the model.");
        };
        using HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/memory/plan", new
        {
            model = "musicgen", modality = "music", duration, cfgScale, batch,
        });
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("music", (await response.Content.ReadFromJsonAsync<OpenAiError>())!.Error.Message,
            StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, loads);
    }

    [Theory]
    [InlineData("/v1/native/music")]
    [InlineData("/v1/native/music/stream")]
    public async Task UnsupportedCpuRamCapReturnsJsonBeforeLoadingOrOpeningTheStream(string route)
    {
        MusicService music = Assert.IsType<MusicService>(_app!.Services.GetRequiredService<IInferenceEngine>().Music);
        int loads = 0;
        music.RunnerLoader = (_, _, _, _) =>
        {
            Interlocked.Increment(ref loads);
            throw new InvalidOperationException("An unsupported RAM cap reached the music loader.");
        };
        using HttpResponseMessage response = await _http.PostAsJsonAsync(route, new
        {
            model = "musicgen",
            modelPath = _model,
            save = false,
            request = new { prompt = "A short click", memory = new { ramLimit = "1GiB" } },
        });

        Assert.Equal(0, loads);
        Assert.Equal(HttpStatusCode.NotImplemented, response.StatusCode);
        Assert.Equal("application/json", response.Content.Headers.ContentType?.MediaType);
        OpenAiError problem = Assert.IsType<OpenAiError>(await response.Content.ReadFromJsonAsync<OpenAiError>());
        Assert.Equal("invalid_request_error", problem.Error.Type);
        Assert.Equal("Audio runners do not yet expose a bounded host or pinned memory profile.", problem.Error.Message);
    }

    [Theory]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"la","yue2Cot":"sideways"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/score", "yue2", """{"prompt":"la","yue2Cot":"sideways"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/stream", "yue2", """{"prompt":"la","yue2Cot":"sideways"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/stream", "yue2", """{"prompt":"la","duration":901}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/stream", "yue2", """{"prompt":"la","loras":{"entries":[{"model":"x","weight":1}]}}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"la","temperature":-1}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"","resumeFrom":"AQIDBAUGBwgJCg=="}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"la","decoder":"sharp"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"la","resumeStage":"mix"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "musicgen", """{"prompt":"la","saveStages":true}""", HttpStatusCode.NotImplemented)]
    [InlineData("/v1/native/music", "musicgen", """{"prompt":"la","decoder":"legacy"}""", HttpStatusCode.NotImplemented)]
    [InlineData("/v1/native/music/stream", "yue2", """{"prompt":"","resumeFrom":"AQIDBAUGBwgJCg=="}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"la","duration":901}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"la","loras":{"entries":[{"model":"x","weight":1}]}}""", HttpStatusCode.BadRequest)]
    public async Task TheAnswerIsMadeBeforeTheModelLoads(string route, string model, string request, HttpStatusCode status)
    {
        using StringContent body = new($$"""{"model":"{{model}}","modelPath":{{System.Text.Json.JsonSerializer.Serialize(_model)}},"request":{{request}}}""",
            System.Text.Encoding.UTF8, "application/json");

        HttpResponseMessage response = await _http.PostAsync(route, body);

        string text = await response.Content.ReadAsStringAsync();
        Assert.True(status == response.StatusCode, $"{route}: {(int)response.StatusCode} {text}");
        if (request.Contains("\"loras\""))
        {
            // Both routes refuse a checkpoint that is not a model at its header check, which reads the header only (no tensor data).
            // The answer is the plain status with the checkpoint's message, and no stream was opened (no SSE event in the body).
            Assert.Contains("neither safetensors nor GGUF", text);
            Assert.DoesNotContain("event: ", text);
        }
    }
}
