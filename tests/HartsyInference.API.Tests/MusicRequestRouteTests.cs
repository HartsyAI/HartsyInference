using System.Net;
using System.Net.Http.Json;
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
    [InlineData("/v1/native/music", "yue2", """{"prompt":"la","yue2Cot":"sideways"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/score", "yue2", """{"prompt":"la","yue2Cot":"sideways"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/stream", "yue2", """{"prompt":"la","yue2Cot":"sideways"}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/stream", "yue2", """{"prompt":"la","duration":901}""", HttpStatusCode.BadRequest)]
    [InlineData("/v1/native/music/stream", "yue2", """{"prompt":"la","loras":{"entries":[{"model":"x","weight":1}]}}""", HttpStatusCode.OK)]
    [InlineData("/v1/native/music", "yue2", """{"prompt":"la","temperature":-1}""", HttpStatusCode.BadRequest)]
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
            if (route.EndsWith("/stream", StringComparison.Ordinal))
            {
                // The stream opens and reaches its loading stage; the checkpoint format check fails there, and the error event is generic.
                // This row does not show that no model loads: it shows that the stream reaches loading.
                Assert.Contains("\"stage\":\"loading\"", text);
                Assert.Contains("event: error", text);
            }
            else
            {
                // The music route answers before any load: the checkpoint format check, which reads only the header, is the answer.
                Assert.Contains("neither safetensors nor GGUF", text);
            }
        }
    }
}
