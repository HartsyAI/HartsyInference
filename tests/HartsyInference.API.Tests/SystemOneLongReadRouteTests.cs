using System.Net;
using System.Text;
using System.Text.Json;
using HartsyInference.Tests;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary><c>POST /v1/systemone</c> on a tiny random Nemotron Decision release, over HTTP on the CPU: a read longer than the model's unscaled positions can never fit, so it is a
/// 400 that names the limit (not a 501, which would say the server cannot do it), and a read inside the limit is answered.</summary>
public sealed class SystemOneLongReadRouteTests : IAsyncLifetime
{
    private readonly string _release = Path.Combine(Path.GetTempPath(), "systemone-long-" + Guid.NewGuid().ToString("N"));
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
        Directory.CreateDirectory(_release);
        NemotronTinyRelease.Write(_release);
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
        if (Directory.Exists(_release)) Directory.Delete(_release, recursive: true);
    }

    [Fact]
    public async Task AReadPastTheLimit_IsA400ThatNamesTheLimit()
    {
        (HttpStatusCode status, string body) = await PostAsync(new string('x', NemotronTinyRelease.Unscaled + 100));

        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains($"longer than {NemotronTinyRelease.Unscaled}, the most this model reads", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AShortRead_IsAnswered()
    {
        (HttpStatusCode status, string body) = await PostAsync("short");

        Assert.Equal(HttpStatusCode.OK, status);
        using JsonDocument doc = JsonDocument.Parse(body);
        Assert.True(doc.RootElement.GetProperty("answers").TryGetProperty("q", out _));
    }

    private async Task<(HttpStatusCode Status, string Body)> PostAsync(string state)
    {
        string request = "{\"model\":" + JsonSerializer.Serialize(_release) + ",\"state\":" + JsonSerializer.Serialize(state)
            + ",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"i\"}}}";
        using StringContent content = new(request, Encoding.UTF8, "application/json");
        using HttpResponseMessage response = await _http.PostAsync("/v1/systemone", content);
        return (response.StatusCode, await response.Content.ReadAsStringAsync());
    }
}
