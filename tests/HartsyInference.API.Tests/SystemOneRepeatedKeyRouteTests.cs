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

/// <summary><c>POST /v1/systemone</c> on a tiny random Nemotron Decision release, over HTTP on the CPU: a JSON object that names a key twice is a 400 that names the key. Python's
/// <c>json.loads</c> keeps the last of two equal keys, the .NET reader keeps both, so a request with a repeated key would render another prompt than the reference does. Cloudflare Clef's
/// reader still accepts such a request (its own lenient checks are unchanged).</summary>
public sealed class SystemOneRepeatedKeyRouteTests : IAsyncLifetime
{
    private readonly string _release = Path.Combine(Path.GetTempPath(), "systemone-tiny-" + Guid.NewGuid().ToString("N"));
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

    private async Task<(HttpStatusCode Status, string Body)> PostAsync(string body)
    {
        using StringContent content = new(body, Encoding.UTF8, "application/json");
        using HttpResponseMessage response = await _http.PostAsync("/v1/systemone", content);
        return (response.StatusCode, await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task ARepeatedKey_IsA400ThatNamesIt()
    {
        string model = JsonSerializer.Serialize(_release);

        (HttpStatusCode status, string body) = await PostAsync("{\"model\":" + model + ",\"state\":\"s\",\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"i\",\"criteria\":{\"a\":\"x\",\"a\":\"y\"}}}}");

        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("twice", body, StringComparison.Ordinal);
        Assert.Contains("'a'", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ARequestWithoutARepeatedKey_IsAnswered()
    {
        string model = JsonSerializer.Serialize(_release);

        (HttpStatusCode status, string body) = await PostAsync("{\"model\":" + model + ",\"state\":\"s\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"i\"}}}");

        Assert.Equal(HttpStatusCode.OK, status);
        using JsonDocument doc = JsonDocument.Parse(body);
        Assert.True(doc.RootElement.GetProperty("answers").TryGetProperty("q", out _));
    }
}
