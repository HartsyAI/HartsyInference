using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using HartsyInference.Tests.Shared;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Universal Brain over HTTP on a tiny random checkpoint: tokens come back as base64 float32 with their shapes, and what cannot be encoded is a 400.</summary>
[Trait("Category", "Unit")]
public sealed class SignalRouteTests : IAsyncLifetime
{
    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-signal-api-").FullName;
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
        TinyUniversalBrainCheckpoint.Write(_folder);
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference();
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(2) };
    }

    public async Task DisposeAsync()
    {
        _http?.Dispose();
        if (_app is not null)
        {
            await _app.DisposeAsync();
        }
        Directory.Delete(_folder, recursive: true);
    }

    private object Body(string device = "eeg", int channels = 2) => new
    {
        model = "universal-brain-base",
        modelPath = _folder,
        request = new
        {
            device,
            sampleRateHz = 200.0,
            preprocess = false,
            windowSeconds = 2.0,
            channels = Enumerable.Range(0, channels).Select(c => Enumerable.Range(0, 800).Select(s => Math.Sin(s * 0.03 * (c + 1))).ToArray()).ToArray(),
        },
    };

    [Fact]
    public async Task Embed_AnswersTokensAsBase64Float32WithTheirShapes()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/signal/embed", Body());

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using JsonDocument json = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        JsonElement root = json.RootElement;
        int[] shape = [.. root.GetProperty("tokensShape").EnumerateArray().Select(e => e.GetInt32())];
        Assert.Equal([2, 2, 4, 12], shape);
        Assert.Equal(2 * 2 * 4 * 12 * sizeof(float), Convert.FromBase64String(root.GetProperty("tokens").GetString()!).Length);
        Assert.Equal([2, 2, 12], root.GetProperty("registersShape").EnumerateArray().Select(e => e.GetInt32()).ToArray());
        Assert.Equal(2 * 2 * 12 * sizeof(float), Convert.FromBase64String(root.GetProperty("registers").GetString()!).Length);
        Assert.Contains("not a medical device", root.GetProperty("notice").GetString());
    }

    [Theory]
    [InlineData("meg")]
    [InlineData("fmri")]
    public async Task OtherDevices_AreA501ThatNamesTheDevice(string device)
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/signal/embed", Body(device));

        Assert.Equal(HttpStatusCode.NotImplemented, response.StatusCode);
        Assert.Contains(device, await response.Content.ReadAsStringAsync(), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task AModelWithNoCheckpoint_IsA400()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/signal/embed",
            new { model = "universal-brain-base", modelPath = Path.Combine(_folder, "absent"), request = new { sampleRateHz = 200.0, channels = new[] { new double[400] } } });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
    }
}
