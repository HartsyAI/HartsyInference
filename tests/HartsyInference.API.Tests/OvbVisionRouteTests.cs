using System.Net;
using System.Net.Http.Json;
using HartsyInference.Core.Configuration;
using HartsyInference.Tests;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Open Vision Banana over HTTP, without weights. A mode the model does not answer is a 501 that names the model; a
/// segmentation with no class names, or more classes than the palette holds, is a 400 before any load; a segmentation with
/// no local checkpoint is a 400 naming the missing checkpoint. The models root is an empty folder and side-model autofetch is off,
/// so nothing here can download or find weights. The 4B and 9B catalog entries take the same route.</summary>
// The models root is process-global: this class shares the "ModelsRootKnob" collection with every other test that sets it, so they never overlap.
[Collection("ModelsRootKnob")]
public sealed class OvbVisionRouteTests : IAsyncLifetime
{
    private const int Width = 64, Height = 48;

    private readonly string _root = Path.Combine(Path.GetTempPath(), "ovb-route-" + Guid.NewGuid().ToString("N"));
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
        Directory.CreateDirectory(_root);
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
        KnobStore.Set(EngineKnobs.SideModelAutofetch, false);
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(5) };
    }

    public async Task DisposeAsync()
    {
        _http?.Dispose();
        if (_app is not null) await _app.DisposeAsync();
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        KnobStore.Clear(EngineKnobs.SideModelAutofetch);
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    private static object Image()
    {
        byte[] rgb = new byte[Width * Height * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)(i % 251);
        return new { rgb = Convert.ToBase64String(rgb), width = Width, height = Height };
    }

    [Theory]
    [InlineData("open-vision-banana-4b")]
    [InlineData("open-vision-banana-9b")]
    public async Task ADetectRequestOnOpenVisionBananaIsA501NamingTheModel(string model)
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model, request = new { image = Image(), mode = "Detect", prompt = "car" } });

        Assert.Equal(HttpStatusCode.NotImplemented, response.StatusCode);
        Assert.Contains(model, await response.Content.ReadAsStringAsync());
    }

    [Theory]
    [InlineData("open-vision-banana-4b")]
    [InlineData("open-vision-banana-9b")]
    public async Task ASegmentRequestWithNoClassNamesIsA400(string model)
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model, request = new { image = Image(), mode = "Segment", prompt = " , " } });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("comma-separated", await response.Content.ReadAsStringAsync());
    }

    [Theory]
    [InlineData("open-vision-banana-4b")]
    [InlineData("open-vision-banana-9b")]
    public async Task ASegmentRequestWithNoPromptIsA400(string model)
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model, request = new { image = Image(), mode = "Segment" } });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("comma-separated", await response.Content.ReadAsStringAsync());
    }

    [Theory]
    [InlineData("open-vision-banana-4b")]
    [InlineData("open-vision-banana-9b")]
    public async Task ASegmentRequestWithMoreClassesThanThePaletteIsA400(string model)
    {
        // 300 names: above the palette (200) and the 254 classes a label byte can hold, so every build refuses it.
        string prompt = string.Join(',', Enumerable.Range(0, 300).Select(i => $"class{i}"));
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model, request = new { image = Image(), mode = "Segment", prompt } });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("Name between 1 and", await response.Content.ReadAsStringAsync());
    }

    [Theory]
    [InlineData("open-vision-banana-4b")]
    [InlineData("open-vision-banana-9b")]
    public async Task ASegmentRequestWithNoCheckpointIsA400NamingTheCheckpoint(string model)
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model, request = new { image = Image(), mode = "Segment", prompt = "person,car" } });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("No checkpoint found", await response.Content.ReadAsStringAsync());
    }
}
