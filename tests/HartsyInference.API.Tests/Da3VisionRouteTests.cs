using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using HartsyInference.Tests;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Depth Anything 3 over HTTP: the refusals before any model loads, and (with <c>HARTSY_DA3_WEIGHTS</c> set to the SMALL checkpoint) one image and two views answered on CPU:
/// relative depth at the image's own size and a camera in its pixels.</summary>
public sealed class Da3VisionRouteTests : IAsyncLifetime
{
    private const string WeightsVariable = "HARTSY_DA3_WEIGHTS";
    private const int Width = 64, Height = 48;

    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference();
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
    }

    private static object Image(int shift = 0, int width = Width)
    {
        byte[] rgb = new byte[width * Height * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)((i * 7 + i / (width * 3) * 5 + shift) % 251);
        return new { rgb = Convert.ToBase64String(rgb), width, height = Height };
    }

    private static string? ModelPath => Environment.GetEnvironmentVariable(WeightsVariable);

    [Fact]
    public async Task ViewsOfDifferentSizesAreA400BeforeAnyLoad()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision/sequence",
            new { model = "da3-s", request = new { images = new[] { Image(), Image(width: 40) }, mode = "Depth", kind = "Views" } });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("share one size", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task MetricDepthOnDepthAnything3IsA501()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model = "da3-s", request = new { image = Image(), mode = "MetricDepth" } });

        Assert.Equal(HttpStatusCode.NotImplemented, response.StatusCode);
    }

    [RealWeightsFact(WeightsVariable)]
    public async Task OneImageReturnsRelativeDepthAndACamera()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model = "da3-s", modelPath = ModelPath, request = new { image = Image(), mode = "Depth" } });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using JsonDocument body = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        AssertResult(body.RootElement);
    }

    [RealWeightsFact(WeightsVariable)]
    public async Task TwoViewsReturnOneResultEach()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision/sequence", new
        {
            model = "da3-s", modelPath = ModelPath,
            request = new { images = new[] { Image(), Image(shift: 40) }, mode = "Depth", kind = "Views" },
        });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using JsonDocument body = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        JsonElement[] views = [.. body.RootElement.GetProperty("views").EnumerateArray()];
        Assert.Equal(2, views.Length);
        foreach (JsonElement view in views) AssertResult(view);
    }

    private static void AssertResult(JsonElement result)
    {
        JsonElement depthMap = result.GetProperty("depthMap");
        Assert.Equal("Relative", depthMap.GetProperty("kind").GetString(), ignoreCase: true);
        JsonElement values = depthMap.GetProperty("values");
        Assert.Equal([Height, Width], values.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()));
        byte[] data = Convert.FromBase64String(values.GetProperty("data").GetString()!);
        Assert.Equal(Width * Height * 4, data.Length);
        for (int i = 0; i < data.Length; i += 4) Assert.True(BitConverter.ToSingle(data, i) > 0);
        JsonElement camera = result.GetProperty("camera");
        Assert.Equal(Width / 2.0, camera.GetProperty("cx").GetDouble(), 6);
        Assert.Equal(Width, camera.GetProperty("width").GetInt32());
        Assert.Equal(12, camera.GetProperty("worldToCamera").GetArrayLength());
    }
}
