using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using HartsyInference.Core.Imaging;
using HartsyInference.Tests;
using HartsyInference.Vision.Codec;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>The BiRefNet ids over HTTP on CPU: each id's own checkpoint (<c>BIREFNET_GENERAL_PATH</c>, <c>BIREFNET_LUCIDA_PATH</c>, <c>BIREFNET_V2LITE_PATH</c>) answers
/// both cutout modes with an RGBA image at the input's size.</summary>
public sealed class BiRefNetVisionRouteTests : IAsyncLifetime
{
    private const int Width = 96, Height = 64;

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
        _http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(15) };
    }

    public async Task DisposeAsync()
    {
        _http?.Dispose();
        if (_app is not null) await _app.DisposeAsync();
    }

    [RealWeightsFact("BIREFNET_GENERAL_PATH")]
    public Task General_AnswersBothCutoutModes() => AnswersBothCutoutModes("birefnet", "BIREFNET_GENERAL_PATH");

    [RealWeightsFact("BIREFNET_LUCIDA_PATH")]
    public Task Lucida_AnswersBothCutoutModes() => AnswersBothCutoutModes("birefnet-lucida", "BIREFNET_LUCIDA_PATH");

    [RealWeightsFact("BIREFNET_V2LITE_PATH")]
    public Task V2Lite_AnswersBothCutoutModes() => AnswersBothCutoutModes("birefnet-v2-lite-dis5k", "BIREFNET_V2LITE_PATH");

    private async Task AnswersBothCutoutModes(string model, string variable)
    {
        byte[] rgb = new byte[Width * Height * 3];
        for (int i = 0; i < rgb.Length; i++)
        {
            int x = i / 3 % Width, y = i / 3 / Width;
            rgb[i] = (byte)(x is > 30 and < 66 && y is > 12 and < 52 ? 220 - i % 3 * 80 : 70 + y / 2);
        }

        JsonElement matting = await PostAsync("Matting"), cutout = await PostAsync("BackgroundRemoval");

        DecodedPng matted = Image(matting), removed = Image(cutout);
        Assert.Equal((Width, Height), (matted.Width, matted.Height));
        Assert.Equal(rgb, matted.Rgb);
        Assert.True(matted.Alpha![32 * Width + 48] > 200 && matted.Alpha[0] < 50);
        Assert.Equal([Height, Width], matting.GetProperty("matte").GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()));
        Assert.Equal(matted.Alpha, removed.Alpha);

        async Task<JsonElement> PostAsync(string mode)
        {
            HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision", new
            {
                model, modelPath = Environment.GetEnvironmentVariable(variable),
                request = new { image = new { rgb = Convert.ToBase64String(rgb), width = Width, height = Height }, mode },
            });
            string body = await response.Content.ReadAsStringAsync();
            Assert.True(response.StatusCode == HttpStatusCode.OK, body);
            return JsonDocument.Parse(body).RootElement;
        }

        static DecodedPng Image(JsonElement result) => PngDecoder.DecodeWithAlpha(Convert.FromBase64String(result.GetProperty("image").GetString()!));
    }
}
