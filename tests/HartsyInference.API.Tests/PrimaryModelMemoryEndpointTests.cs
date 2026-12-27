using System.Net;
using System.Net.Http.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Native and compatible HTTP contracts must preserve policy before resolving a backend for inference.</summary>
public sealed class PrimaryModelMemoryEndpointTests
{
    [Fact]
    public async Task CpuRestrictionReachesEveryVisionAndEmbeddingRoute()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        await using WebApplication app = builder.Build();
        app.MapHartsyInferenceEndpoints();
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        using HttpClient http = new() { BaseAddress = new Uri(address) };

        object memory = new { cpuCompute = "off" };
        object image = new { width = 1, height = 1, rgb = "AQID" };
        object[] images = [image, image];
        const string model = "no-such-checkpoint-primary-policy";
        await Denied("/v1/embeddings", new { model, input = "a", hartsy = new { memory } });
        await Denied("/v1/native/embeddings", new { model, request = new { input = new[] { "a" }, memory } });
        await Denied("/v1/native/vision", new { model, request = new { mode = "Embed", image, memory } });
        await Denied("/v1/native/vision/sequence", new { model, request = new { mode = "Depth", kind = "Views", images, memory } });
        await Denied("/v1/native/vision/sequence", new { model, request = new { mode = "MetricDepth", kind = "Frames", images, fps = 24, memory } });
        await Denied("/v1/native/memory/plan", new { model, modality = "Embedding", memory });
        await Denied("/v1/native/memory/plan", new { model, modality = "Vision", width = 1, height = 1, memory });

        async Task Denied(string route, object body)
        {
            using HttpResponseMessage response = await http.PostAsJsonAsync(route, body);
            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            Assert.Contains("CPU execution is disabled", await response.Content.ReadAsStringAsync());
        }
    }
}
