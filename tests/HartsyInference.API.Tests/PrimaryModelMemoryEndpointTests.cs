using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using HartsyInference.Engine.Planning.Memory;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Native and compatible HTTP contracts must preserve policy before resolving a backend for inference.</summary>
public sealed class PrimaryModelMemoryEndpointTests
{
    private static WebApplication CreateServer(MemoryPolicy? memory = null)
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options =>
        {
            options.Backend = "cpu";
            options.Memory = memory;
        });
        WebApplication app = builder.Build();
        app.MapHartsyInferenceEndpoints();
        return app;
    }

    private static async Task<HttpClient> ConnectAsync(WebApplication app)
    {
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        return new HttpClient { BaseAddress = new Uri(address) };
    }

    [Fact]
    public async Task CpuRestrictionReachesEveryVisionAndEmbeddingRoute()
    {
        await using WebApplication app = CreateServer();
        using HttpClient http = await ConnectAsync(app);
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

    [Fact]
    public async Task UnprofiledVisionKeepsTheServerRamLimitAndReportsUnknownInPreview()
    {
        await using WebApplication app = CreateServer(new() { RamLimit = "1GiB" });
        using HttpClient http = await ConnectAsync(app);
        const string model = "no-such-checkpoint-primary-policy";
        object memory = new { ramLimit = "auto", ramReserve = "0", vramLimit = "1GiB", vramReserve = "128MiB" };
        object image = new { width = 1, height = 1, rgb = "AQID" };
        object[] images = [image, image];
        using HttpResponseMessage preview = await http.PostAsJsonAsync("/v1/native/memory/plan",
            new { model, modality = "Vision", width = 1, height = 1, memory });
        Assert.Equal(HttpStatusCode.OK, preview.StatusCode);
        JsonElement result = await preview.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("Unknown", result.GetProperty("verdict").GetString(), ignoreCase: true);
        string reason = result.GetProperty("reason").GetString()!;
        Assert.Contains("memory profile", reason);
        await Unsupported("/v1/native/vision", new { mode = "Embed", image, memory });
        await Unsupported("/v1/native/vision/sequence", new { mode = "Depth", kind = "Views", images, memory });
        await Unsupported("/v1/native/vision/sequence", new { mode = "MetricDepth", kind = "Frames", images, fps = 24, memory });

        async Task Unsupported(string route, object request)
        {
            using HttpResponseMessage response = await http.PostAsJsonAsync(route, new { model, request });
            Assert.Equal(HttpStatusCode.NotImplemented, response.StatusCode);
            Assert.Contains(reason, await response.Content.ReadAsStringAsync());
        }
    }

    [Fact]
    public async Task VisionBudgetSyntaxIsCheckedByTheEngineInBothPreviewAndExecution()
    {
        await using WebApplication app = CreateServer();
        using HttpClient http = await ConnectAsync(app);
        const string model = "no-such-checkpoint-primary-policy";
        object image = new { width = 1, height = 1, rgb = "AQID" };
        foreach (string field in new[] { "ramLimit", "ramReserve", "vramLimit", "vramReserve" })
        {
            Dictionary<string, string> memory = new() { [field] = "not-a-size" };
            await Invalid("/v1/native/memory/plan", new { model, modality = "Vision", width = 1, height = 1, memory });
            await Invalid("/v1/native/vision", new { model, request = new { mode = "Embed", image, memory } });
        }

        async Task Invalid(string route, object body)
        {
            using HttpResponseMessage response = await http.PostAsJsonAsync(route, body);
            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            Assert.Contains("Invalid memory size", await response.Content.ReadAsStringAsync());
        }
    }
}
