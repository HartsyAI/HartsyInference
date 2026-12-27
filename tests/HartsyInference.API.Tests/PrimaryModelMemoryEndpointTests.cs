using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.Tests;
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

    [RealWeightsFact("HARTSY_HY3D_SHAPE")]
    [Trait("Category", "Integration")]
    public async Task ShapeGridAndBudgetAgreeBetweenMemoryPlanMeshPlanAndExecution()
    {
        string modelPath = Environment.GetEnvironmentVariable("HARTSY_HY3D_SHAPE")!;
        string? folder = Path.GetFileName(Path.GetDirectoryName(Path.GetFullPath(modelPath)));
        string model = folder is "hunyuan3d" or "hunyuan3d-fast" or "hunyuan3d-mv" or "hunyuan3d-turbo"
            ? folder : "hunyuan3d-mini";
        await using WebApplication app = CreateServer();
        using HttpClient http = await ConnectAsync(app);
        object image = new { width = 4, height = 4, rgb = Convert.ToBase64String(new byte[48]) };
        const int gridResolution = 16;
        object memory = new { ramLimit = "1MiB" };
        using HttpResponseMessage preview = await http.PostAsJsonAsync("/v1/native/memory/plan",
            new { model, modelPath, modality = "Mesh", gridResolution, memory });
        Assert.Equal(HttpStatusCode.OK, preview.StatusCode);
        JsonElement result = await preview.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("Infeasible", result.GetProperty("verdict").GetString());
        string reason = result.GetProperty("reason").GetString()!;
        Assert.Contains("configured limit", reason);
        JsonElement host = result.GetProperty("host");
        Assert.Equal(gridResolution, host.GetProperty("mesh").GetProperty("gridResolution").GetInt32());
        long minimum = host.GetProperty("mesh").GetProperty("requiredBytes").GetInt64();
        Assert.True(minimum > host.GetProperty("load").GetProperty("requiredBytes").GetInt64());

        object body = new { model, modelPath, request = new { image, gridResolution, memory } };
        using HttpResponseMessage plan = await http.PostAsJsonAsync("/v1/native/mesh/plan", body);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, plan.StatusCode);
        JsonElement mesh = (await plan.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("memory");
        Assert.Equal(reason, mesh.GetProperty("reason").GetString());
        Assert.Equal(minimum, mesh.GetProperty("host").GetProperty("mesh").GetProperty("requiredBytes").GetInt64());
        using HttpResponseMessage generation = await http.PostAsJsonAsync("/v1/native/mesh", body);
        Assert.Equal(HttpStatusCode.BadRequest, generation.StatusCode);
        JsonElement error = (await generation.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");
        Assert.Equal(reason, error.GetProperty("message").GetString());

        // One competing byte changes an exact fit of the private minimum into a transient refusal.
        InferenceEngine engine = Assert.IsType<InferenceEngine>(app.Services.GetRequiredService<IInferenceEngine>());
        engine.HostMemoryProbe = () => new HostMemoryReading(32L << 30, minimum, minimum);
        using (MemoryReservation concurrent = MemoryReservation.Acquire([new MemoryClaim("commit", 1, minimum)]))
        {
            using HttpResponseMessage pending = await http.PostAsJsonAsync("/v1/native/memory/plan",
                new { model, modelPath, modality = "Mesh", gridResolution });
            JsonElement forecast = await pending.Content.ReadFromJsonAsync<JsonElement>();
            JsonElement load = forecast.GetProperty("host").GetProperty("load");
            Assert.True(load.GetProperty("blockedByReservation").GetBoolean());
            Assert.Equal(minimum - 1, load.GetProperty("commitAvailableBytes").GetInt64());
            using HttpResponseMessage busy = await http.PostAsJsonAsync("/v1/native/mesh",
                new { model, modelPath, request = new { image, gridResolution } });
            Assert.Equal(HttpStatusCode.ServiceUnavailable, busy.StatusCode);
            JsonElement failure = (await busy.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");
            Assert.Equal(forecast.GetProperty("reason").GetString(), failure.GetProperty("message").GetString());
        }
        using HttpResponseMessage released = await http.PostAsJsonAsync("/v1/native/memory/plan",
            new { model, modelPath, modality = "Mesh", gridResolution });
        Assert.Equal("Unknown", (await released.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("verdict").GetString());

        // A missing image and an invalid grid must produce a plan with issues, even when the header is present.
        using HttpResponseMessage invalid = await http.PostAsJsonAsync("/v1/native/mesh/plan",
            new { model, modelPath, request = new { gridResolution = 1536 } });
        Assert.Equal(HttpStatusCode.UnprocessableEntity, invalid.StatusCode);
        JsonElement issues = (await invalid.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("issues");
        Assert.Contains(issues.EnumerateArray(), issue => issue.TryGetProperty("field", out JsonElement field)
            && field.GetString() == "GridResolution");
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
