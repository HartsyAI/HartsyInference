using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Depth Anything 3 over HTTP: the refusals before any model loads, and (with <c>HARTSY_DA3_WEIGHTS</c> set to the SMALL checkpoint) one image and two views answered on CPU:
/// relative depth at the image's own size and a camera in its pixels.</summary>
[Collection("NativeMemoryAdmission")]
public sealed class Da3VisionRouteTests : IAsyncLifetime
{
    private const string WeightsVariable = "HARTSY_DA3_WEIGHTS";
    private const string MonoVariable = "HARTSY_DA3_MONO_WEIGHTS", MetricVariable = "HARTSY_DA3_METRIC_WEIGHTS";
    private const int Width = 64, Height = 48;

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

    private InferenceEngine Engine => Assert.IsType<InferenceEngine>(_app!.Services.GetRequiredService<IInferenceEngine>());

    private async Task<JsonElement> Forecast(string model, string modelPath, int batch, object? memory = null,
        int width = Width, int height = Height)
    {
        using HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/memory/plan",
            new { model, modelPath, modality = "Vision", width, height, batch, memory });
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        return await response.Content.ReadFromJsonAsync<JsonElement>();
    }

    [Fact]
    public async Task MemoryShapeOnlyPayloadIsRejectedOnBothRoutesWithoutExposingThePath()
    {
        string modelPath = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.safetensors");
        try
        {
            using (BinaryWriter writer = new(File.Create(modelPath)))
            {
                byte[] header = """{"model.backbone.pretrained.cls_token":{"dtype":"F32","shape":[1,1,384],"data_offsets":[0,0]}}"""u8.ToArray();
                writer.Write((long)header.Length);
                writer.Write(header);
                writer.Write(0);
            }
            const string model = "da3-s";
            using HttpResponseMessage preview = await _http.PostAsJsonAsync("/v1/native/memory/plan",
                new { model, modelPath, modality = "Vision", width = Width, height = Height });
            using HttpResponseMessage run = await _http.PostAsJsonAsync("/v1/native/vision",
                new { model, modelPath, request = new { image = Image(), mode = "Depth" } });
            foreach (HttpResponseMessage response in new[] { preview, run })
            {
                Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
                string error = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error").GetProperty("message").GetString()!;
                Assert.Contains("Invalid DA3 checkpoint", error);
                Assert.DoesNotContain(Path.GetFileName(modelPath), error);
            }
            Assert.Equal(0, Engine.VisionInternal.CachedModelCount);
        }
        finally { File.Delete(modelPath); }
    }

    [Fact]
    public async Task MemoryRandomWeightsAdmissionMatchesBothVisionRoutes()
    {
        string path = Da3RandomWeights.SmallCheckpoint();
        long one = await CheckMinimum("da3-s", path, 1);
        long two = await CheckMinimum("da3-s", path, 2);
        Assert.True(two > one);
    }

    [RealWeightsFact(WeightsVariable)]
    [Trait("Category", "Integration")]
    public async Task MemorySmallAdmissionMatchesBothVisionRoutes()
    {
        long one = await CheckMinimum("da3-s", ModelPath!, 1);
        long two = await CheckMinimum("da3-s", ModelPath!, 2);
        Assert.True(two > one);
    }

    [RealWeightsFact(MonoVariable)]
    [Trait("Category", "Integration")]
    public async Task MemoryMonoLargeMatchesSingleImageAdmission() =>
        await CheckMinimum("da3-mono-l", Environment.GetEnvironmentVariable(MonoVariable)!, 1);

    [RealWeightsFact(MetricVariable)]
    [Trait("Category", "Integration")]
    public async Task MemoryMetricLargeMatchesSingleImageAdmission() =>
        await CheckMinimum("da3-metric-l", Environment.GetEnvironmentVariable(MetricVariable)!, 1);

    private async Task<long> CheckMinimum(string model, string modelPath, int batch)
    {
        Engine.HostMemoryProbe = () => new HostMemoryReading(32L << 30, 16L << 30, 16L << 30);
        JsonElement preview = await Forecast(model, modelPath, batch);
        Assert.Equal("Unknown", preview.GetProperty("verdict").GetString());
        JsonElement host = preview.GetProperty("host");
        JsonElement work = host.GetProperty("vision");
        Assert.Equal(batch, work.GetProperty("views").GetInt32());
        Assert.Equal(504, work.GetProperty("processedWidth").GetInt32());
        Assert.Equal(378, work.GetProperty("processedHeight").GetInt32());
        Assert.False(string.IsNullOrWhiteSpace(work.GetProperty("phase").GetString()));
        long workspace = work.GetProperty("workspaceBytes").GetInt64();
        long minimum = work.GetProperty("requiredBytes").GetInt64();
        Assert.True(workspace > 0);
        Assert.True(minimum >= workspace);
        Assert.False(host.GetProperty("load").GetProperty("cached").GetBoolean());

        async Task Refuse(long limit, string verdict, HttpStatusCode status)
        {
            object memory = new { ramLimit = limit.ToString(System.Globalization.CultureInfo.InvariantCulture) };
            JsonElement fit = await Forecast(model, modelPath, batch, memory);
            Assert.Equal(verdict, fit.GetProperty("verdict").GetString());
            Assert.Equal(minimum, fit.GetProperty("host").GetProperty("vision").GetProperty("requiredBytes").GetInt64());
            bool metric = model == "da3-metric-l";
            object request = batch == 1
                ? new { image = Image(), mode = metric ? "MetricDepth" : "Depth", focalLengthPx = metric ? 50.0 : (double?)null, memory }
                : new { images = new[] { Image(), Image(40) }, mode = "Depth", kind = "Views", memory };
            string route = batch == 1 ? "/v1/native/vision" : "/v1/native/vision/sequence";
            using HttpResponseMessage rejected = await _http.PostAsJsonAsync(route, new { model, modelPath, request });
            Assert.Equal(status, rejected.StatusCode);
            JsonElement failure = (await rejected.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");
            if (status == HttpStatusCode.BadRequest)
                Assert.Equal(fit.GetProperty("reason").GetString(), failure.GetProperty("message").GetString());
            Assert.Equal(0, Engine.VisionInternal.CachedModelCount);
        }

        // The known allocations alone exceed the first cap. Fitting them does not certify the full forward.
        await Refuse(minimum - 1, "Infeasible", HttpStatusCode.BadRequest);
        await Refuse(16L << 30, "Unknown", HttpStatusCode.NotImplemented);
        return minimum;
    }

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

    [Fact]
    public async Task MetricDepthOnTheMetricModelNeedsAFocalLength_A400BeforeAnyLoad()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model = "da3-metric-l", request = new { image = Image(), mode = "MetricDepth" } });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("focal length", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task DepthModeOnTheMetricModelIsA501_ItGivesMetresViaMetricDepth()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model = "da3-metric-l", request = new { image = Image(), mode = "Depth" } });

        Assert.Equal(HttpStatusCode.NotImplemented, response.StatusCode);
    }

    [Fact]
    public async Task ViewsOnASingleViewModelAreA501()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision/sequence",
            new { model = "da3-mono-l", request = new { images = new[] { Image(), Image() }, mode = "Depth", kind = "Views" } });

        Assert.Equal(HttpStatusCode.NotImplemented, response.StatusCode);
    }

    [RealWeightsFact(MonoVariable)]
    public async Task MonoReturnsRelativeDepthWithASkyMaskAndNoCamera()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model = "da3-mono-l", modelPath = Environment.GetEnvironmentVariable(MonoVariable), request = new { image = Image(), mode = "Depth" } });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using JsonDocument body = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        JsonElement depthMap = body.RootElement.GetProperty("depthMap");
        Assert.Equal("Relative", depthMap.GetProperty("kind").GetString(), ignoreCase: true);
        Assert.Equal([Height, Width], depthMap.GetProperty("validMask").GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()));
        Assert.True(!body.RootElement.TryGetProperty("camera", out JsonElement camera) || camera.ValueKind == JsonValueKind.Null);
    }

    [RealWeightsFact(MetricVariable)]
    public async Task MetricReturnsMetresWithTheFocalLengthGiven()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/vision", new
        {
            model = "da3-metric-l", modelPath = Environment.GetEnvironmentVariable(MetricVariable),
            request = new { image = Image(), mode = "MetricDepth", focalLengthPx = 60.0 },
        });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using JsonDocument body = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        Assert.Equal("MetricMeters", body.RootElement.GetProperty("depthMap").GetProperty("kind").GetString(), ignoreCase: true);
        Assert.Equal(60.0, body.RootElement.GetProperty("camera").GetProperty("fx").GetDouble());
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

    // The success path on random SMALL-shaped weights, so it runs on CI: a 144x4 image comes back in its own size with intrinsics scaled to it.
    [Fact]
    public async Task RandomWeights_OneImageAndTwoViewsComeBackSourceSized()
    {
        object Stripes(int shift)
        {
            byte[] rgb = new byte[144 * 4 * 3];
            for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)((i / 3 % 144 * 255 / 144 + shift + i % 3 * 60 + i / (3 * 144) * 40) % 256);
            return new { rgb = Convert.ToBase64String(rgb), width = 144, height = 4 };
        }

        const string model = "da3-s";
        string modelPath = Da3RandomWeights.SmallCheckpoint();
        using HttpResponseMessage one = await _http.PostAsJsonAsync("/v1/native/vision",
            new { model, modelPath, request = new { image = Stripes(0), mode = "Depth" } });
        Assert.Equal(HttpStatusCode.OK, one.StatusCode);
        JsonElement warm = (await Forecast(model, modelPath, 2, width: 144, height: 4)).GetProperty("host");
        Assert.True(warm.GetProperty("load").GetProperty("cached").GetBoolean());
        JsonElement work = warm.GetProperty("vision");
        Assert.Equal(504, work.GetProperty("processedWidth").GetInt32());
        Assert.Equal(14, work.GetProperty("processedHeight").GetInt32());
        Assert.Equal(2, work.GetProperty("views").GetInt32());
        using HttpResponseMessage two = await _http.PostAsJsonAsync("/v1/native/vision/sequence", new
        {
            model, modelPath,
            request = new { images = new[] { Stripes(0), Stripes(37) }, mode = "Depth", kind = "Views", memory = new { retention = "unload" } },
        });

        Assert.Equal(HttpStatusCode.OK, two.StatusCode);
        Assert.Equal(0, Engine.VisionInternal.CachedModelCount);
        JsonElement cold = (await Forecast(model, modelPath, 2, width: 144, height: 4)).GetProperty("host");
        Assert.False(cold.GetProperty("load").GetProperty("cached").GetBoolean());
        Assert.True(cold.GetProperty("vision").GetProperty("requiredBytes").GetInt64() > work.GetProperty("requiredBytes").GetInt64());
        using JsonDocument oneBody = JsonDocument.Parse(await one.Content.ReadAsStringAsync());
        using JsonDocument twoBody = JsonDocument.Parse(await two.Content.ReadAsStringAsync());
        AssertResult(oneBody.RootElement, 144, 4);
        JsonElement[] views = [.. twoBody.RootElement.GetProperty("views").EnumerateArray()];
        Assert.Equal(2, views.Length);
        foreach (JsonElement view in views) AssertResult(view, 144, 4);
    }

    private static void AssertResult(JsonElement result, int width = Width, int height = Height)
    {
        JsonElement depthMap = result.GetProperty("depthMap");
        Assert.Equal("Relative", depthMap.GetProperty("kind").GetString(), ignoreCase: true);
        JsonElement values = depthMap.GetProperty("values");
        Assert.Equal([height, width], values.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()));
        byte[] data = Convert.FromBase64String(values.GetProperty("data").GetString()!);
        Assert.Equal(width * height * 4, data.Length);
        for (int i = 0; i < data.Length; i += 4) Assert.True(BitConverter.ToSingle(data, i) > 0);
        JsonElement camera = result.GetProperty("camera");
        Assert.Equal(width / 2.0, camera.GetProperty("cx").GetDouble(), 6);
        Assert.Equal(height / 2.0, camera.GetProperty("cy").GetDouble(), 6);
        Assert.Equal(width, camera.GetProperty("width").GetInt32());
        Assert.Equal(12, camera.GetProperty("worldToCamera").GetArrayLength());
    }
}
