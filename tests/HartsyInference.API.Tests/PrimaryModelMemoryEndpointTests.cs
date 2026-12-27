using System.Net;
using System.Net.Http.Json;
using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Native and compatible HTTP contracts must preserve policy before resolving a backend for inference.</summary>
[Collection("NativeMemoryAdmission")]
public sealed class PrimaryModelMemoryEndpointTests
{
    private static WebApplication CreateServer(MemoryPolicy? memory = null, IInferenceEngine? engine = null)
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options =>
        {
            options.Backend = "cpu";
            options.Memory = memory;
        });
        if (engine is not null) builder.Services.AddSingleton(engine);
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

    private static async Task<JsonElement> PostP3SamAsync(HttpClient http, string route, object body, HttpStatusCode status)
    {
        using HttpResponseMessage response = await http.PostAsJsonAsync("/v1/native/" + route, body);
        Assert.Equal(status, response.StatusCode);
        return await response.Content.ReadFromJsonAsync<JsonElement>();
    }

    [Theory]
    [InlineData("hunyuan3d")]
    [InlineData("hunyuan3d-part")]
    public void P3SamAndShapeCpuIgnoreOnlyGpuBudgets(string id)
    {
        MemoryPolicy server = new() { VramLimit = "1MiB" };
        MemoryPolicy request = new() { VramReserve = "12GiB" };
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = server });
        MemoryEstimationService planner = (MemoryEstimationService)engine.MemoryEstimation;
        ModelSpec spec = new() { Requested = id, Modality = Modality.Mesh };
        planner.AssessMesh(spec, new MeshRequest { Memory = request }, null, out bool requiresFit);
        Assert.False(requiresFit);
        MemoryPolicy effective = MeshService.ForMeshBackend(id, MemoryPolicy.Resolve(server, request), cpu: true);
        Assert.Null(effective.VramLimit);
        Assert.Null(effective.VramReserve);
        HostMemoryReading machine = new(8L << 30, 4L << 30, 4L << 30);
        foreach (bool cached in new[] { false, true })
        {
            using MemoryReservation? lease = id == "hunyuan3d-part"
                ? new P3SamHostProfile(1024, 1024, 2048).Reserve(machine, effective, default, cached, cpu: true)
                : new Hunyuan3DHostProfile(1024, 1024).Reserve(machine, effective, default, cached);
        }
        MemoryPolicy host = MeshService.ForMeshBackend(id, request with { RamLimit = "1MiB" }, cpu: true);
        Assert.Equal("1MiB", host.RamLimit);
        Assert.Equal(request, MeshService.ForMeshBackend(id, request, cpu: false));
    }

    [Fact]
    public void P3SamAutoTreatsWholeCardSampleAsAdvisoryButEnforcesHostShortage()
    {
        MemoryEstimate estimate = MeshMemoryProfile.Estimate("hunyuan3d-part", new MeshRequest())!;
        MemoryFit device = MeshMemoryProfile.Judge(estimate, 2L << 30, VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Infeasible, device.Verdict);
        P3SamHostProfile profile = new(1024, 1024, 2048);
        HostMemoryReading room = new(8L << 30, 4L << 30, 4L << 30);
        MemoryFit host = profile.Preview(room, new(), VramTier.Auto, cached: false, cpu: false);
        MemoryFit auto = MemoryEstimationService.PartFit(host, device, deviceBound: false);
        Assert.Equal(MemoryFitVerdict.Unknown, auto.Verdict);
        Assert.Same(estimate, auto.Estimate);
        Assert.Same(host.Host, auto.Host);
        Assert.Equal(MemoryFitVerdict.Infeasible, MemoryEstimationService.PartFit(host, device, deviceBound: true).Verdict);
        MemoryFit shortHost = profile.Preview(room with { AvailableBytes = 0 }, new(), VramTier.Auto, cached: false, cpu: false);
        Assert.Equal(MemoryFitVerdict.Infeasible, MemoryEstimationService.PartFit(shortHost, device, deviceBound: false).Verdict);
    }

    [Fact]
    public void P3SamBoundedDeviceRechecksLiveRoomAfterTheGate()
    {
        IBackend backend = DispatchProxy.Create<IBackend, MeshGpu>();
        MeshGpu gpu = (MeshGpu)backend;
        using InferenceEngine engine = new(backend, "cuda:40224");
        MemoryEstimationService planner = (MemoryEstimationService)engine.MemoryEstimation;
        MemoryPolicy limits = new() { VramLimit = "9GiB", VramReserve = "1GiB" };
        MeshRequest request = new() { Memory = limits };
        ModelSpec spec = new() { Requested = "hunyuan3d-part", Modality = Modality.Mesh };
        Assert.Equal(MemoryFitVerdict.Resident, planner.AssessMesh(spec, request).Verdict);
        using IDisposable gate = MeshDeviceLease.Acquire(backend, default);
        gpu.Free = 0;
        Assert.Throws<HartsyInferenceException>(() => planner.RecheckPartDevice(request, limits));
        gpu.Free = null;
        Assert.Throws<NotSupportedException>(() => planner.RecheckPartDevice(request, limits));
        gpu.Free = 8L << 30;
        planner.RecheckPartDevice(request, limits);
    }

    public class MeshGpu : DispatchProxy
    {
        public long? Free { get; set; } = 8L << 30;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Cuda(40224),
            "get_DeviceKey" => "cuda:40224",
            "get_StepGraphSupported" => false,
            "GetVramInfo" => (Free ?? throw new NotSupportedException(), 10L << 30),
            "FreeActivations" or "TrimMemoryPool" or "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }

    [Fact]
    public async Task P3SamStreamUsesHttpBeforeProgressAndSseAfterProgress()
    {
        IInferenceEngine engine = DispatchProxy.Create<IInferenceEngine, MeshStreamEngine>();
        await using WebApplication app = CreateServer(engine: engine);
        using HttpClient http = await ConnectAsync(app);
        object body = new { model = "hunyuan3d-part", modelPath = Path.GetTempPath(), request = new { } };
        JsonElement blocked = await PostP3SamAsync(http, "mesh/stream", body, HttpStatusCode.ServiceUnavailable);
        Assert.Equal("Pending commit", blocked.GetProperty("error").GetProperty("message").GetString());

        ((MeshStreamEngine)engine).Started = true;
        using HttpResponseMessage response = await http.PostAsJsonAsync("/v1/native/mesh/stream", body);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);
        string events = await response.Content.ReadAsStringAsync();
        Assert.StartsWith("event: progress\n", events);
        Assert.Contains("\n\nevent: error\n", events);
        Assert.DoesNotContain("event: complete", events);
        Assert.DoesNotContain("private-checkpoint", events);
    }

    public class MeshStreamEngine : DispatchProxy, IMeshService
    {
        public bool Started { get; set; }

        public Task<MeshResult> GenerateAsync(ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress = null,
            CancellationToken cancel = default)
        {
            if (Started)
            {
                progress?.Report(new StepPreview { Step = 1, TotalSteps = 2 });
                throw new HartsyInferenceException("Cannot load /private-checkpoint/model.safetensors");
            }
            throw new OutOfHostMemoryException("Pending commit") { BlockedByReservation = true };
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Mesh" => this,
            "get_BackendSelector" or "get_BackendDescription" => "cpu",
            "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task P3SamMissingAndMalformedCheckpointsDoNotExposeServerPaths(bool unrelated)
    {
        const string model = "hunyuan3d-part";
        DirectoryInfo folder = Directory.CreateTempSubdirectory("private-p3sam-");
        try
        {
            await using WebApplication app = CreateServer();
            using HttpClient http = await ConnectAsync(app);
            // An empty override keeps the result independent of any installed catalog weights.
            string modelPath = folder.FullName;
            object sceneMesh = new { format = "obj", data = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"u8.ToArray() };
            object body = new { model, modelPath, request = new { sceneMesh } };
            string absentPath = Path.Combine(modelPath, "absent");
            JsonElement missingPreview = await PostP3SamAsync(http, "memory/plan",
                new { model, modelPath = absentPath, modality = "Mesh" }, HttpStatusCode.BadRequest);
            Assert.DoesNotContain(folder.Name, missingPreview.GetRawText(), StringComparison.OrdinalIgnoreCase);
            object missingPath = new { model, modelPath = absentPath, request = new { sceneMesh } };
            foreach (string route in new[] { "mesh/plan", "mesh", "mesh/stream" })
            {
                JsonElement missing = await PostP3SamAsync(http, route, missingPath, HttpStatusCode.BadRequest);
                Assert.DoesNotContain(folder.Name, missing.GetRawText(), StringComparison.OrdinalIgnoreCase);
            }
            JsonElement emptyPlan = await PostP3SamAsync(http, "mesh/plan", body, HttpStatusCode.UnprocessableEntity);
            Assert.Contains(emptyPlan.GetProperty("issues").EnumerateArray(), i => i.GetProperty("severity").GetString() == "Error"
                && i.GetProperty("message").GetString() == MeshService.MissingPartCheckpoint);
            JsonElement emptyRun = await PostP3SamAsync(http, "mesh", body, HttpStatusCode.BadRequest);
            Assert.Equal(MeshService.MissingPartCheckpoint, emptyRun.GetProperty("error").GetProperty("message").GetString());
            object preview = new { model, modelPath, modality = "Mesh" };
            JsonElement absent = await PostP3SamAsync(http, "memory/plan", preview, HttpStatusCode.OK);
            Assert.Equal("Unknown", absent.GetProperty("verdict").GetString());
            Assert.False(absent.TryGetProperty("host", out JsonElement host) && host.ValueKind == JsonValueKind.Object);
            Assert.DoesNotContain(folder.Name, absent.GetRawText(), StringComparison.OrdinalIgnoreCase);
            object memory = new { ramLimit = "1MiB" };
            JsonElement unsupported = await PostP3SamAsync(http, "memory/plan", new { model, modelPath, modality = "Mesh", memory },
                HttpStatusCode.NotImplemented);
            string unsupportedReason = unsupported.GetProperty("error").GetProperty("message").GetString()!;
            Assert.Contains("cannot enforce", unsupportedReason);
            Assert.DoesNotContain(folder.Name, unsupportedReason, StringComparison.OrdinalIgnoreCase);
            JsonElement noWeights = await PostP3SamAsync(http, "mesh/plan", new { model, modelPath, request = new { sceneMesh, memory } },
                HttpStatusCode.UnprocessableEntity);
            Assert.Equal(unsupportedReason, noWeights.GetProperty("memory").GetProperty("reason").GetString());

            byte[] bytes = unrelated ? [2, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'}'] : [2];
            await File.WriteAllBytesAsync(Path.Combine(modelPath, "p3sam.safetensors"), bytes);
            JsonElement plan = await PostP3SamAsync(http, "mesh/plan", body, HttpStatusCode.UnprocessableEntity);
            JsonElement issue = plan.GetProperty("issues").EnumerateArray().Single(i =>
                i.GetProperty("code").GetString() == "mesh.model.unreadable");
            string message = issue.GetProperty("message").GetString()!;
            Assert.Contains("P3-SAM", message);
            Assert.DoesNotContain("config.yaml", message);
            Assert.DoesNotContain(folder.Name, plan.GetRawText(), StringComparison.OrdinalIgnoreCase);
            Assert.Equal("Unknown", plan.GetProperty("memory").GetProperty("verdict").GetString());
            JsonElement error = await PostP3SamAsync(http, "memory/plan", preview, HttpStatusCode.BadRequest);
            Assert.Equal(message, error.GetProperty("error").GetProperty("message").GetString());
            JsonElement generation = await PostP3SamAsync(http, "mesh", body, HttpStatusCode.BadRequest);
            Assert.Equal(message, generation.GetProperty("error").GetProperty("message").GetString());
            JsonElement stream = await PostP3SamAsync(http, "mesh/stream", body, HttpStatusCode.BadRequest);
            Assert.Equal(message, stream.GetProperty("error").GetProperty("message").GetString());
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    [RealWeightsFact("HARTSY_P3SAM", "HARTSY_P3SAM_INPUT")]
    [Trait("Category", "Integration")]
    public async Task P3SamCpuMinimumAndPendingCommitAgreeAcrossPreviewPlanAndGeneration()
    {
        const string model = "hunyuan3d-part";
        string modelPath = Environment.GetEnvironmentVariable("HARTSY_P3SAM")!;
        byte[] data = await File.ReadAllBytesAsync(Environment.GetEnvironmentVariable("HARTSY_P3SAM_INPUT")!);
        object sceneMesh = new { format = "glb", data };
        await using WebApplication app = CreateServer();
        using HttpClient http = await ConnectAsync(app);
        InferenceEngine engine = Assert.IsType<InferenceEngine>(app.Services.GetRequiredService<IInferenceEngine>());
        engine.HostMemoryProbe = () => new HostMemoryReading(32L << 30, 16L << 30, 16L << 30);

        Task<JsonElement> Preview(object? memory = null) => PostP3SamAsync(http, "memory/plan",
            new { model, modelPath, modality = "Mesh", memory }, HttpStatusCode.OK);
        JsonElement baseline = await Preview();
        Assert.Equal("Unknown", baseline.GetProperty("verdict").GetString());
        JsonElement host = baseline.GetProperty("host");
        JsonElement segmentation = host.GetProperty("segmentation");
        Assert.Equal(100_000, segmentation.GetProperty("pointCount").GetInt32());
        long workspace = segmentation.GetProperty("workspaceBytes").GetInt64();
        long minimum = segmentation.GetProperty("requiredBytes").GetInt64();
        Assert.True(workspace > 0);
        Assert.Equal(host.GetProperty("load").GetProperty("requiredBytes").GetInt64() + workspace, minimum);

        async Task AssertRefusal(object? memory, HttpStatusCode expected)
        {
            JsonElement preview = await Preview(memory);
            Assert.Equal("Infeasible", preview.GetProperty("verdict").GetString());
            string reason = preview.GetProperty("reason").GetString()!;
            Assert.Contains("P3-SAM mask prediction", reason);
            JsonElement load = preview.GetProperty("host").GetProperty("load");
            bool pending = expected == HttpStatusCode.ServiceUnavailable;
            Assert.Equal(pending, load.GetProperty("blockedByReservation").GetBoolean());
            if (pending)
                Assert.Equal(minimum - 1, load.GetProperty("commitAvailableBytes").GetInt64());
            else
                Assert.Contains("configured limit", reason);

            object body = new { model, modelPath, request = new { sceneMesh, memory } };
            JsonElement plan = await PostP3SamAsync(http, "mesh/plan", body, HttpStatusCode.UnprocessableEntity);
            JsonElement fit = plan.GetProperty("memory");
            Assert.Equal(reason, fit.GetProperty("reason").GetString());
            Assert.Equal(minimum, fit.GetProperty("host").GetProperty("segmentation").GetProperty("requiredBytes").GetInt64());
            JsonElement generation = await PostP3SamAsync(http, "mesh", body, expected);
            Assert.Equal(reason, generation.GetProperty("error").GetProperty("message").GetString());
            JsonElement stream = await PostP3SamAsync(http, "mesh/stream", body, expected);
            Assert.Equal(reason, stream.GetProperty("error").GetProperty("message").GetString());
        }

        // The weights fit. The workspace is one byte too large for the cap, then for live commit.
        await AssertRefusal(new { ramLimit = (minimum - 1).ToString(System.Globalization.CultureInfo.InvariantCulture) }, HttpStatusCode.BadRequest);
        engine.HostMemoryProbe = () => new HostMemoryReading(32L << 30, minimum, minimum);
        using (MemoryReservation concurrent = MemoryReservation.Acquire([new MemoryClaim("commit", 1, minimum)]))
            await AssertRefusal(null, HttpStatusCode.ServiceUnavailable);
        JsonElement released = await Preview();
        Assert.Equal("Unknown", released.GetProperty("verdict").GetString());
        Assert.False(released.GetProperty("host").GetProperty("load").GetProperty("blockedByReservation").GetBoolean());
    }

    [Fact]
    public async Task Dinov2PreviewReportsTheNativeImageBudgetAndMatchesServerLimitRefusal()
    {
        string modelPath = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.safetensors");
        try
        {
            long weights = WriteDinoHeader(modelPath);
            await using WebApplication app = CreateServer(new MemoryPolicy { RamLimit = "1MiB" });
            using HttpClient http = await ConnectAsync(app);
            InferenceEngine engine = Assert.IsType<InferenceEngine>(app.Services.GetRequiredService<IInferenceEngine>());
            engine.HostMemoryProbe = () => new HostMemoryReading(16L << 30, 8L << 30, 8L << 30);
            object memory = new { ramLimit = "2GiB", ramReserve = "128MiB", retention = "unload" };
            using HttpResponseMessage preview = await http.PostAsJsonAsync("/v1/native/memory/plan",
                new { model = "clip", modelPath, modality = "Vision", width = 2, height = 1, memory });
            Assert.Equal(HttpStatusCode.OK, preview.StatusCode);
            JsonElement fit = await preview.Content.ReadFromJsonAsync<JsonElement>();
            Assert.Equal("Infeasible", fit.GetProperty("verdict").GetString());
            string reason = fit.GetProperty("reason").GetString()!;
            Assert.Contains("DINOv2", reason);
            Assert.Contains("RAM limit", reason);
            JsonElement budget = fit.GetProperty("host").GetProperty("imageEmbedding");
            JsonElement shortfall = budget.GetProperty("shortfall");
            Assert.Equal("RAM limit", shortfall.GetProperty("resource").GetString());
            Assert.Equal(1L << 20, shortfall.GetProperty("availableBytes").GetInt64());
            Assert.Equal(budget.GetProperty("requiredBytes").GetInt64() - (1L << 20), shortfall.GetProperty("deficitBytes").GetInt64());
            Assert.False(shortfall.GetProperty("blockedByReservation").GetBoolean());
            Assert.False(budget.GetProperty("cached").GetBoolean());
            Assert.Equal(518, budget.GetProperty("imageSize").GetInt32());
            Assert.Equal(1370, budget.GetProperty("tokens").GetInt32());
            Assert.Equal("embedding", budget.GetProperty("peakPhase").GetString());
            Assert.Equal(128L << 20, budget.GetProperty("reserveBytes").GetInt64());
            Assert.Equal(0, budget.GetProperty("weightCopyBytes").GetInt64());
            long workspace = budget.GetProperty("workspaceBytes").GetInt64();
            Assert.True(workspace > 0);
            Assert.Equal(workspace, budget.GetProperty("commitBytes").GetInt64());
            Assert.Equal(weights + workspace, budget.GetProperty("requiredBytes").GetInt64());

            object image = new { width = 2, height = 1, rgb = new byte[6] };
            using HttpResponseMessage response = await http.PostAsJsonAsync("/v1/native/vision",
                new { model = "clip", modelPath, request = new { mode = "Embed", image, memory } });
            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            JsonElement error = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");
            Assert.Equal(reason, error.GetProperty("message").GetString());
            Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        }
        finally { File.Delete(modelPath); }
    }

    [Theory]
    [InlineData("dinov2")]
    [InlineData("dinov3-vitl16")]
    [InlineData("clip")]
    public async Task MalformedDinoCheckpointReturnsTheSameSanitizedClientError(string model)
    {
        string modelPath = Path.Combine(Path.GetTempPath(), $"private-{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteDinoHeader(modelPath, malformed: true);
            await using WebApplication app = CreateServer();
            using HttpClient http = await ConnectAsync(app);
            using HttpResponseMessage preview = await http.PostAsJsonAsync("/v1/native/memory/plan",
                new { model, modelPath, modality = "Vision", width = 1, height = 1 });
            object image = new { width = 1, height = 1, rgb = "AQID" };
            using HttpResponseMessage run = await http.PostAsJsonAsync("/v1/native/vision",
                new { model, modelPath, request = new { mode = "Embed", image } });
            Assert.Equal(HttpStatusCode.BadRequest, preview.StatusCode);
            Assert.Equal(HttpStatusCode.BadRequest, run.StatusCode);
            JsonElement error = (await preview.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");
            Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
            string message = error.GetProperty("message").GetString()!;
            Assert.Contains("DINO", message);
            Assert.DoesNotContain(Path.GetFileName(modelPath), message);
            Assert.DoesNotContain("embeddings.cls_token", message);
            JsonElement failure = (await run.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");
            Assert.Equal(message, failure.GetProperty("message").GetString());
        }
        finally { File.Delete(modelPath); }
    }

    // Leave the payload unpopulated. Even the valid inventory is refused before any model execution.
    private static long WriteDinoHeader(string path, bool malformed = false)
    {
        Dictionary<string, object> tensors = [];
        long offset = 0;
        void Add(string key, params int[] shape)
        {
            long start = offset;
            offset += shape.Aggregate(4L, (size, dimension) => size * dimension);
            tensors.Add(key, new { dtype = "F32", shape, data_offsets = new[] { start, offset } });
        }
        void Linear(string key, int output, int input)
        {
            Add(key + ".weight", output, input);
            Add(key + ".bias", output);
        }
        const int width = 384;
        // A scalar class token is valid safetensors data but cannot identify a DINO preset.
        if (malformed) Add("embeddings.cls_token");
        else Add("embeddings.cls_token", 1, 1, width);
        Add("embeddings.position_embeddings", 1, 1370, width);
        Add("embeddings.patch_embeddings.projection.weight", width, 3, 14, 14);
        Add("embeddings.patch_embeddings.projection.bias", width);
        Add("layernorm.weight", width);
        Add("layernorm.bias", width);
        for (int i = 0; i < 12; i++)
        {
            string p = $"encoder.layer.{i}.";
            foreach (string key in new[] { "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias" }) Add(p + key, width);
            foreach (string key in new[] { "attention.query", "attention.key", "attention.value", "output.dense" })
                Linear(p + "attention." + key, width, width);
            Linear(p + "mlp.fc1", 4 * width, width);
            Linear(p + "mlp.fc2", width, 4 * width);
        }
        byte[] header = JsonSerializer.SerializeToUtf8Bytes(tensors);
        using BinaryWriter writer = new(File.Create(path));
        int pad = (8 - header.Length % 8) % 8;
        writer.Write((long)header.Length + pad);
        writer.Write(header);
        for (int i = 0; i < pad; i++) writer.Write((byte)' ');
        writer.BaseStream.SetLength(writer.BaseStream.Position + offset);
        return offset;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Da3RequestsCannotRaiseTheServerRamCap(int batch)
    {
        await using WebApplication app = CreateServer(new MemoryPolicy { RamLimit = "1MiB" });
        using HttpClient http = await ConnectAsync(app);
        InferenceEngine engine = Assert.IsType<InferenceEngine>(app.Services.GetRequiredService<IInferenceEngine>());
        engine.HostMemoryProbe = () => new HostMemoryReading(32L << 30, 16L << 30, 16L << 30);
        const string model = "da3-s";
        const int width = 64, height = 48;
        string modelPath = Da3RandomWeights.SmallCheckpoint();
        object memory = new { ramLimit = "16GiB" };
        using HttpResponseMessage preview = await http.PostAsJsonAsync("/v1/native/memory/plan",
            new { model, modelPath, modality = "Vision", width, height, batch, memory });
        Assert.Equal(HttpStatusCode.OK, preview.StatusCode);
        JsonElement fit = await preview.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("Infeasible", fit.GetProperty("verdict").GetString());
        Assert.Equal(batch, fit.GetProperty("host").GetProperty("vision").GetProperty("views").GetInt32());

        object image = new { width, height, rgb = new byte[width * height * 3] };
        object request = batch == 1
            ? new { image, mode = "Depth", memory }
            : new { images = new[] { image, image }, mode = "Depth", kind = "Views", memory };
        string route = batch == 1 ? "/v1/native/vision" : "/v1/native/vision/sequence";
        using HttpResponseMessage response = await http.PostAsJsonAsync(route, new { model, modelPath, request });
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        JsonElement failure = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");
        Assert.Equal(fit.GetProperty("reason").GetString(), failure.GetProperty("message").GetString());
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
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
