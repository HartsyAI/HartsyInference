using System.Net;
using System.Net.Http.Json;
using HartsyInference.API;
using HartsyInference.API.Endpoints;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed partial class RecipeRetentionTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADeviceChangeLeavesEveryLeaseAndTheCurrentConfigurationIntact(bool placement)
    {
        using InferenceEngine engine = new("cpu");
        PlacementConfig before = engine.Placement;
        PlacementConfig after = new() { TextEncoderDevice = "cpu" };
        void Reset()
        {
            if (placement) engine.SetPlacement(after);
            else engine.SetBackend("auto");
        }

        LeasedRecipe first = engine.GetOrConstructRecipeLeased(_image);
        LeasedRecipe other = engine.GetOrConstructRecipeLeased(_image);
        Probe pipeline = Assert.IsType<Probe>(first.Pipeline);
        using (other.Lease)
        {
            using (first.Lease) Assert.Throws<RecipeInUseException>(Reset);
            Assert.Throws<RecipeInUseException>(Reset);
            Assert.Equal("cpu", engine.BackendSelector);
            Assert.Equal("cpu", engine.RequestedBackend);
            Assert.Equal(before, engine.Placement);
            Assert.Equal(0, pipeline.Disposals);
            Assert.Same(pipeline, engine.GetOrConstructRecipe(_image));
            engine.CheckDecisionAdmission();
        }
        Reset();
        Assert.Equal(1, pipeline.Disposals);
        Assert.Equal(placement ? after : before, engine.Placement);
        Assert.Equal(placement ? "cpu" : "auto", engine.RequestedBackend);
    }

    [Fact]
    public void AFreeCannotSweepANewlyAdmittedPipeline()
    {
        using InferenceEngine engine = new("cpu");
        Probe pipeline = Assert.IsType<Probe>(engine.GetOrConstructRecipe(_image));
        Exception? open = null;
        Exception? reset = null;
        pipeline.OnDispose = () =>
        {
            open = Record.Exception(() => engine.GetOrConstructVideoRecipe(_video));
            reset = Record.Exception(() => engine.SetBackend("cpu"));
        };
        engine.FreeMemory();
        Assert.IsType<ModelUnloadedException>(open);
        Assert.IsType<RecipeInUseException>(reset);
        Assert.Empty(engine.LoadedPipelineKeys);
        Assert.NotNull(engine.GetOrConstructVideoRecipe(_video));
    }

    [Fact]
    public void ClosingInsideResetCannotDisposeTwiceOrReopenAdmission()
    {
        using InferenceEngine engine = new("cpu");
        Probe pipeline = Assert.IsType<Probe>(engine.GetOrConstructRecipe(_image));
        pipeline.OnDispose = () =>
        {
            if (pipeline.Disposals != 1) return;
            engine.FreeMemory();
            engine.Dispose();
        };
        engine.SetBackend("cpu");
        Assert.Equal(1, pipeline.Disposals);
        Assert.Throws<ObjectDisposedException>(() => engine.GetOrConstructVideoRecipe(_video));
        Assert.Throws<ObjectDisposedException>(() => engine.SetBackend("cpu"));
        Assert.Throws<ObjectDisposedException>(engine.CheckDecisionAdmission);
    }

    [Fact]
    public void ADeviceSelectedBeforeTheLeaseIsStableThroughTheHandoff()
    {
        using InferenceEngine engine = new("cpu");
        Probe pipeline = Assert.IsType<Probe>(engine.GetOrConstructRecipe(_image));
        LeasedRecipe active;
        using (engine.BeginRecipeOperation())
        {
            IBackend original = engine.ComputeBackend;
            Assert.Throws<RecipeInUseException>(() => engine.SetPlacement(new() { TextEncoderDevice = "cpu" }));
            engine.FreeMemory();
            Assert.Equal(0, pipeline.Disposals);
            Assert.Same(original, engine.ComputeBackend);
            active = engine.GetOrConstructRecipeLeased(_image);
        }
        using (active.Lease) Assert.Throws<RecipeInUseException>(() => engine.SetBackend("cpu"));
        engine.SetBackend("cpu");
        Assert.Equal(1, pipeline.Disposals);
    }

    [Fact]
    public void OpeningAndResetCannotInterleaveEvenBeforePublication()
    {
        using InferenceEngine engine = new("cpu");
        Probe first = Assert.IsType<Probe>(engine.GetOrConstructRecipe(_image));
        Exception? reset = null;
        first.OnDispose = () => reset = Record.Exception(() => engine.SetBackend("auto"));
        File.WriteAllBytes(_image.LocalPath!, [3]);
        Probe second = Assert.IsType<Probe>(engine.GetOrConstructRecipe(_image));
        Assert.IsType<RecipeInUseException>(reset);
        Assert.Equal("cpu", engine.BackendSelector);

        Exception? open = null;
        second.OnDispose = () => open = Record.Exception(() => engine.GetOrConstructVideoRecipe(_video));
        engine.SetBackend("cpu");
        Assert.IsType<ModelUnloadedException>(open);
        Assert.NotSame(second, engine.GetOrConstructRecipe(_image));
    }

    [Theory]
    [InlineData("keep")]
    [InlineData("unload")]
    public async Task ShutdownClosesAdmissionAndLeavesTheLastLeaseAbleToRelease(string retention)
    {
        using InferenceEngine engine = new("cpu");
        ImageRequest request = new() { Prompt = "", Memory = new MemoryPolicy { Retention = retention } };
        LeasedRecipe active = engine.GetOrConstructRecipeLeased(_image, request);
        Probe pipeline = Assert.IsType<Probe>(active.Pipeline);
        TaskCompletionSource disposed = new(TaskCreationOptions.RunContinuationsAsynchronously);
        pipeline.OnDispose = () => disposed.TrySetResult();
        using (active.Lease)
        {
            await Task.Run(engine.Dispose).WaitAsync(TimeSpan.FromSeconds(15));
            engine.Dispose();
            Assert.Equal(0, pipeline.Disposals);
            Assert.Throws<ObjectDisposedException>(() => engine.GetOrConstructRecipe(_image));
            Assert.Throws<ObjectDisposedException>(() => engine.GetOrConstructVideoRecipe(_video));
            Assert.Throws<ObjectDisposedException>(() => engine.SetBackend("cpu"));
        }
        await disposed.Task.WaitAsync(TimeSpan.FromSeconds(15));
        Assert.Equal(1, pipeline.Disposals);
    }

    [Theory]
    [InlineData("/admin/memory/free")]
    [InlineData("/admin/backend")]
    public async Task AdminResetReportsConflictUntilTheVideoSessionReleasesItsLease(string route)
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        await using WebApplication app = builder.Build();
        app.MapAdminEndpoints();
        await app.StartAsync();
        using HttpClient http = new() { BaseAddress = new Uri(app.Urls.Single()), Timeout = TimeSpan.FromSeconds(20) };
        InferenceEngine engine = Assert.IsType<InferenceEngine>(app.Services.GetRequiredService<IInferenceEngine>());
        LeasedVideoRecipe session = engine.GetOrConstructVideoRecipeLeased(_video);
        Probe pipeline = Assert.IsType<Probe>(session.Pipeline);
        Task<HttpResponseMessage> Reset() => route == "/admin/backend"
            ? http.PostAsJsonAsync(route, new { backend = "cpu" })
            : http.PostAsJsonAsync(route, new { hard = true });
        using (session.Lease)
        {
            using HttpResponseMessage response = await Reset();
            Assert.Equal(HttpStatusCode.Conflict, response.StatusCode);
            Assert.Contains("conflict_error", await response.Content.ReadAsStringAsync());
            Assert.Equal(0, pipeline.Disposals);
        }
        using HttpResponseMessage retry = await Reset();
        Assert.Equal(HttpStatusCode.OK, retry.StatusCode);
        Assert.Equal(1, pipeline.Disposals);
    }
}
