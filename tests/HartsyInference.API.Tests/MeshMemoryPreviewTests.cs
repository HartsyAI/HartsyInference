using System.Text.Json;
using System.Text.Json.Serialization;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.API.Tests;

public sealed class MeshMemoryPreviewTests
{
    [Fact]
    public void GridResolutionAndLimitsReachTheEngineTogether()
    {
        JsonSerializerOptions web = new(JsonSerializerDefaults.Web) { Converters = { new JsonStringEnumConverter() } };
        MemoryPlanRequest preview = JsonSerializer.Deserialize<MemoryPlanRequest>(
            """{"model":"hunyuan3d","modality":"mesh","gridResolution":256,"memory":{"ramLimit":"8GiB"}}""", web)!;
        MemoryEstimateRequest estimate = preview.ToEstimate();
        Assert.Equal(256, estimate.GridResolution);
        Assert.Equal("8GiB", estimate.Memory!.RamLimit);
        Assert.Equal(0, new MemoryPlanRequest { Model = "hunyuan3d", Modality = Modality.Mesh }.ToEstimate().GridResolution);
        Assert.Equal(0, new MemoryPlanRequest { Model = "hunyuan3d", Modality = Modality.Mesh, GridResolution = 0 }.ToEstimate().GridResolution);
    }

    [Fact]
    public void RejectNegativeOrUnrelatedGrid()
    {
        Assert.Throws<ArgumentException>(() =>
            new MemoryPlanRequest { Model = "hunyuan3d", Modality = Modality.Mesh, GridResolution = -1 }.ToEstimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest { Model = "text", GridResolution = 256 }.ToEstimate());
    }
}
