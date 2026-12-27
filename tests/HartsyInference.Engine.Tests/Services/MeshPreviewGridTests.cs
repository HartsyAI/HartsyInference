using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

[Trait("Category", "Unit")]
public sealed class MeshPreviewGridTests
{
    [Theory]
    [InlineData("pixal3d", 512)]
    [InlineData("trellis2", 768)]
    [InlineData("hunyuan3d-omni", 31)]
    [InlineData("hunyuan3d-xpart", 513)]
    [InlineData("hunyuan3d-paint", 15)]
    [InlineData("hunyuan3d-paint21", 1)]
    [InlineData("cola3d", 250)]
    [InlineData("cola3d", 1040)]
    [InlineData("hunyuan3d-mini", 1291)]
    [InlineData("hunyuan3d-turbo", 2)]
    [InlineData("triposr", 1291)]
    [InlineData("hunyuan3d", -1)]
    public async Task EstimateAndAssessmentRejectTheSameInvalidGridAsGeneration(string id, int grid)
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = id, Modality = Modality.Mesh };
        MemoryEstimateRequest estimate = new(1, 1) { GridResolution = grid };
        ArgumentException generation = Assert.ThrowsAny<ArgumentException>(
            () => MeshRequestValidator.Validate(id, Request(id, grid), matterAvailable: false));
        ArgumentException forecast = await Assert.ThrowsAnyAsync<ArgumentException>(
            () => engine.MemoryEstimation.EstimateAsync(spec, estimate));
        ArgumentException assessment = await Assert.ThrowsAnyAsync<ArgumentException>(
            () => engine.MemoryEstimation.AssessAsync(spec, estimate));
        Assert.Equal(nameof(MeshRequest.GridResolution), MeshFieldTag.FieldOf(generation));
        Assert.Equal(generation.Message, forecast.Message);
        Assert.Equal(generation.Message, assessment.Message);
    }

    [Theory]
    [InlineData("pixal3d", 1024)]
    [InlineData("trellis2", 512)]
    [InlineData("hunyuan3d-omni", 32)]
    [InlineData("hunyuan3d-xpart", 512)]
    [InlineData("hunyuan3d-paint", 16)]
    [InlineData("hunyuan3d-paint21", 4096)]
    [InlineData("cola3d", 1024)]
    [InlineData("hunyuan3d-turbo", 3)]
    [InlineData("hunyuan3d-mini", 1290)]
    [InlineData("triposr", 1290)]
    [InlineData("trellis", 64)]
    [InlineData("hairdeck", 64)]
    public void ValidAndIgnoredGridsSurviveBothChecks(string id, int grid)
    {
        MeshRequestValidator.ValidateGrid(id, grid);
        MeshRequestValidator.Validate(id, Request(id, grid), matterAvailable: false);
    }

    [Fact]
    public void ZeroAlwaysUsesTheDefaultAndRejectedFieldsCannotObtainAPreview()
    {
        foreach (string id in MeshModelIds.Described)
        {
            MeshRequestValidator.ValidateGrid(id, 0);
            MeshFieldSpec grid = MeshModelProfiles.Find(id)!.Fields.Single(f => f.Name == nameof(MeshRequest.GridResolution));
            if (grid.Access != MeshFieldAccess.Rejected) continue;
            NotSupportedException preview = Assert.Throws<NotSupportedException>(() => MeshRequestValidator.ValidateGrid(id, 64));
            NotSupportedException generation = Assert.Throws<NotSupportedException>(
                () => MeshRequestValidator.Validate(id, Request(id, 64), matterAvailable: false));
            Assert.Equal(grid.Name, MeshFieldTag.FieldOf(preview));
            Assert.Equal(grid.Name, MeshFieldTag.FieldOf(generation));
        }
    }

    private static MeshRequest Request(string id, int grid)
    {
        MeshInputKind input = MeshModelProfiles.Find(id)!.Input;
        return new MeshRequest
        {
            GridResolution = grid,
            Image = input == MeshInputKind.SceneMesh ? null : new ImageData
            {
                Width = 4, Height = 4, Rgb = new byte[48], Alpha = [.. Enumerable.Range(0, 16).Select(i => i < 8 ? (byte)0 : (byte)255)],
            },
            SceneMesh = input is MeshInputKind.SceneMesh or MeshInputKind.SceneMeshAndImage
                ? new SceneMeshData { Data = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"u8.ToArray(), Format = "obj" }
                : null,
            Control = input == MeshInputKind.ImageAndControl
                ? new MeshControl { Kind = MeshControlKind.BoundingBox, Values = [0.5f, 0.5f, 0.5f] }
                : null,
        };
    }
}
