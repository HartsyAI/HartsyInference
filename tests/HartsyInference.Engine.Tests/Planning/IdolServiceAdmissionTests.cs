using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ThreeD.Pipelines;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Exercise the installed Budget3D-Idol headers through both planning services. Only
/// refused requests reach GenerateAsync, with a synchronous stop before image preparation.</summary>
[Collection(GlobalLogSink.Name)]
[Trait("Category", "Integration")]
public sealed class IdolServiceAdmissionTests
{
    private const string Models = "HARTSY_IDOL_MODELS";
    private const string Id = "budget3d-idol";
    private const long Required = 3_692_004_864L;
    private static readonly HostMemoryReading Room = new(32L << 30, 16L << 30, 16L << 30);

    private sealed class IdolServiceFactAttribute : FactAttribute
    {
        public IdolServiceFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(Models)))
                Skip = $"Set {Models} to the local directory containing the idol folder.";
        }
    }

    private sealed class StopBeforeLoad : IProgress<StepPreview>
    {
        public void Report(StepPreview value) => throw new InvalidOperationException("Idol admission unexpectedly started the pipeline.");
    }

    [IdolServiceFact]
    public async Task Budget3DIdolChecksTheEncoderMinimumAndRefusesAnUnverifiableCap()
    {
        string directory = Path.Combine(Environment.GetEnvironmentVariable(Models)!, "idol");
        ModelSpec spec = new()
        {
            Requested = Id, Modality = Modality.Mesh, Catalog = ModelCatalog.Find(Id),
            LocalPath = Path.Combine(directory, IdolImageTo3DPipeline.Budget3DFile),
        };
        Assert.True(File.Exists(spec.LocalPath), spec.LocalPath);
        MeshRequest request = new()
        {
            Image = new ImageData
            {
                Width = 4, Height = 4, Rgb = new byte[4 * 4 * 3],
                Alpha = [.. Enumerable.Range(0, 16).Select(i => i < 8 ? (byte)0 : (byte)255)],
            },
        };
        using InferenceEngine engine = new("cpu");
        HostMemoryReading machine = Room;
        engine.HostMemoryProbe = () => machine;
        MeshPlan auto = await Check(request, MemoryFitVerdict.Unknown);
        Assert.True(auto.IsValid, auto.Memory.Reason);

        machine = Room with { AvailableBytes = Required - 1 };
        MeshPlan shortRam = await Check(request, MemoryFitVerdict.Infeasible);
        Assert.False(shortRam.IsValid);
        MeshPlanIssue shortage = Assert.Single(shortRam.Issues, issue => issue.Code == "mesh.memory.infeasible");
        Assert.Contains("Idol conditioning", shortage.Message);
        HartsyInferenceException failure = await Assert.ThrowsAnyAsync<HartsyInferenceException>(() =>
            engine.Mesh.GenerateAsync(spec, request, new StopBeforeLoad()));
        Assert.Equal(shortage.Message, failure.Message);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());

        machine = Room;
        MeshRequest capped = request with { Memory = new MemoryPolicy { RamLimit = "12GiB" } };
        MeshPlan partial = await Check(capped, MemoryFitVerdict.Unknown);
        Assert.False(partial.IsValid);
        MeshPlanIssue unsupported = Assert.Single(partial.Issues, issue => issue.Code == "mesh.memory.unsupported");
        NotSupportedException refusal = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.Mesh.GenerateAsync(spec, capped, new StopBeforeLoad()));
        Assert.Equal(unsupported.Message, refusal.Message);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());

        async Task<MeshPlan> Check(MeshRequest input, MemoryFitVerdict expected)
        {
            MeshPlan plan = await engine.MeshPlanning.PlanAsync(spec, input);
            MemoryFit assessment = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(4, 4) { Memory = input.Memory });
            Assert.Equal(expected, plan.Memory.Verdict);
            Assert.Equal(expected, assessment.Verdict);
            Assert.Equal(plan.Memory.Reason, assessment.Reason);
            HostMemoryFit host = Assert.IsType<HostMemoryFit>(plan.Memory.Host);
            Assert.Equal(3_362_365_440L, host.Load!.RequiredBytes);
            Assert.False(host.Load.Cached);
            Assert.Equal(Required, host.Conditioning!.RequiredBytes);
            Assert.Equal(329_639_424, host.Conditioning.EncoderWorkspaceBytes);
            Assert.Equal(1_912_562_688, host.Conditioning.VaeWorkspaceBytes);
            Assert.Equal("DINOv3", host.Conditioning.Phase);
            Assert.Equal(host.Conditioning, assessment.Host!.Conditioning);
            Assert.Equal(host.Load, assessment.Host.Load);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            return plan;
        }
    }
}
