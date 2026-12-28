using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.Services;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(HostMemoryCountersCollection.Name)]
public sealed class RecipeZeroReserveTests
{
    private static readonly MemoryPolicy Zero = new() { RamReserve = "0", VramReserve = "0MiB" };
    private static readonly HostMemoryReading Room = new(8L << 30, 4L << 30, 6L << 30);

    [Fact]
    public async Task Sd15CpuStillChecksItsMandatoryCopiesWithoutRequiringAFullBound()
    {
        string path = Path.Combine(Path.GetTempPath(), $"sd15-zero-reserve-{Guid.NewGuid():N}.safetensors");
        try
        {
            using Tensor half = new(new TensorShape(4), DType.F16);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
            {
                ["model.diffusion_model.input_blocks.0.0.weight"] = half,
                ["first_stage_model.decoder.conv_in.weight"] = half,
                ["cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"] = half,
            });
            ModelSpec spec = new() { Requested = "sd15", Modality = Modality.Image, LocalPath = path };
            using InferenceEngine engine = new("cpu", new EngineOptions { Memory = Zero });
            engine.HostMemoryProbe = () => Room;
            MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, new(512, 512));
            Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
            Assert.DoesNotContain("cannot be guaranteed", preview.Reason);
            Assert.Equal(16L, preview.Host!.Load!.RequiredBytes);

            MemoryReservation? Admit(MemoryPolicy? request, HostMemoryReading machine, bool cached = false) =>
                RecipeMemoryAdmission.Admit(spec, new(512, 512), machine,
                    HostMemoryDevice.Of(engine.Backend, 0, VramPolicy.For(VramTier.Auto)), engine.Backend,
                    MemoryPolicy.Resolve(Zero, request), PlacementConfig.Single, cached, 0, default, _ => engine.Backend);

            (long, long) before = MemoryReservation.PendingHost();
            using (MemoryReservation? lease = Admit(null, Room))
            {
                Assert.NotNull(lease);
                Assert.Equal((before.Item1 + 16, before.Item2 + 16), MemoryReservation.PendingHost());
                Assert.Null(Admit(null, Room, cached: true));
            }
            Assert.Throws<OutOfHostMemoryException>(() => Admit(null, Room with { AvailableCommitBytes = 0 }));
            Assert.Throws<OutOfHostMemoryException>(() => Admit(new() { RamLimit = "0" }, Room));
            Assert.Throws<NotSupportedException>(() => Admit(new() { RamReserve = "1" }, Room));
            Assert.Equal(before, MemoryReservation.PendingHost());
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void MissingGpuTelemetryDoesNotTurnZeroReserveIntoAnUnsupportedBudget()
    {
        using IBackend gpu = DispatchProxy.Create<IBackend, PixVidMemoryTests.EncoderBackend>();
        ModelSpec spec = new() { Requested = "unprofiled", Modality = Modality.Image };
        HostMemoryDevice device = new(false, 0, static _ => false, VramPolicy.For(VramTier.Auto), false);
        MemoryReservation? Admit(MemoryPolicy policy, bool cached = false) =>
            RecipeMemoryAdmission.Admit(spec, new(512, 512), Room, device, gpu, policy,
                PlacementConfig.Single, cached, 0, default, _ => gpu);

        Assert.Null(RecipeMemoryAdmission.DeviceRoom(gpu, Zero, 0));
        Assert.False(RecipeMemoryAdmission.RequiresProfile(Zero));
        Assert.Null(Admit(Zero));
        Assert.Null(Admit(Zero, cached: true));
        Assert.Null(RecipeMemoryAdmission.ReserveActivations(spec, new(512, 512), gpu, Zero,
            PlacementConfig.Single, _ => gpu, () => Room, default));
        Assert.Throws<NotSupportedException>(() => Admit(Zero with { VramLimit = "0" }));
        Assert.Throws<NotSupportedException>(() => Admit(Zero with { VramReserve = "1" }));
        ((PixVidMemoryTests.EncoderBackend)gpu).Free = 0;
        Assert.Equal(0L, RecipeMemoryAdmission.DeviceRoom(gpu, Zero, 0));
    }

    [Fact]
    public void ZeroReservePermitsComponentPlacementButCannotRelaxAServerBudget()
    {
        PlacementConfig placement = new() { VaeDevice = "cuda:1" };
        RecipeMemoryAdmission.ValidatePlacement(Zero, "cuda:0", placement);
        MemoryPolicy limits = MemoryPolicy.Resolve(new() { VramReserve = "1MiB", RamReserve = "1GiB" }, Zero);
        Assert.Equal(1L << 30, limits.RamReserveBytes);
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(limits, "cuda:0", placement));
        Assert.Throws<NotSupportedException>(() =>
            RecipeMemoryAdmission.ValidatePlacement(Zero with { VramLimit = "0" }, "cuda:0", placement));
        Assert.True(RecipeMemoryAdmission.RequiresProfile(Zero with { PinnedRamLimit = "0" }));
        Assert.True(RecipeMemoryAdmission.RequiresProfile(Zero with { StorageOffload = "off" }));
        Assert.True(RecipeMemoryAdmission.RequiresProfile(Zero with { CpuOffload = "off" }));
    }
}
