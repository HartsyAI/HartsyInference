using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>Exercise the real Ling load up to conversion. The fixture contains expert tensors only, so an
/// admitted load stops at the absent query tokens without constructing either transformer.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class MingEncoderAdmissionTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ShortByOneByteRefusesBeforeConversionAndAnExactFitReleasesOnLoaderFailure(bool commit)
    {
        WithExperts((path, bytes) =>
        {
            HostMemoryReading shortByOne = commit ? new(bytes, bytes, bytes - 1) : new(bytes, bytes - 1, bytes);
            OutOfHostMemoryException failure = Assert.Throws<OutOfHostMemoryException>(() =>
                MingTextEncoder.LoadAdmitted(path, new(), () => shortByOne, CancellationToken.None));
            Assert.Equal(bytes, failure.RequiredBytes);
            Assert.Equal(bytes - 1, failure.AvailableBytes);
            Assert.Contains(commit ? "commit" : "host", failure.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());

            bool sawClaim = false;
            HostMemoryReading Probe()
            {
                sawClaim |= MemoryReservation.PendingHost() == (bytes, bytes);
                return new(bytes, bytes, bytes);
            }
            InvalidDataException missing = Assert.Throws<InvalidDataException>(() =>
                MingTextEncoder.LoadAdmitted(path, new() { RamReserve = "0" }, Probe, CancellationToken.None));
            Assert.Contains("query_tokens", missing.Message);
            Assert.True(sawClaim);
            AssertReleased(path);
        });
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RecheckUnderClaimHandlesLostCommitAndCancellation(bool cancel)
    {
        WithExperts((path, bytes) =>
        {
            using CancellationTokenSource stop = new();
            HostMemoryReading Probe()
            {
                if (MemoryReservation.PendingHost() == (0L, 0L)) return new(bytes, bytes, bytes);
                Assert.Equal((bytes, bytes), MemoryReservation.PendingHost());
                if (cancel) stop.Cancel();
                return new(bytes, bytes, 0);
            }
            void Load() => MingTextEncoder.LoadAdmitted(path, new(), Probe, stop.Token);
            if (cancel) Assert.ThrowsAny<OperationCanceledException>(Load);
            else Assert.Equal(0L, Assert.Throws<OutOfHostMemoryException>(Load).AvailableBytes);
            AssertReleased(path);
        });
    }

    [Fact]
    public void ReusingAnEncoderSkipsLiveCopiesButNotTheCurrentCap()
    {
        WithExperts((path, bytes) =>
        {
            PartialHostAdmission loaded = MingEncoderMemory.Read(path);
            static HostMemoryReading NoNewCopies() => throw new InvalidOperationException("A cached encoder needs no new copies.");
            Assert.Null(MingTextEncoder.ReserveHost(loaded, new(), NoNewCopies, cached: true, CancellationToken.None));
            OutOfHostMemoryException limit = Assert.Throws<OutOfHostMemoryException>(() =>
                MingTextEncoder.ReserveHost(loaded, new() { RamLimit = "0" }, NoNewCopies, cached: true, CancellationToken.None));
            Assert.Equal(bytes, limit.RequiredBytes);
            Assert.Contains("configured limit", limit.Message);
            Assert.Throws<NotSupportedException>(() =>
                MingTextEncoder.ReserveHost(loaded, new() { RamLimit = "1GiB" }, NoNewCopies, cached: true, CancellationToken.None));
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        });
    }

    [Fact]
    public void NoPrivateConversionSkipsTheHostReservation()
    {
        HostMemoryEstimate mapped = new() { MappedBytes = 800, OwnedBytes = 0, Declared = false, Parts = [] };
        PartialHostAdmission profile = new("Ming-Image", mapped, 0, null, false);
        Assert.Null(MingTextEncoder.ReserveHost(profile, new(),
            () => throw new InvalidOperationException("A mapping alone needs no conversion reservation."), cached: false, CancellationToken.None));
    }

    [Fact]
    public void CountsDecodedRepresentationsAndPersistentCastsOnlyOnce()
    {
        Dictionary<string, Tensor> tensors = MingTextEncoderExpertLoadTests.W4A8Checkpoint();
        try
        {
            const string gate = "thinker.layers.0.mlp.experts.gate_up_proj";
            // A correction requires BF16 for this stack only. The other stack still decodes to I8.
            tensors[gate + ".weight_correction"] = new Tensor(new TensorShape(16), DType.F32);
            tensors["thinker.embed_tokens.weight"] = new Tensor(new TensorShape(20, 32), DType.BF16);
            tensors["thinker.layers.1.mlp.gate.proj.weight"] = new Tensor(new TensorShape(3, 32), DType.BF16);
            tensors["thinker.layers.1.mlp.image_gate.expert_bias"] = new Tensor(new TensorShape(3), DType.F32);
            tensors["connector.norm.weight"] = new Tensor(new TensorShape(32), DType.F16);
            tensors["connector.layers.0.self_attn.q_proj.bias"] = new Tensor(new TensorShape(32), DType.BF16);
            tensors["query_tokens"] = new Tensor(new TensorShape(2, 32), DType.BF16);
            tensors["proj_out.bias"] = new Tensor(new TensorShape(32), DType.F32);
            tensors["proj_in.bias"] = new Tensor(new TensorShape(32), DType.BF16);
            // These companions are never sent to the text mapper.
            tensors["vision.unused.comfy_quant"] = tensors[gate + ".comfy_quant"];
            tensors["thinker.layers.1.mlp.audio_gate.comfy_quant"] = tensors[gate + ".comfy_quant"];
            MingTextEncoderExpertLoadTests.WithFile(tensors, path =>
            {
                const long grids = 3 * 32 * 32 * 2 + 3 * 32 * 16;
                const long f32 = (20 * 32 + 3 * 32 + 3 + 32 + 32 + 2 * 2 * 32 + 32) * sizeof(float);
                using CheckpointSource source = CheckpointSource.Open(path, MingTextEncoder.OpenOptions);
                HostMemoryEstimate preview = MingEncoderMemory.Read(path).Weights;
                HostMemoryEstimate actual = MingEncoderMemory.Read(source).Weights;
                Assert.Equal(grids + f32, preview.OwnedBytes);
                Assert.Equal(preview.Parts, actual.Parts);
                Assert.Equal(preview.FirmBytes, actual.StagedBytes);
                Assert.Equal(source.Header.Descriptors.Values.Sum(t => t.ByteLength), preview.MappedBytes);
                Assert.False(preview.Declared);
            });
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values.Distinct()) tensor.Dispose();
        }
    }

    [Fact]
    public async Task ExplicitEncoderShortfallAgreesAcrossPreviewConstructionAndLoad()
    {
        Dictionary<string, Tensor> tensors = MingTextEncoderExpertLoadTests.W4A8Checkpoint();
        string path = Path.Combine(Path.GetTempPath(), $"ming-preview-{Guid.NewGuid():N}.safetensors");
        try
        {
            SafeTensorsWriter.Save(path, tensors);
            ModelSpec spec = new() { Requested = "ming-image", Modality = Modality.Image, LocalPath = path };
            ComponentOverrides components = new() { Ling = path };
            MemoryEstimateRequest work = new(1024, 1024) { Components = components };
            ImageRequest image = new() { Prompt = "", Components = components };
            long bytes = MingEncoderMemory.Read(path).Weights.OwnedBytes;
            HostMemoryReading room = new(bytes * 10, bytes - 1, bytes);
            using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => room };
            MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, work);
            Assert.Equal(MemoryFitVerdict.Infeasible, preview.Verdict);
            Assert.Equal(bytes, preview.Host!.Load!.RequiredBytes);
            Assert.Equal(bytes, preview.Host.Load.CommitBytes);
            Assert.Contains("Ling encoder conversion", preview.Reason);
            OutOfHostMemoryException construction = Assert.Throws<OutOfHostMemoryException>(
                () => engine.GetOrConstructRecipeLeased(spec, image));
            Assert.Equal(preview.Reason, construction.Message);
            OutOfHostMemoryException load = Assert.Throws<OutOfHostMemoryException>(() =>
                MingTextEncoder.LoadAdmitted(path, new(), () => room, CancellationToken.None));
            Assert.Equal(preview.Reason, load.Message);
            AssertReleased(path);

            room = new(bytes * 10, bytes, bytes);
            MemoryFit exact = await engine.MemoryEstimation.AssessAsync(spec, work);
            Assert.Equal(MemoryFitVerdict.Unknown, exact.Verdict);
            Assert.Contains("full generation peak is unknown", exact.Reason);
            using (MemoryReservation.AcquireHost(room, 1, CancellationToken.None))
            {
                MemoryFit competing = await engine.MemoryEstimation.AssessAsync(spec, work);
                Assert.Equal(MemoryFitVerdict.Infeasible, competing.Verdict);
                Assert.True(competing.Host!.Load!.BlockedByReservation);
            }

            room = new(bytes * 10, null, null);
            MemoryFit missing = await engine.MemoryEstimation.AssessAsync(spec, work);
            Assert.Equal(MemoryFitVerdict.Unknown, missing.Verdict);
            Assert.Null(missing.Host!.Load!.AvailableBytes);
            Assert.Contains("Available RAM is unknown", missing.Reason);
            MemoryEstimateRequest wrongPath = work with { Components = new() { Ling = path + ".missing" } };
            MemoryFit absent = await engine.MemoryEstimation.AssessAsync(spec, wrongPath);
            Assert.Equal(MemoryFitVerdict.Unknown, absent.Verdict);
            Assert.Contains("missing or unreadable", absent.Reason);
            await Assert.ThrowsAsync<ArgumentException>(() =>
                engine.MemoryEstimation.AssessAsync(spec with { Requested = "sd15" }, work));
            AssertReleased(path);
        }
        finally
        {
            File.Delete(path);
            foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        }
    }

    [Fact]
    public void ForcedResidencyNeedsProofAndCpuIgnoresDeviceOnlyLimits()
    {
        Assert.Throws<NotSupportedException>(() => MingEncoderMemory.Budget(new() { Mode = "gpu" }, usesGpu: true));
        Assert.Throws<NotSupportedException>(() => MingEncoderMemory.Budget(new() { CpuOffload = "off" }, usesGpu: true));
        MemoryPolicy limits = new() { RamLimit = "12GiB", VramReserve = "0", VramLimit = "0" };
        MemoryPolicy cpu = MingEncoderMemory.Budget(limits, usesGpu: false);
        Assert.Null(cpu.VramLimitBytes);
        Assert.Null(cpu.VramReserveBytes);
        Assert.Equal(12L << 30, cpu.RamLimitBytes);
        MemoryPolicy gpu = MingEncoderMemory.Budget(limits, usesGpu: true);
        Assert.Equal(0, gpu.VramLimitBytes);
        Assert.Null(gpu.VramReserveBytes);
    }

    private static void WithExperts(Action<string, long> test)
    {
        Dictionary<string, Tensor> tensors = MingTextEncoderExpertLoadTests.W4A8Checkpoint();
        try
        {
            MingTextEncoderExpertLoadTests.WithFile(tensors, path =>
            {
                long bytes = MingEncoderMemory.Read(path).Weights.OwnedBytes;
                Assert.True(bytes > 0);
                test(path, bytes);
            });
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        }
    }

    private static void AssertReleased(string path)
    {
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        using FileStream exclusive = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }
}
