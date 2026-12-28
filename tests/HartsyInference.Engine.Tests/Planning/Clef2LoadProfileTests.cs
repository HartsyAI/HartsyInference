using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class Clef2LoadProfileTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"clef2-{Guid.NewGuid():N}.gguf");

    public void Dispose() => File.Delete(_path);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PrivatePeakMatchesHeadAssemblyOrRetainedHeadPlusTrunk(bool convertRouter)
    {
        Write(convertRouter ? DType.F16 : DType.F32);
        using GgufLoader header = new();
        header.Load(_path);
        Qwen4TensorLayout layout = Qwen4TensorLayout.FromMetadata(header.Metadata);
        Assert.Equal(32, layout.Hidden);
        Assert.Equal(64, layout.Inner);
        Assert.Equal(2, layout.ValueHeads);
        Assert.Equal(2, layout.KeyHeads);

        Clef2LoadProfile profile = Clef2LoadProfile.Measure(header, supportsQuantized: true);
        // 3 * (32x32 weights + 32 biases), 12 routing scalars, 10 global scalars,
        // 32 packed + 6 other projection elements, and the final two scorer scalars.
        Assert.Equal(3230 * sizeof(float), profile.HeadBytes);
        Assert.Equal(4 * 32 * 32 * sizeof(float), profile.HeadPeakBytes);
        Assert.Equal(convertRouter ? profile.HeadBytes + 4096 : profile.HeadPeakBytes, profile.CommitBytes);
        long mapped = header.Descriptors.Values.Sum(d => Tensor.ComputeByteSize(d.Shape, d.DType));
        Assert.Equal((long)Math.Ceiling(1.15 * mapped) + profile.CommitBytes, profile.HostBytes);

        using GgufModelLoader.LoadedGgufModel file = GgufModelLoader.Load(_path);
        HeadProbe probe = new();
        Assert.Null(Tensor.LifetimeProbe);
        Tensor.LifetimeProbe = probe;
        try
        {
            using ClefGgufHead head = ClefGgufHead.Read(file.Metadata, file.Weights);
            Assert.Equal(profile.HeadBytes, head.Weights.Values.Sum(t => t.OwnedHostBytes));
            Assert.Equal(profile.HeadPeakBytes, probe.Peak);
            foreach (string kind in new[] { "weight", "bias" })
            {
                Tensor joined = head.Weights["evidence_layers.0.attention.in_proj_" + kind];
                ReadOnlySpan<float> values = joined.AsReadOnlySpan<float>();
                for (int i = 0; i < values.Length; i++)
                    Assert.Equal(1f + i / (values.Length / 3), values[i]);
            }
            Assert.Equal(new TensorShape(1, 1), head.Weights["residual_scorer.3.weight"].Shape);
        }
        finally { Tensor.LifetimeProbe = null; }
        Assert.Empty(probe.Live);
    }

    [Fact]
    public void FailedSecondPieceReleasesPartiallyJoinedProjection()
    {
        Write(DType.F32);
        using GgufModelLoader.LoadedGgufModel file = GgufModelLoader.Load(_path);
        HeadProbe probe = new() { FailSecondPiece = true };
        Assert.Null(Tensor.LifetimeProbe);
        Tensor.LifetimeProbe = probe;
        try { Assert.Throws<OutOfMemoryException>(() => ClefGgufHead.Read(file.Metadata, file.Weights)); }
        finally { Tensor.LifetimeProbe = null; }
        Assert.Equal(4 * 32 * 32 * sizeof(float), probe.Peak);
        Assert.Empty(probe.Live);
    }

    [Fact]
    public void CpuRefusesPackedTrunkBeforePlanningHead()
    {
        Write(DType.Q8_0);
        using CpuBackend backend = new();
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => Clef2LoadProfile.Read(_path, backend));
        Assert.Contains("blk.0.ffn_gate_inp.weight", error.Message);
    }

    [Fact]
    public async Task DecisionRechecksCommitBeforeOpeningAndReleasesEachRefusedClaim()
    {
        Write(DType.F32);
        int probes = 0;
        using InferenceEngine engine = new("cpu")
        {
            HostMemoryProbe = () => new(null, 1 << 20, ++probes % 2 == 1 ? 16384 : 16383),
        };
        ModelSpec spec = new() { Requested = "clef2", Modality = Modality.Decision, LocalPath = _path };
        for (int attempt = 1; attempt <= 2; attempt++)
        {
            OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(
                () => engine.Decisions.DecideAsync(spec, "{}"));
            Assert.Equal(16384, refusal.RequiredBytes);
            Assert.Equal(2 * attempt, probes);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
    }

    [Fact]
    public void CpuChecksPhysicalAndPrivateHeadroomIndependently()
    {
        Write(DType.F32);
        using CpuBackend backend = new();
        Clef2LoadProfile profile = Clef2LoadProfile.Read(_path, backend);
        Assert.Equal(16384, profile.CommitBytes);
        Assert.True(profile.HostBytes > profile.CommitBytes);
        HostMemoryReading room = new(null, profile.HostBytes, profile.CommitBytes);
        Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(room with { AvailableBytes = profile.HostBytes - 1 }));
        Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(room with { AvailableCommitBytes = profile.CommitBytes - 1 }));
        using (MemoryReservation lease = profile.Reserve(room))
        {
            lease.RecheckHost(() => room, default);
            Assert.Equal((profile.HostBytes, profile.CommitBytes), MemoryReservation.PendingHost());
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    private sealed class HeadProbe : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private int _pieces;
        internal bool FailSecondPiece { get; init; }
        internal HashSet<Tensor> Live { get; } = [];
        internal long Peak { get; private set; }

        public override void OnCreated(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId != _thread) return;
            if (FailSecondPiece && tensor.Shape == new TensorShape(32, 32) && ++_pieces == 2)
                throw new OutOfMemoryException("Injected K projection failure");
            Live.Add(tensor);
        }

        public override void OnMaterializing(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId != _thread) return;
            Peak = Math.Max(Peak, Live.Sum(t => t.OwnedHostBytes) + Tensor.ComputeByteSize(tensor.Shape, tensor.DType));
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (Environment.CurrentManagedThreadId == _thread) Live.Remove(tensor);
        }
    }

    // A real head load, with scalar placeholders for projections unrelated to QKV. No trunk forward.
    private void Write(DType router)
    {
        using GgufWriter writer = new(_path);
        writer.SetMetadata("general.architecture", "clef2");
        writer.SetMetadata("clef2.decision.type", "clef");
        writer.SetMetadata("clef2.decision.routing_block_count", 1);
        writer.SetMetadata("clef2.decision.block_count", 0);
        writer.SetMetadata("clef2.decision.head_count", 1);
        writer.SetMetadata("clef2.block_count", 1);
        writer.SetMetadata("clef2.embedding_length", 32);
        writer.SetMetadata("clef2.ssm.inner_size", 64);
        writer.SetMetadata("clef2.ssm.group_count", 2);
        writer.SetMetadata("clef2.ssm.time_step_rank", 2);
        writer.SetMetadata("qwen4exp.ssm.group_count", 1);

        void Add(string name, TensorShape shape, DType type, float value = 0) =>
            writer.AddTensor(name, shape, type, () =>
            {
                if (value == 0) return new Tensor(shape, type);
                Tensor data = new(shape, DType.F32);
                data.AsSpan<float>().Fill(value);
                if (type == DType.F32) return data;
                using (data) return data.CastTo(type);
            });

        Add("blk.0.ffn_gate_inp.weight", new(32, 32), router);
        Add("decision.scales", new(3), DType.F32);
        ClefGgufHead.Visit(1, 0, (from, _) =>
        {
            if (from == "decision.proj_global.weight") Add(from, new(1, 32), DType.Q8_0);
            else Add(from, from == "dec.blk.0.ffn_up.weight" ? new(1, 1) : new(1), DType.F32);
        }, (to, q, k, v) =>
        {
            TensorShape shape = to.EndsWith("weight", StringComparison.Ordinal) ? new(32, 32) : new(32);
            Add(q, shape, DType.F32, 1);
            Add(k, shape, DType.BF16, 2);
            Add(v, shape, DType.F16, 3);
        });
        writer.Flush();
    }
}
