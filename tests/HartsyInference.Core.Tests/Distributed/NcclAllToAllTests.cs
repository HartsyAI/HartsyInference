using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Distributed;

/// <summary>Single-process <see cref="HartsyInference.Cuda.NcclComm"/> all-to-all over one CUDA device per rank: every chunk of the counts
/// matrix lands at its destination. Skips when the host has fewer devices than ranks or libnccl does not resolve, and requires actual
/// NCCL execution in transport-specific cases. Auto exercises the selected transport in either case.</summary>
public sealed class NcclAllToAllTests
{
    private sealed class CollectiveFactAttribute : FactAttribute
    {
        public CollectiveFactAttribute(int ranks, bool requireNccl = true)
        {
            if (!CudaContext.IsAvailable() || CudaContext.GetDeviceCount() < ranks || !Directory.Exists(PtxDir()))
            {
                Skip = $"SKIPPED: needs {ranks} CUDA devices and PTX.";
            }
            else if (requireNccl && NcclApi.Version < NcclApi.MinimumVersion)
            {
                Skip = "SKIPPED: needs NCCL 2.18.3 or later.";
            }
        }
    }

    private readonly ITestOutputHelper _output;

    public NcclAllToAllTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void NonBlockingConfigHasStableNativeLayout()
    {
        NcclApi.Config config = NcclApi.Config.NonBlocking;
        Assert.Equal((nuint)(IntPtr.Size == 8 ? 48 : 36), config.Size);
        Assert.Equal(0xcafebeefu, config.Magic);
        Assert.Equal(21803u, config.Version);
        Assert.Equal(0, config.Blocking);
        Assert.Equal(int.MinValue, config.SplitShare);
        Assert.Equal(int.MinValue, config.MinCtas);
        Assert.Equal(int.MinValue, config.MaxCtas);
        Assert.Equal(int.MinValue, config.CgaClusterSize);
        Assert.Equal(0, config.NetName);
    }

    [Fact]
    public void GroupWaitsForLastSubmissionBeforeQueryingAnyStream()
    {
        int polls = 0;
        int streams = 0;
        NcclComm.WaitForGroup("test", 2, TimeSpan.FromSeconds(2), rank =>
        {
            if (rank == 1 && ++polls == 1) return NcclApi.InProgress;
            return NcclApi.Success;
        }, rank =>
        {
            Assert.True(polls >= 2);
            streams++;
            return rank == 1 || polls > 2;
        });
        Assert.Equal(3, polls);
        Assert.Equal(4, streams);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TimeoutNamesStalledRankAndOperation(bool submitting)
    {
        TimeoutException error = Assert.Throws<TimeoutException>(() =>
            NcclComm.WaitForGroup("probe", 2, TimeSpan.Zero,
                rank => rank == 1 && submitting ? NcclApi.InProgress : NcclApi.Success, rank => rank == 0));
        Assert.Contains("rank 1", error.Message);
        Assert.Contains("probe", error.Message);
        Assert.Contains(submitting ? "NCCL submission" : "CUDA stream completion", error.Message);
        Assert.Contains("1/2 ranks pending", error.Message);
    }

    [Fact]
    public void TimeoutReportsAllStalledStreamsWithoutImplicatingOnlyTheLastRank()
    {
        TimeoutException error = Assert.Throws<TimeoutException>(() =>
            NcclComm.WaitForGroup("AllReduce", 4, TimeSpan.Zero, _ => NcclApi.Success, _ => false));
        Assert.Contains("4/4 ranks pending", error.Message);
        Assert.Contains("CUDA stream completion", error.Message);
    }

    [Fact]
    public void GroupChecksOtherRanksWhileFirstRankIsPending()
    {
        Assert.Throws<InvalidDataException>(() =>
            NcclComm.WaitForGroup("test", 2, TimeSpan.Zero,
                rank => rank == 0 ? NcclApi.InProgress : throw new InvalidDataException(), null));
    }

    [Fact]
    public void FailedAbortDrainsOtherRanksAndPreventsFallback()
    {
        TimeoutException timeout = new();
        List<int> visited = [];
        AggregateException error = Assert.Throws<AggregateException>(() => NcclComm.ReleaseRanks(4, timeout, rank =>
        {
            visited.Add(rank);
            if (rank == 2) throw new NcclComm.TransportException("abort failed");
        }));
        Assert.Equal(new[] { 3, 2, 1, 0 }, visited);
        Assert.Same(timeout, error.InnerExceptions[0]);
        Assert.False(CollectiveComm.CanStageAfter(error));
    }

    [Fact]
    public void FailedStreamQueryPreventsFallbackAfterSuccessfulAbort()
    {
        TimeoutException timeout = new();
        CudaException fault = new(700, "illegal address");
        Assert.True(CollectiveComm.CanStageAfter(timeout));
        Assert.False(CollectiveComm.CanStageAfter(fault));
        Assert.False(CollectiveComm.CanStageAfter(new OperationCanceledException()));
        AggregateException error = Assert.Throws<AggregateException>(() =>
            CollectiveComm.EnsureReady(timeout, 2, rank => rank == 0 ? true : throw fault));
        Assert.Same(timeout, error.InnerExceptions[0]);
        Assert.Same(fault, error.InnerExceptions[1]);
        Assert.False(CollectiveComm.CanStageAfter(error));
    }

    [Fact]
    public void GatherRejectsNarrowOutputBeforeAllocation()
    {
        using Tensor input = new(new TensorShape(1), DType.F32);
        using Tensor output = new(new TensorShape(2), DType.F16);
        using HostStagedComm comm = new(2);
        Assert.Throws<ArgumentException>(() => comm.AllGather([input, input], [output, output]));
        Assert.Throws<ArgumentException>(() => CollectiveLayout.ValidateGather([input, input], [output, output], 2));
    }

    [Trait("Category", "GpuIntegration")]
    [CollectiveFact(2, requireNccl: false)]
    public void TwoGpus_AutoTransport_ExecutesAllCollectives() => RunAllToAll(2, requireNccl: false);

    [Trait("Category", "GpuIntegration")]
    [CollectiveFact(4, requireNccl: false)]
    public void FourGpus_AutoTransport_ExecutesAllCollectives() => RunAllToAll(4, requireNccl: false);

    [Trait("Category", "GpuIntegration")]
    [CollectiveFact(2)]
    public void TwoGpus_AllToAll_DeliversEveryChunk() => RunAllToAll(2);

    [Trait("Category", "GpuIntegration")]
    [CollectiveFact(8)]
    public void EightGpus_AllToAll_DeliversEveryChunk() => RunAllToAll(8);

    private void RunAllToAll(int ranks, bool requireNccl = true)
    {
        List<IBackend> backends = new(ranks);
        try
        {
            for (int r = 0; r < ranks; r++) backends.Add(new CudaBackend(r, PtxDir()));
            using ICollectiveComm comm = CollectiveComm.Create(backends);
            if (requireNccl) Assert.IsType<NcclComm>(comm);
            _output.WriteLine($"Selected transport={comm.Transport}");
            CheckGatherAndReduction(comm);

            // counts[i, j] mixes zero and non-zero pairs, so some ranks exchange nothing with each other.
            long[,] counts = new long[ranks, ranks];
            for (int i = 0; i < ranks; i++)
                for (int j = 0; j < ranks; j++) counts[i, j] = (i + 2 * j) % 3 + (i == j ? 1 : 0);

            Tensor[] send = new Tensor[ranks], recv = new Tensor[ranks];
            try
            {
                for (int i = 0; i < ranks; i++)
                {
                    long total = 0;
                    for (int j = 0; j < ranks; j++) total += counts[i, j];
                    send[i] = new Tensor(new TensorShape(total + 1), DType.F32);
                    for (int j = 0; j < ranks; j++)
                    {
                        long offset = AllToAllLayout.SendOffset(counts, i, j);
                        for (int k = 0; k < counts[i, j]; k++) send[i].AsSpan<float>()[(int)(offset + k)] = i * 100 + j * 10 + k;
                    }
                }
                for (int j = 0; j < ranks; j++)
                {
                    long total = 0;
                    for (int i = 0; i < ranks; i++) total += counts[i, j];
                    recv[j] = new Tensor(new TensorShape(total + 1), DType.F32);
                }

                comm.AllToAll(send, recv, counts);

                for (int j = 0; j < ranks; j++)
                    for (int i = 0; i < ranks; i++)
                    {
                        long offset = AllToAllLayout.RecvOffset(counts, i, j);
                        for (int k = 0; k < counts[i, j]; k++)
                            Assert.Equal(i * 100 + j * 10 + k, recv[j].AsReadOnlySpan<float>()[(int)(offset + k)]);
                    }
                _output.WriteLine($"{comm.Transport} {ranks}-rank AllToAll: every chunk delivered in place.");
            }
            finally
            {
                foreach (Tensor t in send) t?.Dispose();
                foreach (Tensor t in recv) t?.Dispose();
            }
        }
        finally
        {
            foreach (IBackend b in backends) (b as IDisposable)?.Dispose();
        }
    }

    private static void CheckGatherAndReduction(ICollectiveComm comm)
    {
        int ranks = comm.RankCount;
        Tensor[] inputs = new Tensor[ranks];
        Tensor[] outputs = new Tensor[ranks];
        try
        {
            float[] expected = new float[ranks];
            for (int i = 0; i < ranks; i++)
            {
                inputs[i] = new Tensor(new TensorShape(1), DType.F32);
                outputs[i] = new Tensor(new TensorShape(ranks), DType.F32);
                expected[i] = 3 + 2 * i;
                inputs[i].AsSpan<float>()[0] = expected[i];
            }
            comm.AllGather(inputs, outputs);
            foreach (Tensor tensor in outputs) Assert.Equal(expected, tensor.AsReadOnlySpan<float>().ToArray());
            comm.AllReduceSum(outputs);
            for (int i = 0; i < ranks; i++) expected[i] *= ranks;
            foreach (Tensor tensor in outputs) Assert.Equal(expected, tensor.AsReadOnlySpan<float>().ToArray());
        }
        finally
        {
            foreach (Tensor tensor in inputs) tensor?.Dispose();
            foreach (Tensor tensor in outputs) tensor?.Dispose();
        }
    }

    private static string PtxDir() => Path.Combine(AppContext.BaseDirectory, "Ptx");
}
