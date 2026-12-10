using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Tensor exception safety of the MiniMax-H3 DiT forward on the CPU: a fault at any tensor allocation, or inside the
/// op that first writes a tensor, leaves every tensor created before it disposed exactly once, and the success path disposes
/// every intermediate once and keeps its output bits. The faults come from <see cref="TensorFaultProbe"/>, which sweeps every
/// allocation event of one forward per route.</summary>
/// <remarks>The collection is non-parallel: the chunked route sets <c>vram.h3ChunkRows</c>, and the probe is a process-wide
/// seam (it filters on this test's thread, so other assemblies' tests are neither counted nor failed).</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3ExceptionSafetyTests
{
    public static TheoryData<MiniMaxH3TinyRoute> Routes =>
    [
        MiniMaxH3TinyRoute.Dense,
        MiniMaxH3TinyRoute.DenseTimestepRows,
        MiniMaxH3TinyRoute.Chunked,
        MiniMaxH3TinyRoute.Sharded,
        MiniMaxH3TinyRoute.CurveTable,
        MiniMaxH3TinyRoute.TextAtHidden,
    ];

    [Theory]
    [MemberData(nameof(Routes))]
    public void SuccessPathDisposesEveryIntermediateOnceAndKeepsItsBits(MiniMaxH3TinyRoute route)
    {
        using MiniMaxH3TinyForward forward = new(route);
        byte[] unprobed = RunToBytes(forward);

        using TensorFaultProbe probe = new();
        (Tensor video, Tensor audio) = forward.Run();
        using (video)
        using (audio)
        {
            Assert.Equal(unprobed, MiniMaxH3TinyForward.Bytes(video, audio));
            List<string> leaks = probe.Leaks(video, audio);
            Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
            Assert.True(probe.Created.Count > 50, $"the probe saw only {probe.Created.Count} tensors.");
        }
    }

    [Theory]
    [MemberData(nameof(Routes))]
    public void EveryAllocationFaultReleasesEveryTensorCreatedBeforeIt(MiniMaxH3TinyRoute route)
    {
        using MiniMaxH3TinyForward forward = new(route);
        // A first forward fills whatever the backend caches, so every swept forward below takes the same path.
        byte[] warm = RunToBytes(forward);
        int events;
        using (TensorFaultProbe counter = new())
        {
            RunToBytes(forward);
            events = counter.Events;
        }

        List<string> failures = [];
        for (int n = 1; n <= events; n++)
        {
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            try
            {
                RunToBytes(forward);
                failures.Add($"event {n}: the forward finished; the fault was not raised.");
                continue;
            }
            catch (InjectedTensorFault)
            {
            }
            catch (Exception ex)
            {
                failures.Add($"event {n}: {ex.GetType().Name} instead of the injected fault: {ex.Message}");
            }
            foreach (string leak in probe.Leaks())
            {
                failures.Add($"event {n} ({probe.FaultSite}): {leak}");
            }
        }

        // A borrowed tensor (an input, a RoPE table, a weight) is created before any probe and is never tracked. Had a faulted
        // forward disposed one, this clean forward would throw ObjectDisposedException or change its bytes.
        Assert.Equal(warm, RunToBytes(forward));
        Assert.True(events > 100, $"the sweep saw only {events} events.");
        // The distinct creation sites first: one leaking method shows up at every later fault point.
        IEnumerable<string> sites = failures
            .Select(failure => failure.IndexOf("created at ", StringComparison.Ordinal) is int at and >= 0 ? failure[(at + 11)..] : "(no leak)")
            .GroupBy(site => site)
            .Select(group => $"  {group.Count()} x {group.Key}");
        Assert.True(failures.Count == 0,
            $"{failures.Count} problems over {events} fault points. By creating site:{Environment.NewLine}{string.Join(Environment.NewLine, sites)}"
            + $"{Environment.NewLine}First problems:{Environment.NewLine}{string.Join(Environment.NewLine, failures.Take(20))}");
    }

    [Fact]
    public void ChunkedAttentionReleasesKFullWhenVFullCannotBeAllocated()
    {
        // kFull and vFull are the [1, heads, seq, headDim] buffers only the chunked attention allocates at the full sequence;
        // the second one of them in a forward is block 0's vFull.
        using MiniMaxH3TinyForward forward = new(MiniMaxH3TinyRoute.Chunked);
        TensorShape full = new(1, MiniMaxH3Tiny.Heads, MiniMaxH3Tiny.Seq, MiniMaxH3Tiny.HeadDim);
        int seen = 0;
        using TensorFaultProbe probe = new() { FailWhen = (creation, tensor) => creation && tensor.Shape.Equals(full) && ++seen == 2 };

        Assert.Throws<InjectedTensorFault>(() => RunToBytes(forward));

        TensorFaultProbe.Record kFull = Assert.Single(probe.Created, record => record.Tensor.Shape.Equals(full));
        Assert.Equal(1, kFull.Disposals);
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    [Fact]
    public void ChunkedAttentionReleasesBothFullBuffersWhenTheFirstOpOfAChunkFails()
    {
        // The first op inside the first chunk writes the x row slice, the first tensor given a host buffer after vFull exists.
        // This state was already safe at the pin (the op ran inside the old try); the test pins that it stays so.
        using MiniMaxH3TinyForward forward = new(MiniMaxH3TinyRoute.Chunked);
        TensorShape full = new(1, MiniMaxH3Tiny.Heads, MiniMaxH3Tiny.Seq, MiniMaxH3Tiny.HeadDim);
        int fullSeen = 0;
        using TensorFaultProbe probe = new()
        {
            FailWhen = (creation, tensor) =>
            {
                if (creation)
                {
                    fullSeen += tensor.Shape.Equals(full) ? 1 : 0;
                    return false;
                }
                return fullSeen == 2;
            },
        };

        Assert.Throws<InjectedTensorFault>(() => RunToBytes(forward));

        // The fault hit the first chunk's x row slice ([chunk rows, 1, hidden]), not some other op.
        Assert.NotNull(probe.FaultTensor);
        Assert.Equal(new TensorShape(MiniMaxH3TinyForward.ChunkRows, 1, MiniMaxH3Tiny.Hidden), probe.FaultTensor!.Shape);
        List<TensorFaultProbe.Record> fullBuffers = probe.Created.Where(record => record.Tensor.Shape.Equals(full)).ToList();
        Assert.Equal(2, fullBuffers.Count);
        Assert.All(fullBuffers, record => Assert.Equal(1, record.Disposals));
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    [Fact]
    public void OutOfRangeTimestepRowIsRefusedWithoutLeaking()
    {
        // BuildModulationIndex refuses a video timestep row outside [0, timesteps) after the time embedding exists; the
        // embedding and the partly built index must both be released.
        using MiniMaxH3TinyForward forward = new(MiniMaxH3TinyRoute.Dense);
        using TensorFaultProbe probe = new();

        Assert.Throws<ArgumentOutOfRangeException>(() => forward.Run(forward.Primary, shard: null, videoTimestepRows: [0, 1, 2, 0]));

        Assert.Contains(probe.Created, record => record.Tensor.DType == DType.I32);
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    private static byte[] RunToBytes(MiniMaxH3TinyForward forward)
    {
        (Tensor video, Tensor audio) = forward.Run();
        using (video)
        using (audio)
        {
            return MiniMaxH3TinyForward.Bytes(video, audio);
        }
    }
}

/// <summary>A tiny forward's geometry, for tests that pick a tensor out by shape.</summary>
internal static class MiniMaxH3Tiny
{
    public const int Seq = 15, Hidden = Duo.MiniMaxH3DuoForwardTests.Hidden, Heads = Duo.MiniMaxH3DuoForwardTests.Heads,
        HeadDim = Duo.MiniMaxH3DuoForwardTests.HeadDim;
}

/// <summary>Runs <see cref="MiniMaxH3ExceptionSafetyGpuTests"/> alone (and <see cref="MiniMaxH3ChunkedAttentionCudaTests"/>,
/// which also sets the chunk-rows knob and reads process-wide profiler counts). The pool figures it compares are the device's default
/// pool, which every CUDA backend in the process shares, so a CUDA test in another collection running meanwhile would move them.
/// A collection that disables parallelization runs after the parallel ones, by itself; that also covers the chunk-rows knob.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class MiniMaxH3GpuAllocatorCollection
{
    public const string Name = "MiniMaxH3GpuAllocator";
}

/// <summary>The same sweep on a CUDA device, where an allocation fault leaves device memory behind rather than host memory:
/// after a fault mid-forward, a sync, a drain of the pending frees and a pool trim, the residency cache's activation bytes and
/// the pool's handed-out bytes are back at their pre-forward values, and free VRAM is within a slack of it.</summary>
/// <remarks>What it can fault: on CUDA an op binds its output on the device without a host buffer, so the fault points are almost
/// all <c>new Tensor</c> (plus the few host-built tensors: the modulation index, timestep index and curve embedding). A real OOM
/// is raised inside a CUDA op instead. The test shows that every tensor created before a fault gives its device memory back; it
/// does not make a CUDA op fail.</remarks>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3ExceptionSafetyGpuTests
{
    /// <summary>At most this many faulted forwards per route, spread evenly over the events.</summary>
    private const int MaxFaultPoints = 64;

    /// <summary>How far free VRAM may fall between the pre-forward snapshot and a settled faulted forward.</summary>
    private const long FreeVramSlackBytes = 64L << 20;

    [CudaDeviceFact]
    public void DenseFaultMidForwardReturnsTheAllocatorToItsPreForwardState() => SweepOnCuda(MiniMaxH3TinyRoute.Dense);

    [CudaDeviceFact]
    public void ChunkedFaultMidForwardReturnsTheAllocatorToItsPreForwardState() => SweepOnCuda(MiniMaxH3TinyRoute.Chunked);

    private static void SweepOnCuda(MiniMaxH3TinyRoute route)
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using MiniMaxH3TinyForward forward = new(route);
        // The first forward makes the weights resident; the counted one fixes the event bound on the warm path.
        RunOn(cuda, forward);
        int events;
        using (TensorFaultProbe counter = new())
        {
            RunOn(cuda, forward);
            events = counter.Events;
        }
        DeviceMemoryUsage before = Settled(cuda);
        // A failed driver query reports -1 before and after, which would compare equal and pass.
        Assert.True(before.PoolUsedBytes >= 0 && before.ActivationBytes >= 0,
            $"the allocator figures are unavailable: {before.Describe()}");

        List<string> failures = [];
        int stride = Math.Max(1, (events + MaxFaultPoints - 1) / MaxFaultPoints);
        for (int n = 1; n <= events; n += stride)
        {
            using (TensorFaultProbe probe = new() { FailAtEvent = n })
            {
                Exception? error = Record.Exception(() => RunOn(cuda, forward));
                if (error is not InjectedTensorFault)
                {
                    failures.Add($"event {n}: {(error is null ? "no fault raised" : error.GetType().Name + ": " + error.Message)}");
                }
                failures.AddRange(probe.Leaks().Select(leak => $"event {n} ({probe.FaultSite}): {leak}"));
            }
            DeviceMemoryUsage after = Settled(cuda);
            // The cache and pool counts are this backend's own and must match exactly. Free VRAM is the whole card's, so it
            // gets a slack for other processes on a shared card; a leaked activation of the tiny model is far smaller, which
            // is why the exact counts above are the real check and free VRAM only catches a gross leak outside them.
            if (after.ActivationBytes != before.ActivationBytes || after.PoolUsedBytes != before.PoolUsedBytes
                || after.FreeBytes < before.FreeBytes - FreeVramSlackBytes)
            {
                failures.Add($"event {n}: activations {before.ActivationBytes} -> {after.ActivationBytes} bytes, "
                    + $"pool used {before.PoolUsedBytes} -> {after.PoolUsedBytes} bytes, free {before.FreeBytes} -> {after.FreeBytes} bytes; "
                    + $"after: {after.Describe()}");
            }
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures.Take(40)));
    }

    private static void RunOn(IBackend cuda, MiniMaxH3TinyForward forward)
    {
        (Tensor video, Tensor audio) = forward.Run(cuda, shard: null);
        video.Dispose();
        audio.Dispose();
    }

    /// <summary>The allocator once the stream has drained, every queued free has run and the pool has returned its idle blocks.</summary>
    private static DeviceMemoryUsage Settled(IBackend cuda)
    {
        cuda.Sync();
        Tensor.DrainPendingFinalizerGpuCleanup();
        cuda.Sync();
        cuda.TrimMemoryPool();
        return cuda.GetDeviceMemoryUsage();
    }
}
