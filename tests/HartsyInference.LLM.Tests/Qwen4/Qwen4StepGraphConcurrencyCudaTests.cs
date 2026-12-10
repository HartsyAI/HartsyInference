using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The captured decode step while other threads use the GPU. A capture holds its backend's op lock from begin to end, so
/// nothing else issues on that backend meanwhile; work on another backend or device runs on its own stream and must neither fail nor
/// be recorded. Each decode is compared with an eager run bit for bit and with a serial graphed run counter for counter: a capture that
/// failed falls back to the same bits, so only the counters can show it. The prompt fills 56 of the 64 starting cache rows, so the
/// decode captures, replays and re-captures once the attention cache grows.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Qwen4StepGraphConcurrencyCudaTests
{
    private const int Prompt = 56, Steps = 16, MinOverlappingOps = 4;
    private static readonly bool[] Layers = [true, false];
    private static readonly TimeSpan Budget = TimeSpan.FromMinutes(2);

    [CudaFact]
    public void OtherWorkOnTheSameBackend_LeavesTheDecodeAndItsOwnResultsUnchanged()
    {
        // The references and the other work's expected rows come from a throwaway backend, so the dp4a scratch of this one
        // is still at its first size when the decode captures and the other work's wider GEMVs have to grow it.
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        int[] ids = Ids(seed: 4);
        DecodeRun eager, serial;
        OtherWork other;
        long modelScratch;
        using (CudaBackend reference = new(0, CudaPtxDirectory.Resolve()))
        {
            (eager, serial) = References(reference, ids);
            modelScratch = reference.Dp4aScratchBytes;
            other = new OtherWork(backend, reference);
        }
        using OtherWork _other = other;
        using Qwen4Model model = Build(backend, graphs: true);
        Assert.True(modelScratch > 0, "the model's decode took no dp4a scratch; the test does not reach the path it guards");
        (DecodeRun concurrent, OtherWork.Report report) = RunAlongside(() => Decode(model, ids), other);
        AssertSameDecode(eager, serial, concurrent, "graphed decode beside other work on its backend");
        report.AssertClean(MinOverlappingOps);
        Assert.True(backend.Dp4aScratchBytes > modelScratch,
            $"the other work did not grow the dp4a scratch beyond the decode's own {modelScratch} bytes; it holds {backend.Dp4aScratchBytes}");
    }

    [CudaFact]
    public void TwoModelsOnOneBackend_DecodeConcurrently_AsEachDoesAlone()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        int[] first = Ids(seed: 4), second = Ids(seed: 9);
        (DecodeRun eagerFirst, DecodeRun serialFirst) = References(backend, first);
        (DecodeRun eagerSecond, DecodeRun serialSecond) = References(backend, second);
        using Qwen4Model a = Build(backend, graphs: true), b = Build(backend, graphs: true);
        (DecodeRun runA, DecodeRun runB) = Both(() => Decode(a, first), () => Decode(b, second));
        AssertSameDecode(eagerFirst, serialFirst, runA, "first of two graphed models on one backend");
        AssertSameDecode(eagerSecond, serialSecond, runB, "second of two graphed models on one backend");
    }

    /// <summary>Another engine's backend on the same device (a second model loaded with the device gate off, or a stage on another GPU
    /// in the multi-GPU case) uploads, frees and computes while this backend captures.</summary>
    [CudaFact]
    public void WorkOnAnotherBackend_NeitherFailsNorDisturbsTheCapture()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using CudaBackend neighbour = new(0, CudaPtxDirectory.Resolve());
        int[] ids = Ids(seed: 4);
        (DecodeRun eager, DecodeRun serial) = References(backend, ids);
        using OtherWork other = new(neighbour, neighbour);
        using Qwen4Model model = Build(backend, graphs: true);
        (DecodeRun concurrent, OtherWork.Report report) = RunAlongside(() => Decode(model, ids), other);
        AssertSameDecode(eager, serial, concurrent, "graphed decode beside work on another backend");
        report.AssertClean(MinOverlappingOps);
    }

    [CudaFact]
    public void TwoModelsOnTwoBackends_DecodeConcurrently_AsEachDoesAlone()
    {
        using CudaBackend left = new(0, CudaPtxDirectory.Resolve());
        using CudaBackend right = new(0, CudaPtxDirectory.Resolve());
        int[] first = Ids(seed: 4), second = Ids(seed: 9);
        (DecodeRun eagerFirst, DecodeRun serialFirst) = References(left, first);
        (DecodeRun eagerSecond, DecodeRun serialSecond) = References(right, second);
        using Qwen4Model a = Build(left, graphs: true), b = Build(right, graphs: true);
        (DecodeRun runA, DecodeRun runB) = Both(() => Decode(a, first), () => Decode(b, second));
        AssertSameDecode(eagerFirst, serialFirst, runA, "graphed model on the first of two backends");
        AssertSameDecode(eagerSecond, serialSecond, runB, "graphed model on the second of two backends");
    }

    /// <summary>The guarantee the same-backend cases rest on: from the capture's begin to its end, an op another thread starts on the
    /// backend waits.</summary>
    [CudaFact]
    public void ACaptureHoldsTheBackendUntilItEnds()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Tensor host = new(new TensorShape(256), DType.F32);
        host.AsSpan<float>().Fill(0.25f);
        using Tensor input = new(host.Shape, DType.F32), output = new(host.Shape, DType.F32);
        backend.Tanh(input, host);
        backend.Sync();
        using ManualResetEventSlim started = new(), finished = new();
        bool finishedDuringCapture = true;
        Thread other = new(() =>
        {
            started.Set();
            backend.Sync();
            finished.Set();
        });
        object graph = backend.CaptureGraph(() =>
        {
            backend.Scale(output, input, 2f);
            other.Start();
            Assert.True(started.Wait(Budget), "the other thread never started");
            // Long enough for an unserialized Sync to return many times over.
            finishedDuringCapture = finished.Wait(TimeSpan.FromMilliseconds(500));
        })!;
        try
        {
            Assert.True(other.Join(Budget), "the other thread's op never ran after the capture ended");
            Assert.False(finishedDuringCapture, "an op on another thread ran on the backend while it was capturing");
            backend.LaunchGraph(graph);
            backend.Sync();
        }
        finally
        {
            backend.DisposeGraph(graph);
        }
    }

    /// <summary>The detector: a capture in the driver's global mode refuses another thread's allocation on a different backend, with
    /// the capture-unsupported error (900), and that refused call also invalidates the capture, so ending it fails with the
    /// capture-invalidated error (901). This is the interference the other-backend cases would show if the backend captured that way.
    /// The refused preload fails before it uploads anything, so its rollback (a stream sync that is refused too) has nothing to hold;
    /// the follow-up upload and the final op prove neither the neighbour nor the stream is left broken.</summary>
    [CudaFact]
    public void AGlobalModeCaptureRefusesAnotherThreadsAllocation_SoTheHarnessCanSeeInterference()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using CudaBackend neighbour = new(0, CudaPtxDirectory.Resolve());
        backend.Sync();
        using CudaStream stream = new(nonBlocking: true);
        using CudaGraph graph = new(stream.Handle);
        Refusal? refused = null;
        CudaException ended = Assert.Throws<CudaException>(() =>
            graph.Capture(() => refused = UploadOnAnotherThread(neighbour), CudaDriverApi.CU_STREAM_CAPTURE_MODE_GLOBAL));
        Assert.True(refused is not null, "a global-mode capture let another thread allocate; the other-backend cases prove nothing");
        Assert.True(refused!.CudaCode == CudaErrorStreamCaptureUnsupported,
            $"the other thread's upload was refused with {refused.Text}, not the capture-unsupported error ({CudaErrorStreamCaptureUnsupported})");
        Assert.Equal(CudaDriverApi.CUDA_ERROR_STREAM_CAPTURE_INVALIDATED, ended.ErrorCode);

        // Ending the capture left the stream out of capture mode and usable, and nothing leaked into the neighbour.
        Assert.Equal(0, CudaDriverApi.cuStreamIsCapturing(stream.Handle, out int status));
        Assert.Equal(CudaDriverApi.CU_STREAM_CAPTURE_STATUS_NONE, status);
        stream.Synchronize();
        Assert.Null(UploadOnAnotherThread(neighbour)?.Text);
        using Tensor host = new(new TensorShape(256), DType.F32);
        host.AsSpan<float>().Fill(0.5f);
        using Tensor input = new(host.Shape, DType.F32), output = new(host.Shape, DType.F32);
        backend.Tanh(input, host);
        object? normal = backend.CaptureGraph(() => backend.Scale(output, input, 2f));
        Assert.NotNull(normal);
        try
        {
            backend.LaunchGraph(normal!);
            backend.Sync();
        }
        finally
        {
            backend.DisposeGraph(normal!);
        }
    }

    /// <summary>The fix the detector guards: the backend's own capture leaves another thread's allocation alone, every time.</summary>
    [CudaFact]
    public void TheBackendsCaptureLetsAnotherThreadAllocateOnAnotherBackend()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using CudaBackend neighbour = new(0, CudaPtxDirectory.Resolve());
        using Tensor host = new(new TensorShape(256), DType.F32);
        host.AsSpan<float>().Fill(0.5f);
        using Tensor input = new(host.Shape, DType.F32), output = new(host.Shape, DType.F32);
        backend.Tanh(input, host);
        backend.Sync();
        Refusal? refused = new("the capture delegate did not run", null);
        object? graph = backend.CaptureGraph(() =>
        {
            backend.Scale(output, input, 2f);
            refused = UploadOnAnotherThread(neighbour);
        });
        Assert.NotNull(graph);
        try
        {
            Assert.True(refused is null, $"the backend's capture refused another backend's upload: {refused?.Text}");
            backend.LaunchGraph(graph!);
            backend.Sync();
        }
        finally
        {
            backend.DisposeGraph(graph!);
        }
    }

    /// <summary>Uploads and frees a weight on <paramref name="neighbour"/> from a new thread and waits for it: null when the weight went
    /// resident, else what went wrong (an upload the driver refuses can surface as a throw or as a skipped preload).</summary>
    private static Refusal? UploadOnAnotherThread(CudaBackend neighbour)
    {
        Refusal? failure = null;
        Thread other = new(() =>
        {
            using Tensor weight = new(new TensorShape(1 << 16), DType.F32);
            try
            {
                neighbour.PreloadWeights([weight]);
                if (!neighbour.IsWeightResident(weight)) failure = new Refusal("the preload was skipped", null);
                neighbour.FreeWeights([weight]);
            }
            catch (Exception ex)
            {
                failure = new Refusal($"{ex.GetType().Name}: {ex.Message}", FindCudaCode(ex));
            }
        });
        other.Start();
        Assert.True(other.Join(Budget), "the other thread hung");
        return failure;
    }

    private const int CudaErrorStreamCaptureUnsupported = 900;

    /// <summary>Why an upload on another thread failed: the text, and the driver error code when a <see cref="CudaException"/> is in the chain.</summary>
    private sealed record Refusal(string Text, int? CudaCode);

    private static int? FindCudaCode(Exception ex) => ex switch
    {
        CudaException cuda => cuda.ErrorCode,
        AggregateException agg => agg.InnerExceptions.Select(FindCudaCode).FirstOrDefault(c => c is not null),
        _ => ex.InnerException is null ? null : FindCudaCode(ex.InnerException),
    };

    private static Qwen4Model Build(CudaBackend backend, bool graphs)
    {
        Qwen4Model model = Qwen4RealShapeModel.Build(backend, Layers, fileTypes: true);
        model.UseStepGraph = graphs;
        return model;
    }

    private static int[] Ids(int seed)
    {
        Random rng = new(seed);
        int vocab = Qwen4RealShapeModel.Config(Layers).VocabSize;
        int[] ids = new int[Prompt + Steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(vocab);
        return ids;
    }

    /// <summary>The eager rows and a serial graphed run on <paramref name="backend"/>, before anything runs beside it.</summary>
    private static (DecodeRun Eager, DecodeRun Serial) References(CudaBackend backend, int[] ids)
    {
        DecodeRun eager, serial;
        using (Qwen4Model model = Build(backend, graphs: false)) eager = Decode(model, ids);
        using (Qwen4Model model = Build(backend, graphs: true)) serial = Decode(model, ids);
        Assert.True(serial.Captures >= 1 && serial.Recaptures >= 1 && serial.Replays > serial.Captures + serial.Recaptures,
            $"the serial graphed decode did not capture, replay and re-capture: {serial.Stats}");
        return (eager, serial);
    }

    private static DecodeRun Decode(Qwen4Model model, int[] ids)
    {
        using Qwen4DecodeState st = model.NewState();
        float[][] rows = new float[Steps + 1][];
        rows[0] = model.Advance(st, ids[..Prompt], null);
        for (int t = 0; t < Steps; t++) rows[t + 1] = model.Advance(st, [ids[Prompt + t]], null);
        StepGraphCounters c = model.StepGraphStats;
        return new DecodeRun(rows, c.ToString(), c.Captures, c.Recaptures, c.EagerSegments, c.GraphSteps, c.PartialSteps, model.StepGraphReplays);
    }

    private static void AssertSameDecode(DecodeRun eager, DecodeRun serial, DecodeRun got, string what)
    {
        for (int t = 0; t < eager.Rows.Length; t++)
            Assert.True(eager.Rows[t].AsSpan().SequenceEqual(got.Rows[t]), $"{what}: call {t} differs from the eager decode");
        Assert.True(serial.SameCounters(got), $"{what}: counters differ from the serial graphed run (a capture failed or fell back). "
            + $"Serial: {serial.Stats}. Concurrent: {got.Stats}.");
    }

    private static (DecodeRun, OtherWork.Report) RunAlongside(Func<DecodeRun> decode, OtherWork other)
    {
        using CancellationTokenSource stop = new();
        OtherWork.Report report = new();
        Thread worker = new(() => other.Run(report, stop.Token)) { Name = "graph-concurrency-other" };
        worker.Start();
        Assert.True(report.Started.Wait(Budget), "the other thread never started");
        DecodeRun? run = null;
        Exception? decodeFailure = null;
        long before = Interlocked.Read(ref report.Completed);
        try
        {
            run = decode();
        }
        catch (Exception ex)
        {
            decodeFailure = ex;
        }
        report.OverlappingOps = Interlocked.Read(ref report.Completed) - before;
        stop.Cancel();
        bool joined = worker.Join(Budget);
        if (decodeFailure is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(decodeFailure).Throw();
        Assert.True(joined, "the other thread did not stop");
        return (run!, report);
    }

    private static (T, T) Both<T>(Func<T> first, Func<T> second)
    {
        using Barrier start = new(2);
        T a = default!, b = default!;
        Exception? failA = null, failB = null;
        Thread ta = new(() => { start.SignalAndWait(); try { a = first(); } catch (Exception ex) { failA = ex; } });
        Thread tb = new(() => { start.SignalAndWait(); try { b = second(); } catch (Exception ex) { failB = ex; } });
        ta.Start();
        tb.Start();
        Assert.True(ta.Join(Budget) && tb.Join(Budget), "a concurrent decode did not finish");
        Assert.True(failA is null, $"the first decode threw: {failA}");
        Assert.True(failB is null, $"the second decode threw: {failB}");
        return (a, b);
    }

    private sealed record DecodeRun(float[][] Rows, string Stats, long Captures, long Recaptures, long EagerSegments, long GraphSteps,
        long PartialSteps, long Replays)
    {
        public bool SameCounters(DecodeRun other) => Captures == other.Captures && Recaptures == other.Recaptures
            && EagerSegments == other.EagerSegments && GraphSteps == other.GraphSteps && PartialSteps == other.PartialSteps
            && Replays == other.Replays;
    }

    /// <summary>Unrelated work for another thread: Q8_0 GEMVs of one to eight rows at three widths (they share the dp4a scratch with the
    /// decode and grow it), a weight upload and free, and a host read of each result, compared with the same work run serially first.</summary>
    private sealed class OtherWork : IDisposable
    {
        private const int N = 64;
        private static readonly int[] Widths = [1024, 4096, 8192];
        private readonly CudaBackend _backend;
        private readonly Tensor[] _weights;
        private readonly Tensor[][] _inputs;
        private readonly float[][][] _expected;

        /// <summary>Runs on <paramref name="backend"/>; its expected rows are computed on <paramref name="reference"/>, which is
        /// <paramref name="backend"/> itself only when that backend's scratch size does not matter.</summary>
        public OtherWork(CudaBackend backend, CudaBackend reference)
        {
            _backend = backend;
            Random rng = new(21);
            _weights = [.. Widths.Select(k => Q8Weight(rng, k))];
            _inputs = [.. Widths.Select(k => Enumerable.Range(1, 8).Select(m => Host(rng, m, k)).ToArray())];
            _expected = new float[Widths.Length][][];
            for (int w = 0; w < Widths.Length; w++)
            {
                _expected[w] = new float[8][];
                for (int m = 0; m < 8; m++) _expected[w][m] = Gemv(reference, w, m);
            }
        }

        public void Run(Report report, CancellationToken stop)
        {
            report.Started.Set();
            for (long i = 0; !stop.IsCancellationRequested; i++)
            {
                int w = (int)(i % Widths.Length), m = (int)(i / Widths.Length % 8);
                try
                {
                    using Tensor upload = new(new TensorShape(1 << 14), DType.F32);
                    _backend.PreloadWeights([upload]);
                    _backend.FreeWeights([upload]);
                    float[] got = Gemv(_backend, w, m);
                    if (!got.AsSpan().SequenceEqual(_expected[w][m])) Interlocked.Increment(ref report.Mismatches);
                }
                catch (Exception ex)
                {
                    report.Failures.Enqueue($"{Thread.CurrentThread.Name} op {i} (width {Widths[w]}, rows {m + 1}): {ex.GetType().Name}: {ex.Message}");
                    if (report.Failures.Count >= 8) return;
                }
                Interlocked.Increment(ref report.Completed);
            }
        }

        private float[] Gemv(CudaBackend backend, int w, int m)
        {
            using Tensor x = new(_inputs[w][m].Shape, DType.F32);
            backend.Tanh(x, _inputs[w][m]);
            using Tensor y = new(new TensorShape(m + 1, N), DType.F32);
            backend.Linear(y, x, _weights[w], null);
            return y.AsReadOnlySpan<float>().ToArray();
        }

        private static Tensor Host(Random rng, int rows, int k)
        {
            Tensor t = new(new TensorShape(rows, k), DType.F32);
            Span<float> v = t.AsSpan<float>();
            for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() - 0.5);
            return t;
        }

        private static unsafe Tensor Q8Weight(Random rng, int k)
        {
            float[] values = new float[N * k];
            for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            Tensor q = new(new TensorShape(N, k), DType.Q8_0);
            fixed (float* s = values)
                HartsyInference.ModelAssets.Gguf.Codecs.GgufCodecRegistry.Get(DType.Q8_0).QuantizeFromF32(s, (byte*)q.DataPointer, (long)N * k);
            return q;
        }

        public void Dispose()
        {
            foreach (Tensor w in _weights) w.Dispose();
            foreach (Tensor[] row in _inputs)
                foreach (Tensor t in row) t.Dispose();
        }

        public sealed class Report
        {
            public readonly ManualResetEventSlim Started = new();
            public readonly System.Collections.Concurrent.ConcurrentQueue<string> Failures = new();
            public long Completed, Mismatches, OverlappingOps;

            public void AssertClean(int minOverlap)
            {
                Assert.True(Failures.IsEmpty, "the other thread's ops failed: " + string.Join(" | ", Failures));
                Assert.True(Interlocked.Read(ref Mismatches) == 0, $"{Mismatches} of the other thread's results differ from its serial run");
                Assert.True(OverlappingOps >= minOverlap, $"only {OverlappingOps} other ops ran during the decode; the run did not overlap");
            }
        }
    }
}
