using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Layers;

/// <summary>A prefix rewrite (<see cref="IKvPrefixRewrite"/>) against the plain rewrite that hands the attention the joined history: the
/// same keys and values give the same output, whether the backend reads the buffers in place or the layer copies their rows.</summary>
public sealed class AttentionPrefixRewriteTests
{
    [Fact]
    public void AnF32PrefixOnTheCpuEqualsTheJoinedHistory()
    {
        using CpuBackend cpu = new();
        PrefixRig rig = new(heads: 2, headDim: 8, queryRows: 3, historyRows: 5, maxRows: 11, seed: 3);
        Assert.Equal(rig.Joined(cpu, DType.F32), rig.Prefixed(cpu, DType.F32));
    }

    /// <summary>F16 buffers under an F32 call: the CPU copies the rows and widens them, so the output is the joined history's after the
    /// same rounding to F16.</summary>
    [Fact]
    public void AnF16PrefixUnderAnF32CallOnTheCpuEqualsTheJoinedHistoryRoundedToF16()
    {
        using CpuBackend cpu = new();
        PrefixRig rig = new(heads: 2, headDim: 8, queryRows: 3, historyRows: 5, maxRows: 11, seed: 4);
        Assert.Equal(rig.Joined(cpu, DType.F16), rig.Prefixed(cpu, DType.F16));
    }

    [Fact]
    public void TheCpuReadsKeysAndValuesInTheCallsDtype()
    {
        using CpuBackend cpu = new();
        Assert.Equal(DType.F32, PrefixRig.Layer(2, 128).KvReadDType(cpu, DType.F32, queryTokens: 64, maxKeyTokens: 640));
    }

    /// <summary>The layer hands the backend the next pass's call once per length: the call it ran with only the key and value rows set to the
    /// rewrite's <see cref="KvPrefix.NextTokens"/>. A backend that records it stands in for CUDA; no attention is computed.</summary>
    [Fact]
    public void TheLayerAsksTheBackendToPrepareTheNextPrefixOncePerLength()
    {
        using CpuBackend cpu = new();
        RecordingBackend recorder = RecordingBackend.Create(cpu);
        IBackend backend = (IBackend)(object)recorder;
        PrefixRig rig = new(heads: 2, headDim: 8, queryRows: 3, historyRows: 5, maxRows: 11, seed: 11);
        AttentionLayer layer = PrefixRig.Layer(2, 8);

        rig.Prefixed(backend, DType.F32, layer: layer, nextTokens: 11);
        rig.Prefixed(backend, DType.F32, layer: layer, nextTokens: 11);
        rig.Prefixed(backend, DType.F32, layer: layer);
        rig.Prefixed(backend, DType.F32, layer: layer, nextTokens: 8);

        Assert.Equal(4, recorder.Attended);
        AttentionCall prepared = Assert.Single(recorder.Prepared);
        Assert.Equal(11, prepared.Key.Tokens);
        Assert.Equal(11, prepared.Value.Tokens);
        Assert.Equal(3, prepared.Query.Tokens);
        Assert.Equal(recorder.LastAttended.Scale, prepared.Scale);
        Assert.Equal(recorder.LastAttended.PinnedRowId, prepared.PinnedRowId);
    }

    [Fact]
    public void APrefixRewriteRefusesABias()
    {
        using CpuBackend cpu = new();
        PrefixRig rig = new(heads: 2, headDim: 8, queryRows: 3, historyRows: 5, maxRows: 11, seed: 5);
        using Tensor bias = new(new TensorShape(3, 9), DType.F32);
        Assert.Throws<NotSupportedException>(() => rig.Prefixed(cpu, DType.F32, bias));
    }
}

/// <summary>The prefix rewrite on CUDA, where the cuDNN row reads F16 buffers in place. Reported as skipped, never passed, when no CUDA
/// device opens.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class AttentionPrefixRewriteGpuTests
{
    /// <summary>F32 calls run on cuDNN behind a saturating cast to F16, so a cache of them stores F16.</summary>
    [CudaFact]
    public void CudaReadsAnF32CallsKeysAndValuesInF16()
    {
        using CudaBackend cuda = new(0, PtxDirectory());
        Assert.Equal(DType.F16, PrefixRig.Layer(2, 128).KvReadDType(cuda, DType.F32, queryTokens: 64, maxKeyTokens: 640));
        Assert.Equal(DType.F16, PrefixRig.Layer(2, 128).KvReadDType(cuda, DType.F16, queryTokens: 64, maxKeyTokens: 640));
    }

    /// <summary>The F16 buffers read in place give the bytes the F32 joined history gives through the cast row: the same values reach the
    /// same cuDNN plan.</summary>
    [CudaFact]
    public void AnF16PrefixReadInPlaceEqualsTheF32JoinedHistoryOnCuda()
    {
        using CudaBackend cuda = new(0, PtxDirectory());
        PrefixRig rig = new(heads: 2, headDim: 128, queryRows: 40, historyRows: 120, maxRows: 400, seed: 6);
        Assert.Equal(rig.Joined(cuda, DType.F32), rig.Prefixed(cuda, DType.F16));
    }

    [CudaFact]
    public void AnF32PrefixOnCudaEqualsTheJoinedHistory()
    {
        using CudaBackend cuda = new(0, PtxDirectory());
        PrefixRig rig = new(heads: 2, headDim: 128, queryRows: 40, historyRows: 120, maxRows: 400, seed: 7);
        Assert.Equal(rig.Joined(cuda, DType.F32), rig.Prefixed(cuda, DType.F32));
    }

    /// <summary>A pass whose prefix rewrite names the next pass's length has the cuDNN plan of that length built ahead, on a worker thread;
    /// the next pass then runs on that plan and gives the bytes a backend that built the plan itself gives.</summary>
    [CudaFact]
    public void TheNextPrefixPlanIsBuiltAheadAndTheNextPassGivesTheSameBytes()
    {
        const int Query = 40;
        PrefixRig hinting = new(heads: 2, headDim: 128, queryRows: Query, historyRows: 120, maxRows: 400, seed: 8);
        PrefixRig next = new(heads: 2, headDim: 128, queryRows: Query, historyRows: 160, maxRows: 400, seed: 9);

        using CudaBackend prepared = new(0, PtxDirectory());
        hinting.Prefixed(prepared, DType.F16, nextTokens: 160 + Query);
        Assert.True(SpinWait.SpinUntil(() => prepared.CudnnPlansBuiltAhead == 1, TimeSpan.FromSeconds(30)),
            "The plan of the next prefix was not built ahead.");
        int plans = prepared.CudnnPlanCount;
        float[] ahead = next.Prefixed(prepared, DType.F16);
        Assert.Equal(plans, prepared.CudnnPlanCount);

        using CudaBackend cold = new(0, PtxDirectory());
        Assert.Equal(next.Prefixed(cold, DType.F16), ahead);
        Assert.Equal(0, cold.CudnnPlansBuiltAhead);
    }

    /// <summary>A build ahead that fails is recorded once and its key is not asked for again, however many layers hint it; the next pass then
    /// builds the plan on its own call and runs. The failure is forced with an engine index no cuDNN build has.</summary>
    [CudaFact]
    public void AFailedBuildAheadIsRecordedOnceAndNotRetried()
    {
        PrefixRig hinting = new(heads: 2, headDim: 128, queryRows: 40, historyRows: 120, maxRows: 400, seed: 12);
        PrefixRig next = new(heads: 2, headDim: 128, queryRows: 40, historyRows: 160, maxRows: 400, seed: 13);
        using CudaBackend cuda = new(0, PtxDirectory());
        hinting.Prefixed(cuda, DType.F16);
        try
        {
            cuda.CudnnSdpaForcedChoice = new EngineChoice(9999, []);
            // Three layers hint the same next length, each its own layer object, as the blocks of a model do.
            for (int layer = 0; layer < 3; layer++)
            {
                hinting.Prefixed(cuda, DType.F16, layer: PrefixRig.Layer(2, 128), nextTokens: 200);
                Assert.True(SpinWait.SpinUntil(() => cuda.CudnnPlansFailedAhead == 1, TimeSpan.FromSeconds(30)), "The failed build was not recorded.");
            }
        }
        finally
        {
            cuda.CudnnSdpaForcedChoice = null;
        }
        Assert.Equal(1, cuda.CudnnPlansFailedAhead);
        Assert.Equal(0, cuda.CudnnPlansBuiltAhead);
        Assert.Equal(1, cuda.CudnnPlanCount);
        float[] built = next.Prefixed(cuda, DType.F16);
        using CudaBackend cold = new(0, PtxDirectory());
        Assert.Equal(next.Prefixed(cold, DType.F16), built);
    }

    /// <summary>A rewrite that names no next pass, or the length this pass reads, has nothing built ahead.</summary>
    [CudaFact]
    public void NoNextPrefixBuildsNothingAhead()
    {
        PrefixRig rig = new(heads: 2, headDim: 128, queryRows: 40, historyRows: 120, maxRows: 400, seed: 10);
        using CudaBackend cuda = new(0, PtxDirectory());
        rig.Prefixed(cuda, DType.F16);
        rig.Prefixed(cuda, DType.F16, nextTokens: 160);
        cuda.Sync();
        Assert.Equal(0, cuda.CudnnPlansBuiltAhead);
        Assert.Equal(1, cuda.CudnnPlanCount);
    }

    private static string PtxDirectory()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate))
                return candidate;
        }
        throw new DirectoryNotFoundException("Could not find src/HartsyInference.Cuda/Ptx above the test binary.");
    }

    private sealed class CudaFactAttribute : FactAttribute
    {
        public CudaFactAttribute()
        {
            if (!CudaContext.IsAvailable()) Skip = "SKIPPED: CUDA unavailable.";
        }
    }
}

/// <summary>A CPU backend that says it serves token-major attention, takes every attention call without computing it, and records the calls
/// and the <see cref="IBackend.PrepareAttention"/> hints it is given.</summary>
public class RecordingBackend : System.Reflection.DispatchProxy
{
    private CpuBackend? _cpu;

    public List<AttentionCall> Prepared { get; } = [];

    public int Attended { get; private set; }

    public AttentionCall LastAttended { get; private set; }

    public static RecordingBackend Create(CpuBackend cpu)
    {
        IBackend backend = Create<IBackend, RecordingBackend>();
        RecordingBackend proxy = (RecordingBackend)(object)backend;
        proxy._cpu = cpu;
        return proxy;
    }

    protected override object? Invoke(System.Reflection.MethodInfo? targetMethod, object?[]? args)
    {
        switch (targetMethod!.Name)
        {
            case "get_SupportsTokenMajorAttention":
                return true;
            case nameof(IBackend.PrepareAttention):
                Prepared.Add((AttentionCall)args![0]!);
                return null;
            case nameof(IBackend.Attention):
                Attended++;
                LastAttended = (AttentionCall)args![0]!;
                return null;
            default:
                return targetMethod.Invoke(_cpu, args);
        }
    }
}

/// <summary>Random Q, the call's own K and V, and a history of keys and values, attended once through a rewrite that joins the history
/// and once through a prefix rewrite over buffers that hold it.</summary>
internal sealed class PrefixRig(int heads, int headDim, int queryRows, int historyRows, int maxRows, int seed)
{
    private readonly int _width = heads * headDim;
    private readonly float[] _q = Random(queryRows * heads * headDim, seed);
    private readonly float[] _k = Random(queryRows * heads * headDim, seed + 100);
    private readonly float[] _v = Random(queryRows * heads * headDim, seed + 200);
    private readonly float[] _historyK = Random(historyRows * heads * headDim, seed + 300);
    private readonly float[] _historyV = Random(historyRows * heads * headDim, seed + 400);

    /// <summary>A token-major F32 layer whose F32 calls may narrow to F16, as Wan's self-attention is.</summary>
    public static AttentionLayer Layer(int heads, int headDim) => new(new AttentionLayerConfig
    {
        Heads = heads, KvHeads = heads, HeadDim = headDim, ComputeDType = DType.F32, AllowF16 = true, TokenMajorRoute = AttentionRoute.TokenMajor,
    });

    /// <summary>The output with the history and the call's K and V joined in F32, each first rounded through <paramref name="rounding"/>.</summary>
    public float[] Joined(IBackend backend, DType rounding) =>
        Run(backend, new JoinRewrite(Rounded(_historyK, rounding), Rounded(_historyV, rounding), rounding));

    /// <summary>The output through buffers of <paramref name="storage"/> that hold the history in their leading rows.</summary>
    /// <param name="nextTokens">The prefix the rewrite says the next pass reads (<see cref="KvPrefix.NextTokens"/>); 0 says none.</param>
    public float[] Prefixed(IBackend backend, DType storage, Tensor? bias = null, AttentionLayer? layer = null, int nextTokens = 0)
    {
        using Tensor keys = Buffer(_historyK, storage), values = Buffer(_historyV, storage);
        return Run(backend, new BufferRewrite(keys, values, historyRows, nextTokens), bias, layer);
    }

    private float[] Run(IBackend backend, IKvRewrite rewrite, Tensor? bias = null, AttentionLayer? layer = null)
    {
        layer ??= Layer(heads, headDim);
        Tensor q = Rows(_q, queryRows), k = Rows(_k, queryRows), v = Rows(_v, queryRows);
        using Tensor output = layer.AttendFlat(backend, q, k, v, new TensorShape(queryRows, _width),
            new AttentionCallContext { KvRewrite = rewrite, Bias = bias });
        return output.AsSpan<float>().ToArray();
    }

    private Tensor Rows(float[] values, int rows)
    {
        Tensor t = new(new TensorShape(rows, _width), DType.F32);
        values.CopyTo(t.AsSpan<float>());
        return t;
    }

    private Tensor Buffer(float[] history, DType storage)
    {
        Tensor t = new(new TensorShape(maxRows, _width), storage);
        t.AsSpan<byte>().Clear();
        if (storage == DType.F32)
            history.CopyTo(t.AsSpan<float>());
        else
            for (int i = 0; i < history.Length; i++)
                t.AsSpan<Half>()[i] = (Half)history[i];
        return t;
    }

    private static float[] Rounded(float[] values, DType rounding) =>
        rounding == DType.F16 ? values.Select(x => (float)(Half)x).ToArray() : values;

    private static float[] Random(int count, int seed)
    {
        Random rng = new(seed);
        float[] values = new float[count];
        for (int i = 0; i < count; i++)
            values[i] = (float)(rng.NextDouble() * 4 - 2);
        return values;
    }

    /// <summary>Joins the history before the call's own K and V, rounded as the history was, into fresh F32 tensors.</summary>
    private sealed class JoinRewrite(float[] historyK, float[] historyV, DType rounding) : IKvRewrite
    {
        public (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v)
        {
            try
            {
                return (Join(k, historyK), Join(v, historyV));
            }
            finally
            {
                k.Dispose();
                v.Dispose();
            }
        }

        private Tensor Join(Tensor live, float[] history)
        {
            int width = (int)live.Shape[1];
            float[] current = Rounded(live.AsSpan<float>().ToArray(), rounding);
            Tensor joined = new(new TensorShape(history.Length / width + live.Shape[0], width), DType.F32);
            history.CopyTo(joined.AsSpan<float>());
            current.CopyTo(joined.AsSpan<float>()[history.Length..]);
            return joined;
        }
    }

    /// <summary>Writes the call's K and V after the history, in the buffers' dtype, and has the attention read the rows so far in place.</summary>
    private sealed class BufferRewrite(Tensor keys, Tensor values, int at, int next) : IKvPrefixRewrite
    {
        public KvPrefix Append(IBackend backend, Tensor k, Tensor v)
        {
            try
            {
                Write(backend, keys, k);
                Write(backend, values, v);
                return new KvPrefix(keys, values, at + (int)k.Shape[0], next);
            }
            finally
            {
                k.Dispose();
                v.Dispose();
            }
        }

        public (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v) => throw new NotSupportedException("The layer appends.");

        private void Write(IBackend backend, Tensor buffer, Tensor rows)
        {
            if (rows.DType == buffer.DType)
            {
                StridedCopies.ScatterAxis(backend, buffer, rows, 0, at);
                return;
            }
            using Tensor narrow = new(rows.Shape, buffer.DType);
            backend.CastToF16(narrow, rows);
            StridedCopies.ScatterAxis(backend, buffer, narrow, 0, at);
        }
    }
}
