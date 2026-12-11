using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

// The expert-grouped GEMMs of MoE prefill read straight from the quantized expert stacks (Kernels/moe/moe_grouped_mma.cu): each block
// dequantizes its weight tile into shared memory as BF16 and runs mma.sync over one tile of an expert's rows.
public sealed partial class CudaKernels
{
    /// <summary>Rows of one expert tile; a tile list holds an expert's rows in runs of at most this many.</summary>
    public const int MoeGroupedTileRows = 64;

    /// <summary>Output columns per block; the expert intermediate and hidden sizes must be multiples of it.</summary>
    public const int MoeGroupedTileColumns = 64;

    /// <summary>The input length step; the hidden and intermediate sizes must be multiples of it.</summary>
    public const int MoeGroupedTileDepth = 64;

    private const int MoeGroupedThreads = 128;

    private CudaModule? _moeGroupedMmaModule;
    private readonly Dictionary<DType, (nint GateUp, nint Down)> _moeGroupedMma = [];
    private readonly Dictionary<DType, (nint GateUp, nint Down)> _moeGroupedMmaTable = [];

    /// <summary>True when moe_grouped_mma.ptx holds the gate/up and down kernels for experts stored as <paramref name="dtype"/>.</summary>
    public bool HasMoeGroupedMma(DType dtype) => _moeGroupedMma.ContainsKey(dtype);

    /// <summary>True when moe_grouped_mma.ptx also holds the entries that read each expert's matrices from a device address table.</summary>
    public bool HasMoeGroupedMmaTable(DType dtype) => _moeGroupedMmaTable.ContainsKey(dtype);

    private void LoadMoeGroupedMmaKernels()
    {
        string path = Ptx("moe_grouped_mma");
        if (!CanLoad(path)) return;
        _moeGroupedMmaModule = LoadOwnedModule(path);
        foreach ((DType type, string suffix) in new[] { (DType.Q4_K, "q4k"), (DType.Q5_K, "q5k"), (DType.Q6_K, "q6k"), (DType.Q8_0, "q8_0") })
        {
            _moeGroupedMma[type] = (_moeGroupedMmaModule.GetFunction("moe_grouped_gateup_" + suffix),
                _moeGroupedMmaModule.GetFunction("moe_grouped_down_" + suffix));
            _moeGroupedMmaTable[type] = (_moeGroupedMmaModule.GetFunction("moe_grouped_gateup_ptr_" + suffix),
                _moeGroupedMmaModule.GetFunction("moe_grouped_down_ptr_" + suffix));
        }
    }

    /// <summary><see cref="LaunchMoeGroupedGateUp"/> with each expert's gate and up matrices at <c>table[3e]</c> and <c>table[3e + 1]</c>
    /// (device addresses; entries of experts with no tile are not read).</summary>
    public unsafe void LaunchMoeGroupedGateUpTable(DType format, ulong act, ulong x, ulong table, long rowBytes, ulong tiles, int tileCount, int n,
        int k, bool gelu, nint stream)
    {
        nint fn = _moeGroupedMmaTable.TryGetValue(format, out (nint GateUp, nint Down) f) ? f.GateUp : 0;
        if (fn == 0) throw new InvalidOperationException($"moe_grouped_mma has no {format} table kernels in the Ptx folder.");
        ulong actA = act, xA = x, pA = table, tA = tiles;
        long rowA = rowBytes;
        int nA = n, kA = k, geluA = gelu ? 1 : 0;
        void** a = stackalloc void*[8];
        a[0] = &actA; a[1] = &xA; a[2] = &pA; a[3] = &rowA; a[4] = &tA; a[5] = &nA; a[6] = &kA; a[7] = &geluA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)(n / MoeGroupedTileColumns), (uint)tileCount, 1, MoeGroupedThreads, 1, 1, 0, stream, (nint)a, 0)
            .ThrowOnError();
    }

    /// <summary><see cref="LaunchMoeGroupedDown"/> with each expert's down matrix at <c>table[3e + 2]</c>.</summary>
    public unsafe void LaunchMoeGroupedDownTable(DType format, ulong output, ulong act, ulong table, long rowBytes, ulong tiles, int tileCount,
        int n, int k, nint stream)
    {
        nint fn = _moeGroupedMmaTable.TryGetValue(format, out (nint GateUp, nint Down) f) ? f.Down : 0;
        if (fn == 0) throw new InvalidOperationException($"moe_grouped_mma has no {format} table kernels in the Ptx folder.");
        ulong oA = output, aA = act, pA = table, tA = tiles;
        long rowA = rowBytes;
        int nA = n, kA = k;
        void** a = stackalloc void*[7];
        a[0] = &oA; a[1] = &aA; a[2] = &pA; a[3] = &rowA; a[4] = &tA; a[5] = &nA; a[6] = &kA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)(n / MoeGroupedTileColumns), (uint)tileCount, 1, MoeGroupedThreads, 1, 1, 0, stream, (nint)a, 0)
            .ThrowOnError();
    }

    /// <summary>Gate and up of every tile's rows with the activation fused: <c>act[r] = BF16(act(x[r] · gate[e]ᵀ) * (x[r] · up[e]ᵀ))</c>.</summary>
    /// <param name="act">BF16 <c>[rows, n]</c>, expert-major.</param>
    /// <param name="x">BF16 <c>[rows, k]</c>, expert-major.</param>
    /// <param name="tiles">Device <c>int4</c> per tile: expert, first row, rows (1..<see cref="MoeGroupedTileRows"/>), 0.</param>
    public unsafe void LaunchMoeGroupedGateUp(DType format, ulong act, ulong x, ulong gateW, ulong upW, long expertStride, long rowBytes,
        ulong tiles, int tileCount, int n, int k, bool gelu, nint stream)
    {
        nint fn = _moeGroupedMma.TryGetValue(format, out (nint GateUp, nint Down) f) ? f.GateUp : 0;
        if (fn == 0) throw new InvalidOperationException($"moe_grouped_mma has no {format} kernels in the Ptx folder.");
        ulong actA = act, xA = x, gA = gateW, uA = upW, tA = tiles;
        long strideA = expertStride, rowA = rowBytes;
        int nA = n, kA = k, geluA = gelu ? 1 : 0;
        void** a = stackalloc void*[10];
        a[0] = &actA; a[1] = &xA; a[2] = &gA; a[3] = &uA; a[4] = &strideA; a[5] = &rowA; a[6] = &tA; a[7] = &nA; a[8] = &kA; a[9] = &geluA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)(n / MoeGroupedTileColumns), (uint)tileCount, 1, MoeGroupedThreads, 1, 1, 0, stream, (nint)a, 0)
            .ThrowOnError();
    }

    /// <summary>The down projection of every tile's rows: <c>out[r] = act[r] · down[e]ᵀ</c>, F32 <c>[rows, n]</c>.</summary>
    public unsafe void LaunchMoeGroupedDown(DType format, ulong output, ulong act, ulong downW, long expertStride, long rowBytes, ulong tiles,
        int tileCount, int n, int k, nint stream)
    {
        nint fn = _moeGroupedMma.TryGetValue(format, out (nint GateUp, nint Down) f) ? f.Down : 0;
        if (fn == 0) throw new InvalidOperationException($"moe_grouped_mma has no {format} kernels in the Ptx folder.");
        ulong oA = output, aA = act, wA = downW, tA = tiles;
        long strideA = expertStride, rowA = rowBytes;
        int nA = n, kA = k;
        void** a = stackalloc void*[8];
        a[0] = &oA; a[1] = &aA; a[2] = &wA; a[3] = &strideA; a[4] = &rowA; a[5] = &tA; a[6] = &nA; a[7] = &kA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)(n / MoeGroupedTileColumns), (uint)tileCount, 1, MoeGroupedThreads, 1, 1, 0, stream, (nint)a, 0)
            .ThrowOnError();
    }
}
