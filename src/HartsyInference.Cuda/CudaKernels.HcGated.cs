namespace HartsyInference.Cuda;

// The fused gated residual read and write of a few decode rows (Kernels/gating/hc_gated.cu).
public sealed partial class CudaKernels
{
    /// <summary>Most rows the fused read holds per launch (<c>HC_GATED_MAX_ROWS</c> in hc_gated.cu).</summary>
    public const int HcGatedMaxRows = 8;

    // Warps per block of the read kernels (HC_GATED_WARPS); the up kernel gives each warp this many columns before striding.
    private const int HcGatedWarps = 8;
    private const int HcGatedColumnsPerWarp = 2;

    private long _hcGatedUpRowsLaunches;

    /// <summary>Launches of hc_gated_up_rows_q8_0 since the kernels loaded; tests read it to tell that route from a fallback.</summary>
    internal long HcGatedUpRowsLaunches => Interlocked.Read(ref _hcGatedUpRowsLaunches);

    // Columns a block of hc_gated_up_rows_q8_0 holds (HC_GATED_UP_COLS).
    private const int HcGatedUpRowsColumns = 2;

    private CudaModule? _hcGatedModule, _hcGatedQ8Module;
    private nint _hcGatedDown, _hcGatedUp, _hcGatedWrite, _hcGatedDownQ8, _hcGatedUpQ8, _hcGatedUpRowsQ8, _hcGatedDequantQ8;

    /// <summary>True when hc_gated.ptx loaded.</summary>
    public bool HasHcGatedKernels => _hcGatedWrite != 0;

    /// <summary>True when hc_gated_q8_0.ptx loaded: the read of Q8_0 projections, and their decode for the composed read.</summary>
    public bool HasHcGatedQ8Kernels => _hcGatedDequantQ8 != 0;

    // Optional modules: their absence leaves the ops on the composed path.
    private void LoadHcGatedKernels()
    {
        string path = Ptx("hc_gated");
        if (!CanLoad(path)) return;
        _hcGatedModule = LoadOwnedModule(path, required: false);
        _hcGatedDown = _hcGatedModule.GetFunction("hc_gated_down_f32");
        _hcGatedUp = _hcGatedModule.GetFunction("hc_gated_up_f32");
        _hcGatedWrite = _hcGatedModule.GetFunction("hc_gated_write_f32");
        LoadHcGatedRowsKernels();
        string q8 = Ptx("hc_gated_q8_0");
        if (!CanLoad(q8)) return;
        _hcGatedQ8Module = LoadOwnedModule(q8, required: false);
        _hcGatedDownQ8 = _hcGatedQ8Module.GetFunction("hc_gated_down_q8_0");
        _hcGatedUpQ8 = _hcGatedQ8Module.GetFunction("hc_gated_up_q8_0");
        _hcGatedUpRowsQ8 = _hcGatedQ8Module.TryGetFunction("hc_gated_up_rows_q8_0");
        _hcGatedDequantQ8 = _hcGatedQ8Module.GetFunction("hc_gated_dequant_q8_0_f32");
    }

    /// <summary><paramref name="count"/> values (whole blocks) of the Q8_0 tensor at <paramref name="src"/> decoded to F32 at
    /// <paramref name="output"/>.</summary>
    public unsafe void LaunchHcDequantQ8_0(ulong output, ulong src, long count, nint stream)
    {
        if (!HasHcGatedQ8Kernels) throw new InvalidOperationException("hc_gated_q8_0.ptx not present in the Ptx folder.");
        ulong oA = output, sA = src;
        long cA = count;
        void** a = stackalloc void*[3];
        a[0] = &oA; a[1] = &sA; a[2] = &cA;
        uint grid = (uint)Math.Min((count + BlockSize - 1) / BlockSize, GatingMaxBlocks);
        CudaDriverApi.cuLaunchKernel(_hcGatedDequantQ8, grid, 1, 1, BlockSize, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }

    // Dynamic shared memory the up kernel may take for the low-rank rows and the group scales.
    private const int HcGatedSharedBudget = 32 * 1024;

    /// <summary>True when the fused read serves <paramref name="rows"/> rows of <paramref name="n"/> groups of <paramref name="d"/> at rank
    /// <paramref name="r"/>: at most <see cref="HcGatedMaxRows"/> rows, <paramref name="d"/> and <paramref name="r"/> multiples of 4 (float4
    /// loads), and the low-rank rows within the shared-memory budget.</summary>
    public static bool HcGatedReadFits(int rows, int n, int d, int r)
        => rows <= HcGatedMaxRows && d % 4 == 0 && r % 4 == 0 && (long)rows * (r + n) * sizeof(float) <= HcGatedSharedBudget;

    /// <summary>Bytes of the partial-dot and sum-of-squares scratch the read needs between its two launches.</summary>
    public static nuint HcGatedReadScratchBytes(int rows, int n, int projRows) => (nuint)((long)rows * n * (projRows + 1) * sizeof(float));

    /// <summary>The gated residual read in two launches: partial down (and inject) dots with the group sums of squares, then the
    /// low-rank gate, the up product and the group mean. <paramref name="injectWeight"/> and <paramref name="inject"/> are 0 together.</summary>
    /// <param name="q8">The down, inject and up projections are Q8_0 (hc_gated_q8_0.ptx) rather than F32.</param>
    public unsafe void LaunchHcGatedRead(ulong mixed, ulong inject, ulong x, ulong normScale, ulong down, ulong up, ulong injectWeight,
        ulong scratch, int rows, int n, int d, int r, float eps, nint stream, bool q8 = false)
    {
        if (!HasHcGatedKernels) throw new InvalidOperationException("hc_gated.ptx not present in the Ptx folder.");
        if (q8 && !HasHcGatedQ8Kernels) throw new InvalidOperationException("hc_gated_q8_0.ptx not present in the Ptx folder.");
        int projRows = r + (injectWeight != 0 ? n : 0);
        ulong partial = scratch, ss = scratch + (ulong)((long)rows * projRows * n * sizeof(float));
        ulong xA = x, wA = normScale, dA = down, iwA = injectWeight, pA = partial, sA = ss, uA = up, mA = mixed, ijA = inject;
        int tA = rows, nA = n, dimA = d, rA = r, prA = projRows;
        float eA = eps;
        void** a = stackalloc void*[11];
        a[0] = &xA; a[1] = &wA; a[2] = &dA; a[3] = &iwA; a[4] = &pA; a[5] = &sA; a[6] = &tA; a[7] = &nA; a[8] = &dimA; a[9] = &rA;
        a[10] = &prA;
        uint gemvBlocks = (uint)((projRows * n + HcGatedWarps - 1) / HcGatedWarps);
        CudaDriverApi.cuLaunchKernel(q8 ? _hcGatedDownQ8 : _hcGatedDown, gemvBlocks + (uint)(rows * n), 1, 1, 32 * HcGatedWarps, 1, 1, 0, stream,
            (nint)a, 0).ThrowOnError();
        void** b = stackalloc void*[13];
        b[0] = &xA; b[1] = &wA; b[2] = &uA; b[3] = &pA; b[4] = &sA; b[5] = &mA; b[6] = &ijA; b[7] = &tA; b[8] = &nA; b[9] = &dimA;
        b[10] = &rA; b[11] = &prA; b[12] = &eA;
        uint shared = (uint)((rows * r + rows * n) * sizeof(float));
        if (q8 && _hcGatedUpRowsQ8 != 0)
        {
            // A warp per (column, group) row of up, HcGatedUpRowsColumns columns a block (hc_gated_up_rows_q8_0): the same sums.
            uint rowBlocks = (uint)((d + HcGatedUpRowsColumns - 1) / HcGatedUpRowsColumns);
            uint rowShared = shared + (uint)(2 * rows * HcGatedUpRowsColumns * n * sizeof(float));
            CudaDriverApi.cuLaunchKernel(_hcGatedUpRowsQ8, rowBlocks, 1, 1, 32 * HcGatedWarps, 1, 1, rowShared, stream, (nint)b, 0).ThrowOnError();
            Interlocked.Increment(ref _hcGatedUpRowsLaunches);
            return;
        }
        uint upBlocks = (uint)Math.Max(1, (d + HcGatedWarps * HcGatedColumnsPerWarp - 1) / (HcGatedWarps * HcGatedColumnsPerWarp));
        CudaDriverApi.cuLaunchKernel(q8 ? _hcGatedUpQ8 : _hcGatedUp, upBlocks, 1, 1, 32 * HcGatedWarps, 1, 1, shared, stream, (nint)b, 0)
            .ThrowOnError();
    }

    /// <summary><c>output[t, g, c] = residual[t, g, c] + inject[t, g] · sub[t, c]</c>, one thread per element.</summary>
    public unsafe void LaunchHcGatedWrite(ulong output, ulong residual, ulong sub, ulong inject, int rows, int n, int d, nint stream)
    {
        if (!HasHcGatedKernels) throw new InvalidOperationException("hc_gated.ptx not present in the Ptx folder.");
        ulong oA = output, rA = residual, sA = sub, iA = inject;
        int tA = rows, nA = n, dA = d;
        void** a = stackalloc void*[7];
        a[0] = &oA; a[1] = &rA; a[2] = &sA; a[3] = &iA; a[4] = &tA; a[5] = &nA; a[6] = &dA;
        long total = (long)rows * n * d;
        uint grid = (uint)Math.Min((total + BlockSize - 1) / BlockSize, GatingMaxBlocks);
        CudaDriverApi.cuLaunchKernel(_hcGatedWrite, grid, 1, 1, BlockSize, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }
}
