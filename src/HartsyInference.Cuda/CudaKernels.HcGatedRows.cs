namespace HartsyInference.Cuda;

// The elementwise passes of the gated residual read of many rows (Kernels/gating/hc_gated_rows.cu): the group norm with its scale in
// one pass, and the sigmoid gate, product and group mean in another, around the two low-rank GEMMs.
public sealed partial class CudaKernels
{
    private CudaModule? _hcGatedRowsModule;
    private nint _hcRowsNorm, _hcRowsMix;

    /// <summary>True when hc_gated_rows.ptx loaded.</summary>
    public bool HasHcGatedRowsKernels => _hcRowsMix != 0;

    private void LoadHcGatedRowsKernels()
    {
        string path = Ptx("hc_gated_rows");
        if (!CanLoad(path)) return;
        _hcGatedRowsModule = LoadOwnedModule(path, required: false);
        _hcRowsNorm = _hcGatedRowsModule.GetFunction("hc_rows_norm_f32");
        _hcRowsMix = _hcGatedRowsModule.GetFunction("hc_rows_mix_f32");
    }

    /// <summary><c>xn[t, g, c] = x[t, g, c] / sqrt(mean_c x[t, g, c]² + eps) · s[g d + c]</c> over <paramref name="rows"/> rows of
    /// <paramref name="n"/> groups.</summary>
    public unsafe void LaunchHcRowsNorm(ulong xn, ulong x, ulong normScale, int rows, int n, int d, float eps, nint stream)
    {
        if (_hcRowsNorm == 0) throw new InvalidOperationException("hc_gated_rows.ptx not present in the Ptx folder.");
        ulong oA = xn, xA = x, sA = normScale;
        int nA = n, dA = d;
        float eA = eps;
        void** a = stackalloc void*[6];
        a[0] = &oA; a[1] = &xA; a[2] = &sA; a[3] = &nA; a[4] = &dA; a[5] = &eA;
        CudaDriverApi.cuLaunchKernel(_hcRowsNorm, (uint)(rows * n), 1, 1, 256, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary><c>mixed[t, c] = Σ_g sigmoid(gate[t, g, c]) · xn[t, g, c] / n</c>.</summary>
    public unsafe void LaunchHcRowsMix(ulong mixed, ulong gate, ulong xn, int rows, int n, int d, nint stream)
    {
        if (_hcRowsMix == 0) throw new InvalidOperationException("hc_gated_rows.ptx not present in the Ptx folder.");
        ulong mA = mixed, gA = gate, xA = xn;
        int tA = rows, nA = n, dA = d;
        void** a = stackalloc void*[6];
        a[0] = &mA; a[1] = &gA; a[2] = &xA; a[3] = &tA; a[4] = &nA; a[5] = &dA;
        long total = (long)rows * d;
        CudaDriverApi.cuLaunchKernel(_hcRowsMix, (uint)((total + BlockSize - 1) / BlockSize), 1, 1, BlockSize, 1, 1, 0, stream, (nint)a, 0)
            .ThrowOnError();
    }
}
