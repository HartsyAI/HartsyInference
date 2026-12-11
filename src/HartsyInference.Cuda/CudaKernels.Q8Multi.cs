using System.Runtime.InteropServices;

namespace HartsyInference.Cuda;

// Several Q8_0 weights of one K against the same quantized activation rows in one launch (mul_mat_vec_q8_0_q8_1_mb_multi): each output
// row runs the single-weight multi-row kernel's body, so the outputs are those of one LaunchMulMatVecQ8_0Q8_1 per weight.
public sealed partial class CudaKernels
{
    /// <summary>Most weights one multi-weight launch takes (Q8_MULTI_MAX).</summary>
    public const int MulMatVecQ8_0MultiMax = 4;

    private nint _mulMatVecQ8_0Q8_1MbMulti;

    /// <summary>True when the multi-weight Q8_0 kernel is in mul_mat_vec_q8_0_q8_1.ptx.</summary>
    public bool HasMulMatVecQ8_0Multi
    {
        get
        {
            if (_mulMatVecQ8_0Q8_1MbMulti == 0) _mulMatVecQ8_0Q8_1MbMulti = _mulMatVecQ8_0Q8_1Module.TryGetFunction("mul_mat_vec_q8_0_q8_1_mb_multi");
            return _mulMatVecQ8_0Q8_1MbMulti != 0;
        }
    }

    /// <summary>True when one launch of <see cref="LaunchMulMatVecQ8_0Q8_1Multi"/> gives the bits of a <see cref="LaunchMulMatVecQ8_0Q8_1"/>
    /// per weight: every weight takes the warp-per-row kernel (no K-split) at this <paramref name="k"/>.</summary>
    public static bool MulMatVecQ8_0MultiServes(ReadOnlySpan<int> rows, int k)
    {
        foreach (int n in rows)
            if (GemvKsplitWarps(n, k) != 1) return false;
        return true;
    }

    /// <summary>Q8_0 × Q8_1 decode GEMVs of up to <see cref="MulMatVecQ8_0MultiMax"/> weights over the same activation rows.</summary>
    public unsafe void LaunchMulMatVecQ8_0Q8_1Multi(ReadOnlySpan<ulong> outputs, ReadOnlySpan<ulong> weights, ReadOnlySpan<int> rows, ulong xq,
        ulong xd, int K, int M, nint stream)
    {
        int count = weights.Length;
        if (count < 1 || count > MulMatVecQ8_0MultiMax || outputs.Length != count || rows.Length != count)
            throw new ArgumentException($"A multi-weight launch takes 1 to {MulMatVecQ8_0MultiMax} weights with an output and a row count each.");
        if (!HasMulMatVecQ8_0Multi) throw new InvalidOperationException("mul_mat_vec_q8_0_q8_1.ptx has no mul_mat_vec_q8_0_q8_1_mb_multi.");
        const int rowsPerBlock = 4;   // Q8_MB
        uint warps = (uint)_wpbOverride;
        Q8MultiWeights w = default;
        int start = 0;
        for (int s = 0; s < count; s++)
        {
            w.Output[s] = outputs[s];
            w.Weight[s] = weights[s];
            w.Rows[s] = rows[s];
            w.Start[s] = start;
            start += (int)((rows[s] + warps - 1) / warps);
        }
        w.Start[count] = start;
        ulong xqA = xq, xdA = xd;
        int cA = count, kA = K, mA = M;
        void** args = stackalloc void*[6];
        args[0] = &w; args[1] = &xqA; args[2] = &xdA; args[3] = &cA; args[4] = &kA; args[5] = &mA;
        uint gridY = (uint)((M + rowsPerBlock - 1) / rowsPerBlock);
        CudaDriverApi.cuLaunchKernel(_mulMatVecQ8_0Q8_1MbMulti, (uint)start, gridY, 1, 32, warps, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>The kernel's Q8MultiWeights parameter, field for field.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private unsafe struct Q8MultiWeights
    {
        public fixed ulong Output[MulMatVecQ8_0MultiMax];
        public fixed ulong Weight[MulMatVecQ8_0MultiMax];
        public fixed int Rows[MulMatVecQ8_0MultiMax];
        public fixed int Start[MulMatVecQ8_0MultiMax + 1];
    }
}
