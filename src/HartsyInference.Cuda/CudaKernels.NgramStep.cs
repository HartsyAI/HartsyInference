namespace HartsyInference.Cuda;

// The n-gram layer's gate and dilated conv for one decode token (Kernels/lm/ngram_step_f32.cu): one block per stream group.
public sealed partial class CudaKernels
{
    private const uint NgramStepThreads = 256;

    private CudaModule? _ngramStepModule;
    private nint _ngramGateConvStep;

    /// <summary>True when ngram_step_f32.ptx loaded.</summary>
    public bool HasNgramStepKernel => _ngramGateConvStep != 0;

    // Optional module: without it the n-gram layer stays on the host.
    private void LoadNgramStepKernels()
    {
        string path = Ptx("ngram_step_f32");
        if (!CanLoad(path)) return;
        _ngramStepModule = LoadOwnedModule(path);
        _ngramGateConvStep = _ngramStepModule.GetFunction("ngram_gate_conv_step_f32");
    }

    /// <summary>One token's n-gram gate and conv over <paramref name="groups"/> groups of <paramref name="d"/> channels, at the position the
    /// device position buffer holds.</summary>
    public unsafe void LaunchNgramGateConvStep(ulong stream, ulong key, ulong value, ulong normKey, ulong normQuery, ulong normConv,
        ulong taps, ulong ring, ulong devicePos, int groups, int d, int kernel, int dilation, int ringRows, float eps, nint cuStream)
    {
        if (!HasNgramStepKernel) throw new InvalidOperationException("ngram_step_f32.ptx not present in the Ptx folder.");
        ulong sA = stream, kA = key, vA = value, nkA = normKey, nqA = normQuery, ncA = normConv, tA = taps, rA = ring, pA = devicePos;
        int dA = d, keA = kernel, diA = dilation, rrA = ringRows;
        float eA = eps;
        void** a = stackalloc void*[14];
        a[0] = &sA; a[1] = &kA; a[2] = &vA; a[3] = &nkA; a[4] = &nqA; a[5] = &ncA; a[6] = &tA; a[7] = &rA; a[8] = &pA;
        a[9] = &dA; a[10] = &keA; a[11] = &diA; a[12] = &rrA; a[13] = &eA;
        CudaDriverApi.cuLaunchKernel(_ngramGateConvStep, (uint)groups, 1, 1, NgramStepThreads, 1, 1, 0, cuStream, (nint)a, 0).ThrowOnError();
    }
}
