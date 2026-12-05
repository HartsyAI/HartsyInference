using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <summary>The Qwen4 delta-rule prefill with the sigmoid output gate. No PTX kernel carries this gate yet, so it runs the host
    /// reference over the activations (the tensors sync from the device on host access), the same fallback
    /// <see cref="SsmDeltaPrefill"/> takes when its kernels are missing. It is correct on this backend but is not a device path:
    /// the gate folds into the PTX delta kernel in a later step.</summary>
    public void SsmDeltaPrefillSigmoidGate(Tensor output, Tensor state, Tensor q, Tensor k, Tensor v, Tensor z, Tensor alphaRaw,
        Tensor betaRaw, Tensor dtBias, Tensor ssmA, Tensor normW, int hv, int sv, int sk, int repeat, float eps)
    {
        GatedDeltaNetReference.ValidateDeltaScan(output, state, q, k, v, z, alphaRaw, betaRaw, dtBias, ssmA, normW, hv, sv, sk, repeat);
        GatedDeltaNetReference.DeltaScan(output, state, q, k, v, z, alphaRaw, betaRaw, dtBias, ssmA, normW, hv, sv, sk, repeat, eps,
            sigmoidGate: true);
    }
}
