using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <summary>The Qwen4 delta-rule prefill with the sigmoid output gate, on the device: the same delta scan as
    /// <see cref="SsmDeltaPrefill"/> and the sigmoid gated norm entry of ssm_prefill_f32.ptx. The host reference runs only when
    /// that entry or the module is missing, or the key head is wider than the kernel holds.</summary>
    public void SsmDeltaPrefillSigmoidGate(Tensor output, Tensor state, Tensor q, Tensor k, Tensor v, Tensor z, Tensor alphaRaw,
        Tensor betaRaw, Tensor dtBias, Tensor ssmA, Tensor normW, int hv, int sv, int sk, int repeat, float eps)
        => SsmDeltaPrefillCore(output, state, q, k, v, z, alphaRaw, betaRaw, dtBias, ssmA, normW, hv, sv, sk, repeat, eps,
            sigmoidGate: true);
}
