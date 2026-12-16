using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Utilities;

/// <summary>Elementwise steps that take over their input: the input is released whether or not the step succeeds, and an output that
/// could not be filled is released too, so a chain of them leaves nothing behind when a backend runs out of memory.</summary>
internal static class ConsumingOps
{
    /// <summary>SiLU of <paramref name="input"/> as a new F32 tensor.</summary>
    public static Tensor Silu(IBackend backend, Tensor input)
    {
        using (input)
        {
            Tensor output = new(input.Shape, DType.F32);
            try
            {
                backend.Silu(output, input);
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }
    }
}
