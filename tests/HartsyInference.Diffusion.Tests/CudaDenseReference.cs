using HartsyInference.Cuda;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Computes a floating-point reference without dynamically quantizing the unpacked weight again.</summary>
internal static class CudaDenseReference
{
    internal static T Evaluate<T>(CudaBackend backend, Func<T> reference)
    {
        bool enabled = backend.EnableW8A8;
        try
        {
            backend.EnableW8A8 = false;
            return reference();
        }
        finally
        {
            backend.EnableW8A8 = enabled;
        }
    }
}
