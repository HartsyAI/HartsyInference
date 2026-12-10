using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

/// <summary>Which Linears <see cref="CudaBackend"/> may hand to the native fp8 GEMM. The device and <c>numerics.fp8Native</c> are the
/// caller's.</summary>
internal static class NativeFp8GemmGate
{
    /// <summary>Whether an <c>[n, k]</c> weight with these operand dtypes takes the native fp8 GEMM, which quantizes a float input to
    /// e4m3 per tensor.</summary>
    public static bool Takes(Tensor weight, DType input, DType output, int n, int k) =>
        !weight.SkipNativeFp8Gemm && weight.DType.IsFp8
        && weight.QuantInfo?.BlockScale is null   // an MXFP8 weight is not per-tensor fp8
        && !(weight.DType == DType.F8E5M2 && input == DType.F8E5M2)   // no E5M2 × E5M2 kernel exists
        && (input.IsFp8 || input == DType.F32 || input == DType.F16)
        && (output == DType.F16 || output == DType.F32)
        && k % 16 == 0 && n * output.SizeInBytes % 16 == 0;   // cuBLASLt fp8 leading dimensions are 16-byte multiples
}
