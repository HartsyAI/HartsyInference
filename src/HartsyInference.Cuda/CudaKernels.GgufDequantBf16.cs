using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

// GGUF block quantization straight to BF16 (Kernels/dequant/dequant_gguf_to_bf16.cu): the dequant and the F16 -> BF16 cast of a quantized weight in one pass.
public sealed partial class CudaKernels
{
    private CudaModule? _ggufDequantBf16Module;
    private readonly Dictionary<DType, nint> _ggufDequantBf16 = new();

    /// <summary>Test hook: false sends every quantized -> BF16 cast down the two-kernel route (dequant to F16, cast in place), the reference the fused kernels must equal byte for byte.</summary>
    internal bool FusedGgufDequantBf16Enabled { get; set; } = true;

    private void BindGgufDequantBf16()
    {
        string path = Ptx("dequant_gguf_to_bf16");
        if (!CanLoad(path)) return;
        _ggufDequantBf16Module = LoadOwnedModule(path);
        foreach ((DType dtype, string entry) in new[]
        {
            (DType.Q8_0, "dequant_q8_0_to_bf16"), (DType.Q4_0, "dequant_q4_0_to_bf16"), (DType.Q5_0, "dequant_q5_0_to_bf16"),
            (DType.Q4_K, "dequant_q4_k_to_bf16"), (DType.Q5_K, "dequant_q5_k_to_bf16"), (DType.Q6_K, "dequant_q6_k_to_bf16"),
        })
        {
            _ggufDequantBf16[dtype] = _ggufDequantBf16Module.GetFunction(entry);
        }
    }

    /// <summary>The GGUF dtypes that dequantize straight to BF16 here.</summary>
    internal IReadOnlyCollection<DType> GgufDequantBf16Types => _ggufDequantBf16.Keys;

    /// <summary>Launches the fused dequant for <paramref name="dtype"/> when it has one and the buffers allow it: <paramref name="output"/> 16-byte aligned and
    /// <paramref name="elementCount"/> a multiple of eight (and of the quant block size). The result is bit-identical to <see cref="LaunchGgufDequantToF16"/> followed by
    /// <see cref="LaunchCastF16ToBf16InPlace"/>. Returns false, having launched nothing, when it cannot serve the call.</summary>
    internal unsafe bool TryLaunchGgufDequantToBf16(DType dtype, ulong output, ulong input, int elementCount, nint stream)
    {
        if (!FusedGgufDequantBf16Enabled || !_ggufDequantBf16.TryGetValue(dtype, out nint function)) return false;
        if (elementCount <= 0 || elementCount % 8 != 0 || elementCount % dtype.BlockElementCount != 0 || (output & 15) != 0) return false;
        ulong outArg = output, inArg = input;
        uint groups = (uint)(elementCount / 8);
        void** args = stackalloc void*[3];
        args[0] = &outArg;
        args[1] = &inArg;
        args[2] = &groups;
        CudaDriverApi.cuLaunchKernel(function, (groups + 255) / 256, 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
        return true;
    }
}
