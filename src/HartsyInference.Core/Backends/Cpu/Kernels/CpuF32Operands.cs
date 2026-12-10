using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Cpu.Kernels;

/// <summary>The operand check of the kernels that read tensor data through a <c>float*</c>.</summary>
internal static class CpuF32Operands
{
    /// <summary>Refuses a tensor that is not F32. A 16-bit one (a BF16 or F16 weight straight from a checkpoint) has half the bytes per
    /// element, so reading it as floats gives wrong values and runs off the end of its allocation.</summary>
    internal static void Require(string op, Tensor output, Tensor input, Tensor weight, Tensor? bias)
    {
        if (output.DType != DType.F32 || input.DType != DType.F32 || weight.DType != DType.F32 || (bias is not null && bias.DType != DType.F32))
            throw new ArgumentException($"{op}: the CPU backend is F32-only (got output={output.DType}, input={input.DType}, weight={weight.DType}"
                + $"{(bias is null ? "" : $", bias={bias.DType}")}). Cast the operands to F32 first.");
    }

    /// <summary>The same refusal for an op without weights. A 16-bit output is the worst case: the kernel writes past its end.</summary>
    internal static void Require(string op, Tensor output, Tensor a, Tensor? b = null)
    {
        if (output.DType != DType.F32 || a.DType != DType.F32 || (b is not null && b.DType != DType.F32))
            throw new ArgumentException($"{op}: the CPU backend is F32-only (got output={output.DType}, input={a.DType}"
                + $"{(b is null ? "" : $" and {b.DType}")}). Cast the operands to F32 first.");
    }

    /// <summary>Refuses an operand whose elements are not four bytes, for an op that only moves F32 or I32 elements.</summary>
    internal static void RequireFourBytes(string op, Tensor output, Tensor input)
    {
        if (output.DType.SizeInBytes != sizeof(float) || input.DType.SizeInBytes != sizeof(float))
            throw new ArgumentException($"{op}: the CPU backend moves four-byte elements only (got output={output.DType}, input={input.DType}).");
    }
}
