using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <summary>Checks the output and signed count before dispatching a contiguous audio activation.</summary>
    internal static int ValidateAudioUnary(string operation, Tensor output, Tensor input, bool allowHalf = false)
    {
        int count = ValidateUnaryFloatStorage(operation, output, input);
        if (input.DType != DType.F32 && !(allowHalf && input.DType == DType.F16))
            throw new NotSupportedException($"CUDA {operation} does not support {input.DType}.");
        return count;
    }

    /// <summary>Checks the channels-first layout before launching PReLU or Snake.</summary>
    internal static void ValidateAudioChannels(string operation, Tensor output, Tensor input, Tensor alpha,
        Tensor? beta, bool sharedAlpha)
    {
        ValidateUnaryFloatOp(operation, output, input);
        if (input.DType != DType.F32)
            throw new NotSupportedException($"CUDA {operation} requires F32 activations.");
        ValidateAudioShape(input);
        long channels = input.Shape[1];
        ValidateCoefficient(alpha, channels, sharedAlpha, nameof(alpha));
        if (beta is not null) ValidateCoefficient(beta, channels, false, nameof(beta));
    }

    /// <summary>Both AdaIN parameters share one index mode, either broadcast or per batch.</summary>
    internal static void ValidateAudioNorm(Tensor output, Tensor input, Tensor gamma, Tensor beta)
    {
        ValidateAudioShape(input);
        if (output.DType != DType.F32 || input.DType != DType.F32 || gamma.DType != DType.F32 || beta.DType != DType.F32)
            throw new NotSupportedException("CUDA AdaInstanceNorm1d requires F32 tensors.");
        if (output.Shape != input.Shape || gamma.Shape != beta.Shape ||
            (gamma.Shape != new TensorShape(input.Shape[1]) && gamma.Shape != new TensorShape(input.Shape[0], input.Shape[1])))
        {
            throw new ArgumentException("AdaInstanceNorm1d requires matching [B,C,T] activations and a pair of [C] or [B,C] parameters.");
        }
    }

    /// <summary>Checks the repeated time extent and the signed element count used by the kernel.</summary>
    internal static void ValidateAudioRepeat(Tensor output, Tensor input, int numSamples)
    {
        ValidateAudioShape(input);
        if (input.DType != DType.F32 || output.DType != DType.F32)
            throw new NotSupportedException("CUDA RepeatTime requires F32 tensors.");
        if (numSamples <= 0 || input.ElementCount > int.MaxValue / numSamples)
            throw new ArgumentOutOfRangeException(nameof(numSamples), "RepeatTime requires a positive output count within Int32.");
        TensorShape expected = new(input.Shape[0], input.Shape[1], input.Shape[2] * numSamples);
        if (output.Shape != expected)
            throw new ArgumentException($"RepeatTime requires output {expected}. Got {output.Shape}.", nameof(output));
    }

    private static void ValidateAudioShape(Tensor input)
    {
        TensorShape shape = input.Shape;
        if (shape.Rank != 3 || shape[0] is <= 0 or > int.MaxValue || shape[1] is <= 0 or > int.MaxValue ||
            shape[2] is <= 0 or > int.MaxValue || shape[0] * shape[1] > int.MaxValue)
        {
            throw new ArgumentException($"Expected positive [B,C,T] with B*C and T in Int32. Got {shape}.", nameof(input));
        }
    }

    private static void ValidateCoefficient(Tensor coefficient, long channels, bool allowScalar, string name)
    {
        if (coefficient.DType != DType.F32 && coefficient.DType != DType.F16 && coefficient.DType != DType.BF16)
            throw new NotSupportedException($"CUDA audio coefficient {name} requires F32, F16 or BF16. Got {coefficient.DType}.");
        if (coefficient.ElementCount != channels && !(allowScalar && coefficient.ElementCount == 1))
            throw new ArgumentException($"Invalid coefficient count {coefficient.ElementCount} for {channels} channels.", name);
    }
}
