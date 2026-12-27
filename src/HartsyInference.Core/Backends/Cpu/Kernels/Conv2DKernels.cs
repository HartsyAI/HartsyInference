using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Cpu.Kernels;

/// <summary>Provides 2D convolution CPU compute kernels using the im2col + GEMM approach. Input format is NCHW, weight format is [Cout, Cin, KH, KW].</summary>
public static class Conv2DKernels
{
    // Bound temporary storage independently of image area. A full GEMM column tile
    // is the minimum window so only the original final columns ever use scalar tails.
    private const long WindowBytes = 256L << 20;

    /// <summary>One image's simultaneous F32 im2col bytes. The pointwise fast path does not call this.</summary>
    internal static long ScratchBytes(long rows, long columns, long budgetBytes = WindowBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(columns);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(budgetBytes);
        long rowBytes = checked(rows * sizeof(float));
        long fit = budgetBytes / rowBytes;
        if (columns <= fit) return checked(columns * rowBytes);
        const int tile = MatMulKernels.TileSize;
        long width = Math.Min(columns, Math.Max(tile, fit - fit % tile));
        return checked(width * rowBytes);
    }

    /// <summary>Performs 2D convolution: output = conv2d(input, weight) + bias. Uses the im2col approach to convert convolution into matrix multiplication. For 1x1 convolutions (KH=KW=1, stride=1, pad=0), im2col is skipped and the input is treated directly as a matrix.</summary>
    /// <param name="output">Output tensor with shape [N, Cout, outH, outW].</param>
    /// <param name="input">Input tensor with shape [N, Cin, H, W].</param>
    /// <param name="weight">Weight tensor with shape [Cout, Cin, KH, KW].</param>
    /// <param name="bias">Optional bias tensor with shape [Cout], or null.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void Conv2D(
        Tensor output,
        Tensor input,
        Tensor weight,
        Tensor? bias,
        int strideH,
        int strideW,
        int padH,
        int padW) =>
        Conv2DWindowed(output, input, weight, bias, strideH, strideW, padH, padW, WindowBytes);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Conv2DWindowed(Tensor output, Tensor input, Tensor weight, Tensor? bias,
        int strideH, int strideW, int padH, int padW, long scratchBytes)
    {
        weight = CpuF32Weights.Of(weight);
        bias = CpuF32Weights.OfOptional(bias);
        CpuF32Operands.Require(nameof(Conv2D), output, input, weight, bias);
        long N = input.Shape[0];
        long Cin = input.Shape[1];
        long H = input.Shape[2];
        long W = input.Shape[3];

        long Cout = weight.Shape[0];
        long KH = weight.Shape[2];
        long KW = weight.Shape[3];

        long outH = output.Shape[2];
        long outW = output.Shape[3];

        float* pInput = (float*)input.DataPointer;
        float* pWeight = (float*)weight.DataPointer;
        float* pOutput = (float*)output.DataPointer;
        float* pBias = bias != null ? (float*)bias.DataPointer : null;

        int colRows = checked((int)(Cin * KH * KW));
        long colCols = checked(outH * outW);
        if (colCols == 0 || N == 0 || Cout == 0) return;

        // A later window can still need input pixels covered by an earlier output.
        // Preserve aliased inputs, including distinct views of the same host allocation.
        using Tensor? saved = output.HasOverlappingHostStorageWithoutSync(input) ? new Tensor(input.Shape, DType.F32) : null;
        if (saved is not null)
        {
            NativeMemory.Copy(pInput, saved.DataPointer, checked((nuint)(input.Shape.ElementCount * sizeof(float))));
            pInput = (float*)saved.DataPointer;
        }

        // Check for 1x1 convolution shortcut
        bool is1x1 = KH == 1 && KW == 1 && strideH == 1 && strideW == 1 && padH == 0 && padW == 0;

        for (long n = 0; n < N; n++)
        {
            float* inputSlice = pInput + n * Cin * H * W;
            float* outputSlice = pOutput + n * Cout * outH * outW;

            if (is1x1)
            {
                // For 1x1 conv, the im2col is an identity: input is [Cin, H*W], weight is [Cout, Cin]
                // output = weight @ input_reshaped
                TensorShape weightMatShape = new TensorShape(Cout, Cin);
                TensorShape inputMatShape = new TensorShape(Cin, H * W);
                TensorShape outputMatShape = new TensorShape(Cout, outH * outW);

                Tensor weightMat = new Tensor(pWeight, weightMatShape, DType.F32);
                Tensor inputMat = new Tensor(inputSlice, inputMatShape, DType.F32);
                Tensor outputMat = new Tensor(outputSlice, outputMatShape, DType.F32);

                MatMulKernels.MatMul(outputMat, weightMat, inputMat);
            }
            else
            {
                int channels = checked((int)Cout);
                long bytes = ScratchBytes(colRows, colCols, scratchBytes);
                int window = checked((int)(bytes / sizeof(float) / colRows));
                NativeMemory.Clear(outputSlice, checked((nuint)(Cout * colCols * sizeof(float))));
                float* colBuffer = (float*)NativeMemory.Alloc(checked((nuint)bytes));
                try
                {
                    Tensor.LifetimeProbe?.OnCpuScratch(bytes);
                    for (long first = 0; first < colCols; first += window)
                    {
                        int count = (int)Math.Min(window, colCols - first);
                        Im2Col(inputSlice, colBuffer, Cin, H, W, KH, KW, outW, strideH, strideW, padH, padW, first, count);
                        MatMulKernels.MultiplyInto(outputSlice + first, pWeight, colBuffer, channels, count, colRows, colCols);
                    }
                }
                finally
                {
                    NativeMemory.Free(colBuffer);
                }
            }

            if (pBias != null)
            {
                long spatialSize = outH * outW;
                for (long c = 0; c < Cout; c++)
                {
                    float biasVal = pBias[c];
                    float* channelOut = outputSlice + c * spatialSize;

                    long s = 0;

                    if (Avx2.IsSupported)
                    {
                        Vector256<float> vBias = Vector256.Create(biasVal);
                        long vectorEnd = spatialSize - Vector256<float>.Count + 1;

                        for (; s < vectorEnd; s += Vector256<float>.Count)
                        {
                            Vector256<float> vOut = Avx.LoadVector256(channelOut + s);
                            Avx.Store(channelOut + s, Avx.Add(vOut, vBias));
                        }
                    }
                    else if (AdvSimd.IsSupported)
                    {
                        Vector128<float> vBias = Vector128.Create(biasVal);
                        long vectorEnd = spatialSize - Vector128<float>.Count + 1;

                        for (; s < vectorEnd; s += Vector128<float>.Count)
                        {
                            Vector128<float> vOut = AdvSimd.LoadVector128(channelOut + s);
                            AdvSimd.Store(channelOut + s, AdvSimd.Add(vOut, vBias));
                        }
                    }

                    for (; s < spatialSize; s++)
                    {
                        channelOut[s] += biasVal;
                    }
                }
            }
        }
    }

    /// <summary>Converts an input image into a column matrix for GEMM-based convolution. Each column corresponds to one output spatial location and contains the flattened receptive field from all input channels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Im2Col(
        float* input,
        float* colBuffer,
        long Cin,
        long H,
        long W,
        long KH,
        long KW,
        long outW,
        int strideH,
        int strideW,
        int padH,
        int padW,
        long first,
        int count)
    {
        long firstRow = first / outW, firstColumn = first % outW;
        long lastRow = (first + count - 1) / outW, afterLast = (first + count - 1) % outW + 1;
        long colIdx = 0;

        for (long c = 0; c < Cin; c++)
        {
            float* channelIn = input + c * H * W;

            for (long kh = 0; kh < KH; kh++)
            {
                for (long kw = 0; kw < KW; kw++)
                {
                    for (long oh = firstRow; oh <= lastRow; oh++)
                    {
                        long ih = oh * strideH - padH + kh;
                        long end = oh == lastRow ? afterLast : outW;

                        for (long ow = oh == firstRow ? firstColumn : 0; ow < end; ow++)
                        {
                            long iw = ow * strideW - padW + kw;

                            if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                            {
                                colBuffer[colIdx] = channelIn[ih * W + iw];
                            }
                            else
                            {
                                colBuffer[colIdx] = 0.0f;
                            }

                            colIdx++;
                        }
                    }
                }
            }
        }
    }
}
