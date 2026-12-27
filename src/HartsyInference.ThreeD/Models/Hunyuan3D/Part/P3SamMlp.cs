using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ThreeD.Models.Hunyuan3D.Part;

/// <summary>A P3-SAM MLP: <c>Linear, GELU, Linear, GELU, Linear</c> (state-dict keys <c>{prefix}.0</c>, <c>.2</c>, <c>.4</c>), held as owned F32 tensors, with the matrix
/// products going through the backend.</summary>
internal sealed class P3SamMlp : IDisposable
{
    private readonly Tensor[] _layers = new Tensor[6];
    public Tensor T0 => _layers[0];
    public Tensor TB0 => _layers[1];
    public Tensor T1 => _layers[2];
    public Tensor TB1 => _layers[3];
    public Tensor T2 => _layers[4];
    public Tensor TB2 => _layers[5];
    public readonly int In, Hidden, Out;

    public P3SamMlp(IReadOnlyDictionary<string, Tensor> weights, string prefix)
    {
        // Validate all six descriptors before touching a mapped page or allocating a copy.
        Tensor w0 = Get(weights, prefix, 0, "weight"), w2 = Get(weights, prefix, 4, "weight");
        Hidden = (int)w0.Shape[0];
        In = (int)w0.Shape[1];
        Out = (int)w2.Shape[0];
        if (w2.Shape[1] != Hidden)
            throw new HartsyInferenceException($"P3-SAM weight '{prefix}.4.weight' must have {Hidden} columns.");
        Tensor[] source =
        [
            w0, Get(weights, prefix, 0, "bias", new TensorShape(Hidden)),
            Get(weights, prefix, 2, "weight", new TensorShape(Hidden, Hidden)), Get(weights, prefix, 2, "bias", new TensorShape(Hidden)),
            w2, Get(weights, prefix, 4, "bias", new TensorShape(Out)),
        ];
        try
        {
            for (int i = 0; i < source.Length; i++)
                _layers[i] = Own(source[i].AsReadOnlySpan<float>(), source[i].Shape);
        }
        catch
        {
            Release(failed: true);
            throw;
        }
    }

    /// <summary>Releases the layer tensors.</summary>
    public void Dispose() => Release(failed: false);

    private void Release(bool failed)
    {
        Exception? first = null;
        foreach (Tensor? tensor in _layers)
        {
            try { tensor?.Dispose(); }
            catch (Exception error) { first ??= error; }
        }
        if (!failed && first is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(first).Throw();
    }

    // A weight tensor made once. ForceF32Gemm keeps its matrix products in F32 on a GPU backend (the default path casts both operands to F16).
    internal static Tensor Own(float[] values, params long[] shape) => Own(values, new TensorShape(shape));

    private static Tensor Own(ReadOnlySpan<float> values, TensorShape shape)
    {
        if (values.Length != shape.ElementCount)
            throw new ArgumentException($"Expected {shape.ElementCount} values for {shape}, got {values.Length}.", nameof(values));
        Tensor tensor = new(shape, DType.F32) { ForceF32Gemm = true };
        try
        {
            values.CopyTo(tensor.AsSpan<float>());
            return tensor;
        }
        catch
        {
            tensor.Dispose();
            throw;
        }
    }

    /// <summary>The per-column maximum over the rows of <paramref name="source"/> <c>[rows, width]</c> (reads it back to the host), split over cores.</summary>
    internal static unsafe float[] MaxRows(Tensor source, int rows, int width)
    {
        if (rows <= 0 || width <= 0 || source.DType != DType.F32 || source.Shape != new TensorShape(rows, width))
            throw new ArgumentException("Max pooling requires an F32 tensor of the specified row count and width.", nameof(source));
        float* data = (float*)source.DataPointer;
        int chunks = Math.Max(1, Math.Min(Environment.ProcessorCount, rows / 1024));
        float[][] partial = new float[chunks][];
        Parallel.For(0, chunks, chunk =>
        {
            float[] max = new float[width];
            Array.Fill(max, float.NegativeInfinity);
            int from = (int)((long)rows * chunk / chunks), to = (int)((long)rows * (chunk + 1) / chunks);
            for (int i = from; i < to; i++)
            {
                float* row = data + (long)i * width;
                for (int c = 0; c < width; c++)
                    if (row[c] > max[c])
                        max[c] = row[c];
            }

            partial[chunk] = max;
        });
        GC.KeepAlive(source);
        float[] result = partial[0];
        for (int k = 1; k < chunks; k++)
            for (int c = 0; c < width; c++)
                result[c] = Math.Max(result[c], partial[k][c]);
        return result;
    }

    /// <summary>All rows through the whole MLP.</summary>
    public float[] Forward(IBackend backend, float[] rows, int count)
    {
        float[] h = Matmul(backend, rows, count, In, T0, Hidden, TB0);
        h = Gelu(backend, h);
        h = Matmul(backend, h, count, Hidden, T1, Hidden, TB1);
        h = Gelu(backend, h);
        return Matmul(backend, h, count, Hidden, T2, Out, TB2);
    }

    /// <summary>One row through the whole MLP.</summary>
    public float[] ForwardRow(IBackend backend, float[] row) => Forward(backend, row, 1);

    // nn.GELU (exact, erf based) through the backend's own kernel.
    internal static float[] Gelu(IBackend backend, float[] x)
    {
        using Tensor input = new(new TensorShape(x.Length), DType.F32);
        using Tensor output = new(new TensorShape(x.Length), DType.F32);
        Copy(x, input);
        backend.GeluErf(output, input);
        float[] y = new float[x.Length];
        Read(output, y);
        return y;
    }

    internal static float[] Matmul(IBackend backend, float[] input, int rows, int inDim, Tensor weight, int outDim, Tensor? bias)
    {
        using Tensor x = new(new TensorShape(rows, inDim), DType.F32);
        using Tensor y = new(new TensorShape(rows, outDim), DType.F32);
        Copy(input, x);
        backend.Linear(y, x, weight, bias);
        float[] result = new float[(long)rows * outDim];
        Read(y, result);
        return result;
    }

    internal static void Copy(float[] source, Tensor destination)
    {
        if (destination.DType != DType.F32 || source.Length != destination.ElementCount)
            throw new ArgumentException("The destination must be F32 and match the source length.", nameof(destination));
        source.AsSpan().CopyTo(destination.AsSpan<float>());
    }

    /// <summary>Writes rows of <paramref name="left"/> (<paramref name="leftWidth"/> values each) followed by rows of <paramref name="right"/> into <paramref name="destination"/>.</summary>
    internal static void CopyRows(float[] left, int leftWidth, float[] right, int rightWidth, int rows, Tensor destination)
    {
        int width = checked(leftWidth + rightWidth);
        if (rows < 0 || leftWidth < 0 || rightWidth < 0 || left.Length != (long)rows * leftWidth || right.Length != (long)rows * rightWidth
            || destination.DType != DType.F32 || destination.Shape != new TensorShape(rows, width) || destination.ElementCount > int.MaxValue)
            throw new ArgumentException("The input rows and F32 output must match the specified widths and row count.");
        Span<float> target = destination.AsSpan<float>();
        for (int i = 0; i < rows; i++)
        {
            left.AsSpan(i * leftWidth, leftWidth).CopyTo(target.Slice(i * width, leftWidth));
            right.AsSpan(i * rightWidth, rightWidth).CopyTo(target.Slice(i * width + leftWidth, rightWidth));
        }
    }

    internal static void Fill(Tensor destination, float value)
    {
        if (destination.DType != DType.F32)
            throw new ArgumentException("F32 destination required.", nameof(destination));
        destination.AsSpan<float>().Fill(value);
    }

    internal static void Read(Tensor source, float[] destination)
    {
        if (source.DType != DType.F32 || source.ElementCount != destination.Length)
            throw new ArgumentException("The source must be F32 and match the destination length.", nameof(source));
        source.AsReadOnlySpan<float>().CopyTo(destination);
    }

    private static Tensor Get(IReadOnlyDictionary<string, Tensor> weights, string prefix, int layer, string kind, TensorShape? expected = null)
    {
        string key = $"{prefix}.{layer}.{kind}";
        if (!weights.TryGetValue(key, out Tensor? tensor))
            throw new HartsyInferenceException($"P3-SAM weight '{key}' is missing.");
        if (tensor.DType != DType.F32)
            throw new HartsyInferenceException($"P3-SAM weight '{key}' must be F32, got {tensor.DType.Name}.");
        if (expected is TensorShape shape && tensor.Shape != shape)
            throw new HartsyInferenceException($"P3-SAM weight '{key}' has shape {tensor.Shape}, expected {shape}.");
        if (expected is null && (tensor.Shape.Rank != 2 || tensor.Shape[0] is <= 0 or > int.MaxValue || tensor.Shape[1] is <= 0 or > int.MaxValue))
            throw new HartsyInferenceException($"P3-SAM weight '{key}' must be a nonempty matrix with supported dimensions, got {tensor.Shape}.");
        if (tensor.ElementCount > int.MaxValue)
            throw new HartsyInferenceException($"P3-SAM weight '{key}' exceeds the supported span length.");
        return tensor;
    }
}
