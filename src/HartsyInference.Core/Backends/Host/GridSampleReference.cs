using HartsyInference.Core.Backends.Contracts;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Host;

/// <summary>The executable form of <see cref="IBackend.GridSample2D"/> (<c>docs/BACKEND_OPS.md</c>): the host default and the oracle its kernel is
/// checked against. The kernel performs the same rounded operations in the same order, so the two agree bit for bit.</summary>
public static unsafe class GridSampleReference
{
    public static void Apply(Tensor output, Tensor input, Tensor grid, in GridSampleSpec spec, Tensor? weights)
    {
        GridSampleGeometry g = GridSampleContract.Validate(output, input, grid, weights, spec);
        GridSampleSpec mode = spec;
        nint source = (nint)input.DataPointer, positions = (nint)grid.DataPointer, scales = weights is null ? 0 : (nint)weights.DataPointer, target = (nint)output.DataPointer;
        long inputPlane = (long)g.InputHeight * g.InputWidth;
        Parallel.For(0, g.Batch * g.Channels, plane =>
        {
            long item = plane / g.Channels * g.Samples;
            float* src = (float*)source + plane * inputPlane;
            float* xy = (float*)positions + item * 2;
            float* w = scales == 0 ? null : (float*)scales + item;
            float* dst = (float*)target + plane * g.Samples;
            for (long i = 0; i < g.Samples; i++)
            {
                float value = Sample(src, g.InputHeight, g.InputWidth, Position(xy[2 * i + 1], g.InputHeight, mode), Position(xy[2 * i], g.InputWidth, mode));
                dst[i] = w is null ? value : value * w[i];
            }
        });
    }

    /// <summary>One grid number as a pixel position on an axis of extent <paramref name="size"/>.</summary>
    private static float Position(float coordinate, int size, in GridSampleSpec spec)
    {
        float position = spec.Coordinates switch
        {
            GridSampleCoordinates.AlignCorners => (coordinate + 1f) * 0.5f * (size - 1),
            GridSampleCoordinates.HalfPixel => ((coordinate + 1f) * size - 1f) * 0.5f,
            _ => coordinate,
        };
        if (spec.Padding != GridSamplePadding.Border) return position;
        return position < 0f ? 0f : position > size - 1 ? size - 1 : position;   // NaN stays NaN and samples zero
    }

    private static float Sample(float* plane, int h, int w, float y, float x)
    {
        if (!(y > -1f && y < h && x > -1f && x < w)) return 0f;   // also false for NaN
        int y0 = (int)MathF.Floor(y), x0 = (int)MathF.Floor(x), y1 = y0 + 1, x1 = x0 + 1;
        float ly = y - y0, lx = x - x0, hy = 1f - ly, hx = 1f - lx;
        float v = 0f;
        if (y0 >= 0 && x0 >= 0) v += hy * hx * plane[(long)y0 * w + x0];
        if (y0 >= 0 && x1 < w) v += hy * lx * plane[(long)y0 * w + x1];
        if (y1 < h && x0 >= 0) v += ly * hx * plane[(long)y1 * w + x0];
        if (y1 < h && x1 < w) v += ly * lx * plane[(long)y1 * w + x1];
        return v;
    }
}
