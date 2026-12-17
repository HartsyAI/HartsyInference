using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>Moves on frame-major sequences: F32 <c>[frames · lanes, channels, 1, width]</c>, one NCHW image row per time
/// step, lane-minor. Lanes are independent streams sharing weights (channel groups run as a batch); width is the
/// non-time axis, such as frequency bins. Each time step is a batch item, so the CPU backend computes a step the
/// same way whatever the chunk length, and a stream decoded in pieces there is bit-identical to one decoded whole.</summary>
internal static class FrameMajor
{
    /// <summary>Checks <paramref name="sequence"/> is a frame-major F32 tensor of <paramref name="lanes"/> lanes and
    /// returns its frame count.</summary>
    public static int Frames(Tensor sequence, int lanes, string name)
    {
        ArgumentNullException.ThrowIfNull(sequence, name);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(lanes);
        if (sequence.DType != DType.F32 || sequence.Shape.Rank != 4 || sequence.Shape[2] != 1)
        {
            throw new ArgumentException(
                $"A frame-major sequence is F32 [rows, channels, 1, width], not {sequence.Shape} {sequence.DType.Name}.", name);
        }
        if (sequence.Shape[0] % lanes != 0)
            throw new ArgumentException($"{sequence.Shape[0]} rows do not split into {lanes} lanes.", name);
        return (int)(sequence.Shape[0] / lanes);
    }

    /// <summary>Nearest-neighbour upsampling: every time step repeated <paramref name="timeRepeat"/> times and every
    /// width position <paramref name="widthRepeat"/> times. The caller owns the result.</summary>
    public static Tensor Repeat(IBackend backend, Tensor input, int lanes, int timeRepeat, int widthRepeat)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(timeRepeat);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(widthRepeat);
        int frames = Frames(input, lanes, nameof(input));
        long channels = input.Shape[1], width = input.Shape[3];
        Tensor output = new(new TensorShape((long)frames * timeRepeat * lanes, channels, 1, width * widthRepeat), DType.F32);
        long lane = channels * width;
        StridedView source = new([frames, timeRepeat, lanes, channels, width, widthRepeat],
            [lanes * lane, 0, lane, width, 1, 0]);
        backend.CopyStrided(output, input, StridedCopySpec.Gather(source));
        return output;
    }

    /// <summary>Adds a per-channel <paramref name="bias"/> (<c>[channels]</c>, F32) to every row and width position,
    /// in place.</summary>
    public static void AddChannelBias(IBackend backend, Tensor sequence, Tensor bias)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(bias);
        long rows = sequence.Shape[0], channels = sequence.Shape[1], width = sequence.Shape[3];
        if (bias.ElementCount != channels || bias.DType != DType.F32)
            throw new ArgumentException($"The bias is F32 [{channels}], not {bias.Shape} {bias.DType.Name}.", nameof(bias));
        StridedView source = new([rows, channels, width], [0, 1, 0]);
        backend.AccumulateStrided(sequence, bias, new StridedCopySpec(StridedView.Of([rows, channels, width]), source));
    }

    /// <summary>Copies rows <c>[first, first + count)</c> of <paramref name="source"/> over rows <c>[at, at + count)</c>
    /// of <paramref name="destination"/>; both share channels and width.</summary>
    public static void CopyRows(IBackend backend, Tensor destination, long at, Tensor source, long first, long count)
    {
        ArgumentNullException.ThrowIfNull(backend);
        long row = source.Shape[1] * source.Shape[2] * source.Shape[3];
        if (destination.ElementCount / destination.Shape[0] != row)
            throw new ArgumentException($"Rows of {source.Shape} do not fit rows of {destination.Shape}.", nameof(destination));
        if (count == 0)
            return;
        StridedView to = new([count, row], [row, 1], at * row);
        StridedView from = new([count, row], [row, 1], first * row);
        backend.CopyStrided(destination, source, new StridedCopySpec(to, from));
    }
}
