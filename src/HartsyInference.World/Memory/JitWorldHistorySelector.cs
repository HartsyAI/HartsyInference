using System.Buffers;

namespace HartsyInference.World.Memory;

/// <summary>Retrieves up to two completed 17-frame blocks by camera position and orientation using JiT-World's
/// <c>camera_generated_two_blocks_v4</c> policy. The immediately preceding block is supplied separately.</summary>
public static class JitWorldHistorySelector
{
    public const int FramesPerBlock = 17;
    private const int PoseSize = 16;
    private static readonly int[] Offsets = [0, 2, 6, 10, 14];

    /// <summary>Returns zero-based block indices in chronological order. Supply contiguous row-major OpenCV 4×4
    /// camera-to-world matrices from frame zero through the target, in double precision. A partial final block
    /// repeats its last available pose for missing sample points. Poses beyond the target are ignored.</summary>
    public static int[] Select(ReadOnlySpan<double> cameraToWorld, int targetBlock, int validFrames = FramesPerBlock,
        CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(targetBlock);
        if (validFrames is < 1 or > FramesPerBlock)
            throw new ArgumentOutOfRangeException(nameof(validFrames));
        long frameCount = (long)targetBlock * FramesPerBlock + validFrames;
        if (cameraToWorld.Length % PoseSize != 0 || cameraToWorld.Length / PoseSize < frameCount)
            throw new ArgumentException("Expected complete 4×4 poses through the target block.", nameof(cameraToWorld));

        cancellationToken.ThrowIfCancellationRequested();
        ReadOnlySpan<double> poses = cameraToWorld[..((int)frameCount * PoseSize)];
        for (int frame = 0; frame < frameCount; frame++)
        {
            if (frame % FramesPerBlock == 0) cancellationToken.ThrowIfCancellationRequested();
            if (!IsRigid(poses.Slice(frame * PoseSize, PoseSize)))
                throw new ArgumentException($"Frame {frame} needs a finite rigid camera-to-world pose.", nameof(cameraToWorld));
        }
        if (targetBlock < 2) return [];

        int candidates = targetBlock - 1;
        ReadOnlySpan<double> query = poses[(targetBlock * FramesPerBlock * PoseSize)..];
        double[] buffer = ArrayPool<double>.Shared.Rent(candidates * Offsets.Length * Offsets.Length);
        try
        {
            int count = 0;
            for (int block = 0; block < candidates; block++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                ReadOnlySpan<double> history = poses.Slice(block * FramesPerBlock * PoseSize, FramesPerBlock * PoseSize);
                count += CollectDistances(query, history, buffer.AsSpan(count));
            }
            double scale = MedianOrOne(buffer.AsSpan(0, count));
            int best = -1, second = -1, rejected = -1;
            double firstScore = double.PositiveInfinity, secondScore = double.PositiveInfinity;
            for (int block = 0; block < candidates; block++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                ReadOnlySpan<double> history = poses.Slice(block * FramesPerBlock * PoseSize, FramesPerBlock * PoseSize);
                double score = Score(query, history, scale);
                if (double.IsPositiveInfinity(score))
                {
                    rejected = block;
                }
                else if (score <= firstScore)
                {
                    // For equal views prefer the most recent state of moving objects.
                    second = best;
                    secondScore = firstScore;
                    best = block;
                    firstScore = score;
                }
                else if (score <= secondScore)
                {
                    second = block;
                    secondScore = score;
                }
            }

            if (best < 0)
                return candidates == 1 ? [0] : [candidates - 2, candidates - 1];
            if (second < 0) second = rejected;
            if (second < 0) return [best];
            return best < second ? [best, second] : [second, best];
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buffer);
        }
    }

    private static int CollectDistances(ReadOnlySpan<double> query, ReadOnlySpan<double> history, Span<double> distances)
    {
        int count = 0;
        foreach (int offset in Offsets)
        {
            ReadOnlySpan<double> q = Sample(query, offset);
            bool matched = false;
            foreach (int past in Offsets)
            {
                ReadOnlySpan<double> h = Sample(history, past);
                if (!Compatible(q, h)) continue;
                matched = true;
                double distance = Distance(q, h);
                if (distance > 0) distances[count++] = distance;
            }
            // Reject the entire block before its distances can affect the common scale.
            if (!matched) return 0;
        }
        return count;
    }

    private static double Score(ReadOnlySpan<double> query, ReadOnlySpan<double> history, double scale)
    {
        double total = 0;
        foreach (int offset in Offsets)
        {
            ReadOnlySpan<double> q = Sample(query, offset);
            double nearest = double.PositiveInfinity;
            foreach (int past in Offsets)
            {
                ReadOnlySpan<double> h = Sample(history, past);
                if (!Compatible(q, h)) continue;
                double trace = 0;
                for (int row = 0; row < 3; row++)
                    for (int col = 0; col < 3; col++)
                        trace += q[row * 4 + col] * h[row * 4 + col];
                double angle = Math.Acos(Math.Clamp((trace - 1) * 0.5, -1, 1));
                double normalized = Distance(q, h) / scale;
                if (!double.IsFinite(normalized))
                    throw new ArgumentException("Camera distances exceed the supported dynamic range.");
                nearest = Math.Min(nearest, normalized + angle / Math.PI);
            }
            if (double.IsPositiveInfinity(nearest)) return nearest;
            total += nearest;
            if (!double.IsFinite(total))
                throw new ArgumentException("Camera distances exceed the supported dynamic range.");
        }
        return total / Offsets.Length;
    }

    private static ReadOnlySpan<double> Sample(ReadOnlySpan<double> block, int offset)
        => block.Slice(Math.Min(offset, block.Length / PoseSize - 1) * PoseSize, PoseSize);

    private static bool Compatible(ReadOnlySpan<double> q, ReadOnlySpan<double> h)
        => q[2] * h[2] + q[6] * h[6] + q[10] * h[10] >= Math.Cos(Math.PI / 2) - 1e-12;

    private static double Distance(ReadOnlySpan<double> q, ReadOnlySpan<double> h)
    {
        double x = q[3] - h[3], y = q[7] - h[7], z = q[11] - h[11];
        double distance = double.Hypot(double.Hypot(x, y), z);
        if (!double.IsFinite(distance))
            throw new ArgumentException("Camera separation exceeds the supported range.");
        return distance;
    }

    private static double MedianOrOne(Span<double> values)
    {
        if (values.IsEmpty) return 1;
        values.Sort();
        int mid = values.Length / 2;
        return values.Length % 2 != 0 ? values[mid] : values[mid - 1] + (values[mid] - values[mid - 1]) * 0.5;
    }

    private static bool IsRigid(ReadOnlySpan<double> pose)
    {
        foreach (double element in pose)
            if (!double.IsFinite(element)) return false;
        if (Math.Abs(pose[12]) > 1e-5 || Math.Abs(pose[13]) > 1e-5 || Math.Abs(pose[14]) > 1e-5 ||
            Math.Abs(pose[15] - 1) > 2e-5)
            return false;
        for (int i = 0; i < 3; i++)
        {
            for (int j = i; j < 3; j++)
            {
                double dot = pose[i] * pose[j] + pose[i + 4] * pose[j + 4] + pose[i + 8] * pose[j + 8];
                if (i == j ? Math.Abs(dot - 1) > 0.00101 : Math.Abs(dot) > 0.001) return false;
            }
        }
        double determinant = pose[0] * (pose[5] * pose[10] - pose[6] * pose[9])
            - pose[1] * (pose[4] * pose[10] - pose[6] * pose[8])
            + pose[2] * (pose[4] * pose[9] - pose[5] * pose[8]);
        return Math.Abs(determinant - 1) <= 0.00101;
    }
}
