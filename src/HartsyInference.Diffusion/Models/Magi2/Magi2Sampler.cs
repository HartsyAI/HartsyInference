using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>Text-to-video and stereo audio sampling for the MAGI-2 W4A8 checkpoint at 25 fps.</summary>
internal static class Magi2Sampler
{
    /// <summary>Video is decoded in groups of four after the first frame, with one repeated tail frame.</summary>
    public static (int Video, int Audio) Lengths(double seconds)
    {
        if (!double.IsFinite(seconds) || seconds <= 0)
            throw new ArgumentOutOfRangeException(nameof(seconds));
        int count = checked(1 + (int)Math.Ceiling((seconds * 25 - 2) / 4));
        int frames = checked(2 + (count - 1) * 4);
        return (count, checked((int)Math.Ceiling(frames * 44100d / (25 * 1024))));
    }

    /// <summary>Fill owned F32 [1,48,T,H,W] and [A,64] latent buffers. Inputs and checkpoint are borrowed.</summary>
    public static void Sample(IBackend host, ShardedSafeTensorSet source, Tensor text, Tensor video, Tensor audio,
        long seed, int steps = 16, Magi2Residency? residency = null, CancellationToken cancel = default,
        Action<int>? progress = null, bool prefetch = true, IBackend? transformerBackend = null, int startStep = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(steps);
        if (video.DType != DType.F32 || video.Shape.Rank != 5 || video.Shape[0] != 1 || video.Shape[1] != 48 ||
            audio.DType != DType.F32 || audio.Shape.Rank != 2 || audio.Shape[1] != 64 ||
            text.DType != DType.F32 || text.Shape.Rank != 2 || text.Shape[1] != 5120)
            throw new ArgumentException("Expected F32 video [1,48,T,H,W], audio [A,64], text [L,5120].");
        cancel.ThrowIfCancellationRequested();
        int frames = checked((int)video.Shape[2]), height = checked((int)video.Shape[3]), width = checked((int)video.Shape[4]);
        int a = checked((int)audio.Shape[0]), l = checked((int)text.Shape[0]);
        int v = checked(frames * height * width);
        if (v == 0 || a == 0 || l == 0)
            throw new ArgumentException("The generation needs all three modalities.");
        int count = checked(v + a + l);
        int[] types = new int[count];
        Array.Fill(types, 1, v, a);
        Array.Fill(types, 2, v + a, l);
        using Tensor coords = new(new TensorShape(count, 10), DType.F32);
        Coordinates(coords.AsSpan<float>(), frames, height, width, a, l);
        using Tensor time = new(new TensorShape(count, 64), DType.F32);
        using Tensor videoTime = time.SliceRows(0, v);
        using Tensor audioTime = time.SliceRows(v, a);
        using Tensor textTime = time.SliceRows(v + a, l);
        DiTUtils.SinusoidalTimestepEmbedding(textTime, 0, l, 64);
        using Tensor rows = new(time.Shape, DType.F32);
        rows.AsSpan<float>().Clear();
        using Tensor prediction = new(rows.Shape, DType.F32);
        using Tensor velocity = new(video.Shape, DType.F32);
        using Tensor audioVelocity = prediction.SliceRows(v, a);
        FlowMatchEulerDiscreteScheduler vs = new(7), audioSchedule = new(3);
        vs.SetTimesteps(steps);
        audioSchedule.SetTimesteps(steps);
        if ((uint)startStep >= (uint)steps)
            throw new ArgumentOutOfRangeException(nameof(startStep));
        if (startStep == 0)
        {
            Noise(video, seed, "base_video");
            Noise(audio, seed, "base_audio");
        }
        Magi2Transformer transformer = new(source, packed: true, residency);
        StridedView slots = VideoSlots(v);
        for (int step = startStep; step < steps; step++)
        {
            cancel.ThrowIfCancellationRequested();
            DiTUtils.SinusoidalTimestepEmbedding(videoTime, vs.SigmaAt(step) * 1000, v, 64);
            DiTUtils.SinusoidalTimestepEmbedding(audioTime, audioSchedule.SigmaAt(step) * 1000, a, 64);
            host.CopyStrided(rows, video, StridedCopySpec.Scatter(slots));
            audio.AsReadOnlySpan<float>().CopyTo(rows.AsSpan<float>()[(v * 64)..]);
            using (StageProfiler.Begin(transformerBackend ?? host, "magi2", "step"))
                transformer.Forward(transformerBackend ?? host, prediction, rows, text, coords, types, time, count, cancel,
                    prefetch ? Magi2ExpertLayer.ReadAheadBytes : 0);
            host.CopyStrided(velocity, prediction, StridedCopySpec.Gather(slots));
            vs.Step(video, velocity, video, step);
            audioSchedule.Step(audio, audioVelocity, audio, step);
            progress?.Invoke(step + 1);
        }
    }

    // Channel-major video occupies the first 48 lanes of each 64-wide transformer row.
    internal static StridedView VideoSlots(int tokens) => new([48, tokens], [1, 64]);

    private static void Noise(Tensor tensor, long seed, string stream)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(FormattableString.Invariant($"{seed}:{stream}")));
        new TorchCompatibleNoise.Stream(BinaryPrimitives.ReadInt64LittleEndian(hash) & long.MaxValue).Fill(tensor.AsSpan<float>());
    }

    internal static void Coordinates(Span<float> data, int t, int h, int w, int audio, int text)
    {
        float seconds = Math.Max((1 + (t - 1) * 4) / 25f, audio / 43.066f);
        int offset = 0;
        for (int frame = 0; frame < t; frame++)
        {
            float position = frame == 0 ? 0 : (0.04f + (seconds - 0.04f) / (t - 1) * (frame - 0.5f)) * 5;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    ReadOnlySpan<float> row = [0, position, y, x, t, h, w, t, h, w];
                    row.CopyTo(data[offset..]);
                    offset += 10;
                }
        }
        for (int i = 0; i < audio; i++, offset += 10)
        {
            ReadOnlySpan<float> row = [1, (i + 0.5f) * (seconds / audio) * 5, 0, 0, audio, 1, 1, audio, 1, 1];
            row.CopyTo(data[offset..]);
        }
        for (int i = 0; i < text; i++, offset += 10)
        {
            ReadOnlySpan<float> row = [2 + i, 0, 0, 0, text, 1, 1, 1, 1, 1];
            row.CopyTo(data[offset..]);
        }
    }
}
