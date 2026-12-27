using System.Numerics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;

namespace HartsyInference.World.Memory;

/// <summary>Visible bounds in normalized left, top, right, bottom order after depth testing.</summary>
public readonly record struct JitWorldBox(string TrackId, double Left, double Top, double Right, double Bottom);

/// <summary>One block of 17 interleaved RGB control images and five groups of regional attention masks.</summary>
/// <param name="Rgb">Frame-major RGB24 at 832 by 480.</param>
/// <param name="Regions">Row-major [5, 15, 26, track count] membership in the supplied label order.</param>
public sealed record JitWorldGrounding(byte[] Rgb, bool[] Regions)
{
    public const int Width = 832;
    public const int Height = 480;
    private const int Columns = Width / 32;
    private const int Rows = Height / 32;
    private const int FrameBytes = Width * Height * 3;
    private const int Groups = 5;
    private const int Stroke = 4;

    /// <summary>Prepare one recorded DMD block. Supply all tracks, including those invisible in this block,
    /// in the same order on every call. Later outlines overwrite earlier colors, but masks preserve overlaps.</summary>
    public static JitWorldGrounding Encode(IReadOnlyList<string> tracks, IReadOnlyList<IReadOnlyList<JitWorldBox>> frames,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tracks);
        ArgumentNullException.ThrowIfNull(frames);
        if (frames.Count != JitWorldHistorySelector.FramesPerBlock)
            throw new ArgumentException("Expected a complete 17-frame block.", nameof(frames));
        if (tracks.Count is < 1 or > 512)
            throw new ArgumentOutOfRangeException(nameof(tracks), "Expected 1 to 512 object tracks.");
        cancellationToken.ThrowIfCancellationRequested();
        Dictionary<string, int> indices = new(StringComparer.Ordinal);
        for (int i = 0; i < tracks.Count; i++)
        {
            if (string.IsNullOrWhiteSpace(tracks[i]) || !indices.TryAdd(tracks[i], i))
                throw new ArgumentException("Expected unique, nonempty track IDs.", nameof(tracks));
        }
        int count = indices.Count;
        (byte R, byte G, byte B)[] palette = RecordingColors(count);
        byte[] rgb = new byte[frames.Count * FrameBytes];
        bool[] regions = new bool[Groups * Rows * Columns * count];
        int[] seen = new int[count];
        for (int frame = 0; frame < frames.Count; frame++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            IReadOnlyList<JitWorldBox> boxes = frames[frame] ?? throw new ArgumentException($"Missing frame {frame}.", nameof(frames));
            // The VAE emits a row for frame zero and one for each subsequent group of four.
            int group = (frame + 3) / 4;
            foreach (JitWorldBox box in boxes)
            {
                if (box.TrackId is null || !indices.TryGetValue(box.TrackId, out int track) || seen[track] == frame + 1)
                    throw new ArgumentException($"Unknown or repeated track in frame {frame}.", nameof(frames));
                seen[track] = frame + 1;
                if (!(box.Left >= 0 && box.Left < box.Right && box.Right <= 1
                    && box.Top >= 0 && box.Top < box.Bottom && box.Bottom <= 1))
                    throw new ArgumentException($"Invalid normalized box in frame {frame}.", nameof(frames));
                Draw(rgb.AsSpan(frame * FrameBytes, FrameBytes), box, palette[track]);
                for (int row = 0; row < Rows; row++)
                {
                    double y = (double)row / Rows;
                    if (y >= box.Bottom || (double)(row + 1) / Rows <= box.Top) continue;
                    for (int col = 0; col < Columns; col++)
                    {
                        double x = (double)col / Columns;
                        if (x < box.Right && (double)(col + 1) / Columns > box.Left)
                            regions[((group * Rows + row) * Columns + col) * count + track] = true;
                    }
                }
            }
        }
        return new JitWorldGrounding(rgb, regions);
    }

    /// <summary>Pack a recording's 17-frame box control as 1,950 H3 rows. The upstream VAE sees a
    /// 22-frame sequence after tail padding, so the seeded noise has seven time positions per channel.</summary>
    public Tensor EncodeBoxRows(IBackend backend, MiniMaxH3VideoVaeEncoder encoder, CancellationToken cancel = default)
    {
        if (Rgb is null || Rgb.Length != FrameBytes * JitWorldHistorySelector.FramesPerBlock)
            throw new InvalidOperationException("Expected 17 RGB control frames.");
        return EncodeRows(backend, encoder, Rgb, 7, Groups, cancel);
    }

    /// <summary>Pack the first frame as 390 H3 rows. The reference repeats this image for 124 frames before
    /// taking position zero, so retain the 37-position noise stride without encoding seven unused chunks.</summary>
    public static Tensor EncodeReferenceRows(IBackend backend, MiniMaxH3VideoVaeEncoder encoder,
        ReadOnlySpan<byte> rgb, CancellationToken cancel = default)
    {
        if (rgb.Length != FrameBytes) throw new ArgumentException("Expected a single 832 by 480 RGB frame.", nameof(rgb));
        return EncodeRows(backend, encoder, rgb, 37, 1, cancel);
    }

    private static Tensor EncodeRows(IBackend backend, MiniMaxH3VideoVaeEncoder encoder, ReadOnlySpan<byte> rgb,
        int positions, int tokens, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(encoder);
        cancel.ThrowIfCancellationRequested();
        MiniMaxH3VideoVaeConfig config = encoder.Config;
        if (config.ClipLength != 17 || config.TokenDrop != 3 || config.TokensChunkSize != Groups
            || config.VaeRatio != 16 || config.LatentChannels != 24)
            throw new ArgumentException("Expected the H3 Ref2VA video encoder.", nameof(encoder));
        using Tensor noise = TorchCompatibleNoise.Randn(new TensorShape([1L, 24, positions, Height / 16, Width / 16]), 42);
        using Tensor latent = encoder.EncodeSampledPrefix(backend, rgb, Width, Height, noise, tokens, cancel);
        return MiniMaxH3Latents.PackVideo(latent, new MiniMaxH3Config());
    }

    private static void Draw(Span<byte> image, JitWorldBox box, (byte R, byte G, byte B) color)
    {
        int left = (int)Math.Round(box.Left * (Width - 1));
        int top = (int)Math.Round(box.Top * (Height - 1));
        int right = (int)Math.Round(box.Right * (Width - 1));
        int bottom = (int)Math.Round(box.Bottom * (Height - 1));
        for (int y = top; y <= bottom; y++)
        {
            bool edge = y - top < Stroke || bottom - y < Stroke;
            for (int x = left; x <= right; x++)
            {
                if (!edge && x - left >= Stroke && right - x >= Stroke)
                {
                    x = right - Stroke;
                    continue;
                }
                int start = (y * Width + x) * 3;
                image[start] = color.R;
                image[start + 1] = color.G;
                image[start + 2] = color.B;
            }
        }
    }

    // The recording encoder takes one Python random() offset, then shuffles the HSV wheel with getrandbits.
    private static (byte, byte, byte)[] RecordingColors(int count)
    {
        MersenneTwister19937 rng = MersenneTwister19937.FromSingleWordKey(42);
        double offset = ((rng.Next() >> 5) * 67108864d + (rng.Next() >> 6)) / 9007199254740992d;
        (byte, byte, byte)[] colors = new (byte, byte, byte)[count];
        for (int i = 0; i < count; i++)
        {
            double hue = (offset + (double)i / count) % 1d * 6;
            int sector = (int)hue;
            double part = hue - sector;
            const byte low = 71;
            byte falling = (byte)Math.Round((1 - part * 0.72) * 255);
            byte rising = (byte)Math.Round((1 - (1 - part) * 0.72) * 255);
            colors[i] = sector switch
            {
                0 => (255, rising, low),
                1 => (falling, 255, low),
                2 => (low, 255, rising),
                3 => (low, falling, 255),
                4 => (rising, low, 255),
                _ => (255, low, falling)
            };
        }
        for (int i = count - 1; i > 0; i--)
        {
            int shift = BitOperations.LeadingZeroCount((uint)i + 1);
            int j;
            do { j = (int)(rng.Next() >> shift); } while (j > i);
            (colors[i], colors[j]) = (colors[j], colors[i]);
        }
        return colors;
    }
}
