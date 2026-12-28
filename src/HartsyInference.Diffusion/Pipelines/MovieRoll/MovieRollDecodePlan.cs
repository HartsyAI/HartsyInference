using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Diffusion.Models.Vae;

namespace HartsyInference.Diffusion.Pipelines.MovieRoll;

/// <summary>One MovieRoll decode on one device. Static admission counts all weights. After sampling the live check counts only missing weights.</summary>
internal readonly record struct MovieRollDecodePlan(long Weights, long StepBytes, int Preferred, int Frames, long Destination, long History,
    long LateTails = 0, long AttentionFrame = 0)
{
    // Released VAE, RTX 3060: the pool-used peak was 16.1 times the largest activation at 480x272 chunk 1,
    // 14.6 at chunk 2 and 14.2 at 640x384 chunk 1. Keep this empirical estimate separate from clip-length costs.
    private const int ActivationMultiple = 16;

    internal static MovieRollDecodePlan For(HunyuanVideo15Vae vae, long weights, int height, int width, int frames)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(weights);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        HunyuanVideo15VaeConfig config = vae.Config;
        int preferred = Math.Min(frames, vae.ChunkFramesFor(height, width, MovieRollPipeline.DecodeActivationBytes));
        checked
        {
            long step = ActivationMultiple * vae.LargestActivationBytesPerLatentFrame(height, width);
            long pixels = (long)height * width;
            long outputFrames = 1L + (long)(frames - 1) * config.TemporalCompression;
            long destination = outputFrames * pixels * config.SpatialCompression * config.SpatialCompression * 3 * sizeof(float);
            long attentionFrame = config.BlockOutChannels[^1] * pixels * sizeof(float);
            long history = 2L * attentionFrame * frames;
            // The last pass has retired the input and first mid-block tails. Mid block 2 and every decoder
            // level still have theirs. Each residual holds two conv tails. Every level also ends in an
            // upsample conv or the RGB output conv. All use two frames of left context once available.
            long held = Math.Min(2, frames - 1);
            long tails = 2 * held * attentionFrame;
            for (int level = 0; level < config.BlockOutChannels.Length; level++)
            {
                int channels = config.BlockOutChannels[^(level + 1)];
                tails += (2L * (config.LayersPerBlock + 1) + 1) * held * channels * pixels * sizeof(float);
                if (config.DecoderSpatialUpsample(level)) pixels *= 4;
            }
            return new(weights, step, preferred, frames, destination, history, tails, attentionFrame);
        }
    }

    // Only the streamed decoder has a separate output. Its accumulated K and V stay live through the last
    // upsample. At mid attention the final frame also has copies of all visible K and V, a different peak.
    private long StreamedBase => checked(Weights + Destination + History);

    // The live residual, Q/K/V in both layouts and the accumulated output hold eight chunks. The query
    // and result of the current SDPA call each hold one frame. Its copied K/V hold the entire prefix.
    private long AttentionBase => checked(StreamedBase + History + LateTails + 2 * AttentionFrame);

    /// <summary>Incremental bytes for the exact chunk that will execute.</summary>
    internal long BytesFor(int chunk)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(chunk, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(chunk, Preferred);
        checked
        {
            if (chunk == Frames) return Weights + StepBytes * Frames;
            return Math.Max(StreamedBase + StepBytes * chunk, AttentionBase + 8 * AttentionFrame * chunk);
        }
    }

    internal long MinimumBytes => Preferred == Frames ? Math.Min(BytesFor(1), BytesFor(Frames)) : BytesFor(1);

    /// <summary>Prefer the entire clip if allowed. Otherwise keep the largest chunk under both limits.</summary>
    internal int Chunk(long room)
    {
        if (room < MinimumBytes) return 0;
        if (Preferred == Frames && (room - Weights) / StepBytes >= Frames) return Frames;
        long chunk = Math.Min(Math.Min(Preferred, Frames - 1), (room - StreamedBase) / StepBytes);
        if (AttentionFrame > 0) chunk = Math.Min(chunk, (room - AttentionBase) / (8 * AttentionFrame));
        return (int)chunk;
    }

    /// <summary>Apply a per-request peak limit to the full phase before subtracting weights already on the device.</summary>
    internal MovieRollDecodePlan Limit(long? ceiling, long resident)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(resident);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(resident, Weights);
        int preferred = ceiling is long bytes ? Chunk(bytes) : Preferred;
        if (preferred == 0)
            throw new OutOfVramException($"MovieRoll decode needs about {MiBCeiling(MinimumBytes)} MiB. "
                + $"The configured VRAM limit is {ceiling} bytes. Raise it to at least {MinimumBytes} bytes and preview again.",
                MinimumBytes, ceiling!.Value);
        return this with { Weights = Weights - resident, Preferred = preferred };
    }

    private static long MiBCeiling(long bytes) => 1 + (bytes - 1) / (1L << 20);

    internal static void RequireReadings(long free, long total, long reserve, long? limit = null)
    {
        if ((reserve > 0 || limit.HasValue) && (free < 0 || total <= 0))
            throw new NotSupportedException("MovieRoll cannot verify the requested VRAM budget. "
                + "The device did not report both free and total VRAM.");
    }

    /// <summary>Called before sampling. Reject only when even an empty card cannot fit a supported chunk.</summary>
    internal static string? Refusal(HunyuanVideo15Vae vae, long weights, int height, int width, int frames, long total, long reserve, long? limit = null)
    {
        if (total <= 0) return null;
        long room = Math.Max(0, total - reserve);
        long need = For(vae, weights, height, width, frames).Limit(limit, 0).MinimumBytes;
        if (need <= room) return null;
        int spatial = vae.Config.SpatialCompression;
        string reason = $"MovieRoll cannot decode a {width * spatial}x{height * spatial} clip. The smallest decode needs about {MiBCeiling(need)} MiB. "
            + $"At most {room >> 20} MiB is available after reserves. The deficit is {MiBCeiling(need - room)} MiB.";
        if (room <= weights) return reason;
        double scale = Math.Sqrt((room - weights) / (double)(need - weights));
        int w = (int)(width * scale), h = (int)(height * scale);
        if (w < 1 || h < 1 || For(vae, weights, h, w, frames).Chunk(room) == 0) return reason;
        return $"{reason} Request a smaller size, for example {w * spatial}x{h * spatial} "
            + $"({(double)w * h * spatial * spatial / 1e6:F2} megapixels), which passes this decode check.";
    }

    /// <summary>Called after sampling. Null means the driver did not supply usable telemetry and no explicit reserve is required.</summary>
    internal static long? LiveRoom(DeviceMemoryUsage usage, long reserve, long? limit = null)
    {
        RequireReadings(usage.FreeBytes, usage.TotalBytes, reserve, limit);
        return usage.AvailableBytes < 0 ? null : Math.Max(0, Math.Min(usage.TotalBytes, usage.AvailableBytes) - reserve);
    }

    /// <summary>Bounded stage choice after deducting any competing reservations.</summary>
    internal int RequireChunk(long room, string device)
    {
        int chunk = Chunk(room);
        if (chunk == 0)
        {
            long need = MinimumBytes;
            throw new OutOfVramException($"MovieRoll decode needs about {MiBCeiling(need)} MiB on {device}. "
                + $"{room >> 20} MiB is available after reserves. Free at least {MiBCeiling(need - room)} MiB before retrying.", need, room);
        }
        return chunk;
    }
}

/// <summary>Owns the selected decode phase until the decoder has released its weights.</summary>
internal sealed record MovieRollDecodeLease(int Chunk, IDisposable? Claim = null, Action<long>? Uploaded = null) : IDisposable
{
    public void Dispose() => Claim?.Dispose();
}
