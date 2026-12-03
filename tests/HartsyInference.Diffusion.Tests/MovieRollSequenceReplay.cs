using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;

namespace HartsyInference.Diffusion.Tests;

/// <summary>One recorded call of the reference's transformer: a denoise of a window (its velocity is the expected answer) or a KV encode of a clean chunk (it writes the engine's cache at <see cref="Frame"/>).</summary>
internal sealed record ReplayCall(bool Encode, Tensor Window, float[] Timesteps, int Frame, Tensor? Velocity, int[]? RecomputeSizes = null, int ExpectedFrame = -1);

/// <summary>What the engine did with one call: the frames its cache held before the call, the window's frames, and for a denoise the relative RMS of its velocity against the recorded one, and that error per latent frame of the window (the newest chunk is the last frames).</summary>
internal sealed record ReplayResult(int Index, bool Encode, int CachedFramesBefore, int WindowFrames, int DenoiseRound, double? RelativeRms, double[]? PerFrameRms = null, bool Recompute = false, int RecomputeFrame = -1);

/// <summary>Replays a reference's recorded sequence of transformer calls in order on the engine, teacher forced: each encode call runs <see cref="HunyuanVideo15Dit.StreamEncode"/> on the RECORDED clean chunk, so the
/// engine's cache follows the reference's inputs and not the engine's own rollout, and each denoise call runs <see cref="HunyuanVideo15Dit.StreamDenoise"/> over that cache and is compared with the recorded velocity. The
/// single-forward test replays over an empty cache; this is what exercises the cache, the sink trim, the packed RoPE positions and the drain-chunk windows against the reference.</summary>
internal static class MovieRollSequenceReplay
{
    /// <summary>Replays <paramref name="calls"/> on <paramref name="dit"/>. <paramref name="placed"/> runs each call inside the DiT's block placement (the pipeline's streaming scope on a device; a plain call on the CPU).</summary>
    public static List<ReplayResult> Run(IBackend backend, HunyuanVideo15Dit dit, IReadOnlyList<ReplayCall> calls, Tensor qwen, Tensor? byt5, int latentHeight, int latentWidth,
        int fullHistoryBlocks, Func<Func<Tensor?>, Tensor?> placed, Func<ReadOnlySpan<float>, ReadOnlySpan<float>, double> relativeRms)
    {
        using MovieRollKvCache cache = new(backend);
        cache.Init(dit.StreamLayerNames(), latentHeight, latentWidth);
        string firstLayer = HunyuanVideo15Dit.StreamLayerName(0);
        List<ReplayResult> results = [];
        int round = 0;
        for (int i = 0; i < calls.Count; i++)
        {
            ReplayCall call = calls[i];
            int cached = cache.FrameRanges(firstLayer).Sum(range => range.End - range.Start);
            int frames = (int)call.Window.Shape[2];
            if (call.RecomputeSizes is not null)
            {
                // A KV recompute rebuilds the cache from the recorded clean chunks (upstream's _forward_kv_recompute) and returns the frame the next window starts at.
                int returned = 0;
                placed(() =>
                {
                    returned = dit.StreamRecompute(backend, call.Window, call.RecomputeSizes, cache, fullHistoryBlocks);
                    return null;
                });
                results.Add(new ReplayResult(i, false, cached, frames, -1, null, null, Recompute: true, RecomputeFrame: returned));
                continue;
            }
            if (call.Encode)
            {
                placed(() =>
                {
                    dit.StreamEncode(backend, call.Window, call.Timesteps, cache, fullHistoryBlocks, call.Frame);
                    return null;
                });
                results.Add(new ReplayResult(i, true, cached, frames, -1, null));
                continue;
            }
            using Tensor? velocity = placed(() => dit.StreamDenoise(backend, call.Window, call.Timesteps, call.Timesteps[0], qwen, byt5, cache, fullHistoryBlocks));
            double error = relativeRms(call.Velocity!.AsReadOnlySpan<float>(), velocity!.AsReadOnlySpan<float>());
            results.Add(new ReplayResult(i, false, cached, frames, round++, error, PerFrame(call.Velocity.AsReadOnlySpan<float>(), velocity.AsReadOnlySpan<float>(), (int)call.Velocity.Shape[1], frames, relativeRms)));
        }
        return results;
    }

    /// <summary>The error of each latent frame of a <c>[1, C, F, H, W]</c> velocity: a frame is a strided slice, so its values are gathered channel by channel.</summary>
    private static double[] PerFrame(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, int channels, int frames, Func<ReadOnlySpan<float>, ReadOnlySpan<float>, double> relativeRms)
    {
        int plane = expected.Length / channels / frames;
        double[] errors = new double[frames];
        float[] e = new float[channels * plane], a = new float[channels * plane];
        for (int f = 0; f < frames; f++)
        {
            for (int c = 0; c < channels; c++)
            {
                expected.Slice((c * frames + f) * plane, plane).CopyTo(e.AsSpan(c * plane, plane));
                actual.Slice((c * frames + f) * plane, plane).CopyTo(a.AsSpan(c * plane, plane));
            }
            errors[f] = relativeRms(e, a);
        }
        return errors;
    }
}
