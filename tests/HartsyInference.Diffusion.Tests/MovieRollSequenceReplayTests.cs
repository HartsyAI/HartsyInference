using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The sequence replay on the tiny DiT (CPU): an engine run of a scripted sequence (denoise, encode, denoise with a cache, encode, denoise with a trimmed cache, drain-style windows) is recorded, and replaying
/// that recording into a fresh cache gives a velocity difference of exactly 0 for every denoise call, so the harness itself is right: the encode calls are run at the recorded frame index and the cache follows them. A
/// replay that leaves out an encode call is not zero, so the check is sensitive to the cache.</summary>
public sealed class MovieRollSequenceReplayTests
{
    private const int Channels = 4, Height = 2, Width = 3, FullHistory = 1;

    private static HunyuanVideo15Dit TinyDit(SafeTensorsLoader weights)
    {
        HunyuanVideo15Config config = new() { NumBlocks = 2, HiddenSize = 32, NumHeads = 2, LatentChannels = Channels, TextDim = 24, ByT5Dim = 16, RopeAxesDim = [4, 6, 6] };
        HunyuanVideo15Dit dit = new(config);
        dit.LoadWeights(HunyuanVideo15CheckpointConverter.Convert(
            weights.GetAllTensors()
                .Where(pair => !pair.Key.StartsWith("ref.", StringComparison.Ordinal) && !pair.Key.StartsWith("in.", StringComparison.Ordinal)
                    && !pair.Key.StartsWith("win.", StringComparison.Ordinal) && !pair.Key.StartsWith("rec.", StringComparison.Ordinal))
                .ToDictionary(pair => pair.Key, pair => pair.Value), 2, 32));
        return dit;
    }

    private static Tensor Noise(int frames, long seed) => TorchCompatibleNoise.Randn(new TensorShape([1L, Channels, frames, Height, Width]), seed);

    private static double Relative(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        double squares = 0, differences = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            squares += (double)expected[i] * expected[i];
            differences += d * d;
        }
        return Math.Sqrt(differences / squares);
    }

    /// <summary>The scripted sequence: windows of one chunk and of a chunk plus drain frames, encodes of the first chunk (2 frames), a second (1) and a third (1), as a 3-chunk clip's calls in order.</summary>
    private static List<(bool Encode, int Frames, int Frame)> Script() =>
    [
        (false, 2, 0), (false, 3, 0), (true, 2, 0), (false, 4, 2), (true, 1, 2), (false, 3, 3), (true, 1, 3), (false, 3, 4),
    ];

    [Fact]
    public void AnEngineRecordingReplaysIntoAFreshCacheWithZeroDifference()
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "hy15_dit_tiny.safetensors"));
        using CpuBackend backend = new();
        using HunyuanVideo15Dit dit = TinyDit(weights);
        using Tensor qwen = weights.GetTensor("in.qwen");
        using Tensor byt5 = weights.GetTensor("in.byt5");

        // Record: the engine runs the script on its own cache.
        List<ReplayCall> calls = [];
        using (MovieRollKvCache recordingCache = new(backend))
        {
            recordingCache.Init(dit.StreamLayerNames(), Height, Width);
            long seed = 30;
            foreach ((bool encode, int frames, int frame) in Script())
            {
                Tensor window = Noise(frames, seed++);
                float[] timesteps = encode ? new float[frames] : Enumerable.Range(0, frames).Select(f => 1000f - 150f * f).ToArray();
                Tensor? velocity = null;
                if (encode) dit.StreamEncode(backend, window, timesteps, recordingCache, FullHistory, frame);
                else velocity = dit.StreamDenoise(backend, window, timesteps, timesteps[0], qwen, byt5, recordingCache, FullHistory);
                calls.Add(new ReplayCall(encode, window, timesteps, frame, velocity));
            }
        }

        List<ReplayResult> results = MovieRollSequenceReplay.Run(backend, dit, calls, qwen, byt5, Height, Width, FullHistory, run => run(), Relative);

        Assert.Equal(Script().Count, results.Count);
        Assert.All(results.Where(r => !r.Encode), r => Assert.Equal(0.0, r.RelativeRms));
        // The replay covered a non-empty cache, a window after a trim, and the cache grows with each encode.
        Assert.Equal([0, 0, 0, 2, 2, 3, 3, 4], results.Select(r => r.CachedFramesBefore).ToArray());
        foreach (ReplayCall call in calls)
        {
            call.Window.Dispose();
            call.Velocity?.Dispose();
        }
    }

    [Fact]
    public void LeavingOutAnEncodeCallChangesTheLaterVelocities()
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "hy15_dit_tiny.safetensors"));
        using CpuBackend backend = new();
        using HunyuanVideo15Dit dit = TinyDit(weights);
        using Tensor qwen = weights.GetTensor("in.qwen");
        using Tensor byt5 = weights.GetTensor("in.byt5");
        List<ReplayCall> calls = [];
        using (MovieRollKvCache recordingCache = new(backend))
        {
            recordingCache.Init(dit.StreamLayerNames(), Height, Width);
            long seed = 30;
            foreach ((bool encode, int frames, int frame) in Script())
            {
                Tensor window = Noise(frames, seed++);
                float[] timesteps = encode ? new float[frames] : Enumerable.Range(0, frames).Select(f => 1000f - 150f * f).ToArray();
                Tensor? velocity = null;
                if (encode) dit.StreamEncode(backend, window, timesteps, recordingCache, FullHistory, frame);
                else velocity = dit.StreamDenoise(backend, window, timesteps, timesteps[0], qwen, byt5, recordingCache, FullHistory);
                calls.Add(new ReplayCall(encode, window, timesteps, frame, velocity));
            }
        }
        // Drop the first encode (call 2): the denoise at call 3 sees an empty cache where the recording had one chunk.
        List<ReplayCall> without = [.. calls.Where((_, i) => i != 2)];

        List<ReplayResult> results = MovieRollSequenceReplay.Run(backend, dit, without, qwen, byt5, Height, Width, FullHistory, run => run(), Relative);

        Assert.Contains(results.Where(r => !r.Encode && r.DenoiseRound >= 2), r => r.RelativeRms > 1e-3);
        foreach (ReplayCall call in calls)
        {
            call.Window.Dispose();
            call.Velocity?.Dispose();
        }
    }
}
