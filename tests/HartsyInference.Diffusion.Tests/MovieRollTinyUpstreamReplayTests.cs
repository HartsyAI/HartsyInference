using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The sequence replay against MovieRoll's OWN transformer class and rolling pipeline at a tiny shape (<c>dump_movieroll_tiny_rollout.py</c>: 4 blocks, 32 wide, seeded random weights, 81 frames of a 2x3 latent grid:
/// 5 encode-free rounds, 4 encode calls, 4 cached drain windows), on the CPU in seconds. Unlike the older tiny fixtures (a transcription of the upstream blocks), this compares the engine with the real upstream code,
/// the multi-chunk cache path and, when the recording has one (a clip of 449 frames reaches the 18-chunk threshold), the KV recompute included. Environment: <c>MOVIEROLL_TINY_DIR</c> the dumper's output folder (<c>tiny_dit.safetensors</c> and <c>rollout.safetensors</c>). Skipped when it is unset. Prints every call;
/// the bound is <c>MOVIEROLL_TINY_BOUND</c> (default 1e-4: F32 on both sides).</summary>
public sealed class MovieRollTinyUpstreamReplayTests(ITestOutputHelper output)
{
    private const int Channels = 32, Blocks = 4, Hidden = 32, FullHistory = 2;

    private static Tensor LatentChannels(Tensor recorded)
    {
        long perChannel = recorded.Shape[2] * recorded.Shape[3] * recorded.Shape[4];
        ReadOnlySpan<float> all = recorded.AsReadOnlySpan<float>();
        foreach (float value in all[(int)(Channels * perChannel)..]) Assert.Equal(0f, value);
        Tensor window = new(new TensorShape([1L, Channels, recorded.Shape[2], recorded.Shape[3], recorded.Shape[4]]), DType.F32);
        all[..(int)(Channels * perChannel)].CopyTo(window.AsSpan<float>());
        return window;
    }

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

    [Fact]
    public void TheEngineReplayMatchesUpstreamsOwnTinyRollout()
    {
        string? dir = Environment.GetEnvironmentVariable("MOVIEROLL_TINY_DIR");
        if (string.IsNullOrEmpty(dir))
        {
            output.WriteLine("MOVIEROLL_TINY_DIR is not set: skipped.");
            return;
        }
        double bound = double.TryParse(Environment.GetEnvironmentVariable("MOVIEROLL_TINY_BOUND"), System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out double parsed) ? parsed : 1e-4;
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(dir, "tiny_dit.safetensors"));
        using SafeTensorsLoader rollout = new();
        rollout.Load(Path.Combine(dir, "rollout.safetensors"));
        HunyuanVideo15Config config = new() { NumBlocks = Blocks, HiddenSize = Hidden, NumHeads = 2, LatentChannels = Channels, TextDim = 24, ByT5Dim = 1472, RopeAxesDim = [4, 6, 6] };
        using HunyuanVideo15Dit dit = new(config);
        dit.LoadWeights(HunyuanVideo15CheckpointConverter.Convert(weights.GetAllTensors().ToDictionary(pair => pair.Key, pair => pair.Value), Blocks, Hidden));
        using CpuBackend backend = new();
        Tensor qwen = rollout.GetTensor("qwen"), byt5 = rollout.GetTensor("byt5");
        Tensor latents = rollout.GetTensor("latents");

        List<ReplayCall> calls = [];
        for (int i = 0; rollout.GetAllTensors().ContainsKey($"forward_{i:000}.window"); i++)
        {
            bool encode = rollout.GetAllTensors().ContainsKey($"forward_{i:000}.encode");
            bool recompute = rollout.GetAllTensors().ContainsKey($"forward_{i:000}.recompute");
            Tensor window = LatentChannels(rollout.GetTensor($"forward_{i:000}.window"));
            float[] timesteps = rollout.GetTensor($"forward_{i:000}.t").AsReadOnlySpan<float>().ToArray();
            if (recompute)
            {
                int[] sizes = rollout.GetTensor($"forward_{i:000}.recompute").AsReadOnlySpan<float>().ToArray().Select(v => (int)v).ToArray();
                calls.Add(new ReplayCall(false, window, timesteps, 0, null, sizes, (int)rollout.GetTensor($"forward_{i:000}.recompute_frame").AsReadOnlySpan<float>()[0]));
                continue;
            }
            calls.Add(new ReplayCall(encode, window, timesteps, encode ? (int)rollout.GetTensor($"forward_{i:000}.encode").AsReadOnlySpan<float>()[0] : 0,
                encode ? null : rollout.GetTensor($"forward_{i:000}.velocity")));
        }

        List<ReplayResult> results = MovieRollSequenceReplay.Run(backend, dit, calls, qwen, byt5, (int)latents.Shape[3], (int)latents.Shape[4], FullHistory, run => run(), Relative);
        foreach (ReplayResult r in results)
            output.WriteLine(r.Recompute
                ? $"REPLAY {r.Index}: RECOMPUTE of {r.WindowFrames} frames from cache {r.CachedFramesBefore}, returned frame {r.RecomputeFrame} (upstream {calls[r.Index].ExpectedFrame})"
                : r.Encode
                ? $"REPLAY {r.Index}: encode at cache {r.CachedFramesBefore}, chunk {r.WindowFrames} frames"
                : $"REPLAY {r.Index}: denoise cache {r.CachedFramesBefore} window {r.WindowFrames} relative RMS {r.RelativeRms:E3} per frame {string.Join(" ", r.PerFrameRms!.Select(v => v.ToString("E1")))}");
        foreach (ReplayResult r in results.Where(r => r.Recompute))
            Assert.Equal(calls[r.Index].ExpectedFrame, r.RecomputeFrame);
        double worst = results.Where(r => !r.Encode && !r.Recompute).Max(r => r.RelativeRms!.Value);
        Assert.True(worst <= bound, $"worst replayed denoise relative RMS {worst:E3} exceeds {bound:E0}.");
    }
}
