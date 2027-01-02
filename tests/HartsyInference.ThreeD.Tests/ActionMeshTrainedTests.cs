using System.Diagnostics;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ThreeD.Models.ActionMeshV2;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests;

public sealed class ActionMeshTrainedTests(ITestOutputHelper log)
{
    [ActionMeshFixture]
    [Trait("Category", "Integration")]
    public void MatchesUpstreamMotionAndKeepsTwoPinnedFrames()
    {
        (string weights, string fixture) = ActionMeshFixtureAttribute.Folders;
        string prefix = Path.Combine(fixture, "mesh-sample.");
        float[] noise = Read(prefix + "input.f32");
        float[] pinned = Read(prefix + "given.f32");
        float[] expected = Read(prefix + "ref.f32");

        using CpuBackend backend = new();
        Stopwatch clock = Stopwatch.StartNew();
        using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.Open(Path.Combine(weights, "motion_diffusion_model"));
        log.WriteLine($"Checkpoint map {clock.Elapsed.TotalSeconds:F3} seconds.");
        ActionMeshMotion motion = new(backend, checkpoint);
        using Tensor initial = Load(prefix + "reference.f32", 4, 9);
        using Tensor identity = Load(prefix + "identity.f32", 8, 64);
        using Tensor features = Load(prefix + "video.f32", 15, 1024);
        using Tensor zero = new(features.Shape, DType.F32);
        zero.AsSpan<float>().Clear();
        using Tensor current = new(new TensorShape(12, 9), DType.F32);
        using Tensor velocity = new(current.Shape, DType.F32);
        float[] result = new float[noise.Length];
        for (int i = 0; i < 2; ++i)
        {
            clock.Restart();
            ActionMeshFlow.Sample(result, noise, pinned.AsSpan(0, 72), 4, 2, 2, 3d, 1.4f, (value, times, uncond, cond) =>
            {
                value.CopyTo(current.AsSpan<float>());
                motion.Velocity(velocity, current, initial, identity, zero, times, "mesh");
                velocity.AsReadOnlySpan<float>().CopyTo(uncond);
                motion.Velocity(velocity, current, initial, identity, features, times, "mesh");
                velocity.AsReadOnlySpan<float>().CopyTo(cond);
            });
            double seconds = clock.Elapsed.TotalSeconds;
            Assert.True(result.AsSpan(0, 72).SequenceEqual(pinned.AsSpan(0, 72)));
            float maxDifference = 0;
            for (int j = 0; j < expected.Length; ++j)
                maxDifference = Math.Max(maxDifference, Math.Abs(result[j] - expected[j]));
            Assert.InRange(maxDifference, 0, 0.03f);
            log.WriteLine($"Run {i + 1} {seconds:F3} seconds. Max abs {maxDifference:G9}. Expected {expected[^1]:G9}. Actual {result[^1]:G9}.");
        }
    }

    private static float[] Read(string path) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path)).ToArray();

    private static Tensor Load(string path, int rows, int width)
    {
        float[] input = Read(path);
        Assert.Equal(rows * width, input.Length);
        Tensor tensor = new(new TensorShape(rows, width), DType.F32);
        input.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private sealed class ActionMeshFixtureAttribute : FactAttribute
    {
        internal static (string Weights, string Fixture) Folders => (
            Environment.GetEnvironmentVariable("HARTSY_ACTIONMESH_WEIGHTS") ?? "",
            Environment.GetEnvironmentVariable("HARTSY_ACTIONMESH_FIXTURE") ?? "");

        public ActionMeshFixtureAttribute()
        {
            (string weights, string fixture) = Folders;
            if (!File.Exists(Path.Combine(weights, "motion_diffusion_model", "model.safetensors")) ||
                !File.Exists(Path.Combine(fixture, "mesh-sample.ref.f32")))
                Skip = "Requires the pinned local ActionMeshV2 checkpoint and exported upstream sample.";
        }
    }
}
