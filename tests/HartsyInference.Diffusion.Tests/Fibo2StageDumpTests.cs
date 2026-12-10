using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Utilities;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Fibo 2.0 stage dump writes .npy files the saved-noise reader (the diffusers comparison's other direction) reads back unchanged.</summary>
public sealed unsafe class Fibo2StageDumpTests
{
    [Fact]
    public void Create_WithoutADirectory_WritesNothing()
    {
        Assert.Null(Fibo2StageDump.Create(null));
        Assert.Null(Fibo2StageDump.Create("  "));
    }

    [Fact]
    public void Write_RoundTripsATensorAndAnArray()
    {
        string dir = Path.Combine(Path.GetTempPath(), "fibo2-stage-dump-" + Guid.NewGuid().ToString("N"));
        try
        {
            Fibo2StageDump dump = Fibo2StageDump.Create(dir)!;
            using Tensor tensor = new(new TensorShape(1, 2, 3), DType.F32);
            float* p = (float*)tensor.DataPointer;
            for (int i = 0; i < 6; i++)
                p[i] = i * 0.5f - 1f;
            dump.Write("step0_velocity", tensor);
            dump.Write("sigmas", [1f, 0.75f, 0.5f, 0.25f]);

            using Tensor back = SavedNoise.LoadFloat32Npy(Path.Combine(dir, "step0_velocity.npy"), new TensorShape(1, 2, 3));
            Assert.Equal(tensor.AsReadOnlySpan<float>().ToArray(), back.AsReadOnlySpan<float>().ToArray());
            using Tensor sigmas = SavedNoise.LoadFloat32Npy(Path.Combine(dir, "sigmas.npy"), new TensorShape(4));
            Assert.Equal(new[] { 1f, 0.75f, 0.5f, 0.25f }, sigmas.AsReadOnlySpan<float>().ToArray());
        }
        finally
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void Write_RefusesANonF32Tensor()
    {
        string dir = Path.Combine(Path.GetTempPath(), "fibo2-stage-dump-" + Guid.NewGuid().ToString("N"));
        try
        {
            using Tensor tensor = new(new TensorShape(2), DType.F16);
            Assert.Throws<ArgumentException>(() => Fibo2StageDump.Create(dir)!.Write("x", tensor));
        }
        finally
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, true);
        }
    }
}
