using System.Security.Cryptography;
using HartsyInference.Core.Numerics;
using Xunit;

namespace HartsyInference.Core.Tests.Numerics;

/// <summary>Expected values come from numpy 2.5.4: <c>np.random.RandomState(seed)</c> with <c>.randn</c> and
/// <c>.random_sample</c>.</summary>
public sealed class NumpyRandomStateTests
{
    [Fact]
    public void Randn_MatchesNumpyForSeedZero()
    {
        NumpyRandomState rng = new(0);
        double[] expected = [1.764052345967664, 0.4001572083672233, 0.9787379841057392, 2.240893199201458,
            1.8675579901499675];
        Assert.Equal(expected, expected.Select(_ => rng.NextGaussian()).ToArray());
    }

    [Fact]
    public void UniformThenGaussian_ShareOneStream()
    {
        NumpyRandomState rng = new(42);
        Assert.Equal(0.3745401188473625, rng.NextDouble());
        Assert.Equal(0.9507143064099162, rng.NextDouble());
        Assert.Equal(0.6476885381006925, rng.NextGaussian());
        Assert.Equal(1.5230298564080254, rng.NextGaussian());
        Assert.Equal(-0.23415337472333597, rng.NextGaussian());
    }

    [Fact]
    public void Randn_MatchesNumpyForTheLargestSeed()
    {
        NumpyRandomState rng = new(uint.MaxValue);
        Assert.Equal(0.6484086742306527, rng.NextGaussian());
        Assert.Equal(0.6693235306338161, rng.NextGaussian());
    }

    [Fact]
    public void FillStandardNormal_MatchesFloat32CastOf768Draws()
    {
        float[] noise = new float[768];
        new NumpyRandomState(0).FillStandardNormal(noise);
        Assert.Equal(1.8831507f, noise[100]);
        Assert.Equal(0.019279385f, noise[767]);
        Assert.Equal("2bbd366df67e232dd771bce2e9f9ee9cc2abba8840954498a449ceb5e3e09c29",
            Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(noise.AsSpan()))));
    }
}
