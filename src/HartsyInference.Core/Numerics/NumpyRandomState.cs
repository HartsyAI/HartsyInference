namespace HartsyInference.Core.Numerics;

/// <summary>NumPy's legacy <c>np.random.RandomState(seed)</c> normal stream: MT19937 seeded with <c>init_genrand</c>,
/// 53-bit doubles, and the polar (Marsaglia) Gaussian that caches the second value of each pair. Draws are bit-identical
/// to NumPy's in float64; a caller that casts with <c>.astype(np.float32)</c> rounds each value the same way.</summary>
public sealed class NumpyRandomState
{
    private readonly MersenneTwister19937 _twister;
    private bool _hasGauss;
    private double _gauss;

    /// <summary>Seeds like <c>np.random.RandomState(seed)</c> for an integer seed in [0, 2^32).</summary>
    public NumpyRandomState(uint seed) => _twister = new MersenneTwister19937(seed);

    /// <summary>The next double in [0, 1) (<c>random_sample</c>).</summary>
    public double NextDouble()
    {
        uint a = _twister.Next() >> 5;
        uint b = _twister.Next() >> 6;
        return ((a * 67108864.0) + b) / 9007199254740992.0;
    }

    /// <summary>The next standard-normal value (<c>legacy_gauss</c>, one element of <c>randn</c>).</summary>
    public double NextGaussian()
    {
        if (_hasGauss)
        {
            _hasGauss = false;
            return _gauss;
        }
        double x1;
        double x2;
        double r2;
        do
        {
            x1 = (2.0 * NextDouble()) - 1.0;
            x2 = (2.0 * NextDouble()) - 1.0;
            r2 = (x1 * x1) + (x2 * x2);
        }
        while (r2 >= 1.0 || r2 == 0.0);
        double f = Math.Sqrt(-2.0 * Math.Log(r2) / r2);
        _gauss = f * x1;
        _hasGauss = true;
        return f * x2;
    }

    /// <summary>Fills <paramref name="destination"/> as <c>randn(n).astype(np.float32)</c>.</summary>
    public void FillStandardNormal(Span<float> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = (float)NextGaussian();
        }
    }
}
