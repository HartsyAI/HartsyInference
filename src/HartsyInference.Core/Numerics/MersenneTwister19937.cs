namespace HartsyInference.Core.Numerics;

/// <summary>The 32-bit Mersenne Twister (MT19937) seeded with <c>init_genrand</c>, the generator behind both
/// <c>torch.manual_seed</c> on the CPU and NumPy's legacy <c>np.random.RandomState(int)</c>.</summary>
public sealed class MersenneTwister19937
{
    private const int StateSize = 624;
    private const int Period = 397;
    private readonly uint[] _state = new uint[StateSize];
    private int _next = StateSize;

    /// <summary>Seeds the state with <c>init_genrand(seed)</c>.</summary>
    public MersenneTwister19937(uint seed)
    {
        _state[0] = seed;
        for (int i = 1; i < StateSize; i++)
        {
            uint previous = _state[i - 1];
            _state[i] = 1812433253u * (previous ^ (previous >> 30)) + (uint)i;
        }
    }

    /// <summary>The next tempered 32-bit output (<c>genrand_int32</c>).</summary>
    public uint Next()
    {
        if (_next >= StateSize)
        {
            Twist();
        }
        uint y = _state[_next++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C5680u;
        y ^= (y << 15) & 0xEFC60000u;
        y ^= y >> 18;
        return y;
    }

    private void Twist()
    {
        for (int i = 0; i < StateSize; i++)
        {
            uint y = (_state[i] & 0x80000000u) | (_state[(i + 1) % StateSize] & 0x7FFFFFFFu);
            _state[i] = _state[(i + Period) % StateSize] ^ (y >> 1) ^ ((y & 1u) != 0 ? 0x9908B0DFu : 0u);
        }
        _next = 0;
    }
}
