using System.Numerics;
using HartsyInference.Audio.Models.FishAudio;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The starting noise of the ACE Music V1 Flash flow stage for a seed, the same on every backend: Threefry2x32 with 20 rounds over a split counter, then the inverse
/// error function, as MLX and upstream's PyTorch runtime draw it.</summary>
/// <remarks>Follows <c>acemusic/backend/pytorch/dit_noise.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
public static class AceFlashNoise
{
    private const uint KeyParity = 0x1BD11BDA;

    private static readonly int[] Rotations = [13, 15, 26, 6, 17, 29, 16, 24];

    /// <summary>Standard normal values, <paramref name="frames"/> rows of 128.</summary>
    public static float[] Draw(int frames, long seed)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        int half = frames * AceFlashFlowModel.Channels / 2;
        uint high = (uint)((ulong)seed >> 32), low = (uint)seed;
        uint[] keys = [high, low, high ^ low ^ KeyParity];
        float[] noise = new float[2 * half];
        for (int i = 0; i < half; i++)
        {
            uint left = (uint)i + high, right = (uint)(half + i) + low;
            for (int block = 0; block < 5; block++)
            {
                for (int round = 0; round < 4; round++)
                {
                    left += right;
                    right = left ^ BitOperations.RotateLeft(right, Rotations[block % 2 * 4 + round]);
                }
                left += keys[(block + 1) % 3];
                right += keys[(block + 2) % 3] + (uint)block + 1;
            }
            noise[i] = Normal(left);
            noise[half + i] = Normal(right);
        }
        return noise;
    }

    private static float Normal(uint bits)
    {
        float upper = MathF.BitDecrement(1f);
        float uniform = MathF.Min(bits * (1f / 4294967296f), upper);
        return (float)InverseErf(uniform * 2f - upper) * MathF.Sqrt(2f);
    }

    /// <summary>The inverse error function: a rational first guess (Giles), then Newton steps in double precision.</summary>
    internal static double InverseErf(double y)
    {
        if (y == 0) return 0;
        double w = -Math.Log((1 - y) * (1 + y)), x;
        if (w < 5)
        {
            w -= 2.5;
            x = 2.81022636e-08;
            foreach (double c in (ReadOnlySpan<double>)[3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087, -0.00125372503, -0.00417768164, 0.246640727, 1.50140941]) x = c + x * w;
        }
        else
        {
            w = Math.Sqrt(w) - 3;
            x = -0.000200214257;
            foreach (double c in (ReadOnlySpan<double>)[0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773, -0.0076224613, 0.00943887047, 1.00167406, 2.83297682]) x = c + x * w;
        }
        x *= y;
        for (int i = 0; i < 2; i++) x -= (DacOps.Erf(x) - y) / (2 / Math.Sqrt(Math.PI) * Math.Exp(-x * x));
        return x;
    }
}
