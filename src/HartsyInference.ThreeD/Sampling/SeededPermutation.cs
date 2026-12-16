namespace HartsyInference.ThreeD.Sampling;

/// <summary>A seeded random permutation, the stand-in for <c>torch.randperm</c> where a port has no torch generator to follow.</summary>
public static class SeededPermutation
{
    /// <summary>A permutation of <c>0 .. length - 1</c>, a Fisher-Yates shuffle from <see cref="Random"/> seeded with <paramref name="seed"/>.</summary>
    public static int[] Create(int length, int seed)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        int[] permutation = new int[length];
        for (int i = 0; i < length; i++)
        {
            permutation[i] = i;
        }

        Random random = new(seed);
        for (int i = length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (permutation[i], permutation[j]) = (permutation[j], permutation[i]);
        }

        return permutation;
    }
}
