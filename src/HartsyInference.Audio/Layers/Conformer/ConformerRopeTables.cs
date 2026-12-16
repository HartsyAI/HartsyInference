using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>Split-half rotary tables for an encoder that numbers its frames from zero.</summary>
public static unsafe class ConformerRopeTables
{
    /// <summary>Fills <paramref name="cos"/> and <paramref name="sin"/> <c>[1, tokens, headDim]</c>, each half holding the same <c>headDim/2</c>
    /// values so the rotate-half indexing lines up. The angle is a single-precision product of position and inverse frequency, as the released
    /// models build it: an exact angle drifts from it enough to show in long attention rows.</summary>
    public static void Build(Tensor cos, Tensor sin, int tokens, int headDim, float theta)
    {
        ArgumentNullException.ThrowIfNull(cos);
        ArgumentNullException.ThrowIfNull(sin);
        int half = headDim / 2;
        float* cosValues = (float*)cos.DataPointer;
        float* sinValues = (float*)sin.DataPointer;
        for (int j = 0; j < half; j++)
        {
            float inverse = 1f / MathF.Pow(theta, (2f * j) / headDim);
            for (int t = 0; t < tokens; t++)
            {
                float angle = t * inverse;
                float cosine = MathF.Cos(angle);
                float sine = MathF.Sin(angle);
                long row = (long)t * headDim;
                cosValues[row + j] = cosine;
                cosValues[row + j + half] = cosine;
                sinValues[row + j] = sine;
                sinValues[row + j + half] = sine;
            }
        }
    }
}
