using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Replaces only image patch placeholders at their absolute decoder positions.</summary>
internal sealed class Mistral5ImageRows(int[] positions, Tensor features)
{
    internal void Apply(Tensor embedding, int start)
    {
        int width = checked((int)embedding.Shape[1]);
        int count = checked((int)embedding.Shape[0]);
        Span<float> target = embedding.AsSpan<float>();
        ReadOnlySpan<float> source = features.AsSpan<float>();
        if (source.Length != checked(positions.Length * width))
            throw new InvalidDataException("Mistral 5 image features and placeholders disagree.");
        for (int i = 0; i < positions.Length; i++)
        {
            int row = positions[i] - start;
            if ((uint)row < (uint)count)
                source.Slice(i * width, width).CopyTo(target.Slice(row * width, width));
        }
    }
}
