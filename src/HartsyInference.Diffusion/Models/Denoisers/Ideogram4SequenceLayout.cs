using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>The rows of one Ideogram sequence, <c>[text][reference images][output image]</c>: the role of each token and its MRoPE
/// position. Ideogram 4 has no references; Ideogram 4.6 places each reference grid after the text.</summary>
public static unsafe class Ideogram4SequenceLayout
{
    /// <summary>Role of an output image token.</summary>
    public const int OutputImage = 2;

    /// <summary>Role of a text token.</summary>
    public const int Text = 3;

    /// <summary>Role of a reference image token.</summary>
    public const int ReferenceImage = 5;

    /// <summary>Where the output grid starts on every axis, clear of any text or reference position.</summary>
    public const int ImagePositionOffset = 65536;

    /// <summary>One role per row.</summary>
    public static int[] BuildIndicator(int textTokens, int referenceTokens, int imageTokens)
    {
        int[] roles = new int[textTokens + referenceTokens + imageTokens];
        Array.Fill(roles, Text, 0, textTokens);
        Array.Fill(roles, ReferenceImage, textTokens, referenceTokens);
        Array.Fill(roles, OutputImage, textTokens + referenceTokens, imageTokens);
        return roles;
    }

    /// <summary>Positions <c>[1, L, 3]</c> F32 (temporal, height, width). Text token <c>i</c> sits at <c>(i, i, i)</c>. A grid starting at
    /// <c>s</c> puts its tokens at <c>(s, s + row, s + col)</c>: the first reference starts where the text ends, each next one starts
    /// <c>max(rows, columns) + 1</c> further (the extra one is Qwen-VL's vision-start token), and the output starts at
    /// <see cref="ImagePositionOffset"/>.</summary>
    public static Tensor BuildPositionIds(int textTokens, IReadOnlyList<(int Rows, int Columns)> references, int gridH, int gridW)
    {
        ArgumentNullException.ThrowIfNull(references);
        int rows = textTokens + gridH * gridW;
        foreach ((int refRows, int refColumns) in references) rows += refRows * refColumns;
        Tensor positions = new(new TensorShape(1, rows, 3), DType.F32);
        float* p = (float*)positions.DataPointer;
        for (int i = 0; i < textTokens; i++, p += 3)
            p[0] = p[1] = p[2] = i;
        int start = textTokens;
        foreach ((int refRows, int refColumns) in references)
        {
            p = WriteGrid(p, refRows, refColumns, start);
            start += Math.Max(refRows, refColumns) + 1;
        }
        WriteGrid(p, gridH, gridW, ImagePositionOffset);
        return positions;
    }

    private static float* WriteGrid(float* p, int rows, int columns, int start)
    {
        for (int row = 0; row < rows; row++)
        {
            for (int col = 0; col < columns; col++, p += 3)
            {
                p[0] = start;
                p[1] = start + row;
                p[2] = start + col;
            }
        }
        return p;
    }
}
