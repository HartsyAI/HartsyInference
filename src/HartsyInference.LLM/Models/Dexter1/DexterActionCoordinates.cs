namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The coordinate encoding of the cursor in the model's input rows and in the rows it writes. The reference computes it in float32,
/// and so does this, operation by operation, so a step at the edge of a pixel lands where the reference puts it.</summary>
public sealed class DexterActionCoordinates
{
    private readonly float _meanX;
    private readonly float _meanY;
    private readonly float _scale;

    /// <summary>The encoding of a checkpoint.</summary>
    public DexterActionCoordinates(DexterConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        _meanX = config.PixelMeanX;
        _meanY = config.PixelMeanY;
        _scale = config.PixelScalePx;
    }

    /// <summary>The model's unit-to-signed mapping: the state and action statistics are mean 0.5 and std 0.5.</summary>
    public static float Normalize(float unit) => (unit - 0.5f) / 0.5f;

    /// <summary>Cursor positions <c>[rows, 2]</c> in the unit square from state rows <c>[rows, 5]</c> in unit values, as the layout takes
    /// them.</summary>
    public static float[] CursorUnit(ReadOnlySpan<float> unitRows)
    {
        CheckRows(unitRows);
        int rows = unitRows.Length / DexterConfig.ActionDim;
        float[] cursor = new float[2 * rows];
        for (int r = 0; r < rows; r++)
        {
            cursor[2 * r] = (Normalize(unitRows[r * DexterConfig.ActionDim]) + 1f) / 2f;
            cursor[(2 * r) + 1] = (Normalize(unitRows[(r * DexterConfig.ActionDim) + 1]) + 1f) / 2f;
        }
        return cursor;
    }

    /// <summary>The input of the state projection: <paramref name="unitRows"/> (<c>[rows, 5]</c>, x y left right scroll in unit values) of a
    /// screen <paramref name="width"/> by <paramref name="height"/> pixels, the cursor in scaled pixels and the rest signed.</summary>
    public float[] EncodeState(ReadOnlySpan<float> unitRows, int width, int height)
    {
        CheckRows(unitRows);
        CheckScreen(width, height);
        float[] encoded = new float[unitRows.Length];
        for (int i = 0; i < encoded.Length; i++)
        {
            encoded[i] = Normalize(unitRows[i]);
        }
        for (int r = 0; r < encoded.Length / DexterConfig.ActionDim; r++)
        {
            int at = r * DexterConfig.ActionDim;
            encoded[at] = ((encoded[at] + 1f) * 0.5f * width - _meanX) / _scale;
            encoded[at + 1] = ((encoded[at + 1] + 1f) * 0.5f * height - _meanY) / _scale;
        }
        return encoded;
    }

    /// <summary>A signed cursor coordinate pushed through the encoding and back, then to the unit square and clamped, as the reference does to
    /// every action row it returns.</summary>
    internal (float X, float Y) RoundTripToUnit(float signedX, float signedY, int width, int height)
    {
        CheckScreen(width, height);
        float encodedX = ((signedX + 1f) * 0.5f * width - _meanX) / _scale, encodedY = ((signedY + 1f) * 0.5f * height - _meanY) / _scale;
        float x = (((encodedX * _scale) + _meanX) / width * 2f) - 1f, y = (((encodedY * _scale) + _meanY) / height * 2f) - 1f;
        return (Math.Clamp((x * 0.5f) + 0.5f, 0f, 1f), Math.Clamp((y * 0.5f) + 0.5f, 0f, 1f));
    }

    private static void CheckRows(ReadOnlySpan<float> unitRows)
    {
        if (unitRows.Length == 0 || unitRows.Length % DexterConfig.ActionDim != 0)
        {
            throw new ArgumentException($"State rows are {DexterConfig.ActionDim} values each.");
        }
        foreach (float value in unitRows)
        {
            if (!float.IsFinite(value))
            {
                throw new ArgumentException("State values must be finite.");
            }
        }
    }

    private static void CheckScreen(int width, int height)
    {
        if (width < 1 || height < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(width), "The screen needs a positive size.");
        }
    }
}
