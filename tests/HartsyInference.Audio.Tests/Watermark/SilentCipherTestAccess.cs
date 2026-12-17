using HartsyInference.Audio.Watermark.SilentCipher;
using HartsyInference.Core.Backends;

namespace HartsyInference.Audio.Tests.Watermark;

/// <summary>The internal stages of <see cref="SilentCipherModel"/> at a chosen tile size.</summary>
internal static class SilentCipherTestAccess
{
    internal static float[] Pattern(SilentCipherModel model, IBackend backend, float[] magnitude, int frames, int[] row, int tile) =>
        Retile(model, tile).MessagePattern(backend, magnitude, frames, row);

    internal static int[] Symbols(SilentCipherModel model, IBackend backend, float[] magnitude, int frames, int tile) =>
        Retile(model, tile).ReadSymbols(backend, magnitude, frames);

    private static SilentCipherModel Retile(SilentCipherModel model, int tile) => model.WithConvTileColumns(tile);
}
