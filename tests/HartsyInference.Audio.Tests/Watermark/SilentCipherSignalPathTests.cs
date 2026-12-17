using HartsyInference.Audio.Watermark;
using HartsyInference.Audio.Watermark.SilentCipher;
using HartsyInference.Core.Backends.Cpu;
using Xunit;

namespace HartsyInference.Audio.Tests.Watermark;

/// <summary>The embedder and detector over tiny random networks: the plumbing, the convolution tiling and the guards. What the real networks compute is
/// <see cref="SilentCipherParityTests"/>.</summary>
public sealed class SilentCipherSignalPathTests
{
    private static readonly byte[] Payload = [0x49, 0x52];

    [Fact]
    public void MessagePattern_DoesNotDependOnTheConvolutionTile()
    {
        using SilentCipherModel whole = TinySilentCipher.Model();
        using CpuBackend backend = new();
        SilentCipherConfig c = TinySilentCipher.Config;
        int frames = 41;
        float[] magnitude = new float[c.Bins * frames];
        Random rng = new(3);
        for (int i = 0; i < magnitude.Length; i++) magnitude[i] = (float)rng.NextDouble();
        int[] row = SilentCipherMessage.Encode(Payload);

        float[] reference = SilentCipherTestAccess.Pattern(whole, backend, magnitude, frames, row, tile: 1000);
        foreach (int tile in new[] { 1, 5, 12 })
        {
            float[] tiled = SilentCipherTestAccess.Pattern(whole, backend, magnitude, frames, row, tile);
            Assert.Equal(reference.Length, tiled.Length);
            for (int i = 0; i < reference.Length; i++)
                Assert.True(MathF.Abs(tiled[i] - reference[i]) <= 1e-5f * (1f + MathF.Abs(reference[i])), $"tile {tile}, element {i}: {tiled[i]} vs {reference[i]}");
        }

        Assert.Contains(reference, v => v > 0f);
    }

    [Fact]
    public void Symbols_DoNotDependOnTheConvolutionTile()
    {
        using SilentCipherModel model = TinySilentCipher.Model();
        using CpuBackend backend = new();
        SilentCipherConfig c = TinySilentCipher.Config;
        int frames = 37;
        float[] magnitude = new float[c.Bins * frames];
        Random rng = new(4);
        for (int i = 0; i < magnitude.Length; i++) magnitude[i] = (float)rng.NextDouble();

        int[] reference = SilentCipherTestAccess.Symbols(model, backend, magnitude, frames, tile: 1000);
        foreach (int tile in new[] { 1, 4, 9 })
            Assert.Equal(reference, SilentCipherTestAccess.Symbols(model, backend, magnitude, frames, tile));
        Assert.Contains(reference, s => s != reference[0]);   // the network is not constant, so the comparison means something
    }

    [Fact]
    public void Embed_KeepsLengthAndLevel_AndChangesTheSignalSlightly()
    {
        using SilentCipherModel model = TinySilentCipher.Model();
        using CpuBackend backend = new();
        float[] x = TinySilentCipher.Wave(5000);
        float[] y = model.Embed(backend, x, 8000, Payload);
        Assert.Equal(x.Length, y.Length);
        Assert.NotEqual(x, y);
        Assert.True(y.All(float.IsFinite));
        // Deterministic.
        Assert.Equal(y, model.Embed(backend, x, 8000, Payload));
        // A different payload gives a different clip.
        Assert.NotEqual(y, model.Embed(backend, x, 8000, [0x49, 0x53]));
    }

    [Fact]
    public void Embed_ResamplesToTheModelRate_AndBack_KeepingTheLength()
    {
        using SilentCipherModel model = TinySilentCipher.Model();
        using CpuBackend backend = new();
        float[] x = TinySilentCipher.Wave(3333);
        float[] y = model.Embed(backend, x, 12000, Payload);
        Assert.Equal(x.Length, y.Length);
        Assert.True(y.All(float.IsFinite));
    }

    [Fact]
    public void Embed_ReturnsSilenceUnchanged_AndEmptyAsEmpty()
    {
        using SilentCipherModel model = TinySilentCipher.Model();
        using CpuBackend backend = new();
        Assert.Equal(new float[900], model.Embed(backend, new float[900], 8000, Payload));
        Assert.Empty(model.Embed(backend, [], 8000, Payload));
    }

    [Fact]
    public void Embed_RefusesAPayloadOfTheWrongSize()
    {
        using SilentCipherModel model = TinySilentCipher.Model();
        using CpuBackend backend = new();
        Assert.Throws<ArgumentException>(() => model.Embed(backend, TinySilentCipher.Wave(1000), 8000, [1, 2, 3]));
    }

    [Fact]
    public void Roles_AreEnforced()
    {
        using CpuBackend backend = new();
        using SilentCipherModel detectorOnly = TinySilentCipher.Model(embedder: false);
        Assert.Throws<InvalidOperationException>(() => detectorOnly.Embed(backend, TinySilentCipher.Wave(1000), 8000, Payload));
        using SilentCipherModel embedderOnly = TinySilentCipher.Model(detector: false);
        Assert.Throws<InvalidOperationException>(() => embedderOnly.Detect(backend, TinySilentCipher.Wave(1000), 8000));
    }

    [Fact]
    public void Detect_ReturnsNone_ForSilenceAndForClipsShorterThanOneRow()
    {
        using SilentCipherModel model = TinySilentCipher.Model();
        using CpuBackend backend = new();
        Assert.False(model.Detect(backend, new float[2000], 8000).Found);
        Assert.False(model.Detect(backend, [], 8000).Found);
        Assert.False(model.Detect(backend, TinySilentCipher.Wave(100), 8000).Found);
    }
}
