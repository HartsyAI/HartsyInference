using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Detection.GroundingDino;

namespace HartsyInference.Vision.Tests.Swin;

/// <summary>Grounding DINO's image backbone against transformers' <c>SwinBackbone</c> on random weights at a tiny size
/// (<c>tests/python-reference/dump_grounding_dino_swin_tiny.py</c>): the Hugging Face key layout, the padded and shifted windows of every stage and the three
/// exported maps.</summary>
public sealed class GroundingDinoSwinBackboneTests
{
    [Fact]
    public void ExportedMaps_MatchTransformers()
    {
        using SafeTensorsLoader fixture = new();
        fixture.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "grounding_dino_swin_tiny.safetensors"));
        using SwinBackbone backbone = new(new GroundingDinoConfig
        {
            SwinEmbedDim = 4, SwinDepths = [2, 2, 2, 2], SwinNumHeads = [1, 1, 2, 4], SwinWindowSize = 4, BackboneOutChannels = [8, 16, 32],
        });
        backbone.LoadWeights(fixture.GetAllTensors());
        using IBackend backend = new CpuBackend();

        Tensor[] maps = backbone.Forward(backend, fixture.GetTensor("pixels"));

        Assert.Equal(3, maps.Length);
        for (int i = 0; i < maps.Length; i++)
        {
            Tensor expected = fixture.GetTensor($"stage{i + 2}_out");
            Assert.Equal(expected.Shape, maps[i].Shape);
            ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = maps[i].AsReadOnlySpan<float>();
            for (int n = 0; n < e.Length; n++)
                Assert.True(MathF.Abs(e[n] - a[n]) < 5e-5f, $"stage {i + 2}, element {n}: expected {e[n]}, got {a[n]}");
            maps[i].Dispose();
        }
    }
}
