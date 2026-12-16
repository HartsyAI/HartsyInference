using HartsyInference.Audio.Models.MusicCoca;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tests.Tflite;
using HartsyInference.ModelAssets.Tflite;
using Xunit;

namespace HartsyInference.Audio.Tests.MusicCoca;

/// <summary>Checkpoint-free checks of the MusicCoCa text path's own logic: the layout guard, the mapper noise and
/// the normalization. The real-weight parity is in <see cref="MusicCocaGoldenTests"/>.</summary>
public sealed class MusicCocaUnitTests
{
    [Fact]
    public void Graph_RefusesAFileWhoseLayoutFingerprintDiffers()
    {
        string path = WriteTinyModel();
        try
        {
            string actual;
            using (TfliteModel model = TfliteModel.Open(path))
            {
                actual = model.ComputeStructureFingerprint();
            }

            InvalidDataException refused = Assert.Throws<InvalidDataException>(() => new MusicCocaGraph(path, "0000"));
            Assert.Contains(actual, refused.Message, StringComparison.Ordinal);
            using MusicCocaGraph accepted = new(path, actual);
            Assert.Equal(7, accepted.Model.Subgraphs[0].Tensors.Count);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Graph_ReadsAnOperatorConstantByInputSlotUnderTheRequestedShape()
    {
        string path = WriteTinyModel();
        try
        {
            using MusicCocaGraph graph = new(path, Fingerprint(path));
            TfliteOperator add = graph.OperatorsOf(TfliteBuiltinOperator.Add).Single();

            Tensor w = graph.Constant(add, 1, 2, 2);

            Assert.Equal(new TensorShape(2, 2), w.Shape);
            Assert.Equal([1f, -2f, 3.5f, 4f], w.AsSpan<float>().ToArray());
            Assert.Throws<InvalidDataException>(() => graph.Constant(add, 0, 4));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void MapperNoise_IsNumpyRandomStateRandnCastToFloat32()
    {
        float[] noise = MusicCocaTextModel.MapperNoise(0);

        // np.random.RandomState(0).randn(768).astype(np.float32), numpy 2.5.4.
        Assert.Equal(MusicCocaTextModel.Width, noise.Length);
        Assert.Equal(1.7640524f, noise[0]);
        Assert.Equal(1.8831507f, noise[100]);
        Assert.Equal(0.019279385f, noise[767]);
    }

    [Fact]
    public void MapperNoise_RefusesANegativeSeed_AsNumpyDoes()
    {
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() => MusicCocaTextModel.MapperNoise(-1));
        Assert.Equal("seed", error.ParamName);
        Assert.Equal(1.7640524f, MusicCocaTextModel.MapperNoise(0)[0]);
        Assert.Throws<ArgumentOutOfRangeException>(() => MusicCocaTextModel.MapperNoise(int.MinValue));
    }

    [Fact]
    public void Normalize_ScalesToUnitLengthAndLeavesZeroAlone()
    {
        float[] v = [3f, 4f];
        float[] zero = [0f, 0f, 0f];

        MusicCocaTextModel.Normalize(v);
        MusicCocaTextModel.Normalize(zero);

        Assert.Equal([0.6f, 0.8f], v);
        Assert.Equal([0f, 0f, 0f], zero);
    }

    private static string WriteTinyModel()
    {
        string path = Path.Combine(Path.GetTempPath(), $"musiccoca-tiny-{Guid.NewGuid():N}.tflite");
        File.WriteAllBytes(path, TinyTfliteModel.Build());
        return path;
    }

    private static string Fingerprint(string path)
    {
        using TfliteModel model = TfliteModel.Open(path);
        return model.ComputeStructureFingerprint();
    }
}
