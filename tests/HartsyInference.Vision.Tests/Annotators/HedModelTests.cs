using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Annotators;

namespace HartsyInference.Vision.Tests.Annotators;

public sealed class HedModelTests
{
    /// <summary>The learned input shift of a 16-bit checkpoint is read through a widened copy; every storage type gives the shift it stores.</summary>
    [Theory]
    [InlineData("F32")]
    [InlineData("F16")]
    [InlineData("BF16")]
    public void InputShift_IsTheCheckpointsInEveryStorageType(string storage)
    {
        float[] shift = [104f, 117f, 123f];   // exact in all three types
        Dictionary<string, Tensor> weights = [];
        int[] depth = [2, 2, 3, 3, 3];
        for (int block = 1; block <= depth.Length; block++)
        {
            for (int i = 0; i < depth[block - 1]; i++) Add($"block{block}.convs.{i}");
            Add($"block{block}.projection");
        }
        Tensor norm = new(new TensorShape(1, 3, 1, 1), DType.F32);
        shift.CopyTo(norm.AsSpan<float>());
        weights["norm"] = storage switch { "F16" => norm.CastTo(DType.F16), "BF16" => norm.CastTo(DType.BF16), _ => norm };
        HedModel model = new();

        model.LoadWeights(weights);

        Assert.Equal(shift, model.Norm.ToArray());

        void Add(string layer)
        {
            weights[$"{layer}.weight"] = new Tensor(new TensorShape(1, 1, 1, 1), DType.F32);
            weights[$"{layer}.bias"] = new Tensor(new TensorShape(1), DType.F32);
        }
    }
}
