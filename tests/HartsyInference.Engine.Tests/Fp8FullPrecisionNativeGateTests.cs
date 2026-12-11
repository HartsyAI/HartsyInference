using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.Engine.Tests;

/// <summary>A per-tensor fp8 weight whose <c>.comfy_quant</c> declares <c>full_precision_matrix_mult</c> (MiniMax-H3's <c>mlp.fc2</c>) leaves the
/// checkpoint fold refused by <see cref="NativeFp8GemmGate.Takes"/>, so CUDA never quantizes its activation to e4m3; an unflagged fp8 weight of
/// the same aligned shape, folded beside it, still takes the native route.</summary>
public sealed class Fp8FullPrecisionNativeGateTests
{
    private const int Rows = 64, Columns = 128;

    [Fact]
    public void AFullPrecisionLayerIsRefusedByTheNativeGateAndAnUnflaggedOneTakesIt()
    {
        List<Tensor> owned = [];
        try
        {
            Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
            AddFp8Layer(file, owned, "blocks.0.mlp.fc2", """{"format":"float8_e4m3fn","full_precision_matrix_mult":true}""");
            AddFp8Layer(file, owned, "blocks.0.mlp.fc1", """{"format":"float8_e4m3fn"}""");

            // As MiniMax-H3's converter folds it, honouring the declaration.
            Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, honourFp8FullPrecision: true);

            Tensor flagged = folded["blocks.0.mlp.fc2.weight"];
            Tensor unflagged = folded["blocks.0.mlp.fc1.weight"];
            foreach (DType input in (DType[])[DType.F32, DType.F16])
            {
                Assert.False(NativeFp8GemmGate.Takes(flagged, input, DType.F32, Rows, Columns),
                    $"the full-precision layer takes the native fp8 GEMM with a {input} activation");
                // The control: the same shape and dtype without the declaration is what the native route takes.
                Assert.True(NativeFp8GemmGate.Takes(unflagged, input, DType.F32, Rows, Columns),
                    $"the unflagged layer is refused with a {input} activation, so the refusal above shows nothing");
            }
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }

    private static void AddFp8Layer(Dictionary<string, Tensor> file, List<Tensor> owned, string layer, string json)
    {
        Tensor weight = new(new TensorShape(Rows, Columns), DType.F8E4M3);
        owned.Add(weight);
        Tensor scale = new(new TensorShape(1), DType.F32);
        owned.Add(scale);
        scale.AsSpan<float>()[0] = 0.5f;
        byte[] bytes = Encoding.UTF8.GetBytes(json);
        Tensor blob = new(new TensorShape(bytes.Length), DType.U8);
        owned.Add(blob);
        bytes.CopyTo(blob.AsSpan<byte>());
        file[layer + ".weight"] = weight;
        file[layer + ".weight_scale"] = scale;
        file[layer + ".comfy_quant"] = blob;
    }
}
