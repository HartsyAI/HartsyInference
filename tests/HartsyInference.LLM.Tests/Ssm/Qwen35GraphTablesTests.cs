using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>(CUDA: building the rope tables needs a graph-capable backend; run under the GPU lock.) The embedding table graph decode gathers from: a quantized GGUF table is widened to one F16 copy (built once, dropped on request), an F32, F16 or BF16 table is used as it is.</summary>
public sealed class Qwen35GraphTablesTests
{
    [Trait("Category", "GpuIntegration")]
    [CudaFact]
    public void ALoadedF32Table_IsUsedAsItIs_AndReleaseKeepsIt()
    {
        (_, Dictionary<string, Tensor> hf) = SenseNovaLoopTests.TinyWeights(11, 2);
        string json = SenseNovaLoopTests.TinyConfig(2);
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen35Model model = Qwen35Model.FromHuggingFace(hf, Qwen35HfConfig.FromJson(json), 32, loop: SenseNovaLoopConfig.FromJson(json));
        (_, _, Tensor table) = model.EnsureGraphDecodeResident(backend, 16);
        Assert.Same(hf["model.language_model.embed_tokens.weight"], table);
        model.ReleaseGraphDecodeTables();
        Assert.Equal(DType.F32, table.DType);   // the checkpoint's own table is never disposed or copied
        Assert.Equal(table.ElementCount, hf["model.language_model.embed_tokens.weight"].ElementCount);
    }

    [Trait("Category", "GpuIntegration")]
    [CudaFact]
    public void AQuantizedGgufTable_BecomesOneF16Copy_ThatReleaseDropsAndAnotherCallRebuilds()
    {
        (Dictionary<string, float[]> raw, _) = SenseNovaLoopTests.TinyWeights(11, 2);
        string path = Path.Combine(Path.GetTempPath(), $"sensenova_loop_graphtable_{Guid.NewGuid():N}.gguf");
        try
        {
            SenseNovaLoopGgufTests.WriteTinyGguf(path, raw, quantize: true, quantizeEmbedding: true);
            using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
            using Qwen35Model model = Qwen35Model.Load(path);
            (_, _, Tensor first) = model.EnsureGraphDecodeResident(backend, 16);
            Assert.Equal(DType.F16, first.DType);
            (_, _, Tensor again) = model.EnsureGraphDecodeResident(backend, 16);
            Assert.Same(first, again);                        // built once
            model.ReleaseGraphDecodeTables();
            (_, _, Tensor rebuilt) = model.EnsureGraphDecodeResident(backend, 16);
            Assert.NotSame(first, rebuilt);                   // dropped, then built afresh
            Assert.Equal(DType.F16, rebuilt.DType);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
