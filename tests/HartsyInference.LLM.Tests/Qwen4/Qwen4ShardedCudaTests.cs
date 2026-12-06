using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The tiny Qwen4 fixture split across two CUDA devices in one process must match the single-device logits and the transformers
/// fixture within 1e-3. Skips unless two CUDA devices open; a one-GPU machine reports it as skipped, never passed.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4ShardedCudaTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny");

    [CudaFact(devices: 2)]
    public void Cuda_TwoDevices_MatchSingleDevice_Logits_Tiny()
    {
        string model = Path.Combine(Dir, "model");
        int[] ids = Qwen4EngineParityTests.ReadIds(Dir);
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(model, "config.json"))).NumLayers;
        int split = layers / 2;
        string ptx = CudaPtxDirectory.Resolve();
        using IBackend cuda0 = new CudaBackend(0, ptx);
        using IBackend cuda1 = new CudaBackend(1, ptx);
        using Qwen4Model single = Qwen4Model.Load(model, cuda0);
        using Qwen4Model sharded = Qwen4Model.Load(model,
            new LlmPlacement([new LlmStage(cuda0, 0, split), new LlmStage(cuda1, split, layers)]), new Qwen4LoadOptions { ResidentWeights = true });
        Assert.Same(cuda1, sharded.LayerBackend(layers - 1));
        float[] logits = sharded.Logits(ids);
        Qwen4EngineParityTests.AssertClose("sharded logits", Qwen4EngineParityTests.ReadExpected(Dir, "logits"), logits);
        Qwen4EngineParityTests.AssertClose("sharded vs single-device logits", single.Logits(ids), logits);
    }

    /// <summary>The packed Q8_0 path split across two devices: both sides hold the same packed bytes, so the logits must agree within 1e-3.</summary>
    [CudaFact(devices: 2)]
    public void Cuda_TwoDevices_PackedQ8_MatchSingleDevice_Logits_Tiny()
    {
        string model = Path.Combine(Dir, "model");
        int[] ids = Qwen4EngineParityTests.ReadIds(Dir);
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(model, "config.json"))).NumLayers;
        int split = layers / 2;
        string ptx = CudaPtxDirectory.Resolve();
        using IBackend cuda0 = new CudaBackend(0, ptx);
        using IBackend cuda1 = new CudaBackend(1, ptx);
        Qwen4Weights oneWeights = Qwen4ReferenceModel.LoadWeights(model, null);
        Qwen4PackedQ8Tests.PackMatrices(oneWeights);
        using Qwen4Model single = Qwen4Model.FromWeights(cuda0, oneWeights);
        Qwen4Weights splitWeights = Qwen4ReferenceModel.LoadWeights(model, null);
        Qwen4PackedQ8Tests.PackMatrices(splitWeights);
        using Qwen4Model sharded = Qwen4Model.FromWeights(
            new LlmPlacement([new LlmStage(cuda0, 0, split), new LlmStage(cuda1, split, layers)]), splitWeights,
            new Qwen4LoadOptions { ResidentWeights = true });
        Qwen4EngineParityTests.AssertClose("packed sharded vs single-device logits", single.Logits(ids), sharded.Logits(ids));
    }
}
