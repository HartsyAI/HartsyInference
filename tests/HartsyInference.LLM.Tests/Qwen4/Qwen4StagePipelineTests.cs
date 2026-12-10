using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Moe;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A many-pass prefill on a two-stage split runs as a pipeline (<c>numerics.qwen4StagePipeline</c>): the second stage takes pass N
/// while the first runs pass N + 1. Each stage runs its passes in order over the same inputs, so the hidden rows, and the decode steps after
/// them, must equal the serial passes bit for bit: on two CPU stages (the plumbing, on the CPU lane) and on two CUDA devices.</summary>
[Collection(MoeKnobCollection.Name)]
public sealed class Qwen4StagePipelineTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void TwoCpuStages_PipelinedPasses_EqualTheSerialPasses(string fixture)
    {
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        AssertPipelineIsExact(fixture, first, second);
    }

    [Trait("Category", "GpuIntegration")]
    [CudaFact(devices: 2)]
    public void TwoCudaDevices_PipelinedPasses_EqualTheSerialPasses()
    {
        string ptx = CudaPtxDirectory.Resolve();
        using IBackend first = new CudaBackend(0, ptx);
        using IBackend second = new CudaBackend(1, ptx);
        foreach (string fixture in new[] { "tiny", "tiny_ple", "tiny_sparse" }) AssertPipelineIsExact(fixture, first, second);
    }

    private static void AssertPipelineIsExact(string fixture, IBackend first, IBackend second)
    {
        string model = Path.Combine(Root, fixture, "model");
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(Root, fixture)));
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(model, "config.json"))).NumLayers;
        int split = layers / 2, prompt = ids.Length - 3;
        using Qwen4Model sharded = Qwen4Model.Load(model,
            new LlmPlacement([new LlmStage(first, 0, split), new LlmStage(second, split, layers)]), new Qwen4LoadOptions { ResidentWeights = true });
        sharded.MaxPassRows = 7;
        (float[] serial, long serialPasses) = Run(sharded, ids, prompt, pipeline: false);
        (float[] piped, long pipedPasses) = Run(sharded, ids, prompt, pipeline: true);
        Assert.Equal(0, serialPasses);
        Assert.Equal((prompt + 6) / 7, pipedPasses);
        Assert.Equal(serial, piped);
    }

    /// <summary>The prompt as passes of at most 7 rows, then three one-token steps; every hidden row, and the passes pipelined.</summary>
    private static (float[] Hidden, long Pipelined) Run(Qwen4Model model, int[] ids, int prompt, bool pipeline)
    {
        long before = model.PipelinedPasses;
        try
        {
            KnobStore.Set(EngineKnobs.Qwen4StagePipeline, pipeline);
            using Qwen4DecodeState st = model.NewState();
            List<float> rows = [.. model.Advance(st, ids[..prompt], null)];
            for (int t = prompt; t < ids.Length; t++) rows.AddRange(model.Advance(st, [ids[t]], null));
            return ([.. rows], model.PipelinedPasses - before);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.Qwen4StagePipeline);
        }
    }
}
