using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>A reply its caller halts (a stop string, a stream filter) ends on the SSM pipeline as at a stop token: the halting token is
/// kept, the model
/// is not run on it, and the result comes back with its timings.</summary>
public sealed class SsmHaltTests
{
    [Fact]
    public void AHaltedReplyKeepsTheHaltingTokenAndRunsTheModelOnNothingAfterIt()
    {
        using CpuBackend backend = new();
        CountingModel model = new();
        int seen = 0;
        GenerationRequest request = new()
        {
            RawTokenIds = [1, 2, 3],
            MaxTokens = 8,
            Sampling = SamplingOptions.GreedyPreset,
            Halted = () => seen >= 3,
        };

        GenerationResult result = new SsmGenerationPipeline(model, new CharTokenizer(), backend).Generate(request, _ => seen++);

        Assert.Equal([7, 7, 7], result.TokenIds);
        Assert.True(result.StoppedOnStopToken);
        Assert.Equal(3, model.Forwards);   // the prompt, then the first two reply tokens
    }

    private sealed class CountingModel : ISsmModel
    {
        public int Forwards;
        public int VocabSize => 8;
        public GgufMetadata Metadata => throw new NotSupportedException();
        public void ResetState() { }
        public void ReserveContext(int promptTokens, int replyTokens, IBackend backend) { }

        public float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids)
        {
            Forwards++;
            return [0, 0, 0, 0, 0, 0, 0, 1];
        }

        public void Dispose() { }
    }
}
