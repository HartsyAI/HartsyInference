using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Cached decode on the CUDA backend, F32 weights: the same chunked runs as the CPU lane must match the full recompute on the same
/// device within 1e-3, per row, for hidden states and logits. A lane with no CUDA device reports the test as skipped.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4CachedDecodeCudaTests
{
    [CudaFact]
    public void Cuda_F32_CachedDecode_Tiny_MatchesFullRecompute() => Run("tiny", "uneven-chunks");

    [CudaFact]
    public void Cuda_F32_CachedDecode_TinyPle_MatchesFullRecompute() => Run("tiny_ple", "prefill-then-decode");

    [CudaFact]
    public void Cuda_F32_CachedDecode_TinySparse_OneTokenAtATime_MatchesFullRecompute() => Run("tiny_sparse", "one-token-at-a-time");

    [CudaFact]
    public void Cuda_F32_CachedDecode_TinySparse_UnevenChunks_MatchesFullRecompute() => Run("tiny_sparse", "uneven-chunks");

    private static void Run(string fixture, string plan)
    {
        string dir = Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, fixture);
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), backend);
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(model, ids, Qwen4CachedDecodeTests.ChunksFor(plan, ids.Length));
    }
}
