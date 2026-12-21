using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[Trait("Category", "GpuIntegration")]
public sealed class H3RouteSelectionGpuTests
{
    [RouteTheory]
    [InlineData(VideoSparseAttentionProfileKind.ComfySol64V1, true, false)]
    [InlineData(VideoSparseAttentionProfileKind.ComfySol64V1, false, false)]
    [InlineData(VideoSparseAttentionProfileKind.ComfySol64V1, false, true)]
    [InlineData(VideoSparseAttentionProfileKind.FastVideoVsa64V1, false, false)]
    [InlineData(VideoSparseAttentionProfileKind.FastVideoVsa64V1, false, true)]
    public void FineAttentionVisitsExactlyTheExpectedBlocks(VideoSparseAttentionProfileKind profile, bool keepAll, bool tied)
    {
        const int heads = 56, blocks = 65, prefix = 2, dim = 128;
        using CudaBackend backend = GpuDevices.OpenCuda();
        VideoSparseAttentionPlan plan = new()
        {
            Profile = profile,
            SequenceLength = blocks,
            BlockOffsets = Enumerable.Range(0, blocks + 1).ToArray(),
            SourceIndices = Enumerable.Range(0, blocks).ToArray(),
            SegmentClasses = new int[blocks],
            PrefixSinkBlocks = prefix,
            KeepFraction = keepAll ? 1f : 0.1f
        };
        using IVideoSparseAttentionSession session = backend.CreateVideoSparseAttentionSession(plan);
        TensorShape shape = new(1, heads, blocks, dim);
        using Tensor q = new(shape, DType.F32);
        using Tensor k = new(shape, DType.F32);
        using Tensor v = new(shape, DType.F32);
        using Tensor gate = new(shape, DType.F32);
        using Tensor output = new(shape, DType.F32);
        q.AsSpan<float>().Clear();
        k.AsSpan<float>().Clear();
        v.AsSpan<float>().Clear();
        gate.AsSpan<float>().Clear();

        // One token per block. A zero coarse gate and one-hot values make every fine route observable.
        for (int row = 0; row < heads * blocks; row++)
        {
            int block = row % blocks;
            q.AsSpan<float>()[row * dim] = 1;
            k.AsSpan<float>()[row * dim] = tied ? 0 : block / 64f;
            v.AsSpan<float>()[row * dim + block] = 1;
        }
        session.Execute(output, q, k, v, gate);
        backend.Sync();
        ReadOnlySpan<float> result = output.AsReadOnlySpan<float>();
        int keep = (int)MathF.Ceiling((blocks - prefix) * plan.KeepFraction);
        bool comfy = profile == VideoSparseAttentionProfileKind.ComfySol64V1;
        for (int row = 0; row < heads * blocks; row++)
        {
            int query = row % blocks;
            for (int block = 0; block < blocks; block++)
            {
                // A strict threshold admits no ties. FastVideo breaks equal scores by lower block index.
                bool ranked = tied ? !comfy && block < prefix + keep : block >= blocks - keep;
                bool selected = keepAll || query < prefix || block < prefix || ranked || (comfy && Math.Abs(query - block) <= 1);
                float value = result[row * dim + block];
                if (selected) Assert.True(float.IsFinite(value) && value > 0);
                else Assert.Equal(0f, value);
            }
        }
    }

    private sealed class RouteTheoryAttribute : TheoryAttribute
    {
        public RouteTheoryAttribute()
        {
            if (!CudaContext.IsAvailable())
            {
                Skip = "SKIPPED: CUDA unavailable.";
                return;
            }
            using CudaContext context = new();
            if (context.Sm < 80) Skip = "SKIPPED: H3 VSA requires SM80 or newer.";
        }
    }
}
