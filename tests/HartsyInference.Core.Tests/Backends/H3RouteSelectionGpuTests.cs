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

    [RouteTheory]
    [InlineData(VideoSparseAttentionProfileKind.ComfySol64V1)]
    [InlineData(VideoSparseAttentionProfileKind.FastVideoVsa64V1)]
    public void MultipleCandidateTilesPreserveFineAndCoarseWeights(VideoSparseAttentionProfileKind profile)
    {
        const int heads = 56, dim = 128, prefix = 3, blocks = prefix + 2 * dim;
        using CudaBackend backend = GpuDevices.OpenCuda();
        VideoSparseAttentionPlan plan = new()
        {
            Profile = profile,
            SequenceLength = blocks,
            BlockOffsets = Enumerable.Range(0, blocks + 1).ToArray(),
            SourceIndices = Enumerable.Range(0, blocks).ToArray(),
            SegmentClasses = new int[blocks],
            PrefixSinkBlocks = prefix,
            KeepFraction = 0.125f
        };
        using IVideoSparseAttentionSession session = backend.CreateVideoSparseAttentionSession(plan);
        TensorShape shape = new(1, heads, blocks, dim);
        using Tensor q = new(shape, DType.F32);
        using Tensor k = new(shape, DType.F32);
        using Tensor v = new(shape, DType.F32);
        using Tensor gate = new(shape, DType.F32);
        using Tensor output = new(shape, DType.F32);
        q.AsSpan<float>().Fill(1);
        k.AsSpan<float>().Clear();
        v.AsSpan<float>().Clear();
        gate.AsSpan<float>().Fill(0.25f);

        // Opposite keys give an exact zero mean. The first 126 products cancel in pairs,
        // so the last lane's last element determines the rank even after INT8 quantization.
        double[] weights = new double[blocks];
        for (int block = 0; block < blocks; block++)
        {
            int pair = (block - prefix) / 2;
            float score = block < prefix ? 0 : (pair + 1) / 128f * ((block - prefix) % 2 == 0 ? 1 : -1);
            weights[block] = Math.Exp(score / Math.Sqrt(dim));
            for (int head = 0; head < heads; head++)
            {
                int start = (head * blocks + block) * dim;
                Span<float> key = k.AsSpan<float>().Slice(start, dim);
                for (int i = 0; i < dim - 2; i += 2)
                {
                    key[i] = score;
                    key[i + 1] = -score;
                }
                key[^1] = score;
                // Three heads together expose every key, including the final partial tile.
                if (block / dim == head % 3) v.AsSpan<float>()[start + block % dim] = 1;
            }
        }

        session.Execute(output, q, k, v, gate);
        backend.Sync();
        ReadOnlySpan<float> result = output.AsReadOnlySpan<float>();
        int keep = (int)MathF.Ceiling((blocks - prefix) * plan.KeepFraction);
        double cutoff = weights.OrderDescending().ElementAt(keep);
        double total = weights.Sum();
        bool comfy = profile == VideoSparseAttentionProfileKind.ComfySol64V1;
        for (int query = 0; query < blocks; query++)
        {
            bool Selected(int block) => query < prefix || block < prefix || weights[block] > cutoff
                || (comfy && Math.Abs(query - block) <= 1);
            double selected = 0;
            for (int block = 0; block < blocks; block++)
                if (Selected(block)) selected += weights[block];
            for (int block = 0; block < blocks; block++)
            {
                double expected = weights[block] * (0.25 / total + (Selected(block) ? 1 / selected : 0));
                int index = (block / dim * blocks + query) * dim + block % dim;
                Assert.InRange(Math.Abs(result[index] - expected), 0, 2e-6);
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
