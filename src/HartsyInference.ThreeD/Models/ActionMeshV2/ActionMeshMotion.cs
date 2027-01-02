using HartsyInference.Core.Backends;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ThreeD.Models.ActionMeshV2;

/// <summary>F32 CPU velocity for one unpadded video window. Frame indices are relative to the window start.</summary>
internal sealed class ActionMeshMotion(IBackend ops, HfQuantCheckpoint source)
{
    private const int Width = 2048;
    private const int Heads = 16;
    private const int Size = 128;

    private readonly ActionMeshLayers _layers = new(ops, source);

    private static Tensor Rows(int count, int width = Width) => new(new TensorShape(count, width), DType.F32);

    private static void Frequencies(Span<float> dst, float position)
    {
        int half = dst.Length / 2;
        for (int i = 0; i < half; i++)
            (dst[i], dst[half + i]) = MathF.SinCos(position * MathF.Exp(-MathF.Log(10000f) * i / half));
    }

    private void MotionAttention(Tensor result, Tensor query, Tensor context, string root, int batch,
        Tensor? cosine = null, Tensor? sine = null)
    {
        int qn = (int)query.Shape[0] / batch;
        int kn = (int)context.Shape[0] / batch;
        using Tensor q = Rows(batch * qn);
        using Tensor k = Rows(batch * kn);
        using Tensor v = Rows(batch * kn);
        _layers.Linear(q, query, root + ".to_q", false);
        _layers.Linear(k, context, root + ".to_k", false);
        _layers.Linear(v, context, root + ".to_v", false);
        _layers.HeadNorm(q, root + ".norm_q", Size, 1e-6f);
        _layers.HeadNorm(k, root + ".norm_k", Size, 1e-6f);
        if (cosine is not null && sine is not null)
        {
            ops.Rotary(RotaryCall.Rows(q, cosine, sine, qn, Heads, Size, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix));
            ops.Rotary(RotaryCall.Rows(k, cosine, sine, kn, Heads, Size, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix));
        }
        using Tensor hq = new(new TensorShape(batch, Heads, qn, Size), DType.F32);
        using Tensor hk = new(new TensorShape(batch, Heads, kn, Size), DType.F32);
        using Tensor hv = new(hk.Shape, DType.F32);
        using Tensor mixed = new(hq.Shape, DType.F32);
        ops.Permute0213(hq, q, qn, Heads, Size);
        ops.Permute0213(hk, k, kn, Heads, Size);
        ops.Permute0213(hv, v, kn, Heads, Size);
        ops.ScaledDotProductAttention(mixed, hq, hk, hv, null, 1f / MathF.Sqrt(Size));
        ops.Permute0213(q, mixed, Heads, qn, Size);
        _layers.Linear(result, q, root + ".to_out.0");
    }

    private void FlowFeedForward(Tensor output, Tensor input, string up, string down)
    {
        using Tensor hidden = Rows((int)input.Shape[0], 4 * Width);
        using Tensor act = new(hidden.Shape, DType.F32);
        _layers.Linear(hidden, input, up);
        ops.GeluErf(act, hidden);
        _layers.Linear(output, act, down);
    }

    private void MotionEmbed(Tensor hidden, Tensor nodes, Tensor reference, ReadOnlySpan<float> steps,
        Tensor cosine, Tensor sine)
    {
        int frames = steps.Length;
        int points = (int)reference.Shape[0];
        using Tensor time = Rows(frames);
        using Tensor flow = Rows(frames);
        using Tensor indices = Rows(points, 256);
        using Tensor position = Rows(points);
        using Tensor pairs = Rows(points, 18);
        using Tensor embedded = Rows(points);
        for (int point = 0; point < points; ++point)
            Frequencies(indices.AsSpan<float>().Slice(point * 256, 256), point);
        _layers.Linear(position, indices, "node_index_embedder.linear");
        for (int i = 0; i < frames; ++i)
            Frequencies(time.AsSpan<float>().Slice(i * Width, Width), steps[i]);
        FlowFeedForward(flow, time, "flow_step_embedder.linear_1", "flow_step_embedder.linear_2");
        for (int i = 0; i < frames; ++i)
        {
            int first = i * (points + 1);
            using Tensor group = nodes.SliceRows(i * points, points);
            using Tensor target = hidden.SliceRows(first + 1, points);
            ops.Concat(pairs, [group, reference], 1);
            _layers.Linear(embedded, pairs, "node_proj_in");
            ops.Add(target, embedded, position);
            flow.AsReadOnlySpan<float>().Slice(i * Width, Width).CopyTo(hidden.AsSpan<float>()[(first * Width)..]);
            for (int row = first; row <= first + points; ++row)
            {
                int offset = row * Size / 2;
                for (int j = 0; j < Size / 2; ++j)
                {
                    float angle = i / MathF.Pow(10000f, 2f * j / Size);
                    (sine.AsSpan<float>()[offset + j], cosine.AsSpan<float>()[offset + j]) = MathF.SinCos(angle);
                }
            }
        }
    }

    /// <summary>Inputs are token-major F32 rows. Nodes and reference use the model's scaled coordinates.
    /// The velocity output is shaped [frames times points, 9].</summary>
    internal void Velocity(Tensor output, Tensor nodes, Tensor reference, Tensor identity, Tensor features,
        ReadOnlySpan<float> steps, string kind, CancellationToken cancellationToken = default)
    {
        int frames = steps.Length;
        int points = (int)reference.Shape[0];
        if (kind is not ("mesh" or "gaussians") || frames is < 1 or > 16 || points is < 1 or > 128 ||
            reference.Shape != new TensorShape(points, 9) || nodes.Shape != new TensorShape(frames * points, 9) ||
            output.Shape != nodes.Shape || identity.Shape.Rank != 2 || identity.Shape[1] != 64 || identity.Shape[0] < 1 ||
            features.Shape.Rank != 2 || features.Shape[1] != 1024 || features.Shape[0] < frames || features.Shape[0] % frames != 0 ||
            (output.DType != DType.F32 || nodes.DType != DType.F32 || reference.DType != DType.F32 ||
             identity.DType != DType.F32 || features.DType != DType.F32))
            throw new ArgumentException("Inconsistent motion inputs");
        cancellationToken.ThrowIfCancellationRequested();
        int tokens = frames * (points + 1);
        using Tensor mapped = new(identity.Shape, DType.F32);
        _layers.Linear(mapped, identity, "identity_maps." + kind, false);
        using Tensor hidden = Rows(tokens);
        using Tensor cos = Rows(tokens, Size / 2);
        using Tensor sin = Rows(tokens, Size / 2);
        MotionEmbed(hidden, nodes, reference, steps, cos, sin);
        using Tensor input = Rows(tokens);
        using Tensor delta = Rows(tokens);
        using Tensor residual = Rows(tokens);
        Stack<Tensor> skips = [];
        try
        {
            for (int i = 0; i < 21; ++i)
            {
                cancellationToken.ThrowIfCancellationRequested();
                string key = $"blocks.{i}.";
                if (i > 10)
                {
                    using Tensor skip = skips.Pop();
                    using Tensor both = Rows(tokens, 2 * Width);
                    ops.Concat(both, [skip, hidden], 1);
                    _layers.Linear(input, both, key + "skip_linear");
                    _layers.Normalize(hidden, input, key + "skip_norm");
                }
                _layers.Normalize(input, hidden, key + "norm_self");
                MotionAttention(delta, input, input, key + "self_attn", 1, cos, sin);
                ops.Add(residual, hidden, delta);
                _layers.Normalize(input, residual, key + "norm_video");
                MotionAttention(delta, input, features, key + "video_attn", frames);
                ops.Add(hidden, residual, delta);
                _layers.Normalize(input, hidden, key + "norm_ff");
                FlowFeedForward(delta, input, key + "ff.net.0.proj", key + "ff.net.2");
                ops.Add(residual, hidden, delta);
                _layers.Normalize(input, residual, key + "norm_identity");
                MotionAttention(delta, input, mapped, key + "identity_attn", 1);
                ops.Add(hidden, residual, delta);
                if (i < 10)
                {
                    Tensor copy = Rows(tokens);
                    skips.Push(copy);
                    ops.CopyInto(copy, hidden);
                }
            }
            _layers.Normalize(input, hidden, "norm_out");
            for (int i = 0; i < frames; ++i)
            {
                using Tensor data = input.SliceRows(i * (points + 1) + 1, points);
                using Tensor result = output.SliceRows(i * points, points);
                _layers.Linear(result, data, "node_proj_out");
            }
        }
        finally
        {
            foreach (Tensor skip in skips) skip.Dispose();
        }
    }
}
