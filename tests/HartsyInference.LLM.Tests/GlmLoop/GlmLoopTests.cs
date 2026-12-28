using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.LLM.Transformer.Dsa;
using Xunit;

namespace HartsyInference.LLM.Tests.GlmLoop;

/// <summary>GLM loop scheduling and small F32 examples with PyTorch CPU reference values.</summary>
public sealed class GlmLoopTests
{
    [Fact]
    public void ReleaseUses106CacheSlotsAndReplaysTheFirstCyclesSelections()
    {
        string[] indexers = [.. Enumerable.Range(0, 78).Select(i => i < 3 || i % 4 == 2 ? "full" : "shared")];
        GlmLoopSchedule schedule = Schedule(26, 28, 24, 2, 128, indexers);
        Assert.Equal(106, schedule.Plan.Slots);
        Assert.Equal(128, schedule.Window);
        Assert.Equal(26, schedule.Plan.Order[26]);
        Assert.Equal(53, schedule.Plan.Order[53]);
        Assert.Equal(26, schedule.Plan.Order[54]);
        Assert.Equal(53, schedule.Plan.Order[81]);
        Assert.Equal(54, schedule.Plan.Order[82]);
        Assert.Equal(77, schedule.Plan.Order[105]);
        Assert.Equal(50, schedule.Anchor(81));
        Assert.Equal(54, schedule.Anchor(82));
        Assert.Equal(74, schedule.Anchor(105));
    }

    [Fact]
    public void RejectsInconsistentPartitionsAndMissingOrInvalidIndexers()
    {
        Assert.Throws<InvalidDataException>(() => Schedule(1, 2, 1, 2, 8, ["full", "shared"]));
        Assert.Throws<InvalidDataException>(() => Schedule(0, 2, 0, 1, 8, ["full", "shared"]));
        Assert.Throws<InvalidDataException>(() => Schedule(0, 2, 0, 2, 0, ["full", "shared"]));
        Assert.Throws<InvalidDataException>(() => Schedule(0, 2, 0, 2, 8, ["shared", "full"]));
        Assert.Throws<InvalidDataException>(() => Schedule(0, 2, 0, 2, 8, ["full", "unknown"]));
    }

    [Fact]
    public void EachTokenDampsFromItsOwnCycleInput()
    {
        IBackend backend = new CpuBackend();
        using Tensor input = Make([2, -1, 0.5f, -1, 3, 4, 1e-5f, 0, 0], 3, 3);
        using Tensor candidate = Make([4, 5, -0.5f, 2, 0, 6, 8, 2, 1], 3, 3);
        using Tensor unit = Make([1, 1, 1], 3);
        using Tensor weight = Make([1, -0.25f, 0.5f], 1, 3);
        using Tensor bias = Make([0.125f], 1);
        using Tensor result = new(input.Shape, DType.F32);
        GlmLoopDamping.Apply(backend, result, input, candidate, unit, weight, bias);
        Close([3.7646892f, 4.2940674f, -0.3823446f, 0.6568651f, 1.3431349f, 5.1045766f, 4.307316f, 1.0768278f, 0.5384139f],
            result.AsReadOnlySpan<float>());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void OneSoftmaxCoversTheSelectedPrefixAndTheLocalWindow(int chunk)
    {
        GlmLoopSchedule schedule = Schedule(1, 1, 1, 2, 2, ["full", "shared", "shared"]);
        DsaAttentionSettings settings = new()
        {
            Dim = 2, Heads = 1, QLoraRank = 2, KvLoraRank = 2, QkNopeDim = 2, QkRopeDim = 0, VDim = 2, Window = 0, NormEps = 1e-5f,
        };
        using Tensor eye = Make([1, 0, 0, 1], 2, 2);
        using Tensor kv = Make([1, 0, 0, 1, 1, 0, 0, 1], 4, 2);
        using Tensor gains = Make([1, 1], 2);
        DsaAttentionWeights weights = new() { QA = eye, QB = eye, QANorm = gains, KvA = eye, KvANorm = gains, KvB = kv, WoB = eye };
        IBackend backend = new CpuBackend();
        using DsaAttention owner = new(backend, settings, weights, null, new DsaWindowSelector(1));
        using DsaAttention shared = new(backend, settings, weights, null, new DsaWindowSelector(3));
        using DsaAttentionState prelude = new(3, settings, 0);
        using DsaAttentionState first = new(3, settings, 0);
        using DsaAttentionState second = new(3, settings, 0);
        using DsaAttentionState coda = new(3, settings, 0);
        DsaAttentionState[] states = [prelude, first, second, coda];
        float[] a = [1, 0, 0, 1, -1, 0], b = [0, 1, 1, 0, 0, -1];
        float[] replay = new float[6], end = new float[6];
        for (int pos = 0; pos < 3; pos += chunk)
        {
            int tokens = Math.Min(chunk, 3 - pos);
            DsaKeySelection?[] selections = new DsaKeySelection?[3];
            Span<float> scratch = new float[tokens * 2];
            ReadOnlySpan<float> x = a.AsSpan(pos * 2, tokens * 2);
            ReadOnlySpan<float> y = b.AsSpan(pos * 2, tokens * 2);
            schedule.Attend(0, owner, x, tokens, pos, states, selections, scratch);
            schedule.Attend(1, shared, x, tokens, pos, states, selections, scratch);
            schedule.Attend(2, shared, y, tokens, pos, states, selections, replay.AsSpan(pos * 2, tokens * 2));
            schedule.Attend(3, shared, x, tokens, pos, states, selections, end.AsSpan(pos * 2, tokens * 2));
        }
        // At position t, SDPA over [a[t], b[max(0,t-1)..t]], including both representations of t.
        Close([0.27658173f, 1.1376176f, 0.95152354f, 0.46267575f, 0, -0.95152354f], replay);
        Close([1.4141994f, 0, 0, 1.4141994f, -1.4141994f, 0], end);
        Assert.Throws<ArgumentException>(() => shared.ForwardSelected(a, 3, 0, coda, end,
            new DsaKeySelection([1, 1, 2], 1, [1, 1, 1]), first, 2));
        Assert.Throws<ArgumentException>(() => shared.ForwardSelected(a, 3, 0, first, end,
            new DsaKeySelection([0, 1, 2], 1, [1, 1, 1]), first, 2));
    }

    private static GlmLoopSchedule Schedule(int prelude, int repeated, int coda, int cycles, int window, string[] indexers) =>
        new(JsonSerializer.SerializeToElement(new
        {
            model_type = "glm_loop",
            text_config = new
            {
                model_type = "glm_loop_text", num_hidden_layers = indexers.Length, loop_prelude_layers = prelude, loop_layers = repeated,
                loop_coda_layers = coda, loop_cycles = cycles, loop_swa_window = window, indexer_types = indexers,
            },
        }));

    private static Tensor Make(float[] data, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        data.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static void Close(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, 2e-6f);
    }
}
