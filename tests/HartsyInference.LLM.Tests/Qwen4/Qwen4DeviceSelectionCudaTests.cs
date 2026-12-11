using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The device selection on CUDA at the real attention shape (16 query heads over 2, head dim 256, so the paged decode-lengths row
/// <c>flash.decode.lengths.paged</c> runs inside the model) against the host route on the same backend, with an indexer budget of 64 tokens
/// so a 200-token sequence selects. Both routes run with TF32 off. The tolerance, fixed before the first run: every hidden value within
/// 2e-3 of the host route, relative to the largest magnitude (the routes differ in summation order, and the host route's dense attention
/// over the masked cache is a different kernel). The control with a budget past the sequence must differ by more than that.</summary>
[Trait("Category", "GpuIntegration")]
[Collection("AttentionSemantics")]
public sealed class Qwen4DeviceSelectionCudaTests
{
    private const float Tolerance = 2e-3f;
    private static readonly bool[] Layers = [true, true, true, false, true, true, true, false];

    private static int[] Ids(Qwen4Model model, int length)
    {
        Random random = new(17);
        return [.. Enumerable.Range(0, length).Select(_ => random.Next(model.Config.VocabSize))];
    }

    private static float[] Run(Qwen4Model model, int[] ids, int[] chunks)
    {
        using Qwen4DecodeState st = model.NewState();
        List<float> rows = [];
        int at = 0;
        foreach (int size in chunks)
        {
            rows.AddRange(model.Advance(st, ids[at..(at + size)], null));
            at += size;
        }
        return [.. rows];
    }

    [CudaTheory]
    [InlineData("prefill", new[] { 200 })]
    [InlineData("prefill-then-steps", new[] { 150, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 40 })]
    [InlineData("turns", new[] { 30, 50, 1, 1, 70, 1, 47 })]
    public void Cuda_DeviceSelection_MatchesTheHostRoute(string plan, int[] chunks)
    {
        _ = plan;
        KnobStore.Set(EngineKnobs.SdpaNoTf32, true);
        KnobStore.Set(EngineKnobs.NoTf32, true);
        // The per-row F32 row (F.10): the F16 block row is compared with it in Cuda_TheBlockRow_MatchesThePerRowRow.
        KnobStore.Set(EngineKnobs.PagedPrefillF16, false);
        try
        {
            using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
            using Qwen4Model device = Qwen4RealShapeModel.Build(backend, Layers, budget: 64);
            using Qwen4Model host = Qwen4RealShapeModel.Build(backend, Layers, budget: 64);
            // The exact knobs make the reference route the default; the device route is asked for by name.
            Assert.True(host.HostSelection);
            device.HostSelection = false;
            int[] ids = Ids(device, chunks.Sum());
            float[] want = Run(host, ids, chunks), got = Run(device, ids, chunks);
            float worst = MaxRelative(want, got);
            Assert.True(worst <= Tolerance, $"device against host selection: max difference {worst} of the largest value");

            // Prefill equals step decode on the device route.
            float[] steps = Run(device, ids, [.. Enumerable.Repeat(1, ids.Length)]);
            Assert.True(MaxRelative(got, steps) <= Tolerance, $"prefill against step decode: {MaxRelative(got, steps)}");

            // The control: no selection.
            using Qwen4Model dense = Qwen4RealShapeModel.Build(backend, Layers, budget: 4096);
            dense.HostSelection = false;
            float control = MaxRelative(Run(dense, ids, chunks), got);
            Assert.True(control > 4 * Tolerance, $"the selection changed nothing: {control}");
        }
        finally
        {
            KnobStore.Set(EngineKnobs.SdpaNoTf32, false);
            KnobStore.Set(EngineKnobs.NoTf32, false);
            KnobStore.Clear(EngineKnobs.PagedPrefillF16);
        }
    }

    /// <summary>The F16 block row (F.11) inside the model against the per-row F32 row (F.10), both on the device route, every hidden value
    /// within 1e-2 of the largest (fixed before the run: F.11 rounds queries, keys, values and probabilities to F16). Plans: a prefill
    /// that crosses the budget mid-pass, uneven passes whose rows are not a multiple of 16 (a short last block, a pass under 16 rows that
    /// F.10 keeps), single steps after a long prefill, and a pass that starts just under the budget.</summary>
    [CudaTheory]
    [InlineData("crossing", new[] { 200 })]
    [InlineData("uneven", new[] { 70, 37, 9, 1, 1, 51 })]
    [InlineData("near-budget", new[] { 60, 5, 1, 1, 130 })]
    public void Cuda_TheBlockRow_MatchesThePerRowRow(string plan, int[] chunks)
    {
        _ = plan;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        if (!backend.PagedPrefillServedForTest(256, 8)) return;
        using Qwen4Model model = Qwen4RealShapeModel.Build(backend, Layers, budget: 64);
        model.HostSelection = false;
        int[] ids = Ids(model, chunks.Sum());
        float[] block = Run(model, ids, chunks), perRow;
        KnobStore.Set(EngineKnobs.PagedPrefillF16, false);
        try
        {
            perRow = Run(model, ids, chunks);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.PagedPrefillF16);
        }
        float worst = MaxRelative(perRow, block);
        Assert.True(worst <= 1e-2f, $"block row against per-row row: {worst} of the largest value");
    }

    /// <summary>A context whose attention caches the card cannot hold beside the load is refused by name, with the numbers, before anything
    /// is allocated; a context within the load's reserve is not.</summary>
    [CudaFact]
    public void Cuda_AContextPastTheDeviceIsRefusedByName()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        bool[] attention = [.. Enumerable.Repeat(false, 24)];
        using Qwen4Model model = Qwen4RealShapeModel.Build(backend, attention, reservedContext: 1024);
        Qwen4Config cfg = model.Config;
        // The prompt, the 2,048-token reply allowance and a margin, to a multiple of 1,024: a few MB that any card holds.
        Assert.Equal(3072, model.PlanSequenceContext(10, 0));
        // The longest context a state holds, at 24 attention layers, is about 30 GB of caches.
        int longest = model.MaxSequenceTokens;
        long need = attention.Length * Qwen4Config.AttentionLayerReserveBytes(longest, cfg.NumKvHeads, cfg.HeadDim, cfg.HiddenSize, cfg.IndexerBudget,
            cfg.IndexerCompressRatio, cfg.IndexerHeadDim);
        DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
        if (usage.FreeBytes + Math.Max(0, usage.PoolReservedBytes - usage.PoolUsedBytes) >= need) return;   // a card this large holds it
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => model.PlanSequenceContext(longest, 0));
        Assert.Contains("MB more on", ex.Message);
        Assert.Contains("The model was placed for 1,024 tokens", ex.Message);
    }

    private static float MaxRelative(float[] want, float[] got)
    {
        Assert.Equal(want.Length, got.Length);
        float largest = 0, worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"value {i} is {got[i]}");
            largest = MathF.Max(largest, MathF.Abs(want[i]));
            worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        }
        return worst / MathF.Max(largest, 1e-30f);
    }
}
