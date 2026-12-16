using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Moe;
using HartsyInference.LLM.Tests.Parity;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A pass whose keys are all visible through the paged union prefill kernel (<c>numerics.qwen4DensePaged</c>) against the F32 per-row
/// decode it replaces, at the real 35B-A3B attention shapes: a first pass, a follow-up pass at a nonzero start and decode steps after them. The
/// knob off must never take the route; on, every attention layer of a pass of 64 or more rows takes it.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MoeKnobCollection.Name)]
public sealed class Qwen4DensePagedCudaTests(ITestOutputHelper output)
{
    private static readonly bool[] Layers = [false, true, false];

    // Fixed before the run: F16 query, key and probability operands with F32 accumulation against an all-F32 decode, through three layers of
    // random real-shape weights: within 2e-2 of the hidden rows' scale.
    private const double Tolerance = 2e-2;

    [CudaFact]
    public void AllVisiblePasses_MatchTheDecode_AndTheKnobSelectsTheRoute()
    {
        int[] ids = [.. Enumerable.Range(0, 300).Select(static i => (i * 37 + 11) % 512)];
        (float[] decode, long offCalls) = Run(ids, densePaged: false);
        (float[] paged, long onCalls) = Run(ids, densePaged: true);
        Assert.Equal(0, offCalls);
        Assert.Equal(2 * 2, onCalls);   // two attention layers, two passes of 64 rows or more
        double scale = 0, worst = 0;
        foreach (float v in decode) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < decode.Length; i++) worst = Math.Max(worst, Math.Abs(decode[i] - paged[i]));
        output.WriteLine($"max |paged - decode| = {worst:E3} of the scale {scale:E3} ({worst / scale:E3})");
        Assert.True(scale > 0);
        Assert.True(worst <= Tolerance * scale, $"The paged route is {worst / scale:E3} of the scale from the decode (bound {Tolerance:E1}).");
    }

    /// <summary>200 rows, then 98 more at start 200 (a follow-up turn's suffix), then two one-token steps, every hidden row kept.</summary>
    private static (float[] Hidden, long DensePagedCalls) Run(int[] ids, bool densePaged)
    {
        try
        {
            KnobStore.Set(EngineKnobs.Qwen4DensePaged, densePaged);
            using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
            // A reserved cache of whole pages, as a generation reserves its prompt and steps: every pass's pages lie whole in the buffer.
            using Qwen4Model model = Qwen4RealShapeModel.Build(cuda, Layers, budget: 4096, reservedContext: 512);
            using Qwen4DecodeState st = model.NewState();
            List<float> rows = [.. model.Advance(st, ids[..200], null)];
            rows.AddRange(model.Advance(st, ids[200..298], null));
            rows.AddRange(model.Advance(st, [ids[298]], null));
            rows.AddRange(model.Advance(st, [ids[299]], null));
            return ([.. rows], model.DensePagedCalls);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.Qwen4DensePaged);
        }
    }
}
