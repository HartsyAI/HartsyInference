using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Tests.Duo;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The w6a8 MiniMax-H3 build quantizes two places the int8 ConvRot build keeps wide: the token refiner's four linears
/// and the video output head. Its load turns them into <c>int8_tensorwise</c> ConvRot weights, which the recipe's
/// <see cref="QuantizedWeightPolicy"/> pass widens for a backend without a packed path, so the tiny CPU forward over those
/// layers packed and then prepared must match the forward over their own dequantized weights.</summary>
public sealed class MiniMaxH3Int8HeadAndRefinerTests
{
    private static readonly string[] Packed =
    [
        "token_refiner.blocks.0.attn.qkv_proj.weight", "token_refiner.blocks.0.attn.out_proj.weight",
        "token_refiner.blocks.0.mlp.fc1.weight", "token_refiner.blocks.0.mlp.fc2.weight", "final_layer.video_out.weight",
    ];

    [Fact]
    public void Int8RefinerAndVideoHeadMatchTheirDequantizedWeights()
    {
        List<Tensor> scales = [];
        try
        {
            using CpuBackend backend = new();
            int widened = 0;
            // The prepared weights pass to the transformer, which disposes them; the handle is not disposed as well.
            using MiniMaxH3Transformer packed = MiniMaxH3DuoForwardTests.Transformer(edit: weights =>
            {
                Swap(weights, scales, keepPacked: true);
                widened = QuantizedWeightPolicy.PrepareForBackend(weights, backend).WidenedCount;
            });
            Assert.Equal(Packed.Length, widened);
            using MiniMaxH3Transformer dense = MiniMaxH3DuoForwardTests.Transformer(edit: weights => Swap(weights, scales, keepPacked: false));
            (Tensor video, Tensor audio) = Forward(packed, backend);
            (Tensor refVideo, Tensor refAudio) = Forward(dense, backend);
            using (video)
            using (audio)
            using (refVideo)
            using (refAudio)
            {
                AssertClose(refVideo, video);
                AssertClose(refAudio, audio);
            }
        }
        finally
        {
            foreach (Tensor scale in scales) scale.Dispose();
        }
    }

    /// <summary>Replaces each layer in <see cref="Packed"/> with an int8_tensorwise ConvRot copy (group 4, the hidden width being 8),
    /// or with that copy's F32 dequant.</summary>
    private static void Swap(Dictionary<string, Tensor> weights, List<Tensor> scales, bool keepPacked)
    {
        foreach (string key in Packed)
        {
            Tensor source = weights[key];
            (Tensor weight, Tensor scale) = Int8ConvRotCodec.QuantizeFromF32(source, 4);
            source.Dispose();
            scales.Add(scale);
            weight.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = scale, ConvRotGroupSize = 4 };
            if (keepPacked)
            {
                // The policy replaces this entry with a widened copy, so the test, not the transformer, frees it.
                scales.Add(weight);
                weights[key] = weight;
                continue;
            }
            using (weight)
            using (Tensor bf16 = Int8ConvRotCodec.DequantToBf16(weight, scale, 4))
            {
                weights[key] = bf16.CastTo(DType.F32);
            }
        }
    }

    private static (Tensor Video, Tensor Audio) Forward(MiniMaxH3Transformer transformer, CpuBackend backend)
    {
        MiniMaxH3PackedLayout layout = new(textLen: 5, latentT: 1, latentH: 4, latentW: 4, audioT: 3);
        using Tensor text = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(5, MiniMaxH3DuoForwardTests.TextDim),
            MiniMaxH3DuoForwardTests.Values(2, 5 * MiniMaxH3DuoForwardTests.TextDim));
        using Tensor video = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(4, MiniMaxH3DuoForwardTests.VideoIn),
            MiniMaxH3DuoForwardTests.Values(3, 4 * MiniMaxH3DuoForwardTests.VideoIn));
        using Tensor audio = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(6, MiniMaxH3DuoForwardTests.AudioIn),
            MiniMaxH3DuoForwardTests.Values(4, 6 * MiniMaxH3DuoForwardTests.AudioIn));
        (Tensor cos, Tensor sin) = MiniMaxH3Rope.BuildTables(layout.PositionIds, MiniMaxH3Rope.DefaultInvFreq(16),
            MiniMaxH3DuoForwardTests.HeadDim);
        using (cos)
        using (sin)
        {
            Dictionary<MiniMaxH3SegmentKind, int> rows = new()
            {
                [MiniMaxH3SegmentKind.Text] = 0, [MiniMaxH3SegmentKind.Audio] = 1, [MiniMaxH3SegmentKind.Video] = 1,
            };
            return transformer.Forward(backend, layout, video, audio, text, cos, sin, [0.7f, 0.2f], rows);
        }
    }

    private static void AssertClose(Tensor expected, Tensor actual)
    {
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        Assert.Equal(e.Length, a.Length);
        double num = 0, den = 0;
        for (int i = 0; i < e.Length; i++)
        {
            Assert.True(float.IsFinite(a[i]), $"element {i} is {a[i]}");
            num += (a[i] - e[i]) * (double)(a[i] - e[i]);
            den += e[i] * (double)e[i];
        }
        // The packed run may round its weights and activations differently from the F32 dense run; a miswired scale or
        // rotation is off by order one.
        Assert.True(Math.Sqrt(num / den) < 1e-2, $"relative L2 {Math.Sqrt(num / den):E3}");
    }
}
