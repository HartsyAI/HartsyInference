using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The H3 text encoder's attention reshapes and RoPE run as backend ops (<c>Permute0213</c>, <c>Rotary</c>) on
/// tables from the shared Core/Rope M-RoPE builders. The tables are bit-equal to the host builder they replaced (kept
/// below as the oracle), and a tiny encoder matches the output the host loops produced before the change.</summary>
public sealed class MiniMaxH3TextEncoderDeviceOpsTests
{
    private const int ImageToken = MiniMaxH3TinyTextEncoder.ImageToken;
    private const int Hidden = MiniMaxH3TinyTextEncoder.Hidden;
    private const int HeadDim = MiniMaxH3TinyTextEncoder.HeadDim;

    /// <summary>Output of <see cref="MiniMaxH3TinyTextEncoder"/> on <see cref="CpuBackend"/> through the pre-change host
    /// path (<c>FlatToHeads</c>, <c>ApplyRopeSplitHalf</c>, <c>HeadsToFlat</c> and the private M-RoPE builders), as F32
    /// bit patterns, <c>[9, 32]</c> row-major. Captured at <c>29eed06c7</c>, the commit before the change, and
    /// re-checked there: <see cref="TinyEncoder_MatchesTheHostPathOutput"/> uses only public API, so it compiles and
    /// passes on that commit unchanged (with <see cref="RopeTables_BitEqualToTheHostBuilder"/> removed, which needs
    /// the new internal builder).</summary>
    private const string HostPathOutput =
        "c003ed15bc6508a03e4b07983fa8f08cc03c951ec063c1d940586df1c041d41e3fb9a7cb3f9190f7bfae314340a874df" +
        "40981a37bfc88fcb3f8f8b0bbedf8d10bd9ab4a03ed1cd603f29d563bfbda1743fc89434bf5ee8a43f787e74bf671846" +
        "3fd11411bfbcbcfb3e1839babe6fb858bf889f193eb0a98ac0617ba63fe7dab0bf45c7f24021d8c9bf1e2fc43ef30710" +
        "c01fd2b3bde05b783f49246ec030e2143dd421d03d2b41b0bffeb22d400b5d873c4985c0be9a11c64003c1e63c32de00" +
        "bf8b5389bf369acebf325287bfae6b1f3e3c98eebfb105e7bfd2f7da3f96c1dfbf626935c085b3603fc1d6cd3e2541e4" +
        "bf0f20e140096822be202facbf9080e0bfabe40040778042bed7bcb03ef1ca3cc00e1c77bf7141f43f8abbc6bffeaf06" +
        "3f3198233fd8d7f4bf9d15c440991a51402ad402bfa21da73f0b555e404ac95fbfb7ef593dfd5b0cc0390046bfb848d4" +
        "bfab76d0c040a58bbfc4f4fcbf90caa4bea2b8c2bfccd43240231b0a3d725cf0bfe770874028a050c03297cec0038edf" +
        "c03c2db1bd3f67f03f7bc0d6404665f23f8409e2bf54ab8c3e8dd6b2c0400db63fce87044022ff47bfb6cbb440aac66d" +
        "403bd9983da38d883f7c00ef40059bf2beb67c99beb3274ec02fc2c9bf95570ebecaeec0bfaf145d3e497d2e400023d7" +
        "3ed26b96bd40657c400733d53f96b3113e95bf36be737226bf0bd348c0180014c01daec43fcecf7cbe40eb183e8526e0" +
        "bffd03c03fc1a60c3e8068e6bfda422abf2804654023fde7c057652b40034db440651940bfcafea640266c9f4007c634" +
        "bf6747fa3bcb5100bfc72e18bdd8ada0bfb50451bf8803c2bf2fcb56bfac71e43f2014d2bf7719464031b1bebf413b72" +
        "c078b6333fc9043c3f7bcb02c03961b1c0216c9abf12228c3fd749374027c3d13f4f69a8be851b963ee48240c0148b90" +
        "3ee394063fed63f1bf584bf84065ed47401f72b3be0ee6383fd132493f24a9383f946ada3f9c6e08bf68e10a3fa9d634" +
        "3f659603bf8e439e3f3e480a3efb4ae1bede70883e923af640714929bf2cb41bbe0e555e3f2d07683e33b9e0bf3e5c68" +
        "bf56f8a03fbbf21640082c683ff96ee2c026beb63fd03658be6210a23f36a8c04014885a4072052cc02135ca405ba59e" +
        "3f6952b73c12c3803f4ce531c066a26e3f6ecb45bf8dd3dcbe7d00cc3f4610a4bf8d091cbf1ebd263fef0bbe4028455f" +
        "3feae883c085ea633f476e52bf9e90ec3f0abc1c3fbf0cf6bc6f2d80bfa389dac039dfda3fbe221b3f9653813f85b79a" +
        "bfbcda003f1b56cabf386626c0827b4640396932400c6d95bfbf46bc405e0f2abff79e63bf45f8ca3fe8320e3eb0f9f8" +
        "3e16b3aebf88c6cbbfcef9803e3ef9b3c02e7372be954d303f2cbf74be5e07e23e66ae68c0361fa040107984bebefb82" +
        "bfb5c07f3ee3e51c3e9a1a21c0b3deefc03052353ebd60ec40194051405f5debbf016333c01eca01bf07f7b8bf952b58" +
        "3ef607a240262c9bbfed85403f9a51813f301bdfbfda94f23fb4c9083f2db085bee62fa73f81887dbf8ba7063fc3eeac" +
        "bf6be337c0202333bfeae4cb3f42b554bd216ec4bfddba5a3f98a94cbfb018c8be42ff88bebbf5f13f500eacbfd87ae0";

    [Theory]
    [InlineData(128, 5_000_000f, new[] { 24, 20, 20 })]
    [InlineData(HeadDim, 10_000f, new[] { 2, 3, 3 })]
    public void RopeTables_BitEqualToTheHostBuilder(int headDim, float theta, int[] section)
    {
        // Text, an image run of 2x3 merged tokens, text, a 4x2 run, text: distinct T/H/W positions and a base that jumps.
        List<int> ids = [5, 6, 7, 1];
        ids.AddRange(Enumerable.Repeat(ImageToken, 6));
        ids.AddRange([2, 8, 9, 1]);
        ids.AddRange(Enumerable.Repeat(ImageToken, 8));
        ids.AddRange([2, 10, 11]);
        int[] tokenIds = [.. ids];
        (int H, int W)[] grids = [(2, 3), (4, 2)];

        (float[] halfCos, float[] halfSin) = HostTable(tokenIds, grids, headDim, theta, section);
        (Tensor cos, Tensor sin) = MiniMaxH3TextEncoder.BuildRopeTables(tokenIds, ImageToken,
            [new MRopeImageGrid(1, 2, 3), new MRopeImageGrid(1, 4, 2)], headDim, theta, section);
        using (cos)
        using (sin)
        {
            Assert.Equal(new TensorShape(1, tokenIds.Length, headDim), cos.Shape);
            Assert.Equal(new TensorShape(1, tokenIds.Length, headDim), sin.Shape);
            AssertFullWidthBitEqual(halfCos, cos.AsSpan<float>(), tokenIds.Length, headDim);
            AssertFullWidthBitEqual(halfSin, sin.AsSpan<float>(), tokenIds.Length, headDim);
        }
    }

    [Fact]
    public void IndependentLabelsMatchSeparateRunsWithoutPaddingRows()
    {
        using IBackend cpu = new CpuBackend();
        Dictionary<string, Tensor> weights = MiniMaxH3TinyTextEncoder.Weights();
        try
        {
            using MiniMaxH3TextEncoder encoder = MiniMaxH3TinyTextEncoder.Create(weights);
            int[][] labels = [[3, 17], [5, 29, 0, 11], [8], [3, 17]];
            using Tensor batch = encoder.EncodeLabels(cpu, labels);
            Assert.Equal(new TensorShape(9, Hidden), batch.Shape);
            int offset = 0;
            foreach (int[] ids in labels)
            {
                MiniMaxH3TextEncoding.Encoded item = MiniMaxH3TextEncoding.Build(_ => ids, "label");
                using Tensor separate = encoder.Encode(cpu, item).HiddenStates;
                ReadOnlySpan<float> actual = batch.AsSpan<float>().Slice(offset, ids.Length * Hidden);
                ReadOnlySpan<float> expected = separate.AsSpan<float>();
                for (int i = 0; i < actual.Length; i++)
                    Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0, 1e-5f);
                offset += actual.Length;
            }
            Assert.Throws<ArgumentException>(() => encoder.EncodeLabels(cpu, []));
            Assert.Throws<ArgumentException>(() => encoder.EncodeLabels(cpu, [[1], []]));
            Assert.Throws<ArgumentException>(() => encoder.EncodeLabels(cpu, Enumerable.Repeat(labels[0], 17).ToArray()));
            Assert.Throws<OperationCanceledException>(() => encoder.EncodeLabels(cpu, labels, new CancellationToken(true)));
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    [Fact]
    public void TinyEncoder_MatchesTheHostPathOutput()
    {
        using IBackend cpu = new CpuBackend();
        Dictionary<string, Tensor> weights = MiniMaxH3TinyTextEncoder.Weights();
        try
        {
            using MiniMaxH3TextEncoder encoder = MiniMaxH3TinyTextEncoder.Create(weights);
            MiniMaxH3TextEncoder.Result result = encoder.Encode(cpu, MiniMaxH3TinyTextEncoder.Presentation());
            using Tensor states = result.HiddenStates;

            Assert.Equal(new TensorShape(MiniMaxH3TinyTextEncoder.TokenIds.Length, Hidden), states.Shape);
            ReadOnlySpan<float> got = states.AsSpan<float>();
            Assert.Equal(HostPathOutput.Length / 8, got.Length);
            // Exact bits, stricter than the plan's 1e-6: on CPU the backend ops do the same float arithmetic as the host loops.
            for (int i = 0; i < got.Length; i++)
            {
                int expected = Convert.ToInt32(HostPathOutput.Substring(i * 8, 8), 16);
                Assert.True(expected == BitConverter.SingleToInt32Bits(got[i]),
                    $"element {i}: {got[i]} vs host path {BitConverter.Int32BitsToSingle(expected)}");
            }
        }
        finally
        {
            foreach (Tensor t in weights.Values) t.Dispose();
        }
    }

    /// <summary>The host builder the encoder used before Core/Rope (<c>BuildRopeIndex</c> plus
    /// <c>BuildInterleavedMropeTable</c>), taking its inputs as arguments: a split-half table of <c>seqLen Â· headDim/2</c>
    /// entries. An image run's length is <c>llmH Â· llmW</c> where the old code read the tower's merged-token count;
    /// the two are equal for the <c>T = 1</c> blocks H3 produces.</summary>
    private static (float[] Cos, float[] Sin) HostTable(int[] tokenIds, (int H, int W)[] grids, int headDim, float ropeTheta,
        int[] mropeSection)
    {
        int seqLen = tokenIds.Length;
        int[] pt = new int[seqLen], ph = new int[seqLen], pw = new int[seqLen];
        int current = 0, imgIdx = 0, s = 0;
        while (s < seqLen)
        {
            if (tokenIds[s] != ImageToken)
            {
                pt[s] = ph[s] = pw[s] = current;
                current++;
                s++;
                continue;
            }
            int llmH = grids[imgIdx].H;
            int llmW = grids[imgIdx].W;
            int count = llmH * llmW;
            for (int i = 0; i < count; i++)
            {
                pt[s + i] = current;
                ph[s + i] = current + (i / llmW) % llmH;
                pw[s + i] = current + i % llmW;
            }
            current += Math.Max(llmH, llmW);
            s += count;
            imgIdx++;
        }

        int half = headDim / 2;
        double[] invFreq = new double[half];
        for (int j = 0; j < half; j++)
            invFreq[j] = 1.0 / Math.Pow(ropeTheta, (double)(2 * j) / headDim);
        int interleavedLen = Math.Min(half, mropeSection[1] * 3);

        float[] cos = new float[(long)seqLen * half];
        float[] sin = new float[(long)seqLen * half];
        for (s = 0; s < seqLen; s++)
        {
            long b = (long)s * half;
            for (int j = 0; j < half; j++)
            {
                int axis = j < interleavedLen ? j % 3 : 0;
                int pos = axis == 0 ? pt[s] : axis == 1 ? ph[s] : pw[s];
                double angle = pos * invFreq[j];
                cos[b + j] = (float)Math.Cos(angle);
                sin[b + j] = (float)Math.Sin(angle);
            }
        }
        return (cos, sin);
    }

    /// <summary>Row <c>s</c> of the full-width table must hold the half row twice: entries <c>i</c> and <c>i + half</c>
    /// both carry pair <c>i</c>'s value, which is what the old split-half loop read for both elements of the pair.</summary>
    private static void AssertFullWidthBitEqual(float[] half, ReadOnlySpan<float> full, int seqLen, int headDim)
    {
        int h = headDim / 2;
        for (int s = 0; s < seqLen; s++)
        {
            for (int i = 0; i < h; i++)
            {
                int expected = BitConverter.SingleToInt32Bits(half[s * h + i]);
                Assert.True(expected == BitConverter.SingleToInt32Bits(full[s * headDim + i]), $"row {s} pair {i}");
                Assert.True(expected == BitConverter.SingleToInt32Bits(full[s * headDim + h + i]), $"row {s} pair {i} (second half)");
            }
        }
    }
}
