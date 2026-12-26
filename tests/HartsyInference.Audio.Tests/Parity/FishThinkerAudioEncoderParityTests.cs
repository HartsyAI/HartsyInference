using HartsyInference.Audio.Models.FishThinker;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Parity;

public sealed class FishThinkerAudioEncoderParityTests
{
    private const int Block = 128 * 100;

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void StreamingMatchesMaskedWholeSequenceAcrossFirstEvictions()
    {
        // NumPy F64, 22 independent convolution blocks then a single 286-row sequence per layer.
        // Query i sees max(0, i - 255) through i. Row 256 evicts the first key inside a block.
        // Row 260 starts the first block requiring physical cache compaction.
        ReadOnlySpan<int> rows = [0, 12, 13, 255, 256, 259, 260, 285];
        ReadOnlySpan<float> expected =
        [
            -0.164007505f, -0.161825920f, 0.214497605f, 0.077741114f, 0.037981791f, 0.180302837f, -0.027404561f, -0.048152673f,
            -0.161387651f, -0.191525930f, 0.242689993f, 0.094500319f, 0.036519039f, 0.176866842f, -0.028557511f, -0.047440707f,
            -0.150960687f, -0.224820573f, 0.226525493f, 0.125409257f, -0.001998933f, 0.165059369f, -0.000320373f, -0.035542480f,
            -0.159024615f, -0.195803212f, 0.237166163f, 0.100316341f, 0.024320500f, 0.174433434f, -0.027223834f, -0.043144950f,
            -0.157595773f, -0.211253651f, 0.234951106f, 0.111332972f, 0.017356689f, 0.169357373f, -0.010356582f, -0.041460241f,
            -0.159948720f, -0.211451920f, 0.231578894f, 0.112773242f, 0.019026078f, 0.170406888f, -0.004737401f, -0.043559836f,
            -0.156262324f, -0.228290988f, 0.228412155f, 0.125335151f, 0.002891888f, 0.161197737f, 0.011121837f, -0.036048845f,
            -0.158053256f, -0.204026386f, 0.234774155f, 0.108479323f, 0.024394772f, 0.176953676f, -0.018051323f, -0.046766669f
        ];
        using CpuBackend cpu = new();
        using Fixture fixture = new(cpu);
        FishThinkerAudioEncoder encoder = fixture.Encoder;
        float[] mel = new float[22 * Block];
        FishAudioFixture.Fill("mel", mel);
        int index = 0;
        for (int block = 0; block < 22; block++)
        {
            if (block == 1)
            {
                Assert.Throws<OperationCanceledException>(() => encoder.Encode(mel.AsSpan(0, Block), new CancellationToken(true)));
                Assert.Throws<ArgumentException>(() => encoder.Encode(mel.AsSpan(0, Block - 1)));
            }
            using Tensor output = encoder.Encode(mel.AsSpan(block * Block, Block));
            Assert.Equal(new TensorShape(1, 13, 8), output.Shape);
            while (index < rows.Length && rows[index] / 13 == block)
            {
                ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>().Slice(rows[index] % 13 * 8, 8);
                for (int c = 0; c < 8; c++)
                {
                    Assert.InRange(MathF.Abs(actual[c] - expected[index * 8 + c]), 0f, 1e-5f);
                }
                index++;
            }
        }
        Assert.Equal(rows.Length, index);
        encoder.Reset();
        using Tensor first = encoder.Encode(mel.AsSpan(0, Block));
        Assert.InRange(MathF.Abs(expected[0] - first.AsReadOnlySpan<float>()[0]), 0f, 1e-5f);
    }

    [Fact]
    public void CancellingAfterWritingKeysDiscardsAllLayers()
    {
        using CpuBackend cpu = new();
        using CancellationTokenSource stop = new();
        bool cancel = false;
        IBackend backend = ForwardingBackend.Create(cpu, hook: (_, _, weight, _) =>
        {
            // The first feed-forward projection follows the attention cache writes.
            if (cancel && weight.Shape[0] == 12) stop.Cancel();
            return false;
        });
        using Fixture fixture = new(backend);
        float[] mel = new float[Block];
        FishAudioFixture.Fill("mel", mel);
        using Tensor initial = fixture.Encoder.Encode(mel);
        cancel = true;
        Assert.Throws<OperationCanceledException>(() => fixture.Encoder.Encode(new float[Block], stop.Token));
        cancel = false;
        using Tensor fresh = fixture.Encoder.Encode(mel);
        Assert.True(initial.AsReadOnlySpan<float>().SequenceEqual(fresh.AsReadOnlySpan<float>()));
    }

    [Fact]
    public void PublicTowerChecksInputAndLifetimeBeforeEncoding()
    {
        using CpuBackend cpu = new();
        using FishThinkerAudioEncoder encoder = new(cpu);
        Assert.Equal(525, encoder.ExpectedWeights().Count());
        Assert.Equal(new long[] { 2048, 1280 }, encoder.ExpectedWeights().Single(w => w.Key == "proj2.weight").Shape);
        Assert.Throws<ArgumentException>(() => encoder.Encode(new float[Block + 1]));
        Assert.Throws<InvalidOperationException>(() => encoder.Encode(new float[Block]));
        encoder.Dispose();
        Assert.Throws<ObjectDisposedException>(() => encoder.Reset());
        Assert.Throws<ObjectDisposedException>(() => encoder.Encode(new float[Block]));
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void PcmBlocksBorrowOverlapAndResetAtEnd()
    {
        // NumPy F64, three amplitude levels and two pauses. The final 16,001 samples
        // exercise the extra convolution block after the 640-sample padding step.
        using CpuBackend cpu = new();
        using Fixture fixture = new(cpu);
        FishThinkerAudioEncoder encoder = fixture.Encoder;
        float[] samples = TestSignal();
        using Tensor first = encoder.EncodePcm(samples.AsSpan(0, 16240), false);
        Assert.Throws<ArgumentException>(() => encoder.EncodePcm(samples.AsSpan(16000, 16239), false));
        Assert.Throws<ArgumentException>(() => encoder.EncodePcm(samples.AsSpan(16000, 16241), true));
        Assert.Throws<OperationCanceledException>(() => encoder.EncodePcm([], true, new CancellationToken(true)));
        using Tensor second = encoder.EncodePcm(samples.AsSpan(16000, 16240), false);
        using Tensor last = encoder.EncodePcm(samples.AsSpan(32000), true);
        Assert.Equal(new TensorShape(1, 13, 8), first.Shape);
        Assert.Equal(first.Shape, second.Shape);
        Assert.Equal(new TensorShape(1, 14, 8), last.Shape);
        Check(first, 0, -0.160668169f);
        Check(first, 12, -0.166031175f);
        Check(second, 0, -0.165409842f);
        Check(second, 12, -0.162894947f);
        Check(last, 0, -0.162892398f);
        Check(last, 13, -0.163727943f);
        using Tensor repeat = encoder.EncodePcm(samples.AsSpan(0, 16240), false);
        Assert.True(first.AsReadOnlySpan<float>().SequenceEqual(repeat.AsReadOnlySpan<float>()));

        static void Check(Tensor result, int row, float expected)
        {
            Assert.InRange(MathF.Abs(result.AsReadOnlySpan<float>()[row * 8] - expected), 0f, 1e-5f);
        }
    }

    [Theory]
    [InlineData(0, 1, 1)]
    [InlineData(1, 1, 1)]
    [InlineData(240, 1, 1)]
    [InlineData(640, 1, 1)]
    [InlineData(641, 5, 1)]
    [InlineData(8000, 49, 7)]
    [InlineData(16000, 97, 13)]
    [InlineData(16001, 101, 14)]
    [InlineData(16239, 101, 14)]
    [InlineData(16240, 101, 14)]
    public void FinalPcmRoundsUpBeforeDroppingTheLastFrame(int length, int frames, int rows)
    {
        using CpuBackend cpu = new();
        using Fixture fixture = new(cpu);
        float[] tail = new float[length];
        using Tensor mel = FishThinkerMel.Extract(tail, true);
        Assert.Equal(new TensorShape(128, frames), mel.Shape);
        foreach (float value in mel.AsReadOnlySpan<float>()) Assert.Equal(-1.5f, value);
        using Tensor result = fixture.Encoder.EncodePcm(tail, true);
        Assert.Equal(new TensorShape(1, rows, 8), result.Shape);
    }

    [Fact]
    public void RealLookaheadAndLocalNormalizationMatchTheMelReference()
    {
        float[] samples = TestSignal();
        using Tensor first = FishThinkerMel.Extract(samples.AsSpan(0, 16240), false);
        using Tensor second = FishThinkerMel.Extract(samples.AsSpan(16000, 16240), false);
        Assert.Equal(new TensorShape(128, 100), first.Shape);
        Assert.InRange(MathF.Abs(first.AsReadOnlySpan<float>()[0] + 0.992986106f), 0f, 1e-4f);
        Assert.InRange(MathF.Abs(first.AsReadOnlySpan<float>()[599] - 0.444025155f), 0f, 1e-4f);
        Assert.InRange(MathF.Abs(second.AsReadOnlySpan<float>()[0] + 0.095675773f), 0f, 1e-4f);
        samples.AsSpan(16000, 240).Clear();
        using Tensor changed = FishThinkerMel.Extract(samples.AsSpan(0, 16240), false);
        Assert.NotEqual(changed.AsReadOnlySpan<float>()[599], first.AsReadOnlySpan<float>()[599]);
    }

    private static float[] TestSignal()
    {
        float[] samples = new float[48001];
        for (int i = 0; i < samples.Length; i++)
        {
            if (i < 2000 || i is > 22000 and < 24500) continue;
            int shift = i < 16000 ? 3 : i < 32000 ? 6 : 4;
            samples[i] = (((i * 73L + i * 13L * i) % 65521 - 32760) >> shift) / 32768f;
        }
        return samples;
    }

    private sealed class Fixture : IDisposable
    {
        private readonly Dictionary<string, Tensor> _weights = [];
        public FishThinkerAudioEncoder Encoder { get; }

        public Fixture(IBackend backend)
        {
            Encoder = new FishThinkerAudioEncoder(backend, new Qwen3AsrAudioConfig
            {
                NumMelBins = 128, DownsampleHiddenSize = 3, DModel = 8, Heads = 2, FfnDim = 12, Layers = 2,
                NWindow = 50, NWindowInfer = 800, OutputDim = 8
            });
            FishAudioFixture.Populate(Encoder.ExpectedWeights(), _weights);
            Encoder.LoadWeights(_weights);
        }

        public void Dispose()
        {
            Encoder.Dispose();
            foreach (Tensor weight in _weights.Values) weight.Dispose();
        }
    }
}
