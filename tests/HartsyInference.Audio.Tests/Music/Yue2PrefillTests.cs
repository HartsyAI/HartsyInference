using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>The YuE2 language model's prefill honours a cancel token between layers, and the logit window each phase reads.</summary>
public sealed class Yue2PrefillTests
{
    [Fact]
    public void ACancelledTokenStopsAPrefillWithoutCommittingItToTheCache()
    {
        Yue2Config config = TinyYue2.Config;
        Dictionary<string, Tensor> weights = TinyYue2.ArWeights(config.Ar);
        using Yue2ArLm lm = new(config);
        lm.LoadWeights(weights);
        using CpuBackend cpu = new();
        float[] logits = Yue2ArLm.AllocateLogits(Yue2Phase.Semantic);

        using IKvCache stopped = lm.CreateCache(8);
        using CancellationTokenSource cancel = new();
        cancel.Cancel();
        Assert.Throws<OperationCanceledException>(
            () => lm.Forward(cpu, [1, 2, 3], posStart: 0, stopped, logits, Yue2Phase.Semantic, cancel.Token));
        Assert.Equal(0, stopped.CurrentLength);

        using IKvCache whole = lm.CreateCache(8);
        lm.Forward(cpu, [1, 2, 3], posStart: 0, whole, logits, Yue2Phase.Semantic, CancellationToken.None);
        Assert.Equal(3, whole.CurrentLength);
        Assert.Contains(logits, v => v != 0f);
        foreach (Tensor tensor in weights.Values) tensor.Dispose();
    }

    [Fact]
    public void TheSignaturesFromBeforeTheCancelTokenStillExistForCompiledCallers()
    {
        Assert.NotNull(typeof(Yue2ArLm).GetMethod(nameof(Yue2ArLm.Forward),
            [typeof(IBackend), typeof(ReadOnlySpan<int>), typeof(int), typeof(IKvCache), typeof(Span<float>), typeof(Yue2Phase)]));
        Assert.NotNull(typeof(OobleckVae).GetMethod(nameof(OobleckVae.DecodeTiled),
            [typeof(IBackend), typeof(Tensor), typeof(int), typeof(int)]));
    }

    [Theory]
    [InlineData(Yue2Phase.Abc)]
    [InlineData(Yue2Phase.Semantic)]
    public void TheWindowHelperCopiesTheRowsThePhaseSamplesFrom(Yue2Phase phase)
    {
        float[] head = new float[Yue2Protocol.VocabSize];
        for (int i = 0; i < head.Length; i++) head[i] = i;
        (int start, int count) = Yue2Protocol.Window(phase);
        float[] window = Yue2ArLm.AllocateLogits(phase);

        Yue2HeadWindow.Copy(head, phase, window);

        Assert.Equal(start, (int)window[0]);
        Assert.Equal(start + count - 1, (int)window[^1]);
    }

    [Theory]
    [InlineData(Yue2Phase.Abc)]
    [InlineData(Yue2Phase.Semantic)]
    public void AHeadTooShortForTheWindowIsRefused(Yue2Phase phase)
    {
        (int start, int count) = Yue2Protocol.Window(phase);

        Assert.Throws<InvalidOperationException>(
            () => Yue2HeadWindow.Copy(new float[start + count - 1], phase, new float[count]));
    }
}
