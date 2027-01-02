using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Independent CPU reference from transformers 5.27.1. See tests/python-reference/dump_inkling2_tiny.py.</summary>
public sealed class Inkling2ParityTests
{
    private static readonly int[] Tokens = [1, 8, 15, 4, 12, 20, 8, 10, 6, 3, 4, 2];
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Inkling2", name);

    [Theory]
    [InlineData(4)]
    [InlineData(67)]
    [InlineData(128)]
    public void AttentionValuesMatchScalarTokenOrderBitForBit(int width)
    {
        float[] expected = new float[width], result = new float[width], value = new float[width];
        Random random = new(42);
        for (int row = 0; row < 513; row++)
        {
            float p = random.NextSingle();
            for (int i = 0; i < width; i++)
            {
                value[i] = 2 * random.NextSingle() - 1;
                expected[i] += p * value[i];
            }
            Inkling2Ops.AccumulateValue(result, value, p);
        }
        Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(result.AsSpan())));
    }

    [Theory]
    [InlineData(4)]
    [InlineData(67)]
    [InlineData(2304)]
    public void NormalizationAndInPlaceScalingPreserveScalarChannelBits(int width)
    {
        Random random = new(41);
        float[] x = new float[width], actual = new float[width], expected = new float[width];
        for (int i = 0; i < width; i++) x[i] = 2 * random.NextSingle() - 1;
        float scale = 1f / MathF.Sqrt(HostMath.Dot(x, x) / width + 1e-6f);
        for (int i = 0; i < width; i++) expected[i] = x[i] * scale;
        Inkling2Ops.Normalize(x, actual);
        Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
        for (int i = 0; i < width; i++) expected[i] *= 0.37f;
        Inkling2Ops.ScaleChannels(actual, actual, 0.37f);
        Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(37)]
    public void LoopControllerMatchesSerialEvaluationBitForBit(int rows)
    {
        const int width = 2304;
        Random random = new(22);
        Tensor Matrix()
        {
            Tensor t = new(new TensorShape(rows, width), DType.F32);
            Span<float> data = t.AsSpan<float>();
            for (int i = 0; i < data.Length; i++) data[i] = 8 * random.NextSingle() - 4;
            return t;
        }
        using Tensor input = Matrix();
        using Tensor message = Matrix();
        using Tensor gain = Matrix();
        using Tensor forget = Matrix();
        float[] expected = input.AsReadOnlySpan<float>().ToArray();
        ReadOnlySpan<float> m = message.AsReadOnlySpan<float>(), g = gain.AsReadOnlySpan<float>(), f = forget.AsReadOnlySpan<float>();
        for (int i = 0; i < expected.Length; i++)
            expected[i] = expected[i] * (1 - MathF.Tanh(f[i])) + m[i] * MathF.Tanh(g[i]);
        Inkling2Ops.ApplyController(input, message, gain, forget);
        Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(input.AsReadOnlySpan<byte>()));
    }

    [Fact]
    public void SlidingPagesKeepTheFirstQueryWindowAndRollbackAfterWholeChunkWrites()
    {
        const int chunk = Inkling2Transformer.CudaChunkSize;
        Inkling2Config cfg = new() { HeadDim = 4, KvHeads = 2, HiddenSize = 16, ConvSize = 3, Window = 37 };
        using Inkling2Sequence.Visit visit = new(cfg, sliding: true, capacity: 3 * chunk, chunkSize: chunk);
        int stride = 2 * cfg.KvWidth;
        for (int start = 0; start < 3 * chunk; start += chunk)
        {
            for (int j = start; j < start + chunk; j++)
                visit.Append(j).Fill(j);
            int first = Math.Max(0, start + 1 - cfg.Window - Inkling2Sequence.DraftLimit);
            float[] history = new float[(start + chunk - first) * stride];
            visit.CopyHistory(first, start + chunk - first, history, default);
            for (int i = 0; i < history.Length; i++) Assert.Equal((float)(first + i / stride), history[i]);
            Assert.Throws<OperationCanceledException>(() =>
                visit.CopyHistory(first, start + chunk - first, history, new CancellationToken(canceled: true)));
            for (int pos = first; pos < start + chunk;)
            {
                ReadOnlySpan<float> page = visit.ReadPage(pos, out int available);
                Assert.True(available > 0);
                Assert.Equal(available * stride, page.Length);
                int count = Math.Min(available, start + chunk - pos);
                for (int i = 0; i < count; i++)
                {
                    Assert.Equal((float)(pos + i), page[i * stride]);
                    Assert.Equal((float)(pos + i), page[(i + 1) * stride - 1]);
                }
                pos += count;
            }
        }
    }

    [RealWeightsFact("HARTSY_INKLING2_WEIGHTS")]
    [Trait("Category", "Integration")]
    public void PublishedCheckpointPrefillAndDecodeAreFinite()
    {
        using CpuBackend backend = new();
        using Inkling2LanguageModel model = Inkling2LanguageModel.Load(Environment.GetEnvironmentVariable("HARTSY_INKLING2_WEIGHTS")!, backend);
        int[] ids = model.Template.Encode(model.Tokenizer, [HartsyInference.LLM.ChatTemplates.ChatMessage.User("Say hello.")], true, false);
        using ISequenceState state = model.Transformer.CreateSequenceState(new SequenceStateOptions(ids.Length + 1));
        using Tensor hidden = model.Transformer.Prefill(new PrefillChunk(ids, 0, LastRowOnly: true), state);
        using Tensor logits = model.Transformer.ProjectLogits(hidden, 1);
        float[] scores = logits.AsReadOnlySpan<float>().ToArray();
        Assert.Equal(200058, scores.Length);
        Assert.True(scores.All(float.IsFinite));
        Assert.True(scores.Max() > scores.Min());
        using Tensor next = model.Transformer.DecodeBatch([Array.IndexOf(scores, scores.Max())], [state]);
        using Tensor cached = model.Transformer.ProjectLogits(next, 1);
        Assert.True(cached.AsReadOnlySpan<float>().ToArray().All(float.IsFinite));
        Assert.Equal(ids.Length + 1, state.Length);
    }

    [Theory]
    [InlineData(12)]
    [InlineData(5)]
    [InlineData(1)]
    public void ThreePassDecoderMatchesTransformers(int chunk)
    {
        using CpuBackend backend = new();
        using Inkling2LanguageModel model = Inkling2LanguageModel.Load(Fixture("tiny.gguf"), backend);
        Assert.Equal(29, model.Transformer.Info.VocabSize);
        Assert.Equal(32, model.Config.PaddedVocabSize);
        using ISequenceState state = model.Transformer.CreateSequenceState(new SequenceStateOptions(Tokens.Length));
        ReadOnlySpan<float> expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Fixture("logits.f32")));
        float largest = 0;
        int worst = 0;
        for (int start = 0; start < Tokens.Length; start += chunk)
        {
            int count = Math.Min(chunk, Tokens.Length - start);
            using Tensor hidden = model.Transformer.Prefill(new PrefillChunk(Tokens.AsMemory(start, count), start), state);
            using Tensor logits = model.Transformer.ProjectLogits(hidden, count);
            Assert.Equal(new TensorShape(1, count, 29), logits.Shape);
            Assert.Equal(start + count, state.Length);
            ReadOnlySpan<float> actual = logits.AsReadOnlySpan<float>();
            for (int j = 0; j < actual.Length; j++)
            {
                int index = start * 29 + j;
                float error = MathF.Abs(expected[index] - actual[j]);
                Assert.True(float.IsFinite(error));
                if (error > largest) (largest, worst) = (error, index);
            }
        }
        Assert.True(largest < 0.00005f, $"Largest logit error {largest:G8} at token {worst / 29}, column {worst % 29}.");
    }

    [Fact]
    public void SplicedEmbeddingsAndCachedSuffixMatchChunkedPrefill()
    {
        using CpuBackend backend = new();
        using Inkling2LanguageModel model = Inkling2LanguageModel.Load(Fixture("tiny.gguf"), backend);
        Inkling2Transformer decoder = model.Transformer;
        int[] tokens = [.. Enumerable.Range(0, 8).SelectMany(_ => Tokens)];
        using ISequenceState state = decoder.CreateSequenceState(new SequenceStateOptions(tokens.Length));
        using Tensor direct = decoder.Prefill(new PrefillChunk(tokens, 0, LastRowOnly: true), state);
        state.Reset();
        using (CpuParallel.EnterInline())
        using (Tensor inline = decoder.Prefill(new PrefillChunk(tokens, 0, LastRowOnly: true), state))
            Assert.True(direct.AsReadOnlySpan<byte>().SequenceEqual(inline.AsReadOnlySpan<byte>()));
        state.Reset();
        using Tensor embeds = new(new TensorShape(1, 75, model.Config.HiddenSize), DType.F32);
        decoder.EmbedLookup(embeds, tokens.AsSpan(0, 75));
        using Tensor prefix = decoder.Prefill(new PrefillChunk(tokens.AsMemory(0, 75), 0, Embeds: embeds), state);
        using Tensor tail = decoder.Prefill(new PrefillChunk(tokens.AsMemory(75), 75, LastRowOnly: true), state);
        for (int i = 0; i < model.Config.HiddenSize; i++)
            Assert.InRange(MathF.Abs(direct.AsReadOnlySpan<float>()[i] - tail.AsReadOnlySpan<float>()[i]), 0, 0.00005f);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(8)]
    public void RejectedDraftRestoresKvsAndEveryConvolution(int rejected)
    {
        using CpuBackend backend = new();
        using Inkling2LanguageModel model = Inkling2LanguageModel.Load(Fixture("tiny.gguf"), backend);
        Inkling2Transformer decoder = model.Transformer;
        using ISequenceState state = decoder.CreateSequenceState(new SequenceStateOptions(128));
        int[] prefix = [.. Enumerable.Range(0, 8).SelectMany(_ => Tokens)];
        using Tensor head = decoder.Prefill(new PrefillChunk(prefix, 0), state);
        using Tensor verify = decoder.Prefill(new PrefillChunk(Tokens.AsMemory(0, 9), prefix.Length), state);
        state.Truncate(prefix.Length + 9 - rejected);
        using Tensor next = decoder.Prefill(new PrefillChunk(new[] { 17 }, state.Length), state);
        state.Reset();
        int[] accepted = [.. prefix, .. Tokens.Take(9 - rejected), 17];
        using Tensor expected = decoder.Prefill(new PrefillChunk(accepted, 0, LastRowOnly: true), state);
        for (int i = 0; i < model.Config.HiddenSize; i++)
            Assert.InRange(MathF.Abs(expected.AsReadOnlySpan<float>()[i] - next.AsReadOnlySpan<float>()[i]), 0, 0.00005f);
    }

    [Fact]
    public void FailedContinuationPreservesCommittedPrefixAcrossLocalWrap()
    {
        using CpuBackend backend = new();
        using Inkling2LanguageModel model = Inkling2LanguageModel.Load(Fixture("tiny.gguf"), backend);
        Inkling2Transformer decoder = model.Transformer;
        using ISequenceState state = decoder.CreateSequenceState(new SequenceStateOptions(160));
        TestDraft draft = new();
        ((Inkling2Sequence)state).Draft = draft;
        using Tensor head = decoder.Prefill(new PrefillChunk(Tokens, 0), state);
        // Both full chunks reach the draft before the final token fails validation.
        int[] invalid = [.. new int[128], -1];
        Assert.Throws<ArgumentOutOfRangeException>(() => decoder.Prefill(new PrefillChunk(invalid, Tokens.Length), state));
        Assert.Equal(Tokens.Length, state.Length);
        Assert.Equal(state.Length, draft.Length);
        using Tensor actual = decoder.Prefill(new PrefillChunk(new[] { 17 }, Tokens.Length), state);
        state.Reset();
        using Tensor expected = decoder.Prefill(new PrefillChunk(Tokens.Append(17).ToArray(), 0, LastRowOnly: true), state);
        for (int i = 0; i < model.Config.HiddenSize; i++)
            Assert.InRange(MathF.Abs(expected.AsReadOnlySpan<float>()[i] - actual.AsReadOnlySpan<float>()[i]), 0, 0.00005f);
        // A successful multi-chunk continuation must keep the newly appended rows.
        using Tensor accepted = decoder.Prefill(new PrefillChunk(invalid.AsMemory(0, 128), state.Length), state);
        Assert.Equal(Tokens.Length + 1 + 128, draft.Length);
    }

    [Fact]
    public void GreedyDraftReceivesVisitFeaturesAndRejectionDoesNotChangeOutput()
    {
        using CpuBackend backend = new();
        using Inkling2LanguageModel model = Inkling2LanguageModel.Load(Fixture("tiny.gguf"), backend);
        TextGenerationPipeline pipeline = new(model.Transformer, model.Tokenizer, model.Template);
        GenerationRequest request = new()
        {
            RawTokenIds = Tokens, Sampling = SamplingOptions.GreedyPreset, MaxTokens = 15, SpeculativeDecode = false,
        };
        GenerationResult expected = pipeline.Generate(request);
        TestDraft draft = new();
        model.Transformer.DraftFactory = _ => draft;
        GenerationResult verified = pipeline.Generate(request with { SpeculativeDecode = true });
        Assert.Equal(expected.TokenIds.ToArray(), verified.TokenIds.ToArray());
        Assert.True(draft.Rewinds > 0);
        Assert.True(draft.Disposed);
    }

    private sealed class TestDraft : IInkling2Draft
    {
        public int Length { get; private set; }
        public bool Disposed { get; private set; }
        public int Rewinds { get; private set; }
        public int BlockSize => 8;
        public int[] TargetLayers { get; } = [1, 5, 13, 16];

        public void SavePrefix(Inkling2Sequence.PrefixBackup backup, int count)
        {
            int length = Length;
            backup.OnRollback(() => Length = length);
        }

        public void Append(ReadOnlySpan<Tensor> taps, int startPosition)
        {
            Assert.Equal(4, taps.Length);
            Assert.Equal(Length, startPosition);
            foreach (Tensor tap in taps)
            {
                Assert.Equal(16, tap.Shape[1]);
                Assert.Contains(tap.AsReadOnlySpan<float>().ToArray(), x => x != 0);
            }
            Length += (int)taps[0].Shape[0];
        }

        public int[] Propose(int anchorToken, int maxDraft) => Enumerable.Repeat(25, maxDraft).ToArray();

        public void Truncate(int position)
        {
            if (position != 0) Assert.InRange(position, Math.Max(0, Length - 8), Length);
            Rewinds++;
            Length = position;
        }

        public void Dispose() => Disposed = true;
    }

    [Fact]
    public void LoopCountIsOnlyOverridableOnVariableRelease()
    {
        using CpuBackend backend = new();
        using Inkling2LanguageModel model = Inkling2LanguageModel.Load(Fixture("tiny.gguf"), backend);
        Inkling2Config fixedModel = model.Config with { VariableLoops = false };
        Assert.Throws<ArgumentException>(() => fixedModel.ResolveLoops(2));
        Assert.Equal(3, fixedModel.ResolveLoops(0));
        Assert.Equal(3, fixedModel.ResolveLoops(3));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Config.ResolveLoops(-1));
        using ISequenceState state = model.Transformer.CreateSequenceState(new SequenceStateOptions(12, Loops: 1));
        Assert.Throws<OperationCanceledException>(() => model.Transformer.Prefill(new PrefillChunk(Tokens, 0), state, new CancellationToken(true)));
        Assert.Equal(0, state.Length);
        using Tensor hidden = model.Transformer.Prefill(new PrefillChunk(Tokens, 0), state);
        Assert.Equal(12, state.Length);
    }
}
