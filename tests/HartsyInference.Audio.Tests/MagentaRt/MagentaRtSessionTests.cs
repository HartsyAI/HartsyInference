using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Sampling;
using HartsyInference.Audio.Tests.SpectroStream;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>The text-to-music session on the tiny depthformer and codec: determinism, streaming against one call and a whole
/// decode, when a mid-stream change takes effect, forced silence, and prefill against a hand-run teacher-forced stream.</summary>
public sealed class MagentaRtSessionTests : IDisposable
{
    // More frames than every tiny window (3, 2 and 4 past frames), so each ring wraps.
    private const int Frames = 12;

    private readonly MagentaTinySessionRun _run = new();
    private readonly CpuBackend _backend = new();

    public void Dispose() => _run.Dispose();

    [Fact]
    public void DepthRotary_ReusesPositionsUntilSessionDisposal()
    {
        using MagentaDepthformer model = _run.Tiny.Model(widen: false);
        MagentaDepthformerSession session = model.CreateSession();
        (Tensor Cos, Tensor Sin) first = session.DepthRotary(0);
        (Tensor Cos, Tensor Sin) repeated = session.DepthRotary(0);
        (Tensor Cos, Tensor Sin) next = session.DepthRotary(1);

        Assert.Same(first.Cos, repeated.Cos);
        Assert.Same(first.Sin, repeated.Sin);
        Assert.NotSame(first.Cos, next.Cos);
        model.BeginDepth(session);
        Assert.Same(first.Cos, session.DepthRotary(0).Cos);
        session.Dispose();
        Assert.Throws<ObjectDisposedException>(() => session.DepthRotary(0));
    }

    [Fact]
    public void ASeededRun_RepeatsAndStreamsAsOneCallAndAsAWholeDecode()
    {
        MagentaRtSessionOptions options = MagentaTinySessionRun.Options(seed: 7);
        MagentaTinySessionRun.Output single = _run.Run(_backend, options, Frames, chunk: 1);
        MagentaTinySessionRun.Output whole = _run.Run(_backend, options, Frames, chunk: Frames);
        MagentaTinySessionRun.Output uneven = _run.Run(_backend, options, Frames, chunk: 5);

        Assert.Equal(single.Codes, whole.Codes);
        Assert.Equal(single.Codes, uneven.Codes);
        Assert.True(single.Audio.AsSpan().SequenceEqual(whole.Audio), "One frame per call differs from one call.");
        Assert.True(single.Audio.AsSpan().SequenceEqual(uneven.Audio), "Calls of 5 frames differ from one frame per call.");
        float[] decoded = SpectroStreamFixtures.Decode(_backend, _run.Decoder, single.Codes, 4, Frames, raw: false);
        Assert.True(decoded.AsSpan().SequenceEqual(single.Audio), "The streamed audio differs from decoding every code at once.");
        Assert.Contains(single.Audio, s => s != 0f);
        Assert.All(single.Codes, c => Assert.InRange(c, 0, 10));
    }

    [Fact]
    public void AStyleChangeDuringFrameK_TakesEffectFromFrameKPlusOne()
    {
        const int K = 4;
        int[] styleB = [8, 0, 5];
        MagentaRtSessionOptions options = MagentaTinySessionRun.Options(seed: 3);
        MagentaTinySessionRun.Output steady = _run.Run(_backend, options, Frames, chunk: 1);
        MagentaTinySessionRun.Output changed = _run.Run(_backend, options, Frames, chunk: 1,
            during: (session, frame) =>
            {
                if (frame == K) session.SetStyle(styleB);
            });

        int[] before = steady.InputIds[0];
        int[] after = (int[])before.Clone();
        for (int level = 0; level < styleB.Length; level++) after[level] = styleB[level] + 7;
        for (int f = 0; f < Frames; f++)
            Assert.Equal(f <= K ? before : after, changed.InputIds[f]);
        int codes = (K + 1) * 4;
        Assert.Equal(steady.Codes[..codes], changed.Codes[..codes]);
    }

    [Fact]
    public void GuidanceAndRoleChangesBetweenCalls_ReachTheNextFrame()
    {
        MagentaRtSessionOptions options = MagentaTinySessionRun.Options(seed: 1);
        MagentaTinySessionRun.Output run = _run.Run(_backend, options, 6, chunk: 3, between: (session, done) =>
        {
            if (done == 3)
            {
                session.SetGuidance(new MagentaRtGuidance(4f, 2f, -1f));
                session.SetRole(2);
                session.SetSampling(0f, 1);
            }
        });

        int roleAt = run.InputIds[0].Length - 4;
        Assert.All(run.InputIds.Take(3), ids => Assert.Equal([6, 18, 12, 29], ids[roleAt..]));
        Assert.All(run.InputIds.Skip(3), ids => Assert.Equal([9, 31, 26, 6], ids[roleAt..]));
    }

    [Fact]
    public void ForcedSilence_FixesTheFirstFramesAcrossCalls()
    {
        MagentaRtSessionOptions options = MagentaTinySessionRun.Options(seed: 9) with { ForcedSilenceFrames = 3 };
        MagentaTinySessionRun.Output run = _run.Run(_backend, options, 6, chunk: 2);

        for (int f = 0; f < 3; f++)
            Assert.Equal(MagentaTinySessionRun.Silent, run.Codes[(f * 4)..((f + 1) * 4)]);
    }

    [Fact]
    public void Prefill_TeacherForcesAllButTheLastFrameWithTheStyleMasked()
    {
        int[] prefill = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        MagentaRtSessionOptions options = MagentaTinySessionRun.Options(seed: 0) with { Temperature = 0f };
        MagentaDepthformerConfig config = _run.Tiny.Config;
        int frames = prefill.Length / 4;
        float[] audio;
        int[] codes = new int[4];
        long prefilledSteps;
        using (MagentaDepthformer model = _run.Tiny.Model(widen: false))
        using (MagentaRtSession session = new(_backend, model, _run.Decoder, options))
        {
            int started = 0;
            session.FrameStarted = (_, _) => started++;
            session.Prefill(prefill);
            prefilledSteps = session.State.Frames;
            Assert.Equal(Absolute(config, prefill[^4..]), session.State.PreviousFrame);
            Assert.Equal(0, started);
            Assert.Equal(0, session.FramesGenerated);
            audio = new float[session.FrameSamples * session.Channels];
            session.Generate(1, audio, codes);
            Assert.Throws<InvalidOperationException>(() => session.Prefill(prefill));
        }

        int[] masked = new int[config.InputChannels];
        MagentaRtConditioning.Build(config, null, 0, null, MagentaRtGuidance.Default, masked);
        int[] styled = new int[config.InputChannels];
        MagentaRtConditioning.Build(config, options.Style, 3, null, MagentaRtGuidance.Default, styled);
        Assert.All(masked[..3], id => Assert.Equal(6, id));
        int[] expected;
        using (MagentaDepthformer model = _run.Tiny.Model(widen: false))
        using (MagentaDepthformerSession state = model.CreateSession())
        {
            for (int s = 0; s < frames - 1; s++)
            {
                int[] frame = prefill[(s * 4)..((s + 1) * 4)];
                state.PreviousFrame = Absolute(config, frame);
                model.Step(_backend, state, masked, (q, _) => frame[q]);
            }
            state.PreviousFrame = Absolute(config, prefill[^4..]);
            expected = model.Step(_backend, state, styled, (_, logits) => LogitSampling.ArgMax(logits.AsReadOnlySpan<float>()))
                .Select((id, q) => id - config.CodebookStart(q)).ToArray();
        }
        int[] decodedCodes = [.. prefill[..^4], .. expected];
        float[] decoded = SpectroStreamFixtures.Decode(_backend, _run.Decoder, decodedCodes, 4, 1, raw: false);

        Assert.Equal(frames - 1, prefilledSteps);
        Assert.Equal(expected, codes);
        Assert.True(decoded.AsSpan(decoded.Length - audio.Length).SequenceEqual(audio),
            "The first generated frame's audio is not the decoder continuing from the prefill frames.");
    }

    [Fact]
    public void ADecoderWithFewerLevelsThanTheModelsCodebooks_IsRefused()
    {
        using SpectroStreamDecoder narrow = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny, SpectroStreamFixtures.TinyWeights);
        using MagentaDepthformer model = _run.Tiny.Model(widen: false);
        Assert.Throws<ArgumentException>(() => new MagentaRtSession(_backend, model, narrow, MagentaTinySessionRun.Options(0)));
        Assert.Throws<ArgumentException>(() => new MagentaRtSession(_backend, model, _run.Decoder,
            MagentaTinySessionRun.Options(0) with { SilentCodes = [1, 2, 3, 11] }));
    }

    private static int[] Absolute(MagentaDepthformerConfig config, int[] codes) =>
        codes.Select((c, q) => config.CodebookStart(q) + c).ToArray();
}
