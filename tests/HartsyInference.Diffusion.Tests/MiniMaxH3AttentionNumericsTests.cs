using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Tests.Duo;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;
using static HartsyInference.Diffusion.Tests.Duo.MiniMaxH3DuoForwardTests;

namespace HartsyInference.Diffusion.Tests;

/// <summary>H3's attention numerics contract: F32 storage, F16 refused. Its residual stream reaches ~2.7e6 on real weights
/// and |V| has no F16 bound, so every self-attention call of the DiT, dense and chunked, carries an F16 refusal that keeps a
/// backend knob (<c>numerics.sdpaF16</c>, <c>numerics.int8AttnV2F16Pv</c>) from narrowing it. At default knobs no F16 row
/// admits an F32 H3 call, so the refusal leaves the default call, its row and its output unchanged.</summary>
/// <remarks>In the knob-store collection: the chunked route sets <c>vram.h3ChunkRows</c>, and the evidence session is
/// process-wide.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3AttentionNumericsTests
{
    /// <summary>The CUDA head-major rows that store or multiply in F16: none may run an H3 call.</summary>
    internal static readonly string[] CudaF16Rows =
        ["sage.int8.f16", "flash.f16", "cudnn.f16", "cudnn.f32.sat", "materialized.f16", "int8.v2.f16pv"];

    [Theory]
    [InlineData(MiniMaxH3TinyRoute.Dense)]
    [InlineData(MiniMaxH3TinyRoute.Chunked)]
    public void EveryAttentionCallOfTheForwardRefusesF16(MiniMaxH3TinyRoute route)
    {
        using MiniMaxH3TinyForward forward = new(route);
        AttentionEvidenceEvent[] executed = ExecutedRows(forward, forward.Primary);

        Assert.Equal(ExpectedCalls(route), executed.Length);
        foreach (AttentionEvidenceEvent e in executed)
        {
            Assert.True((e.Numerics.Refused & AttentionFormats.F16) != 0,
                $"an H3 attention call on row {e.Implementation} does not refuse F16 (refused: {e.Numerics.Refused}).");
        }
    }

    [Theory]
    [InlineData(false, 3)]
    [InlineData(true, 3)]
    [InlineData(true, 100)]
    public void OnlyTiledRecordingBlocksReceiveTheSessionBf16Grant(bool enabled, int chunkRows)
    {
        using IBackend cpu = new HartsyInference.Core.Backends.Cpu.CpuBackend();
        using MiniMaxH3Transformer model = MiniMaxH3DuoForwardTests.Transformer();
        using IDisposable scope = KnobProfile.Create("jit-attention").With(EngineKnobs.JitWorldBf16, enabled).Push();
        using MiniMaxH3Transformer.JitSession session = new(model, cpu);
        using IDisposable changed = KnobProfile.Create("next-recording").With(EngineKnobs.JitWorldBf16, !enabled).Push();
        JitWorldBlock block = new([2, 3], [0, 1, 1, 1, 1], [false, true, false, true, false], 1, true, 2, 2);
        using Tensor text = MakeTensor(new TensorShape(5, TextDim), Values(31, 5 * TextDim));
        using Tensor video = MakeTensor(new TensorShape(11, VideoIn), Values(32, 11 * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(2, AudioIn), Values(33, 2 * AudioIn));
        // A recorded scene starts dense, then carries its projections into the larger tiled continuation.
        using Tensor dense = model.ForwardJitWorld(cpu, block, text, video, audio, JitWorldSampler.Time(0),
            chunkRowsOverride: 100, session: session, step: 0);
        using AttentionEvidenceSession evidence = AttentionEvidence.Begin();
        using Tensor result = model.ForwardJitWorld(cpu, block, text, video, audio, JitWorldSampler.Time(0),
            chunkRowsOverride: chunkRows, session: session, step: 0);
        cpu.Sync();
        AttentionEvidenceEvent[] rows = [.. evidence.Snapshot().Where(e => e.Kind == AttentionEvidenceKind.Execution)];
        float[] expectedRows = dense.AsReadOnlySpan<float>().ToArray();
        for (int i = 0; i < expectedRows.Length; i++)
            Assert.InRange(Math.Abs(expectedRows[i] - result.AsReadOnlySpan<float>()[i]), 0f, 1e-5f);
        int tiles = (block.Layout.Length + chunkRows - 1) / chunkRows;
        Assert.True(rows.Length >= tiles);
        Assert.False(model.SelfAttention.Config.AllowBf16);
        for (int i = 0; i < rows.Length; i++)
        {
            AttentionNumerics expected = enabled && tiles > 1 && i >= rows.Length - tiles
                ? AttentionNumerics.Bf16Storage : AttentionNumerics.Exact;
            Assert.Equal(expected with { Refused = AttentionFormats.F16 }, rows[i].Numerics);
        }
    }

    [Fact]
    public void RefusalLeavesTheDefaultCallUnchangedOnCpu()
    {
        using IBackend cpu = new HartsyInference.Core.Backends.Cpu.CpuBackend();
        AssertRefusalLeavesTheCallUnchanged(cpu, MiniMaxH3DuoForwardTests.HeadDim, MiniMaxH3Tiny.Seq, null);
    }

    /// <summary>Attention calls one tiny forward on <paramref name="route"/> makes: the token refiner's one dense call, then one
    /// per block, or one per query chunk of each block when chunked.</summary>
    internal static int ExpectedCalls(MiniMaxH3TinyRoute route) => MiniMaxH3ChunkedAttentionParityTests.RefinerBlocks
        + MiniMaxH3ChunkedAttentionParityTests.Blocks
        * (route == MiniMaxH3TinyRoute.Chunked ? MiniMaxH3ChunkedAttentionParityTests.ChunksPerBlock : 1);

    /// <summary>The attention rows one forward of <paramref name="forward"/> on <paramref name="backend"/> executed, in order.</summary>
    internal static AttentionEvidenceEvent[] ExecutedRows(MiniMaxH3TinyForward forward, IBackend backend) =>
        ExecutedRows(forward, backend, out Tensor video, out Tensor audio, keepOutputs: false);

    /// <summary>As <see cref="ExecutedRows(MiniMaxH3TinyForward, IBackend)"/>, returning the forward's outputs as floats.</summary>
    internal static AttentionEvidenceEvent[] ExecutedRows(MiniMaxH3TinyForward forward, IBackend backend, out float[] output)
    {
        AttentionEvidenceEvent[] rows = ExecutedRows(forward, backend, out Tensor video, out Tensor audio, keepOutputs: true);
        using (video)
        using (audio)
        {
            output = [.. video.AsReadOnlySpan<float>(), .. audio.AsReadOnlySpan<float>()];
        }
        return rows;
    }

    private static AttentionEvidenceEvent[] ExecutedRows(MiniMaxH3TinyForward forward, IBackend backend, out Tensor video, out Tensor audio,
        bool keepOutputs)
    {
        AttentionEvidenceEvent[] events;
        using (AttentionEvidenceSession session = AttentionEvidence.Begin())
        {
            (video, audio) = forward.Run(backend, shard: null);
            backend.Sync();
            events = session.Snapshot();
        }
        if (!keepOutputs)
        {
            video.Dispose();
            audio.Dispose();
        }
        return [.. events.Where(e => e.Kind == AttentionEvidenceKind.Execution)];
    }

    /// <summary>One chunk-shaped and one dense-shaped call, unbiased and biased, through the H3 transformer's attention layer and
    /// through a layer with its config less the refusal (the pre-contract config) on <paramref name="backend"/>: the same row runs
    /// and the outputs are equal to the bit. <paramref name="headDim"/> picks the transformer's head dim; with
    /// <paramref name="profile"/> both run under it.</summary>
    internal static void AssertRefusalLeavesTheCallUnchanged(IBackend backend, int headDim, int keys, KnobProfile? profile,
        bool biasedToo = true)
    {
        using MiniMaxH3Transformer transformer = Transformer(headDim);
        AttentionLayer contract = transformer.SelfAttention;
        Assert.Equal(AttentionFormats.F16, contract.Config.RefusedFormats);
        AttentionLayer before = new(contract.Config with { RefusedFormats = AttentionFormats.None });
        foreach (int queryRows in new[] { keys / 4 + 1, keys })
        {
            foreach (bool biased in biasedToo ? new[] { false, true } : new[] { false })
            {
                (string beforeRow, byte[] beforeOut) = RunLayer(backend, before, queryRows, keys, headDim, biased, profile);
                (string contractRow, byte[] contractOut) = RunLayer(backend, contract, queryRows, keys, headDim, biased, profile);
                Assert.Equal(beforeRow, contractRow);
                Assert.Equal(beforeOut, contractOut);
            }
        }
    }

    /// <summary>One head-major call through <paramref name="layer"/> on seeded operands, into a caller output with the operands
    /// borrowed, as the transformer issues it; returns the executed row and the output's bytes.</summary>
    internal static (string Row, byte[] Output) RunLayer(IBackend backend, AttentionLayer layer, int queryRows, int keys, int headDim,
        bool biased, KnobProfile? profile)
    {
        int heads = layer.Config.Heads;
        using Tensor q = Filled(new TensorShape(1, heads, queryRows, headDim), 21);
        using Tensor k = Filled(new TensorShape(1, heads, keys, headDim), 22);
        using Tensor v = Filled(new TensorShape(1, heads, keys, headDim), 23);
        using Tensor? bias = biased ? Mask(queryRows, keys) : null;
        using Tensor output = new(new TensorShape(1, heads, queryRows, headDim), DType.F32);
        AttentionEvidenceEvent[] events;
        using (profile?.Push())
        using (AttentionEvidenceSession session = AttentionEvidence.Begin())
        {
            layer.AttendHeadMajorOperands(backend, q, k, v, new AttentionCallContext { Bias = bias }, OperandOwnership.None, output: output);
            backend.Sync();
            events = session.Snapshot();
        }
        AttentionEvidenceEvent executed = Assert.Single(events, e => e.Kind == AttentionEvidenceKind.Execution);
        return (executed.Implementation!, output.AsReadOnlySpan<byte>().ToArray());
    }

    /// <summary>An H3 transformer of the tiny geometry with head dim <paramref name="headDim"/>; only its attention layer is used,
    /// so it loads no weights.</summary>
    internal static MiniMaxH3Transformer Transformer(int headDim) => new(new MiniMaxH3Config
    {
        HiddenSize = MiniMaxH3DuoForwardTests.Hidden,
        NumLayers = 1,
        TokenRefinerNumLayers = 1,
        NumAttentionHeads = MiniMaxH3DuoForwardTests.Heads,
        AttentionHeadDim = headDim,
        FfnHiddenSize = MiniMaxH3DuoForwardTests.Ffn,
        LatentsDim = 24,
        HasAudio = true,
        TextDim = MiniMaxH3DuoForwardTests.TextDim,
        OutputHeadCount = 4,
        TimeEmbedHiddenSize = MiniMaxH3DuoForwardTests.TimeEmbedHidden,
        TimeEmbedDim = MiniMaxH3DuoForwardTests.TimeEmbedDim,
    });

    private static Tensor Filled(TensorShape shape, int seed) =>
        MiniMaxH3DuoForwardTests.MakeTensor(shape, MiniMaxH3DuoForwardTests.Values(seed, (int)shape.ElementCount));

    private static Tensor Mask(int rows, int keys)
    {
        float[] values = new float[rows * keys];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < keys; c++)
            {
                values[r * keys + c] = (r + c) % 3 == 0 ? -1e9f : 0.01f * ((r * 7 + c) % 5);
            }
        }
        return MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(rows, keys), values);
    }
}

/// <summary>Setting <c>numerics.sdpaF16</c> for an H3 run warns, as Lens does, that its attention ignores it.</summary>
[Collection(DiffusionLogSinkCollection.Name)]
public sealed class MiniMaxH3AttentionNumericsWarningTests
{
    [Fact]
    public void SdpaF16KnobWarnsOncePerTransformer()
    {
        List<string> warnings = [];
        LogLevel minLevel = Logs.MinLevel;
        Logs.MinLevel = LogLevel.Info;
        Logs.SetLogger((level, message) =>
        {
            if (level == LogLevel.Warning && message.Contains("numerics.sdpaF16", StringComparison.Ordinal)) warnings.Add(message);
        });
        try
        {
            using MiniMaxH3TinyForward forward = new(MiniMaxH3TinyRoute.Dense);
            RunOnce(forward);
            Assert.Empty(warnings);
            using (KnobProfile.Create("h3-sdpa-f16").With(EngineKnobs.SdpaF16, true).Push())
            {
                RunOnce(forward);
                RunOnce(forward);
            }
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
            Logs.MinLevel = minLevel;
        }
        string warning = Assert.Single(warnings);
        Assert.Contains("MiniMax-H3", warning, StringComparison.Ordinal);
    }

    private static void RunOnce(MiniMaxH3TinyForward forward)
    {
        (Tensor video, Tensor audio) = forward.Run();
        video.Dispose();
        audio.Dispose();
    }
}

/// <summary>The CUDA dispatch under the knobs that narrow attention: with <c>numerics.sdpaF16</c>, and with INT8 v2 in its F16-PV form,
/// no H3 attention call runs an F16 row; the rows and outputs equal the default-knob run's. Each test first shows its knob is live on
/// the device (the same call less the refusal does take the F16 row), else it fails as inconclusive rather than pass.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3AttentionNumericsCudaTests
{
    /// <summary>The largest |knob-on − default| allowed; the same row runs both times, so 0 is expected.</summary>
    private const float OutputBound = 1e-6f;

    /// <summary>INT8 v2 engages from this many query rows and keys in the INT8 test (default 1024), so a tiny call reaches it.</summary>
    private const int Int8MinTokens = 64;

    private readonly ITestOutputHelper _output;

    public MiniMaxH3AttentionNumericsCudaTests(ITestOutputHelper output) => _output = output;

    [CudaDeviceFact]
    public void SdpaF16KnobRunsNoF16RowInTheDenseH3Forward() => SdpaF16KnobRunsNoF16Row(MiniMaxH3TinyRoute.Dense);

    [CudaDeviceFact]
    public void SdpaF16KnobRunsNoF16RowInTheChunkedH3Forward() => SdpaF16KnobRunsNoF16Row(MiniMaxH3TinyRoute.Chunked);

    private void SdpaF16KnobRunsNoF16Row(MiniMaxH3TinyRoute route)
    {
        using MiniMaxH3TinyForward forward = new(route);
        AttentionEvidenceEvent[] baseline;
        float[] baselineOut;
        using (IBackend cuda = GpuDevices.OpenCuda())
        {
            baseline = MiniMaxH3AttentionNumericsTests.ExecutedRows(forward, cuda, out baselineOut);
        }

        KnobProfile f16 = KnobProfile.Create("h3-sdpa-f16").With(EngineKnobs.SdpaF16, true);
        AttentionEvidenceEvent[] knobOn;
        float[] knobOnOut;
        string control;
        // The backend reads numerics.sdpaF16 when it is built, so it is opened under the profile.
        using (f16.Push())
        using (IBackend cuda = GpuDevices.OpenCuda())
        {
            knobOn = MiniMaxH3AttentionNumericsTests.ExecutedRows(forward, cuda, out knobOnOut);
            using MiniMaxH3Transformer transformer = MiniMaxH3AttentionNumericsTests.Transformer(MiniMaxH3DuoForwardTests.HeadDim);
            AttentionLayer unrefused = new(transformer.SelfAttention.Config with { RefusedFormats = AttentionFormats.None });
            control = MiniMaxH3AttentionNumericsTests.RunLayer(cuda, unrefused, MiniMaxH3TinyForward.ChunkRows, MiniMaxH3Tiny.Seq,
                MiniMaxH3DuoForwardTests.HeadDim, biased: false, profile: null).Row;
        }
        _output.WriteLine($"control (no refusal, numerics.sdpaF16): {control}");
        Assert.True(control is "cudnn.f32.sat" or "materialized.f16",
            $"inconclusive: with numerics.sdpaF16 an unrefused call ran {control}, not an F16 row, so the knob is not live here.");

        AssertSameRowsNoF16(route, baseline, knobOn);
        AssertWithinBound(baselineOut, knobOnOut);
    }

    [CudaDeviceFact]
    public void Int8V2F16PvRunsNoF16PvRowThroughTheH3Layer()
    {
        const int headDim = 128, keys = 2 * Int8MinTokens;
        KnobProfile int8 = KnobProfile.Create("h3-int8-f16pv").With(EngineKnobs.Int8AttnV2, true).With(EngineKnobs.Int8AttnV2F16Pv, true)
            .With(EngineKnobs.Int8AttnV2MinTokens, Int8MinTokens);
        using IBackend cuda = GpuDevices.OpenCuda();
        using MiniMaxH3Transformer transformer = MiniMaxH3AttentionNumericsTests.Transformer(headDim);
        AttentionLayer contract = transformer.SelfAttention;
        AttentionLayer unrefused = new(contract.Config with { RefusedFormats = AttentionFormats.None });

        // A chunk of the long sequence and the whole of it, as the chunked and dense routes issue them.
        foreach (int queryRows in new[] { Int8MinTokens, keys })
        {
            string control = MiniMaxH3AttentionNumericsTests.RunLayer(cuda, unrefused, queryRows, keys, headDim, false, int8).Row;
            _output.WriteLine($"query rows {queryRows}: control (no refusal) ran {control}");
            Assert.True(control == "int8.v2.f16pv",
                $"inconclusive: with INT8 v2 F16-PV an unrefused call ran {control}, so the F16-PV row is not live here.");

            (string defaultRow, byte[] defaultOut) = MiniMaxH3AttentionNumericsTests.RunLayer(cuda, contract, queryRows, keys, headDim, false, null);
            (string knobRow, byte[] knobOut) = MiniMaxH3AttentionNumericsTests.RunLayer(cuda, contract, queryRows, keys, headDim, false, int8);
            _output.WriteLine($"query rows {queryRows}: H3 layer ran {knobRow} under the knobs, {defaultRow} at defaults");
            Assert.DoesNotContain(knobRow, MiniMaxH3AttentionNumericsTests.CudaF16Rows);
            Assert.Equal(defaultRow, knobRow);
            AssertWithinBound(Floats(defaultOut), Floats(knobOut));
        }
    }

    [CudaDeviceFact]
    public void RefusalLeavesTheDefaultCallUnchangedOnCuda()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        MiniMaxH3AttentionNumericsTests.AssertRefusalLeavesTheCallUnchanged(cuda, MiniMaxH3DuoForwardTests.HeadDim, MiniMaxH3Tiny.Seq, null);
        MiniMaxH3AttentionNumericsTests.AssertRefusalLeavesTheCallUnchanged(cuda, 128, 2 * Int8MinTokens, null);
    }

    private void AssertSameRowsNoF16(MiniMaxH3TinyRoute route, AttentionEvidenceEvent[] baseline, AttentionEvidenceEvent[] knobOn)
    {
        int expected = MiniMaxH3AttentionNumericsTests.ExpectedCalls(route);
        Assert.Equal(expected, baseline.Length);
        Assert.Equal(expected, knobOn.Length);
        for (int i = 0; i < expected; i++)
        {
            _output.WriteLine($"call {i}: default {baseline[i].Implementation}, numerics.sdpaF16 {knobOn[i].Implementation}");
            Assert.DoesNotContain(knobOn[i].Implementation, MiniMaxH3AttentionNumericsTests.CudaF16Rows);
            Assert.True((knobOn[i].Numerics.Refused & AttentionFormats.F16) != 0, $"call {i} does not refuse F16.");
            Assert.Equal(baseline[i].Implementation, knobOn[i].Implementation);
        }
    }

    private void AssertWithinBound(float[] baseline, float[] knobOn)
    {
        Assert.Equal(baseline.Length, knobOn.Length);
        float maxDiff = 0f;
        for (int i = 0; i < baseline.Length; i++)
        {
            Assert.True(float.IsFinite(knobOn[i]), $"output {i} is {knobOn[i]}.");
            maxDiff = MathF.Max(maxDiff, MathF.Abs(baseline[i] - knobOn[i]));
        }
        _output.WriteLine($"max |knob-on - default| {maxDiff:E3} (bound {OutputBound:E0})");
        Assert.True(maxDiff <= OutputBound, $"the knob moved the output by {maxDiff}, past {OutputBound}.");
    }

    private static float[] Floats(byte[] bytes) => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(bytes).ToArray();
}
