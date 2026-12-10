using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Tensor exception safety of <see cref="DtypeCastHelper.EnsureDtype"/> on the CPU: a fault at the cast output's creation or at its
/// host buffer (which the cast op allocates on its first write) leaves the output released and the source untouched, and the success path
/// returns the same bits as the helper's previous body, kept here verbatim as the oracle. <see cref="TensorFaultProbe"/> raises the faults.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class DtypeCastHelperExceptionSafetyTests
{
    public static TheoryData<DType, DType, bool> Casts
    {
        get
        {
            TheoryData<DType, DType, bool> data = [];
            foreach ((DType from, DType to) in new[] { (DType.F32, DType.F16), (DType.F32, DType.BF16), (DType.F16, DType.F32), (DType.BF16, DType.F32) })
            {
                data.Add(from, to, true);
                data.Add(from, to, false);
            }
            return data;
        }
    }

    [Theory]
    [MemberData(nameof(Casts))]
    public void SuccessPathMatchesThePreviousBodyAndLeavesOnlyTheOutput(DType from, DType to, bool disposeSource)
    {
        using CpuBackend backend = new();
        using Tensor reference = Source(from);
        using Tensor oracle = PreviousBody(backend, reference, to);
        Tensor? input = null;
        try
        {
            Tensor output;
            using (TensorFaultProbe probe = new())
            {
                // The source is tracked too: it must be disposed once when the helper takes it, and not at all otherwise.
                input = Source(from);
                int before = probe.Events;
                output = DtypeCastHelper.EnsureDtype(backend, input, to, disposeSource);
                Assert.Equal(2, probe.Events - before);
                List<string> leaks = disposeSource ? probe.Leaks(output) : probe.Leaks(output, input);
                Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
            }
            using (output)
            {
                Assert.Equal(to, output.DType);
                Assert.Equal(oracle.AsSpan<byte>().ToArray(), output.AsSpan<byte>().ToArray());
            }
        }
        finally
        {
            input?.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(Casts))]
    public void EveryAllocationFaultReleasesTheOutputAndLeavesTheSourceWithTheCaller(DType from, DType to, bool disposeSource)
    {
        using CpuBackend backend = new();
        // The helper's events are the output's creation (1) and its host buffer (2), which the cast op allocates on its first write.
        for (int n = 1; n <= 2; n++)
        {
            bool armed = false;
            int seen = 0;
            Tensor? input = null;
            try
            {
                using TensorFaultProbe probe = new() { FailWhen = (_, _) => armed && ++seen == n };
                input = Source(from);
                byte[] before = input.AsSpan<byte>().ToArray();
                armed = true;
                Assert.Throws<InjectedTensorFault>(() => DtypeCastHelper.EnsureDtype(backend, input, to, disposeSource));
                armed = false;
                Assert.Equal(n == 1, probe.FaultSite!.StartsWith("creation", StringComparison.Ordinal));
                // The source is the caller's after a fault: zero disposals. Everything else, the cast output included, exactly one.
                List<string> leaks = probe.Leaks(input);
                Assert.True(leaks.Count == 0, $"fault at event {n}: " + string.Join(Environment.NewLine, leaks));
                Assert.Equal(before, input.AsSpan<byte>().ToArray());
            }
            finally
            {
                input?.Dispose();
            }
        }
    }

    [Fact]
    public void AMatchingDtypeReturnsTheInputWithoutAllocating()
    {
        using CpuBackend backend = new();
        using Tensor input = Source(DType.F32);
        using TensorFaultProbe probe = new() { FailAtEvent = 1 };
        Assert.Same(input, DtypeCastHelper.EnsureDtype(backend, input, DType.F32));
        Assert.Equal(0, probe.Events);
    }

    /// <summary>A caller: the H3 audio VAE decoder casts a 16-bit latent to F32 with <c>disposeSourceOnCast: false</c>. Its waveform from a
    /// BF16 latent equals the one from that latent cast by the previous helper body, and a fault at the cast output's host buffer leaves no
    /// tensor behind and the caller's latent intact.</summary>
    [Fact]
    public void AudioVaeDecodeOfA16BitLatentKeepsItsBitsAndReleasesTheCastOnAFault()
    {
        using CpuBackend backend = new();
        List<Tensor> widened = [];
        using SafeTensorsLoader io = new();
        io.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Duo", "duo_l3b_codec_stream.safetensors"));
        using MiniMaxH3AudioVaeDecoder decoder = DuoCodecFixture.AudioDecoder(io, widened);
        try
        {
            TensorShape shape = new(1, decoder.LatentChannels, 2, 1);
            using Tensor latentF32 = DuoCodecFixture.Seeded(shape, seed: 31);
            using Tensor latent = latentF32.CastTo(DType.BF16);
            using Tensor oracleInput = PreviousBody(backend, latent, DType.F32);
            using Tensor expected = decoder.Decode(backend, oracleInput);

            Tensor waveform;
            using (TensorFaultProbe probe = new())
            {
                waveform = decoder.Decode(backend, latent);
                List<string> leaks = probe.Leaks(waveform);
                Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
            }
            using (waveform)
            {
                Assert.Equal(expected.AsSpan<byte>().ToArray(), waveform.AsSpan<byte>().ToArray());
            }

            // The decoder's first F32 host buffer of the latent's shape is the cast output's.
            using (TensorFaultProbe probe = new() { FailWhen = (creation, tensor) => !creation && tensor.DType == DType.F32 && tensor.Shape.Equals(shape) })
            {
                Assert.Throws<InjectedTensorFault>(() => decoder.Decode(backend, latent));
                // Pin that the failed buffer is the cast output: the first tensor Decode creates, faulted at its second event (its
                // host buffer, right after its creation), so a change to Decode cannot move the fault onto another allocation unseen.
                Assert.Same(probe.Created[0].Tensor, probe.FaultTensor);
                Assert.Equal(2, probe.Events);
                List<string> leaks = probe.Leaks();
                Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
            }
            // The latent is still the caller's and unchanged: decoding it again gives the same waveform.
            using Tensor again = decoder.Decode(backend, latent);
            Assert.Equal(expected.AsSpan<byte>().ToArray(), again.AsSpan<byte>().ToArray());
        }
        finally
        {
            widened.ForEach(t => t.Dispose());
        }
    }

    /// <summary>The body of <see cref="DtypeCastHelper.EnsureDtype"/> before this fix, for the three supported targets, without the source dispose.</summary>
    private static Tensor PreviousBody(IBackend backend, Tensor input, DType target)
    {
        Tensor output = new Tensor(input.Shape, target);
        if (target == DType.F16) backend.CastToF16(output, input);
        else if (target == DType.F32) backend.CastToF32(output, input);
        else if (target == DType.BF16) backend.CastToBf16(output, input);
        return output;
    }

    /// <summary>A [3, 37] tensor of <paramref name="dtype"/> with values that round differently in F16 and BF16, plus signed zeros and infinities.</summary>
    private static Tensor Source(DType dtype)
    {
        TensorShape shape = new(3, 37);
        using Tensor f32 = DuoCodecFixture.Seeded(shape, seed: 7, scale: 70000f);
        Span<float> values = f32.AsSpan<float>();
        values[0] = -0f;
        values[1] = float.PositiveInfinity;
        values[2] = float.NegativeInfinity;
        values[3] = 1e-8f;
        return f32.CastTo(dtype);
    }
}
