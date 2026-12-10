using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>Who releases what <see cref="DuoRecipe"/>'s codec load creates. The recipe's own <c>LoadCodecs</c> runs on the tiny seeded codecs
/// of the parity fixtures in place of the two VAE files (the loaders stand in for <see cref="MiniMaxH3Recipe.LoadVideoVae"/> and
/// <see cref="MiniMaxH3Recipe.LoadAudioVae"/>, and like them release what they built when they fail). Every tensor the load creates, the
/// reference encoder's convolution weight copies included, must be released once by the loaders it hands back: in reverse, as
/// <see cref="DuoRecipePipeline.Dispose"/> does, or through a <see cref="CompositeDisposable"/>, as a failed <see cref="DuoRecipe"/> build does.
/// <see cref="TensorFaultProbe"/> tracks every tensor and raises the injected faults.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class DuoCodecOwnershipTests : IDisposable
{
    private static readonly DuoAssets Assets = new("lora", ["backbone.safetensors"], "video_vae.safetensors", "audio_vae.safetensors");
    private readonly SafeTensorsLoader _codecs = DuoCodecFixture.Open("duo_l3b_codec_stream.safetensors");
    private readonly SafeTensorsLoader _encoder = DuoCodecFixture.Open("duo_l3_reference_weights.safetensors");
    private readonly List<Tensor> _widened = [];
    private readonly Dictionary<string, Tensor> _audioWeights;
    private TensorFaultProbe? _probe;
    private bool _audioLoading, _failAudioAtEntry, _audioMissing;

    public DuoCodecOwnershipTests() => _audioWeights = DuoCodecFixture.WidenedAudioWeights(_codecs, _widened);

    [Fact]
    public void ThePipelinesLoadersReleaseEveryCodecTensorTheEncodersIncluded()
    {
        using TensorFaultProbe probe = new();
        List<IDisposable> loaders = [];
        DuoCodecs codecs = DuoRecipe.LoadCodecs(Assets, loaders, LoadVideoVae, LoadAudioVae);

        MiniMaxH3VideoVaeEncoder encoder = Assert.IsType<MiniMaxH3VideoVaeEncoder>(codecs.ReferenceEncoder);
        Assert.Contains(encoder, loaders);
        int encoderTensors = encoder.EnumerateWeights().Count(weight => probe.Created.Any(record => ReferenceEquals(record.Tensor, weight)));
        Assert.True(encoderTensors > 0, "the encoder holds no tensor of its own, so this test cannot see it leak.");
        for (int i = loaders.Count - 1; i >= 0; i--)
        {
            loaders[i].Dispose();
        }

        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, $"{leaks.Count} of {probe.Created.Count} tensors:{Environment.NewLine}{string.Join(Environment.NewLine, leaks)}");
    }

    [Fact]
    public void AFailedBuildReleasesEveryCodecTensorTheEncodersIncluded()
    {
        // A build that fails after the codecs loaded (the AdaLN tables, the merge, the weight load) disposes its loaders as one.
        using TensorFaultProbe probe = new();
        List<IDisposable> loaders = [];
        DuoRecipe.LoadCodecs(Assets, loaders, LoadVideoVae, LoadAudioVae);
        new CompositeDisposable([.. loaders]).Dispose();

        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, $"{leaks.Count} of {probe.Created.Count} tensors:{Environment.NewLine}{string.Join(Environment.NewLine, leaks)}");
    }

    /// <summary>The audio VAE load fails while the reference encoder exists and only <c>LoadCodecs</c>'s loaders hold it: either before it
    /// reads anything (a missing or unreadable file) or at its first tensor allocation.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFailedAudioVaeLoadReleasesEveryCodecTensorTheEncodersIncluded(bool atFirstAllocation)
    {
        int seen = 0;
        using TensorFaultProbe probe = new() { FailWhen = (_, _) => _audioLoading && atFirstAllocation && ++seen == 1 };
        _probe = probe;
        _failAudioAtEntry = !atFirstAllocation;
        List<IDisposable> loaders = [];
        try
        {
            Assert.Throws<InjectedTensorFault>(() => DuoRecipe.LoadCodecs(Assets, loaders, LoadVideoVae, LoadAudioVae));
        }
        finally
        {
            _probe = null;
            _audioLoading = false;
            _failAudioAtEntry = false;
        }
        Assert.Equal(atFirstAllocation, probe.FaultSite is not null);
        Assert.Contains(loaders, loader => loader is MiniMaxH3VideoVaeEncoder);
        // What DuoRecipe.Build's catch does with the loaders gathered so far.
        new CompositeDisposable([.. loaders]).Dispose();

        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, $"{leaks.Count} of {probe.Created.Count} tensors:{Environment.NewLine}{string.Join(Environment.NewLine, leaks)}");
    }

    /// <summary>A fault at every allocation of the whole codec load, inside the three VAE weight loads included, leaves nothing behind
    /// once the loaders gathered so far are disposed as <see cref="DuoRecipe"/>'s failed build disposes them.</summary>
    [Fact]
    public void EveryAllocationFaultDuringTheCodecLoadReleasesEveryTensorCreatedBeforeIt()
    {
        int events;
        using (TensorFaultProbe counter = new())
        {
            List<IDisposable> clean = [];
            DuoRecipe.LoadCodecs(Assets, clean, LoadVideoVae, LoadAudioVae);
            new CompositeDisposable([.. clean]).Dispose();
            events = counter.Events;
            List<string> leaks = counter.Leaks();
            Assert.True(leaks.Count == 0, $"the clean load leaves {leaks.Count}:{Environment.NewLine}{string.Join(Environment.NewLine, leaks)}");
        }

        List<string> failures = [];
        for (int n = 1; n <= events; n++)
        {
            List<IDisposable> loaders = [];
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            try
            {
                DuoRecipe.LoadCodecs(Assets, loaders, LoadVideoVae, LoadAudioVae);
                failures.Add($"event {n}: the load finished; the fault was not raised.");
            }
            catch (InjectedTensorFault)
            {
            }
            catch (Exception ex)
            {
                failures.Add($"event {n}: {ex.GetType().Name} instead of the injected fault: {ex.Message}");
            }
            new CompositeDisposable([.. loaders]).Dispose();
            foreach (string leak in probe.Leaks())
            {
                failures.Add($"event {n} ({probe.FaultSite}): {leak}");
            }
        }

        Assert.True(events > 100, $"the sweep saw only {events} events.");
        Assert.True(failures.Count == 0,
            $"{failures.Count} problems over {events} fault points:{Environment.NewLine}{string.Join(Environment.NewLine, failures.Take(20))}");
    }

    [Fact]
    public void AnAudioVaeFileWithoutADecoderReleasesEveryCodecTensorTheEncodersIncluded()
    {
        // LoadCodecs refuses a missing audio decoder after the video halves are loaded.
        using TensorFaultProbe probe = new();
        _audioMissing = true;
        List<IDisposable> loaders = [];
        try
        {
            Assert.Throws<ArgumentNullException>(() => DuoRecipe.LoadCodecs(Assets, loaders, LoadVideoVae, LoadAudioVae));
        }
        finally
        {
            _audioMissing = false;
        }
        Assert.Contains(loaders, loader => loader is MiniMaxH3VideoVaeEncoder);
        new CompositeDisposable([.. loaders]).Dispose();

        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, $"{leaks.Count} of {probe.Created.Count} tensors:{Environment.NewLine}{string.Join(Environment.NewLine, leaks)}");
    }

    public void Dispose()
    {
        _widened.ForEach(tensor => tensor.Dispose());
        _encoder.Dispose();
        _codecs.Dispose();
    }

    /// <summary>The decoder and encoder halves of one video VAE, released together when either load fails.</summary>
    private (MiniMaxH3VideoVaeDecoder Decoder, MiniMaxH3VideoVaeEncoder? Encoder) LoadVideoVae(string file, List<IDisposable> loaders)
    {
        Assert.Equal(Assets.VideoVae, file);
        MiniMaxH3VideoVaeDecoder decoder = DuoCodecFixture.VideoDecoder(_codecs);
        try
        {
            return (decoder, DuoCodecFixture.VideoEncoder(_encoder.GetAllTensors()));
        }
        catch
        {
            decoder.Dispose();
            throw;
        }
    }

    private (MiniMaxH3AudioVaeDecoder? Decoder, MiniMaxH3AudioVaeEncoder? Encoder) LoadAudioVae(string? file, List<IDisposable> loaders)
    {
        Assert.Equal(Assets.AudioVae, file);
        if (_failAudioAtEntry)
        {
            throw new InjectedTensorFault("The audio VAE file could not be read.");
        }
        if (_audioMissing)
        {
            return (null, null);
        }
        _audioLoading = _probe is not null;
        return (DuoCodecFixture.AudioDecoder(_audioWeights), null);
    }
}
