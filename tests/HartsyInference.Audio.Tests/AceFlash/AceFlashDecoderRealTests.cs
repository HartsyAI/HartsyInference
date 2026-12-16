using System.Diagnostics;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Tests.Dsp;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.AceFlash;

/// <summary>The released ACE Music V1 Flash audio decoder against upstream's F32 (<c>tests/python-reference/dump_ace_flash_decoder_real.py</c>). <c>ACE_FLASH_DECODER_REFERENCE</c> is that
/// script's output folder, made on the CPU (upstream's CUDA inverse transform adds noise above 23.5 kHz), <c>ACE_FLASH_RELEASE</c> the release folder (holds <c>decoder/</c>), <c>ACE_FLASH_COMFY</c> the ComfyUI file.</summary>
[Trait("Category", "Integration")]
public sealed class AceFlashDecoderRealTests(ITestOutputHelper output)
{
    [CudaRealWeightsFact("ACE_FLASH_DECODER_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ReleasedWeights_OnCuda_GiveUpstreamsSamples() =>
        Compare(Path.Combine(Environment.GetEnvironmentVariable("ACE_FLASH_RELEASE")!, "decoder", "weights.safetensors"));

    [CudaRealWeightsFact("ACE_FLASH_DECODER_REFERENCE", "ACE_FLASH_COMFY")]
    public void ComfyWeights_OnCuda_GiveUpstreamsSamples() => Compare(Environment.GetEnvironmentVariable("ACE_FLASH_COMFY")!);

    private void Compare(string path)
    {
        string folder = Environment.GetEnvironmentVariable("ACE_FLASH_DECODER_REFERENCE")!;
        using CheckpointSource file = CheckpointSource.Open(path, new CheckpointOpenOptions()), flow = CheckpointSource.Open(Path.Combine(folder, "flow_reference.safetensors"), new CheckpointOpenOptions()),
            expected = CheckpointSource.Open(Path.Combine(folder, "decoder_reference.safetensors"), new CheckpointOpenOptions());
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        using AceFlashDecoder decoder = AceFlashDecoder.Load(file.Weights);
        cuda.PreloadWeights(decoder.EnumerateWeights());
        Tensor rows = flow.Weights["latents"];
        using Tensor latents = new(new TensorShape(1, rows.Shape[0], rows.Shape[1]), DType.F32);
        rows.AsReadOnlySpan<float>().CopyTo(latents.AsSpan<float>());
        string exact;
        double exactError;
        using (ExactGemmScope scope = new(cuda)) (exactError, exact) = Measure(cuda, decoder, latents, expected.Weights["pcm"]);
        (double error, string report) = Measure(cuda, decoder, latents, expected.Weights["pcm"]);
        report = $"exact: {exact}\ndefault: {report}";
        output.WriteLine(report);
        Assert.True(exactError < 2e-4 && error < 1e-2, report);
    }

    private static (double Error, string Report) Measure(CudaBackend cuda, AceFlashDecoder decoder, Tensor latents, Tensor reference)
    {
        decoder.Decode(cuda, latents);
        Stopwatch clock = Stopwatch.StartNew();
        (float[] left, float[] right) = decoder.Decode(cuda, latents);
        clock.Stop();
        ReadOnlySpan<float> pcm = reference.AsReadOnlySpan<float>();
        Assert.Equal(pcm.Length, 2 * left.Length);
        float[] upstream = new float[left.Length];
        for (int i = 0; i < upstream.Length; i++) upstream[i] = pcm[2 * i];
        // The released model itself leaves a pattern at its 25 latents a second. The port must not add to it.
        double ours = FramePattern.Level(left, AceFlashDecoder.SamplesPerFrame), theirs = FramePattern.Level(upstream, AceFlashDecoder.SamplesPerFrame);
        Assert.InRange(ours - theirs, -0.1, 0.1);
        double error = 0, energy = 0;
        for (int i = 0; i < left.Length; i++)
        {
            error += Math.Pow(pcm[2 * i] - left[i], 2) + Math.Pow(pcm[2 * i + 1] - right[i], 2);
            energy += Math.Pow(pcm[2 * i], 2) + Math.Pow(pcm[2 * i + 1], 2);
        }
        return (Math.Sqrt(error / energy), $"relRMS {Math.Sqrt(error / energy):E2}; 25 Hz pattern {ours:F2} dB, upstream {theirs:F2} dB; {left.Length / (double)AceFlashDecoder.SampleRate:F1} s of audio in {clock.Elapsed.TotalSeconds:F2} s, "
            + $"pool reserved {cuda.GetMemPoolUsage().ReservedBytes / 1073741824.0:F2} GiB");
    }
}
