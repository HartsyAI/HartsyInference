using HartsyInference.Audio.Io;
using HartsyInference.Audio.Watermark;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Audio.Watermark.SilentCipher;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Cuda;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Watermark;

/// <summary>The sony/silentcipher 44.1 kHz checkpoint (<c>44_1_khz/73999_iteration</c>, pinned a1c4d021) against the upstream networks (SesameAILabs/silentcipher
/// d46d7d08) run by <c>tests/python-reference/silentcipher/silentcipher_ref.py</c> on a 5 s clip at 44.1 kHz (a FLEURS clip, CC BY 4.0, resampled), through
/// upstream's own <c>encode_wav</c> / <c>decode_wav</c> signal path. Each stage starts from the reference's saved input, so an error is attributed to the stage
/// that made it. 44.1 kHz is the model's rate: the resampling around it is the engine's sinc resampler, checked in its own tests.
///
/// <para><c>HARTSY_SILENTCIPHER_DIR</c> is the folder holding <c>hparams.yaml</c>, <c>enc_c.ckpt</c>, <c>dec_c.ckpt</c> and <c>dec_m_0.ckpt</c>;
/// <c>HARTSY_SILENTCIPHER_REF</c> is the dump.</para></summary>
public sealed class SilentCipherParityTests(ITestOutputHelper output)
{
    private const float PatternBound = 2e-6f;
    private const float MarkedBound = 5e-7f;
    private const float CudaPatternBound = 1e-3f;   // measured 6.9e-4 and 8.1e-4 (RTX 3060 on two clips, cuDNN F32, 2026-12-17)
    private const float CudaMarkedBound = 5e-6f;    // measured 2.6e-6 (RTX 3060, cuDNN F32, synthetic 5 s clip, 2026-12-17)
    private static readonly byte[] IrodoriPayload = [73, 82, 68, 84, 83];

    [RealWeightsFact("HARTSY_SILENTCIPHER_DIR", "HARTSY_SILENTCIPHER_REF")]
    public void Stages_MatchUpstream_OnCpu()
    {
        using SilentCipherModel model = SilentCipherModel.Load(Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_DIR")!);
        using SafeTensorsLoader dump = new();
        dump.Load(Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_REF")!);
        Dictionary<string, Tensor> r = dump.GetAllTensors();
        using CpuBackend backend = new();

        float[] input = Floats(r["input"]);
        float[] carrier = Floats(r["carrier"]);
        int frames = (int)r["carrier"].Shape[1];
        Assert.Equal(model.Config.Bins, (int)r["carrier"].Shape[0]);

        // Stage 0: the STFT of the power-normalised input and the inverse of the reconstructed magnitude with the original phase.
        double power = 0;
        foreach (float v in input) power += (double)v * v;
        float toTraining = MathF.Sqrt((float)model.Config.AverageEnergy / (float)(power / input.Length));
        float[] padded = new float[input.Length + (model.Config.NFft - input.Length % model.Config.NFft)];
        for (int i = 0; i < input.Length; i++) padded[i] = input[i] * toTraining;
        (float[] magnitude, float[] phase, int analysedFrames) = model.Analyze(padded);
        Assert.Equal(frames, analysedFrames);
        float stftError = RelativeError(magnitude, carrier);
        float[] synthesized = model.Synthesize(Floats(r["reconstructed"]), Floats(r["phase"]), frames, input.Length);
        float[] expectedSynth = Floats(r["marked"]);
        for (int i = 0; i < expectedSynth.Length; i++) expectedSynth[i] *= toTraining;
        float istftError = RelativeError(synthesized, expectedSynth);
        output.WriteLine($"stft magnitude: relative error {stftError:E3}, max abs {MaxAbsError(magnitude, carrier):E3}; phase max abs {MaxAbsError(phase, Floats(r["phase"])):E3}; istft: relative error {istftError:E3}, max abs {MaxAbsError(synthesized, expectedSynth):E3}");

        // Stage 1: the encoder and carrier decoder, from the reference's own carrier.
        float[] pattern = model.MessagePattern(backend, carrier, frames, SilentCipherMessage.Encode(IrodoriPayload));
        float patternError = RelativeError(pattern, Floats(r["pattern"]));
        output.WriteLine($"pattern [{model.Config.MessageBandSize}, {frames}]: relative error {patternError:E3}, max abs {MaxAbsError(pattern, Floats(r["pattern"])):E3}");
        Assert.True(patternError <= PatternBound, $"pattern error {patternError:E3}");

        // Stage 2: the detector's symbols, from the reference's own magnitudes (clean and marked).
        int[] clean = model.ReadSymbols(backend, carrier, frames);
        int[] marked = model.ReadSymbols(backend, Floats(r["marked_carrier"]), frames);
        int cleanMiss = Misses(clean, r["symbols_clean"].AsReadOnlySpan<int>());
        int markedMiss = Misses(marked, r["symbols_marked"].AsReadOnlySpan<int>());
        output.WriteLine($"symbols over {frames} frames: clean {cleanMiss} differ, marked {markedMiss} differ");
        Assert.Equal(0, cleanMiss);
        Assert.Equal(0, markedMiss);

        // Stage 3: the whole embedder from the 44.1 kHz input.
        float[] ours = model.Embed(backend, input, 44_100, IrodoriPayload);
        float[] theirs = Floats(r["marked"]);
        float markedError = RelativeError(ours, theirs);
        output.WriteLine($"embed {input.Length} samples: relative error {markedError:E3}, max abs {MaxAbsError(ours, theirs):E3}; "
            + $"our mark vs the input {Sdr(input, ours):F2} dB, upstream's {Sdr(input, theirs):F2} dB");
        Assert.True(markedError <= MarkedBound, $"embedded audio error {markedError:E3}");

        // Stage 4: the whole detector, on upstream's audio and on ours.
        WatermarkReading onTheirs = model.Detect(backend, theirs, 44_100);
        WatermarkReading onOurs = model.Detect(backend, ours, 44_100);
        float upstreamConfidence = r["confidence"].AsReadOnlySpan<float>()[0];
        output.WriteLine($"detect upstream audio: {string.Join(",", onTheirs.Payload)} confidence {onTheirs.Confidence:F6} (upstream {upstreamConfidence:F6}); our audio: {string.Join(",", onOurs.Payload)} confidence {onOurs.Confidence:F6}");
        Assert.True(onTheirs.Found);
        Assert.Equal(IrodoriPayload, onTheirs.Payload);
        Assert.Equal(upstreamConfidence, onTheirs.Confidence, 5);
        Assert.Equal(IrodoriPayload, onOurs.Payload);
        AssertUnmarked(model.Detect(backend, input, 44_100));

        // Stage 5: the files a caller gets. Through a 16-bit WAV (the format the CLI and API return) the mark must still read, with ours and, when
        // HARTSY_SILENTCIPHER_OUT names a folder, with upstream's decoder: the test leaves the 32-bit float and 16-bit files there for silentcipher_ref.py decode.
        string wav16 = Path.Combine(Path.GetTempPath(), $"silentcipher-{Guid.NewGuid():N}.wav");
        try
        {
            WavFile.WriteMono16(wav16, ours, 44_100);
            WavFile.DecodedAudio reread = WavFile.Read(wav16);
            WatermarkReading after16 = model.Detect(backend, reread.ToMono(), reread.SampleRate);
            output.WriteLine($"detect after a 16-bit WAV: {string.Join(",", after16.Payload)} confidence {after16.Confidence:F6}");
            Assert.True(after16.Found);
            Assert.Equal(IrodoriPayload, after16.Payload);

            string? keep = Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_OUT");
            if (!string.IsNullOrEmpty(keep))
            {
                Directory.CreateDirectory(keep);
                File.Copy(wav16, Path.Combine(keep, "marked16.wav"), overwrite: true);
                using FileStream stream = File.Create(Path.Combine(keep, "markedf32.wav"));
                WavFile.Write(stream, ours, 44_100, WavSampleFormat.Float32);
            }
        }
        finally
        {
            File.Delete(wav16);
        }
    }

    /// <summary>Audio at another rate than the model's (48 kHz, a codec's output rate) goes through the engine's resampler on the way in and out: the mark must still read, at 48 kHz and after a 16-bit WAV.</summary>
    [RealWeightsFact("HARTSY_SILENTCIPHER_DIR", "HARTSY_SILENTCIPHER_REF")]
    public void Embed_At48kHz_ThenDetect_ReadsThePayload_AndLeavesTheAudioAlone()
    {
        using SilentCipherModel model = SilentCipherModel.Load(Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_DIR")!);
        using SafeTensorsLoader dump = new();
        dump.Load(Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_REF")!);
        float[] input44 = Floats(dump.GetAllTensors()["input"]);
        float[] input = SincResampler.Resample(input44, 44_100, 48_000);
        using CpuBackend backend = new();

        float[] marked = model.Embed(backend, input, 48_000, IrodoriPayload);

        Assert.Equal(input.Length, marked.Length);
        WatermarkReading reading = model.Detect(backend, marked, 48_000);
        float[] rounded = [.. marked.Select(static v => MathF.Round(Math.Clamp(v, -1f, 1f) * 32767f) / 32767f)];
        WatermarkReading after16 = model.Detect(backend, rounded, 48_000);
        output.WriteLine($"48 kHz: mark {Sdr(input, marked):F2} dB below the input; detect {string.Join(",", reading.Payload)} confidence {reading.Confidence:F6}; after 16-bit rounding {string.Join(",", after16.Payload)} confidence {after16.Confidence:F6}; unmarked input found: {model.Detect(backend, input, 48_000).Found}");
        Assert.Equal(IrodoriPayload, reading.Payload);
        Assert.Equal(IrodoriPayload, after16.Payload);
        AssertUnmarked(model.Detect(backend, input, 48_000));
        Assert.True(Sdr(input, marked) > 35f, "the mark must stay well below the audio");
    }

    [RealWeightsFact("HARTSY_SILENTCIPHER_DIR")]
    public void PinnedDigests_MatchTheFilesOnDisk()
    {
        string folder = Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_DIR")!;
        foreach (HartsyInference.Audio.Cache.AudioModelFile file in SilentCipherAssets.Files())
        {
            using FileStream stream = File.OpenRead(Path.Combine(folder, Path.GetFileName(file.Name)));
            Assert.Equal(file.Sha256, Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(stream)).ToLowerInvariant());
        }
        SilentCipherAssets.RequireFiles(folder, embedder: true, detector: true);
    }

    [RealWeightsFact("HARTSY_SILENTCIPHER_DIR", "HARTSY_SILENTCIPHER_REF")]
    public void Cost_PerSecondOfAudio_OnCpu()
    {
        using CpuBackend backend = new();
        Measure(backend, "CPU");
    }

    [CudaRealWeightsFact("HARTSY_SILENTCIPHER_DIR", "HARTSY_SILENTCIPHER_REF")]
    public void Cost_PerSecondOfAudio_OnCuda()
    {
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        Measure(backend, "CUDA");
    }

    /// <summary>Embeds and detects the dump's 5 s clip (a warm-up pass first on a device) and reports seconds of work per second of audio, and the extra memory.</summary>
    private void Measure(IBackend backend, string device)
    {
        using SilentCipherModel model = SilentCipherModel.Load(Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_DIR")!);
        using SafeTensorsLoader dump = new();
        dump.Load(Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_REF")!);
        float[] input = Floats(dump.GetAllTensors()["input"]);
        double seconds = input.Length / 44_100.0;
        if (device != "CPU")
        {
            _ = model.Embed(backend, input, 44_100, IrodoriPayload);
        }
        long before = GC.GetTotalMemory(forceFullCollection: true);
        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        float[] marked = model.Embed(backend, input, 44_100, IrodoriPayload);
        double embed = clock.Elapsed.TotalSeconds;
        clock.Restart();
        WatermarkReading reading = model.Detect(backend, marked, 44_100);
        double detect = clock.Elapsed.TotalSeconds;
        Assert.Equal(IrodoriPayload, reading.Payload);
        output.WriteLine($"{device}: {seconds:F1} s of audio: embed {embed:F2} s ({embed / seconds:F2} s per audio second), detect {detect:F2} s ({detect / seconds:F2} s per audio second); managed heap {before / 1048576} MiB before");
    }

    /// <summary>The CUDA convolutions (cuDNN, F32) are not the CPU's float arithmetic: the pattern differs from upstream's by about 7e-4 of its norm (measured 2026-12-17, RTX 3060, a 5 s clip),
    /// and the audio by far less than the 48 dB mark. What must hold is that the mark still reads: on upstream's audio, on the audio the CUDA embedder wrote (read by the CUDA
    /// detector and by the CPU one), with the upstream symbols on the reference magnitudes.</summary>
    [CudaRealWeightsFact("HARTSY_SILENTCIPHER_DIR", "HARTSY_SILENTCIPHER_REF")]
    public void Stages_MatchUpstream_OnCuda()
    {
        using SilentCipherModel model = SilentCipherModel.Load(Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_DIR")!);
        using SafeTensorsLoader dump = new();
        dump.Load(Environment.GetEnvironmentVariable("HARTSY_SILENTCIPHER_REF")!);
        Dictionary<string, Tensor> r = dump.GetAllTensors();
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        using CpuBackend cpu = new();
        float[] input = Floats(r["input"]), carrier = Floats(r["carrier"]), theirs = Floats(r["marked"]);
        int frames = (int)r["carrier"].Shape[1];

        float[] pattern = model.MessagePattern(cuda, carrier, frames, SilentCipherMessage.Encode(IrodoriPayload));
        float patternError = RelativeError(pattern, Floats(r["pattern"]));
        int cleanMiss = Misses(model.ReadSymbols(cuda, carrier, frames), r["symbols_clean"].AsReadOnlySpan<int>());
        int markedMiss = Misses(model.ReadSymbols(cuda, Floats(r["marked_carrier"]), frames), r["symbols_marked"].AsReadOnlySpan<int>());
        float[] ours = model.Embed(cuda, input, 44_100, IrodoriPayload);
        float markedError = RelativeError(ours, theirs);
        WatermarkReading onTheirs = model.Detect(cuda, theirs, 44_100);
        WatermarkReading onOursCuda = model.Detect(cuda, ours, 44_100);
        WatermarkReading onOursCpu = model.Detect(cpu, ours, 44_100);
        output.WriteLine($"CUDA pattern: relative error {patternError:E3}; symbols clean {cleanMiss} differ, marked {markedMiss} differ; embed relative error {markedError:E3}, mark {Sdr(input, ours):F2} dB below the input (upstream {Sdr(input, theirs):F2} dB); "
            + $"detect on upstream audio {string.Join(",", onTheirs.Payload)} at {onTheirs.Confidence:F6}, on ours with CUDA {string.Join(",", onOursCuda.Payload)} at {onOursCuda.Confidence:F6}, with CPU {string.Join(",", onOursCpu.Payload)} at {onOursCpu.Confidence:F6}");
        Assert.True(patternError <= CudaPatternBound, $"CUDA pattern error {patternError:E3}");
        Assert.Equal(0, cleanMiss);
        Assert.Equal(0, markedMiss);
        Assert.True(markedError <= CudaMarkedBound, $"CUDA embedded audio error {markedError:E3}");
        Assert.Equal(IrodoriPayload, onTheirs.Payload);
        Assert.Equal(IrodoriPayload, onOursCuda.Payload);
        Assert.Equal(IrodoriPayload, onOursCpu.Payload);
    }

    /// <summary>An unmarked clip reads as nothing, or as a payload that is not Irodori's with a confidence far below a marked clip's (0.96 and up): the upstream decoder
    /// does the same on a clip without a mark (a synthetic harmonic clip reads 153,159,159,36,6 at 0.51 there), so a reading is only a mark when it equals the payload expected.</summary>
    private static void AssertUnmarked(WatermarkReading reading)
    {
        if (!reading.Found) return;
        Assert.NotEqual(IrodoriPayload, reading.Payload);
        Assert.True(reading.Confidence < 0.9, $"an unmarked clip read {string.Join(",", reading.Payload)} at confidence {reading.Confidence:F3}");
    }

    private static float[] Floats(Tensor t) => t.AsReadOnlySpan<float>().ToArray();

    private static int Misses(int[] actual, ReadOnlySpan<int> expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        int n = 0;
        for (int i = 0; i < actual.Length; i++)
            if (actual[i] != expected[i]) n++;
        return n;
    }

    private static float RelativeError(float[] actual, float[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double difference = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            difference += d * d;
            norm += (double)expected[i] * expected[i];
        }

        return (float)(Math.Sqrt(difference) / Math.Max(Math.Sqrt(norm), 1e-12));
    }

    private static float MaxAbsError(float[] actual, float[] expected)
    {
        float worst = 0f;
        for (int i = 0; i < expected.Length; i++) worst = MathF.Max(worst, MathF.Abs(actual[i] - expected[i]));
        return worst;
    }

    private static double Sdr(float[] original, float[] marked)
    {
        double signal = 0, noise = 0;
        for (int i = 0; i < original.Length; i++)
        {
            signal += (double)original[i] * original[i];
            double d = original[i] - marked[i];
            noise += d * d;
        }

        return 10 * Math.Log10(signal / noise);
    }
}
