using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.AceFlash;

/// <summary>The released ACE Music V1 Flash text encoders and flow stage against upstream (<c>tests/python-reference/dump_ace_flash_flow_real.py</c>).
/// <c>ACE_FLASH_FLOW_REFERENCE</c> is that script's output folder, <c>ACE_FLASH_RELEASE</c> the release folder (holds <c>dit/</c>), <c>ACE_FLASH_COMFY</c> the ComfyUI INT8 file.</summary>
[Trait("Category", "Integration")]
public sealed class AceFlashFlowRealTests(ITestOutputHelper output)
{
    private static string Env(string name) => Environment.GetEnvironmentVariable(name)!;

    private static CheckpointSource Open(string path) => CheckpointSource.Open(path, new CheckpointOpenOptions());

    [RealWeightsFact("ACE_FLASH_FLOW_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ConditionTexts_GiveUpstreamsIds()
    {
        string folder = Env("ACE_FLASH_FLOW_REFERENCE");
        JsonElement song = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "song.json"))).RootElement;
        JsonElement want = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "condition.json"))).RootElement;
        AceFlashCondition condition = AceFlashCondition.From(AceFlashPlan.Parse(song.GetProperty("plan").GetString()!), song.GetProperty("duration").GetDouble(),
            song.GetProperty("caption").GetString()!, song.GetProperty("lyrics").GetString()!);
        Assert.Equal(want.GetProperty("prompt").GetString(), condition.Prompt);
        Assert.Equal(want.GetProperty("lyric").GetString(), condition.Lyrics);
        using FileStream json = File.OpenRead(Path.Combine(Env("ACE_FLASH_RELEASE"), "dit", "tokenizer", "tokenizer.json"));
        GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(json, eosToken: "<|endoftext|>");
        Assert.Equal(Ids(want, "prompt_ids"), tokenizer.Encode(condition.Prompt, addSpecial: true));
        Assert.Equal(Ids(want, "lyric_ids"), tokenizer.Encode(condition.Lyrics, addSpecial: true));
    }

    /// <summary>The released BF16 weights. Measured on an RTX 3060: prompt 1.2e-2, lyrics 5.7e-3, one call 2.3e-3, latents 1.3e-2.</summary>
    [CudaRealWeightsFact("ACE_FLASH_FLOW_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ReleasedWeights_OnCuda_GiveUpstreamsLatents()
    {
        using CheckpointSource file = Open(Path.Combine(Env("ACE_FLASH_RELEASE"), "dit", "weights.safetensors"));
        Compare(file.Weights, "prompt_encoder", "lyrics_encoder", ".transformer", 3e-2, 6e-3, 3e-2, backend: null);
    }

    /// <summary>The INT8 ConvRot file: the distance is the quantization's. Measured on an RTX 3060: prompt 4.1e-2, lyrics 2.7e-2, one call 7.7e-3, latents 3.4e-2.</summary>
    [CudaRealWeightsFact("ACE_FLASH_FLOW_REFERENCE", "ACE_FLASH_COMFY")]
    public void Int8Weights_OnCuda_StayNearUpstreamsLatents()
    {
        using CheckpointSource file = Open(Env("ACE_FLASH_COMFY"));
        Compare(file.Weights, "text_encoders.prompt_encoder", "text_encoders.lyrics_encoder", "", 0.1, 2e-2, 8e-2, backend: null);
    }

    /// <summary>One model call on Vulkan. It has no attention kernel for heads of 256, so that step runs on the host: the result is checked here, the speed is not usable.</summary>
    [VulkanRealWeightsFact("ACE_FLASH_FLOW_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ReleasedWeights_OnVulkan_GiveUpstreamsVelocity()
    {
        using CheckpointSource file = Open(Path.Combine(Env("ACE_FLASH_RELEASE"), "dit", "weights.safetensors"));
        using VulkanBackend vulkan = new();
        Compare(file.Weights, "prompt_encoder", "lyrics_encoder", ".transformer", 3e-2, 6e-3, 3e-2, vulkan);
    }

    /// <summary>The longest song there is, 600 seconds with the most text the model reads: the silence table wraps and every row attends to 17,562 others. There is no reference at
    /// this length, so it checks that the stage fits the card, stays finite and keeps its level, in windows and as one sequence.</summary>
    [CudaRealWeightsFact("ACE_FLASH_FLOW_REFERENCE", "ACE_FLASH_COMFY")]
    public void TenMinutes_FitTheCard()
    {
        using CheckpointSource file = Open(Env("ACE_FLASH_COMFY")), expected = Open(Path.Combine(Env("ACE_FLASH_FLOW_REFERENCE"), "flow_reference.safetensors"));
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        Dictionary<string, Tensor> weights = file.Weights.Where(w => !w.Key.StartsWith("text_encoders.lm.", StringComparison.Ordinal)).ToDictionary();
        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackend(weights, cuda, DType.BF16);
        using AceFlashFlowModel model = AceFlashFlowModel.Load(weights);
        cuda.PreloadWeights(model.EnumerateWeights());
        int[] written = Ids(JsonDocument.Parse(File.ReadAllText(Path.Combine(Env("ACE_FLASH_FLOW_REFERENCE"), "song.json"))).RootElement, "codes");
        int[] codes = [.. Enumerable.Range(0, AceFlashFlowModel.MaxFrames).Select(i => written[i % written.Length])];
        using Tensor prompt = Repeated(expected.Weights["prompt"], 512), lyric = Repeated(expected.Weights["lyric"], 2048);
        Level(cuda, "windows", () => AceFlashWindows.Render(cuda, model, codes, prompt, lyric, seed: 11));
        using AceFlashFlowModel.Song song = model.Prepare(cuda, codes, prompt, lyric);
        using Tensor noise = new(new TensorShape(1, codes.Length, AceFlashFlowModel.Channels), DType.F32);
        AceFlashNoise.Draw(codes.Length, 11).CopyTo(noise.AsSpan<float>());
        Level(cuda, "one sequence", () => AceFlashSolver.Solve(cuda, noise, song.Velocity));
    }

    private void Level(CudaBackend cuda, string name, Func<Tensor> render)
    {
        Stopwatch clock = Stopwatch.StartNew();
        using Tensor latents = render();
        cuda.Sync();
        clock.Stop();
        ReadOnlySpan<float> values = latents.AsReadOnlySpan<float>();
        const int second = AceFlashFlowModel.Channels * AceFlashFlowModel.FramesPerSecond;
        double[] seconds = new double[values.Length / second];
        for (int i = 0; i < values.Length; i++)
        {
            Assert.True(float.IsFinite(values[i]), $"value {i} is {values[i]}");
            seconds[i / second] += values[i] * values[i] / (double)second;
        }
        output.WriteLine($"{name}: {seconds.Length} s of audio in {clock.Elapsed.TotalSeconds:F1} s, RMS of a second {Math.Sqrt(seconds.Min()):F3} to "
            + $"{Math.Sqrt(seconds.Max()):F3}, from 400 s on {Math.Sqrt(seconds[400..].Average()):F3}, before {Math.Sqrt(seconds[..400].Average()):F3}, "
            + $"pool reserved {cuda.GetMemPoolUsage().ReservedBytes / 1073741824.0:F2} GiB");
        Assert.InRange(Math.Sqrt(seconds[400..].Average()) / Math.Sqrt(seconds[..400].Average()), 0.8, 1.25);
    }

    private static Tensor Repeated(Tensor rows, int count)
    {
        int width = (int)rows.Shape[2], have = (int)rows.Shape[1];
        Tensor output = new(new TensorShape(1, count, width), DType.F32);
        for (int i = 0; i < count; i++) rows.AsReadOnlySpan<float>().Slice(i % have * width, width).CopyTo(output.AsSpan<float>()[(i * width)..]);
        return output;
    }

    private static int[] Ids(JsonElement root, string name) => [.. root.GetProperty(name).EnumerateArray().Select(v => v.GetInt32())];

    private void Compare(IReadOnlyDictionary<string, Tensor> file, string prompt, string lyrics, string inner, double textBound, double callBound, double latentBound, IBackend? backend)
    {
        string folder = Env("ACE_FLASH_FLOW_REFERENCE");
        using CheckpointSource expected = Open(Path.Combine(folder, "flow_reference.safetensors"));
        JsonElement condition = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "condition.json"))).RootElement;
        int[] codes = Ids(JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "song.json"))).RootElement, "codes");
        using CudaBackend? owned = backend is null ? new CudaBackend(0, Path.Combine(AppContext.BaseDirectory, "Ptx")) : null;
        IBackend device = backend ?? owned!;
        Dictionary<string, Tensor> weights = file.Where(w => !w.Key.StartsWith("text_encoders.lm.", StringComparison.Ordinal)).ToDictionary();
        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackend(weights, device, DType.BF16);
        using Tensor first = Encode(device, weights, prompt, inner, 512, Ids(condition, "prompt_ids")), second = Encode(device, weights, lyrics, inner, 2048, Ids(condition, "lyric_ids"));
        double promptDistance = Distance(device, first, expected.Weights["prompt"]), lyricDistance = Distance(device, second, expected.Weights["lyric"]);
        using AceFlashFlowModel model = AceFlashFlowModel.Load(weights);
        device.PreloadWeights(model.EnumerateWeights());
        using AceFlashFlowModel.Song song = model.Prepare(device, codes, expected.Weights["prompt"], expected.Weights["lyric"]);
        using Tensor noise = new(new TensorShape(1, codes.Length, AceFlashFlowModel.Channels), DType.F32);
        AceFlashNoise.Draw(codes.Length, 11).CopyTo(noise.AsSpan<float>());
        double noiseDistance = Distance(device, noise, expected.Weights["noise"]);
        double call, solved;
        using (Tensor velocity = song.Velocity(noise, 1)) call = Distance(device, velocity, expected.Weights["velocity"]);
        if (owned is null)
        {
            string once = $"relRMS: prompt {promptDistance:E2}, lyrics {lyricDistance:E2}, one call {call:E2}";
            output.WriteLine(once);
            Assert.True(promptDistance < textBound && lyricDistance < textBound && noiseDistance < 1e-6 && call < callBound, once);
            return;
        }
        Stopwatch clock = Stopwatch.StartNew();
        using (Tensor latents = AceFlashSolver.Solve(device, noise, song.Velocity))
        {
            device.Sync();
            clock.Stop();
            solved = Distance(device, latents, expected.Weights["latents"]);
        }
        double whole;
        using (AceFlashFlowModel.Song own = model.Prepare(device, codes, first, second))
        using (Tensor latents = AceFlashSolver.Solve(device, noise, own.Velocity)) whole = Distance(device, latents, expected.Weights["latents"]);
        int[] longer = expected.Weights["codes_windows"].AsReadOnlySpan<int>().ToArray();
        clock.Restart();
        using Tensor joined = AceFlashWindows.Render(device, model, longer, expected.Weights["prompt"], expected.Weights["lyric"], seed: 11);
        double windowSeconds = clock.Elapsed.TotalSeconds, windows = Distance(device, joined, expected.Weights["latents_windows"]);
        output.WriteLine($"{longer.Length} frames in windows: relRMS {windows:E2}, {windowSeconds:F2} s");
        string report = $"relRMS: prompt {promptDistance:E2}, lyrics {lyricDistance:E2}, noise {noiseDistance:E2}, one call {call:E2}, latents {solved:E2}, latents from our own encodings {whole:E2}; "
            + $"{codes.Length} frames in {clock.Elapsed.TotalSeconds:F2} s, pool reserved {owned.GetMemPoolUsage().ReservedBytes / 1073741824.0:F2} GiB";
        output.WriteLine(report);
        Assert.True(promptDistance < textBound && lyricDistance < textBound && noiseDistance < 1e-6 && call < callBound && solved < latentBound && whole < 3 * latentBound
            && windows < 2 * latentBound, report);
    }

    private static Tensor Encode(IBackend backend, Dictionary<string, Tensor> weights, string prefix, string inner, int limit, int[] ids)
    {
        using AceFlashTextEncoder encoder = AceFlashTextEncoder.Load(weights, prefix, prefix + inner, limit);
        backend.PreloadWeights(encoder.EnumerateWeights());
        return encoder.Encode(backend, ids);
    }

    private static double Distance(IBackend backend, Tensor got, Tensor want)
    {
        backend.Sync();
        ReadOnlySpan<float> a = got.AsReadOnlySpan<float>(), b = want.AsReadOnlySpan<float>();
        Assert.Equal(b.Length, a.Length);
        double error = 0, energy = 0;
        for (int i = 0; i < b.Length; i++)
        {
            error += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
            energy += (double)b[i] * b[i];
        }
        return Math.Sqrt(error / energy);
    }
}
