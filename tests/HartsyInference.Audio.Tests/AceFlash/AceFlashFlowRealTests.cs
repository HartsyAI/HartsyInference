using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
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

    /// <summary>The released BF16 weights. The bounds sit above upstream's own BF16-to-F32 distance, which the reference script prints.</summary>
    [CudaRealWeightsFact("ACE_FLASH_FLOW_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ReleasedWeights_OnCuda_GiveUpstreamsLatents()
    {
        using CheckpointSource file = Open(Path.Combine(Env("ACE_FLASH_RELEASE"), "dit", "weights.safetensors"));
        Compare(file.Weights, "prompt_encoder", "lyrics_encoder", ".transformer", 0.05, 0.05, 0.1);
    }

    /// <summary>The INT8 ConvRot file: the distance is the quantization's.</summary>
    [CudaRealWeightsFact("ACE_FLASH_FLOW_REFERENCE", "ACE_FLASH_COMFY")]
    public void Int8Weights_OnCuda_StayNearUpstreamsLatents()
    {
        using CheckpointSource file = Open(Env("ACE_FLASH_COMFY"));
        Compare(file.Weights, "text_encoders.prompt_encoder", "text_encoders.lyrics_encoder", "", 0.15, 0.15, 0.4);
    }

    private static int[] Ids(JsonElement root, string name) => [.. root.GetProperty(name).EnumerateArray().Select(v => v.GetInt32())];

    private void Compare(IReadOnlyDictionary<string, Tensor> file, string prompt, string lyrics, string inner, double textBound, double callBound, double latentBound)
    {
        string folder = Env("ACE_FLASH_FLOW_REFERENCE");
        using CheckpointSource expected = Open(Path.Combine(folder, "flow_reference.safetensors"));
        JsonElement condition = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "condition.json"))).RootElement;
        int[] codes = Ids(JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "song.json"))).RootElement, "codes");
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        Dictionary<string, Tensor> weights = file.Where(w => !w.Key.StartsWith("text_encoders.lm.", StringComparison.Ordinal)).ToDictionary();
        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackend(weights, cuda, DType.BF16);
        Tensor first = Encode(cuda, weights, prompt, inner, 512, Ids(condition, "prompt_ids")), second = Encode(cuda, weights, lyrics, inner, 2048, Ids(condition, "lyric_ids"));
        double promptDistance = Distance(cuda, first, expected.Weights["prompt"]), lyricDistance = Distance(cuda, second, expected.Weights["lyric"]);
        first.Dispose(); second.Dispose();
        using AceFlashFlowModel model = AceFlashFlowModel.Load(weights);
        cuda.PreloadWeights(model.EnumerateWeights());
        using AceFlashFlowModel.Song song = model.Prepare(cuda, codes, expected.Weights["prompt"], expected.Weights["lyric"]);
        using Tensor noise = new(new TensorShape(1, codes.Length, AceFlashFlowModel.Channels), DType.F32);
        AceFlashNoise.Draw(codes.Length, 11).CopyTo(noise.AsSpan<float>());
        double noiseDistance = Distance(cuda, noise, expected.Weights["noise"]);
        double call, solved;
        using (Tensor velocity = song.Velocity(cuda, noise, 1)) call = Distance(cuda, velocity, expected.Weights["velocity"]);
        Stopwatch clock = Stopwatch.StartNew();
        using (Tensor latents = AceFlashSolver.Solve(cuda, noise, (state, time) => song.Velocity(cuda, state, time)))
        {
            cuda.Sync();
            clock.Stop();
            solved = Distance(cuda, latents, expected.Weights["latents"]);
        }
        string report = $"relRMS: prompt {promptDistance:E2}, lyrics {lyricDistance:E2}, noise {noiseDistance:E2}, one call {call:E2}, latents {solved:E2}; "
            + $"{codes.Length} frames in {clock.Elapsed.TotalSeconds:F2} s, pool reserved {cuda.GetMemPoolUsage().ReservedBytes / 1073741824.0:F2} GiB";
        output.WriteLine(report);
        Assert.True(promptDistance < textBound && lyricDistance < textBound && noiseDistance < 1e-6 && call < callBound && solved < latentBound, report);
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
