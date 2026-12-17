using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.AceFlash;

/// <summary>The released ACE Music V1 Flash language model against upstream's logits and token ids (<c>tests/python-reference/dump_ace_flash_lm_real.py</c>).
/// <c>ACE_FLASH_LM_REFERENCE</c> is that script's output folder, <c>ACE_FLASH_RELEASE</c> the release folder (holds <c>lm/</c>), <c>ACE_FLASH_COMFY</c> the ComfyUI INT8 file.</summary>
[Trait("Category", "Integration")]
public sealed class AceFlashLanguageModelRealTests(ITestOutputHelper output)
{
    private const string TokenizerKey = "text_encoders.ace_lm_tokenizer_json";

    private static string Env(string name) => RealWeightsFactAttribute.Resource(name);

    [RealWeightsFact("ACE_FLASH_LM_REFERENCE", "ACE_FLASH_RELEASE")]
    public void Tokenizer_GivesUpstreamsIds()
    {
        using Loaded loaded = Loaded.Release(Env("ACE_FLASH_RELEASE"), backend: null);
        foreach (JsonElement c in JsonDocument.Parse(File.ReadAllText(Path.Combine(Env("ACE_FLASH_LM_REFERENCE"), "tokenizer.json"))).RootElement.EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            int[] ids = loaded.Model.Encode(text);
            Assert.Equal(c.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()), ids);
            Assert.Equal(text, loaded.Model.Decode(ids));
        }
    }

    /// <summary>The prompts around the score have upstream's ids.</summary>
    [RealWeightsFact("ACE_FLASH_LM_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ScorePrompts_GiveUpstreamsIds()
    {
        using Loaded loaded = Loaded.Release(Env("ACE_FLASH_RELEASE"), backend: null);
        JsonElement song = JsonDocument.Parse(File.ReadAllText(Path.Combine(Env("ACE_FLASH_LM_REFERENCE"), "score.json"))).RootElement;
        string Text(string name) => song.GetProperty(name).GetString()!;
        int[] Ids(string name) => [.. song.GetProperty(name).EnumerateArray().Select(v => v.GetInt32())];
        string opened = $"{AceFlashPrompt.Chat(Text("caption"), Text("lyrics"), score: true)}{Text("plan")}\n{AceFlashScore.Start}\n";
        string ended = $"{Text("score")}{AceFlashScore.End}";
        Assert.Equal(Ids("prompt_ids"), loaded.Model.Encode(opened));
        Assert.Equal(ended, loaded.Model.Decode(Ids("score_ids")));
        Assert.Equal(Ids("music_prompt_ids"), loaded.Model.Encode($"{opened}{ended}\n\n"));
    }

    /// <summary>The score's logits. Measured on an RTX 3060: relative RMS 3.92e-4, the same best token at 49 of 49 positions.</summary>
    [CudaRealWeightsFact("ACE_FLASH_LM_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ReleasedWeights_OnCuda_GiveUpstreamsScoreLogits() =>
        Compare(backend => Loaded.Release(Env("ACE_FLASH_RELEASE"), backend), 2e-3, 47, AceFlashStage.Score);

    /// <summary>Measured on an RTX 3060: relative RMS 8.16e-3, the same best token at 49 of 49 positions.</summary>
    [CudaRealWeightsFact("ACE_FLASH_LM_REFERENCE", "ACE_FLASH_COMFY")]
    public void Int8Weights_OnCuda_StayNearUpstreamsScoreLogits() =>
        Compare(backend => Loaded.Comfy(Env("ACE_FLASH_COMFY"), backend), 2.5e-2, 43, AceFlashStage.Score);

    /// <summary>The released BF16 weights. Measured on an RTX 3060: relative RMS 1.44e-3, the same best token at 49 of 49 positions.</summary>
    [CudaRealWeightsFact("ACE_FLASH_LM_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ReleasedWeights_OnCuda_GiveUpstreamsLogits() => Compare(backend => Loaded.Release(Env("ACE_FLASH_RELEASE"), backend), 4e-3, 47);

    /// <summary>The INT8 ConvRot file: the distance is the quantization's. Measured on an RTX 3060: relative RMS 1.85e-2, the same best token at 46 of 49 positions.</summary>
    [CudaRealWeightsFact("ACE_FLASH_LM_REFERENCE", "ACE_FLASH_COMFY")]
    public void Int8Weights_OnCuda_StayNearUpstreamsLogits() => Compare(backend => Loaded.Comfy(Env("ACE_FLASH_COMFY"), backend), 4.5e-2, 43);

    [CudaRealWeightsFact("ACE_FLASH_LM_REFERENCE", "ACE_FLASH_RELEASE")]
    public void ReleasedWeights_OnCuda_WriteASong() => WriteASong(backend => Loaded.Release(Env("ACE_FLASH_RELEASE"), backend));

    [CudaRealWeightsFact("ACE_FLASH_LM_REFERENCE", "ACE_FLASH_COMFY")]
    public void Int8Weights_OnCuda_WriteASong() => WriteASong(backend => Loaded.Comfy(Env("ACE_FLASH_COMFY"), backend));

    /// <summary>Writes a song on the reference's description and words in a key with a sharp, and reports the speed with and without the prefill, as upstream's own count has it.</summary>
    private void WriteASong(Func<IBackend, Loaded> load)
    {
        JsonElement song = JsonDocument.Parse(File.ReadAllText(Path.Combine(Env("ACE_FLASH_LM_REFERENCE"), "song.json"))).RootElement;
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        using Loaded loaded = load(cuda);
        Stopwatch clock = Stopwatch.StartNew();
        double plan = 0, stage = 0, first = 0;
        int notes = 0;
        AceFlashSong written = loaded.Model.Write(cuda, new AceFlashSongRequest
        {
            Caption = song.GetProperty("caption").GetString()!, Lyrics = song.GetProperty("lyrics").GetString()!, Duration = 12, Seed = 11, KeyScale = "F# minor", WriteScore = true,
        }, (part, count, _) =>
        {
            if (part == AceFlashStage.Score) (plan, notes) = (count == 0 ? clock.Elapsed.TotalSeconds : plan, count);
            if (part != AceFlashStage.Music) return;
            if (count == 0) stage = clock.Elapsed.TotalSeconds;
            if (count == 1) first = clock.Elapsed.TotalSeconds;
        });
        double seconds = clock.Elapsed.TotalSeconds;
        output.WriteLine(written.Plan.Text);
        output.WriteLine(written.Score ?? "no score");
        output.WriteLine($"{written.Codes.Length} music tokens, plan {plan:F1} s, score of {notes} tokens {stage - plan:F1} s, music {written.Codes.Length / (seconds - stage):F1} tokens/s with the prefill of {first - stage:F2} s, "
            + $"{(written.Codes.Length - 1) / (seconds - first):F1} without, {Memory(cuda)}");
        Assert.Equal("F# minor", written.Plan.KeyScale);
        Assert.Equal(12, written.Duration);
        Assert.InRange(written.Codes.Length, 200, 300);
        Assert.True(written.Codes.Distinct().Count() > 50);
    }

    private static string Memory(CudaBackend cuda) => $"pool reserved {cuda.GetMemPoolUsage().ReservedBytes / 1073741824.0:F2} GiB";

    private void Compare(Func<IBackend, Loaded> load, double bound, int agreement, AceFlashStage stage = AceFlashStage.Music)
    {
        using CheckpointSource reference = CheckpointSource.Open(Path.Combine(Env("ACE_FLASH_LM_REFERENCE"), "lm_reference.safetensors"), new CheckpointOpenOptions());
        int[] ids = reference.Weights[stage == AceFlashStage.Music ? "ids" : "score_ids"].AsReadOnlySpan<int>().ToArray();
        Tensor want = reference.Weights[stage == AceFlashStage.Music ? "music_logits" : "score_logits"];
        int rows = (int)want.Shape[0], width = (int)want.Shape[1], prefill = ids.Length - rows + 1;
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        using Loaded loaded = load(cuda);
        float[] row = loaded.Model.AllocateLogits(stage);
        Assert.Equal(width, row.Length);
        double error = 0, energy = 0;
        int same = 0;
        for (int i = 0; i < rows; i++)
        {
            if (i == 0) loaded.Model.Start(cuda, stage, ids[..prefill], row);
            else loaded.Model.Step(cuda, stage, [ids[prefill + i - 1]], row);
            ReadOnlySpan<float> upstream = want.AsReadOnlySpan<float>().Slice(i * width, width);
            for (int j = 0; j < width; j++)
            {
                double d = row[j] - upstream[j];
                error += d * d;
                energy += (double)upstream[j] * upstream[j];
            }
            if (row.AsSpan().IndexOf(row.Max()) == upstream.IndexOf(upstream.ToArray().Max())) same++;
        }
        double distance = Math.Sqrt(error / energy);
        output.WriteLine($"relRMS {distance:E2}, same best token {same}/{rows}, {Memory(cuda)}");
        Assert.True(distance < bound && same >= agreement, $"relRMS {distance:E2} (bound {bound}), same best token {same}/{rows} (at least {agreement})");
    }

    /// <summary>A language model with the files it reads from.</summary>
    private sealed class Loaded(AceFlashLanguageModel model, IDisposable[] owned) : IDisposable
    {
        public AceFlashLanguageModel Model { get; } = model;

        public static Loaded Comfy(string path, IBackend backend)
        {
            CheckpointSource file = CheckpointSource.Open(path, new CheckpointOpenOptions());
            Dictionary<string, Tensor> weights = file.Weights.Where(w => w.Key.StartsWith("text_encoders.lm.", StringComparison.Ordinal)).ToDictionary();
            QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackend(weights, backend, DType.BF16);
            AceFlashLanguageModel model = AceFlashLanguageModel.Load(weights, "text_encoders.lm", AceFlashLoopWeights.FromComfy(weights),
                file.Weights[TokenizerKey].AsReadOnlySpan<byte>());
            backend.PreloadWeights(model.EnumerateWeights());
            return new Loaded(model, [prepared, file]);
        }

        public static Loaded Release(string folder, IBackend? backend)
        {
            string lm = Path.Combine(folder, "lm");
            CheckpointSource trunk = CheckpointSource.Open(Path.Combine(lm, "model.safetensors"), new CheckpointOpenOptions());
            CheckpointSource loop = CheckpointSource.Open(Path.Combine(lm, "loop", "weights.safetensors"), new CheckpointOpenOptions());
            // Upstream makes the table from this seed every time it loads.
            using Tensor noise = TorchCompatibleNoise.Randn(new TensorShape(24_576, 2048), 42);
            Span<float> values = noise.AsSpan<float>();
            float unit = MathF.Sqrt(2048);
            for (int i = 0; i < values.Length; i++) values[i] /= unit;
            Tensor table = noise.CastTo(DType.BF16);
            AceFlashLoopWeights boundary = AceFlashLoopWeights.FromRelease(loop.Weights, table);
            AceFlashLanguageModel model = AceFlashLanguageModel.Load(trunk.Weights, "model.language_model", boundary, File.ReadAllBytes(Path.Combine(lm, "tokenizer.json")));
            backend?.PreloadWeights(model.EnumerateWeights());
            return new Loaded(model, [boundary.Scale, boundary.Decay, table, loop, trunk]);
        }

        public void Dispose()
        {
            Model.Dispose();
            foreach (IDisposable item in owned) item.Dispose();
        }
    }
}
