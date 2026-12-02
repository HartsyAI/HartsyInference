using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>Diagnostic: the engine's Qwen3 prompt features for the FLUX.2 Klein / Open Vision Banana prompts, at every layer, written for
/// <c>tests/python-reference/compare_ovb_text_taps.py</c> to score against transformers.</summary>
/// <remarks>Environment: <c>OVB_TEXT_ENCODER</c> (the encoder file, or a transformers shard folder), <c>OVB_TEXT_PROMPT</c> (a prompt text file), <c>OVB_TEXT_OUT</c>
/// (the output safetensors), <c>OVB_TEXT_SIZE</c> (<c>4b</c> for Qwen3-4B, <c>9b</c> for Qwen3-8B), <c>OVB_TEXT_LANE</c>
/// (<c>shipped</c>: the recipe's open options for this backend, NVFP4 to fp8 off Blackwell; <c>nvfp4-f16</c>: NVFP4 unpacked to
/// F16; <c>f16</c>: every weight dequantized to F16 before load) and <c>OVB_TEXT_BACKEND</c> (<c>cpu</c>, the default, or
/// <c>cuda</c>). Writes the prompt and the empty prompt as <c>cond</c> and <c>uncond</c>, <c>[512, 35 · hidden]</c> with hidden
/// layers 1..35 in order (transformers' <c>hidden_states[1..35]</c>), and their token ids. Asserts only that it wrote them.</remarks>
[Trait("Category", "Integration")]
public sealed class OvbTextEncoderTapTests(ITestOutputHelper output)
{
    [TextTapFact]
    public void TheEncoderFeaturesAreWrittenAtEveryLayer()
    {
        string encoderPath = Environment.GetEnvironmentVariable("OVB_TEXT_ENCODER")!;
        string prompt = File.ReadAllText(Environment.GetEnvironmentVariable("OVB_TEXT_PROMPT")!).TrimEnd('\n');
        string outPath = Environment.GetEnvironmentVariable("OVB_TEXT_OUT")!;
        LlamaStyleEncoderConfig config = Environment.GetEnvironmentVariable("OVB_TEXT_SIZE") == "9b"
            ? LlamaStyleEncoderConfig.Qwen3_8B : LlamaStyleEncoderConfig.Qwen3_4B;
        string lane = Environment.GetEnvironmentVariable("OVB_TEXT_LANE") ?? "shipped";
        using IBackend backend = Environment.GetEnvironmentVariable("OVB_TEXT_BACKEND") == "cuda" ? GpuDevices.OpenCuda() : new CpuBackend();

        CheckpointOpenOptions options = lane switch
        {
            "shipped" => CheckpointOpenOptions.ForNvfp4Consumer(backend),
            "nvfp4-f16" or "f16" => new CheckpointOpenOptions(),
            _ => throw new ArgumentException($"Unknown OVB_TEXT_LANE '{lane}'."),
        };
        // A folder is a transformers shard set (FLUX.2 Klein's own bf16 text_encoder), a file a single checkpoint.
        using CheckpointSource source = Directory.Exists(encoderPath)
            ? CheckpointSource.OpenShards(HfCheckpointDirectory.CheckpointFiles(encoderPath), options)
            : CheckpointSource.Open(encoderPath, options);
        Dictionary<string, Tensor> weights = new(source.Weights, StringComparer.Ordinal);
        List<Tensor> widened = [];
        if (lane == "f16")
        {
            foreach (string key in weights.Keys.ToList())
            {
                Tensor t = weights[key];
                if (t.DType == DType.F16 || t.DType == DType.F32 || t.DType.IsQuantized || t.Shape.Rank == 0)
                    continue;
                Tensor wide = t.CastTo(DType.F16);
                widened.Add(wide);
                weights[key] = wide;
            }
        }
        output.WriteLine($"lane {lane}: dtypes " + string.Join(", ", weights.Values.GroupBy(t => t.DType).Select(g => $"{g.Key} x{g.Count()}")));
        using LlamaStyleEncoder encoder = new(config);
        encoder.LoadWeights(weights);

        using Qwen3Tokenizer tokenizer = new(maxLength: 512);
        int[] layers = Enumerable.Range(1, config.NumLayers - 1).ToArray();
        Dictionary<string, Tensor> written = new(StringComparer.Ordinal);
        try
        {
            foreach ((string name, string text) in new[] { ("cond", prompt), ("uncond", "") })
            {
                (int[] ids, int realLength) = tokenizer.EncodeChatWithLength(text);
                TextEncoderPadding? padding = realLength < ids.Length ? TextEncoderPadding.Transformers(realLength) : null;
                using Tensor features = encoder.EncodeMultiLayer(backend, [ids], layers, interleavedLayout: false, padding);
                Tensor host = new(features.Shape, DType.F32);
                features.AsReadOnlySpan<float>().CopyTo(host.AsSpan<float>());
                written[name] = host;
                Tensor idTensor = new(new TensorShape(ids.Length), DType.F32);
                for (int i = 0; i < ids.Length; i++) idTensor.AsSpan<float>()[i] = ids[i];
                written[name + "_ids"] = idTensor;
                output.WriteLine($"{name}: {realLength} real tokens, features {features.Shape}");
            }
            SafeTensorsWriter.Save(outPath, written);
            Assert.True(File.Exists(outPath));
        }
        finally
        {
            foreach (Tensor t in written.Values) t.Dispose();
            foreach (Tensor t in widened) t.Dispose();
        }
    }

    private sealed class TextTapFactAttribute : FactAttribute
    {
        public TextTapFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("OVB_TEXT_OUT")))
                Skip = "SKIPPED: OVB_TEXT_OUT is unset; diagnostic, no features written.";
            else
                Skip = RealWeightsFactAttribute.MissingFileSkip(["OVB_TEXT_PROMPT"]);
        }
    }
}
