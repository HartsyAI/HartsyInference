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

/// <summary>Diagnostic: the engine's Qwen3 prompt features at every layer, for <c>compare_ovb_text_taps.py</c> to score.</summary>
/// <remarks>Environment: <c>OVB_TEXT_ENCODER</c> (the encoder file, or a transformers shard folder), <c>OVB_TEXT_PROMPT</c>
/// (a prompt text file), <c>OVB_TEXT_OUT</c> (the output safetensors), <c>OVB_TEXT_SIZE</c> (<c>4b</c> for Qwen3-4B, <c>9b</c> for
/// Qwen3-8B), <c>OVB_TEXT_LANE</c> (<c>shipped</c>: the recipe's open options for the backend, NVFP4 to fp8 off Blackwell;
/// <c>nvfp4-f16</c>: NVFP4 unpacked to F16; <c>f16</c>: every weight dequantized to F16 before load), and optionally
/// <c>OVB_TEXT_REF</c> (a <c>dump_klein_text_taps.py</c> output whose token ids must equal the engine's).
/// <para>Writes the prompt and the empty prompt as <c>cond</c> and <c>uncond</c>, <c>[1, 512, (layers - 1) · hidden]</c> with
/// hidden layers 1..layers-1 in order (transformers' <c>hidden_states[1..]</c>), and their token ids. Skipped while
/// <c>OVB_TEXT_OUT</c> is unset or an input is missing; with <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> a missing input fails.</para></remarks>
public sealed class OvbTextEncoderTapTests(ITestOutputHelper output)
{
    private const int PromptTokens = 512;

    [TextTapFact]
    [Trait("Category", "Integration")]
    public void TheEncoderFeaturesAreWrittenAtEveryLayerOnCpu()
    {
        using IBackend backend = new CpuBackend();
        WriteFeatures(backend);
    }

    [TextTapFact(Cuda = true)]
    [Trait("Category", "GpuIntegration")]
    public void TheEncoderFeaturesAreWrittenAtEveryLayerOnCuda()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        WriteFeatures(backend);
    }

    private void WriteFeatures(IBackend backend)
    {
        string encoderPath = Required("OVB_TEXT_ENCODER", Directory.Exists);
        string prompt = File.ReadAllText(Required("OVB_TEXT_PROMPT", File.Exists)).TrimEnd('\n');
        string outPath = Environment.GetEnvironmentVariable("OVB_TEXT_OUT")
            ?? throw new InvalidOperationException("OVB_TEXT_OUT must name the output file.");
        LlamaStyleEncoderConfig config = Environment.GetEnvironmentVariable("OVB_TEXT_SIZE") switch
        {
            "4b" => LlamaStyleEncoderConfig.Qwen3_4B,
            "9b" => LlamaStyleEncoderConfig.Qwen3_8B,
            string other => throw new ArgumentException($"OVB_TEXT_SIZE must be 4b or 9b, not '{other}'."),
            null => throw new ArgumentException("OVB_TEXT_SIZE must be 4b or 9b."),
        };
        string lane = Environment.GetEnvironmentVariable("OVB_TEXT_LANE") ?? "shipped";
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
        Dictionary<string, Tensor> written = new(StringComparer.Ordinal);
        try
        {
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
            using Qwen3Tokenizer tokenizer = new(maxLength: PromptTokens);
            int[] layers = Enumerable.Range(1, config.NumLayers - 1).ToArray();

            foreach ((string name, string text) in new[] { ("cond", prompt), ("uncond", "") })
            {
                (int[] ids, int realLength) = tokenizer.EncodeChatWithLength(text);
                Assert.Equal(PromptTokens, ids.Length);
                Assert.All(ids[..realLength], id => Assert.NotEqual(tokenizer.PadTokenId, id));
                Assert.All(ids[realLength..], id => Assert.Equal(tokenizer.PadTokenId, id));
                // The same rotary positions as diffusers' Flux2KleinPipeline, which OVB uses (IrisZPrompt.Padding).
                TextEncoderPadding? padding = realLength < ids.Length ? TextEncoderPadding.SequentialPositions(realLength) : null;
                using Tensor features = encoder.EncodeMultiLayer(backend, [ids], layers, interleavedLayout: false, padding);
                Assert.Equal(new TensorShape(1, PromptTokens, layers.Length * config.HiddenSize), features.Shape);
                Tensor host = new(features.Shape, DType.F32);
                written[name] = host;
                features.AsReadOnlySpan<float>().CopyTo(host.AsSpan<float>());
                Assert.True(AllFinite(host.AsReadOnlySpan<float>()), $"{name}: a feature is not finite");
                Tensor idTensor = new(new TensorShape(ids.Length), DType.F32);
                written[name + "_ids"] = idTensor;
                for (int i = 0; i < ids.Length; i++) idTensor.AsSpan<float>()[i] = ids[i];
                output.WriteLine($"{name}: {realLength} real tokens, features {features.Shape}");
            }
            AssertIdsMatchTheReference(written);
            SafeTensorsWriter.Save(outPath, written);
        }
        finally
        {
            foreach (Tensor t in written.Values) t.Dispose();
            foreach (Tensor t in widened) t.Dispose();
        }
    }

    /// <summary>With <c>OVB_TEXT_REF</c> set, the token ids equal those diffusers' encoder received.</summary>
    private static void AssertIdsMatchTheReference(Dictionary<string, Tensor> written)
    {
        string? reference = Environment.GetEnvironmentVariable("OVB_TEXT_REF");
        if (string.IsNullOrWhiteSpace(reference))
            return;
        using CheckpointSource refSource = CheckpointSource.Open(Required("OVB_TEXT_REF", File.Exists));
        foreach (string key in new[] { "cond_ids", "uncond_ids" })
        {
            using Tensor expected = refSource.Weights[key].CastTo(DType.F32);
            Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), written[key].AsReadOnlySpan<float>().ToArray());
        }
    }

    private static bool AllFinite(ReadOnlySpan<float> values)
    {
        foreach (float v in values)
        {
            if (!float.IsFinite(v))
                return false;
        }
        return true;
    }

    /// <summary>A variable that names an existing path, or a failure naming it.</summary>
    private static string Required(string variable, Func<string, bool> orAlso) =>
        Environment.GetEnvironmentVariable(variable) is { Length: > 0 } path && (File.Exists(path) || orAlso(path))
            ? path
            : throw new InvalidOperationException($"{variable} must name an existing file or folder.");

    /// <summary>Skipped while <c>OVB_TEXT_OUT</c> is unset or an input is missing (or, with <see cref="Cuda"/>, no CUDA device
    /// opens); <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> runs it regardless, so a missing input fails.</summary>
    private sealed class TextTapFactAttribute : FactAttribute
    {
        private bool _cuda;

        public TextTapFactAttribute()
        {
            Evaluate();
        }

        /// <summary>Also skipped without a usable CUDA device.</summary>
        public bool Cuda
        {
            get => _cuda;
            set
            {
                _cuda = value;
                Evaluate();
            }
        }

        private void Evaluate()
        {
            Skip = null;
            if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1")
                return;
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("OVB_TEXT_OUT")))
                Skip = "SKIPPED: OVB_TEXT_OUT is unset; diagnostic, no features written.";
            else if (Environment.GetEnvironmentVariable("OVB_TEXT_ENCODER") is not { Length: > 0 } encoder
                || !(File.Exists(encoder) || Directory.Exists(encoder)))
                Skip = "SKIPPED: OVB_TEXT_ENCODER is unset or not an existing file or folder.";
            else if (_cuda && GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}).";
            else
                Skip = RealWeightsFactAttribute.MissingFileSkip(["OVB_TEXT_PROMPT"]);
        }
    }
}
