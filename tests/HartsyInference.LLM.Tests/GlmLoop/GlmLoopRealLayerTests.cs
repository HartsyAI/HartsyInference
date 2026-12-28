using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.DeepSeekV41;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.LLM.Transformer.Dsa;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.GlmLoop;

/// <summary>Opt-in CPU check of the original GLM-5.4 tokenizer, embedding and first dense decoder layer.</summary>
public sealed class GlmLoopRealLayerTests(ITestOutputHelper output)
{
    private const string DirectoryVariable = "HARTSY_GLM54_DIRECTORY";
    private const string FirstShard = "model-00001-of-00282.safetensors";

    [AttributeUsage(AttributeTargets.Method)]
    internal sealed class FirstLayerFactAttribute : FactAttribute
    {
        public FirstLayerFactAttribute()
        {
            string? path = Environment.GetEnvironmentVariable(DirectoryVariable);
            if (string.IsNullOrEmpty(path) || !File.Exists(Path.Combine(path, FirstShard)))
                Skip = $"Set {DirectoryVariable} to the local GLM-5.4 directory with tokenizer, chat template, config and first shard.";
        }
    }

    [FirstLayerFact]
    [Trait("Category", "Integration")]
    public void FirstDenseLayerMatchesExpandedF32Attention()
    {
        string path = Environment.GetEnvironmentVariable(DirectoryVariable)!;
        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(path, "config.json")));
        GlmLoopTextConfig text = new(config.RootElement);
        (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(path);
        (ILlmTokenizer tokenizer, IChatTemplate template) = HfChatAssets.Load(path, [154820, 154827, 154829], bos, eos, hfWhitespace: true);
        int[] ids = template.Encode(tokenizer, [new ChatMessage("user", "What is 2 + 3?")], addGenerationPrompt: true);
        // Jinja2 with HF whitespace and the release byte-level BPE tokenizer.
        int[] expected = [154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154827, 3838, 374, 220, 17, 488, 220, 18, 30, 154828, 154841];
        Assert.Equal(expected, ids);

        using CpuBackend cpu = new();
        Stopwatch elapsed = Stopwatch.StartNew();
        using GlmLoopCheckpoint source = new(ShardedSafeTensorSet.OpenFiles([Path.Combine(path, FirstShard)], new ShardSetOptions { AdviseRandom = true }));
        using Tensor embedding = source.Read("model.language_model.embed_tokens.weight");
        using Tensor hidden = new(new TensorShape(ids.Length, text.Attention.Dim), DType.F32);
        using Tensor index = IndexTensor.Rows(ids);
        RowIndexReference.Gather(hidden, embedding, index);
        DeepSeekV41RopeTable rope = DeepSeekV41RopeTable.Build(text.Attention.QkRopeDim, ids.Length, text.Theta, scaling: null);
        using GlmLoopLayer layer = new(cpu, text, 0, source, rope);
        using DsaAttentionState state = new(ids.Length, text.Attention);
        output.WriteLine($"Mapping, embedding and initialization: {elapsed.Elapsed.TotalMilliseconds:F2} ms.");
        elapsed.Restart();
        layer.Forward(hidden, 0, 0, [state], new DsaKeySelection?[1]);
        output.WriteLine($"Layer 0, {ids.Length} tokens: {elapsed.Elapsed.TotalMilliseconds:F2} ms.");
        ReadOnlySpan<float> y = hidden.AsReadOnlySpan<float>();
        Assert.Equal(ids.Length, state.Length);
        // PyTorch 2.6 CPU. All 20 positions fit within the 2,048 selected rows. Ordinary causal attention
        // over the expanded keys and values is an independent reference for this short prompt.
        ReadOnlySpan<float> first = [-0.000671857f, -0.003161279f, -0.003926087f, -0.002066708f, 0.004204226f, 0.003568413f, -0.005095043f, -0.003404349f];
        ReadOnlySpan<float> last = [0.004933673f, -0.000575529f, -0.004199396f, -0.001786979f, 0.001938633f, 0.000521007f, -0.002515929f, -0.007284773f];
        for (int i = 0; i < first.Length; i++)
        {
            Assert.InRange(Math.Abs(y[i] - first[i]), 0, 0.000001f);
            Assert.InRange(Math.Abs(y[y.Length - text.Attention.Dim + i] - last[i]), 0, 0.000001f);
        }
        double sumSquares = 0;
        foreach (float value in y) sumSquares += (double)value * value;
        Assert.InRange(Math.Abs(Math.Sqrt(sumSquares) - 2.498704), 0, 0.00002);
    }
}
