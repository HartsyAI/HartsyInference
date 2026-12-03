using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The prompt the layerwise reference rendered and tokenized (<c>tools/sensenova_loop/real_checkpoint_reference.py</c>: the HF tokenizer and the
/// checkpoint's own chat template, thinking off) against the engine as the service builds it: the chat template and tokenizer read from the GGUF's own
/// metadata (<see cref="GgufLanguageModel.BuildTemplate"/>, <see cref="GgufLanguageModel.BuildTokenizer"/>) must encode the same message to the same ids.
/// Metadata only, no GPU. Variables: <c>SENSENOVA_LOOP_GGUF</c> and <c>SENSENOVA_LOOP_REFERENCE</c> (<c>reference_bf16.safetensors</c>, with its json beside it).</summary>
[Trait("Category", "Integration")]
public sealed unsafe class SenseNovaLoopRealTokenizerTests(ITestOutputHelper output)
{
    [RealWeightsFact("SENSENOVA_LOOP_GGUF", "SENSENOVA_LOOP_REFERENCE")]
    public void GgufEmbeddedTemplateAndTokenizer_EncodeThePromptToTheReferenceIds()
    {
        string referencePath = Environment.GetEnvironmentVariable("SENSENOVA_LOOP_REFERENCE")!;
        int[] want;
        using (SafeTensorsLoader loader = new())
        {
            loader.Load(referencePath);
            Tensor ids = loader.GetTensor("input_ids");
            want = new ReadOnlySpan<int>((void*)ids.DataPointer, (int)ids.ElementCount).ToArray();
        }
        string rendered = JsonDocument.Parse(File.ReadAllText(Path.ChangeExtension(referencePath, ".json"))).RootElement.GetProperty("rendered_prompt").GetString()!;
        const string userOpen = "<|im_start|>user\n", userClose = "<|im_end|>\n<|im_start|>assistant";
        string userText = rendered[(rendered.IndexOf(userOpen, StringComparison.Ordinal) + userOpen.Length)..rendered.LastIndexOf(userClose, StringComparison.Ordinal)];

        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(Environment.GetEnvironmentVariable("SENSENOVA_LOOP_GGUF")!);
        ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(handle.Metadata);
        IChatTemplate template = GgufLanguageModel.BuildTemplate(handle.Metadata, tokenizer);
        Assert.NotEqual("chatml", template.Name);   // the embedded Jinja template compiled, not the ChatML fallback
        int[] got = template.Encode(tokenizer, [new ChatMessage("user", userText)], addGenerationPrompt: true, enableThinking: false);
        int first = Enumerable.Range(0, Math.Min(want.Length, got.Length)).Cast<int?>().FirstOrDefault(i => want[i!.Value] != got[i.Value]) ?? Math.Min(want.Length, got.Length);
        output.WriteLine($"template {template.Name}; reference {want.Length} ids, engine {got.Length} ids; first difference at {first}");
        Assert.Equal(want, got);
    }
}
