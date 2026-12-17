using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>MiniMax Music 3 moved from its own merge to the shared one. The same LoRA through the removed rules (every layer offered to the language model
/// and to the flow transformer as <c>Transformer</c> layers, a miss only a warning) and through the shared ones gives the same merged weights where the
/// LoRA reaches the transformer, and differs in the two cases the shared rules decide differently: a LoRA that reaches only the language model's weights, and one that
/// matches nothing.</summary>
public sealed class MiniMaxMusic3LoraMoveTests : IDisposable
{
    private const string Key = "layers.0.self_attn.q_proj.weight";

    private readonly string _folder = Directory.CreateTempSubdirectory("mm3-lora-move").FullName;
    private readonly CpuBackend _cpu = new();

    public void Dispose()
    {
        _cpu.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    private static Tensor Filled(float start, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = start + 0.1f * ((i * 7) % 11);
        }
        return tensor;
    }

    /// <summary>A plain PEFT adapter on <c>layers.0.self_attn.q_proj</c>, the bare name a flow transformer's LoRA uses.</summary>
    private string Adapter(string name, string module = "layers.0.self_attn.q_proj")
    {
        Dictionary<string, Tensor> tensors = new()
        {
            [$"{module}.lora_A.weight"] = Filled(0.2f, 2, 4),
            [$"{module}.lora_B.weight"] = Filled(-0.3f, 4, 2),
        };
        string path = Path.Combine(_folder, name + ".safetensors");
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        return path;
    }

    private static Dictionary<string, Tensor> Weights(string key) => new() { [key] = Filled(1f, 4, 4) };

    private MusicLoadContext Context(string path) => new()
    {
        Backend = _cpu,
        Loras = new Requests.LoraStack { Entries = [new LoraEntry { Model = path, Weight = 0.5 }] },
    };

    /// <summary>The removed merge, as it was: every layer offered to both dictionaries as Transformer layers; the count of merged weights is the result.</summary>
    private int OldRules(string path, Dictionary<string, Tensor> language, Dictionary<string, Tensor> transformer, out ModelAssets.Lora.LoraStack stack)
    {
        stack = new ModelAssets.Lora.LoraStack();
        stack.AddFromPath(path, 0.5f);
        return stack.ApplyTo(language, LoraTarget.Transformer, _cpu) + stack.ApplyTo(transformer, LoraTarget.Transformer, _cpu);
    }

    [Fact]
    public void ALoraOnTheTransformerGivesTheSameMergedWeightsOldAndNew()
    {
        string path = Adapter("dit");
        Dictionary<string, Tensor> oldLanguage = Weights("other.weight"), oldDit = Weights(Key);
        Dictionary<string, Tensor> newLanguage = Weights("other.weight"), newDit = Weights(Key);

        int merged = OldRules(path, oldLanguage, oldDit, out ModelAssets.Lora.LoraStack oldStack);
        using ModelAssets.Lora.LoraStack? newStack = MusicLoras.Merge(Context(path), "MiniMaxMusic3", null, newDit, [newLanguage]);
        using ModelAssets.Lora.LoraStack _ = oldStack;

        Assert.Equal(1, merged);
        Assert.NotNull(newStack);
        Assert.Equal(oldDit[Key].AsSpan<float>().ToArray(), newDit[Key].AsSpan<float>().ToArray());
        Assert.NotEqual(Weights(Key)[Key].AsSpan<float>().ToArray(), newDit[Key].AsSpan<float>().ToArray());
        Assert.Equal(oldLanguage["other.weight"].AsSpan<float>().ToArray(), newLanguage["other.weight"].AsSpan<float>().ToArray());
    }

    [Fact]
    public void ALoraThatMatchesNothingWasAWarningAndIsNowARefusalNamingTheFile()
    {
        string path = Adapter("nowhere", "layers.9.self_attn.q_proj");

        int merged = OldRules(path, Weights("other.weight"), Weights(Key), out ModelAssets.Lora.LoraStack oldStack);
        using ModelAssets.Lora.LoraStack _ = oldStack;
        NotSupportedException error = Assert.Throws<NotSupportedException>(
            () => MusicLoras.Merge(Context(path), "MiniMaxMusic3", null, Weights(Key), [Weights("other.weight")]));

        Assert.Equal(0, merged);
        Assert.Contains("nowhere.safetensors", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ALoraThatReachesOnlyTheLanguageModelIsMergedThereAsBefore()
    {
        // A first version of the move offered Transformer layers to the flow transformer only, and this case was refused; the merge target now lists both.
        string path = Adapter("language");
        Dictionary<string, Tensor> oldLanguage = Weights(Key), newLanguage = Weights(Key);

        int merged = OldRules(path, oldLanguage, Weights("other.weight"), out ModelAssets.Lora.LoraStack oldStack);
        using ModelAssets.Lora.LoraStack _ = oldStack;
        using ModelAssets.Lora.LoraStack? newStack = MusicLoras.Merge(Context(path), "MiniMaxMusic3", null, Weights("other.weight"), [newLanguage]);

        Assert.Equal(1, merged);
        Assert.NotNull(newStack);
        Assert.Equal(oldLanguage[Key].AsSpan<float>().ToArray(), newLanguage[Key].AsSpan<float>().ToArray());
        Assert.NotEqual(Weights(Key)[Key].AsSpan<float>().ToArray(), newLanguage[Key].AsSpan<float>().ToArray());
    }
}
