using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>YuE2 reads the request's LoRAs when it loads: through the shared resolver and merge, into the language stack and the acoustic stack at their own
/// strengths, before the weights are prepared; a strength of zero loads the plain model; a LoRA that matches nothing is an error naming the file; and a
/// load that fails afterwards frees the stack, so the file can be deleted again.</summary>
public sealed class Yue2LoraLoadTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("yue2-lora-load").FullName;
    private readonly CpuBackend _cpu = new();

    public void Dispose()
    {
        _cpu.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    private string Adapter(string name, bool language, bool acoustic, int layer = 0) => Yue2TinyLora.Write(_folder, name, language, acoustic, layer);

    private static LoraStack Stack(params LoraEntry[] entries) => new() { Entries = entries };

    private MusicLoadContext Context(LoraStack? loras) => new() { Backend = _cpu, Loras = loras };

    private static Yue2Weights Weights(Yue2Config config)
    {
        Dictionary<string, Tensor> vae = TinyOobleck.Weights(DType.F32, inputChannels: config.LatentDim);
        return new Yue2Weights(TinyYue2.ArWeights(config.Ar), TinyYue2.AcousticWeights(config), vae, TinyYue2.TokenizerJson(), []);
    }

    private IMusicRunner Load(LoraStack? loras)
    {
        Yue2Config config = TinyYue2.Config;
        using LoadScope scope = new();
        return Yue2MusicModel.Build(Context(loras), scope, null, Weights(config), config, TinyOobleck.ConfigWith(4, config.LatentDim));
    }

    private float[] Song(LoraStack? loras)
    {
        using IMusicRunner runner = Load(loras);
        MusicRequest request = new()
        {
            Prompt = "la", Genre = "pop", Yue2Cot = "off", CfgScale = 1, Seed = 5, Duration = 0.2, InferSteps = 2, Yue2MinTokens = 0,
        };
        return runner.Synthesize(_cpu, request, null, CancellationToken.None).Left;
    }

    [Fact]
    public void ALoraChangesTheSongOfEachStackItTargetsAndBothTogetherChangeItAgain()
    {
        float[] plain = Song(null);
        LoraEntry language = new() { Model = Adapter("language", language: true, acoustic: false) };
        LoraEntry acoustic = new() { Model = Adapter("acoustic", language: false, acoustic: true) };

        float[] languageOnly = Song(Stack(language));
        float[] acousticOnly = Song(Stack(acoustic));
        float[] both = Song(Stack(language, acoustic));

        Assert.NotEmpty(plain);
        Assert.NotEqual(plain, languageOnly);
        Assert.NotEqual(plain, acousticOnly);
        Assert.NotEqual(languageOnly, both);
        Assert.NotEqual(acousticOnly, both);
        // The file's name picks the stack: a language adapter never touches the acoustic stack.
        Assert.NotEqual(languageOnly, acousticOnly);
    }

    [Fact]
    public void AStrengthOfZeroGivesTheBaseSamplesBitForBit()
    {
        LoraEntry zero = new() { Model = Adapter("both", language: true, acoustic: true), Weight = 0 };

        float[] plain = Song(null);
        float[] zeroed = Song(Stack(zero));

        Assert.Equal(plain, zeroed);
        Assert.Equal(Context(null).CacheSuffix(), Context(Stack(zero)).CacheSuffix());
    }

    [Fact]
    public void TheTextEncoderStrengthRulesTheLanguageStackAndTheModelStrengthTheAcousticOne()
    {
        string both = Adapter("both", language: true, acoustic: true);
        float[] plain = Song(null);
        float[] full = Song(Stack(new LoraEntry { Model = both, Weight = 1, TextEncoderWeight = 1 }));
        float[] languageOff = Song(Stack(new LoraEntry { Model = both, Weight = 1, TextEncoderWeight = 0 }));
        float[] acousticOff = Song(Stack(new LoraEntry { Model = both, Weight = 0, TextEncoderWeight = 1 }));

        // With the language side off only the acoustic stack moves, and the other way round: the two differ from each other, from the full run and from the plain one.
        Assert.Equal(4, new[] { plain, full, languageOff, acousticOff }.Select(Hash).Distinct().Count());

        // A language-only adapter at model strength 1 and text-encoder strength 0 changes nothing: the samples are the base model's.
        string languageAlone = Adapter("language", language: true, acoustic: false);
        Assert.Equal(plain, Song(Stack(new LoraEntry { Model = languageAlone, Weight = 1, TextEncoderWeight = 0 })));

        // The same adapter written for one stack reproduces those partial runs exactly.
        string languageOnly = Adapter("language", language: true, acoustic: false);
        string acousticOnly = Adapter("acoustic", language: false, acoustic: true);
        Assert.Equal(acousticOff, Song(Stack(new LoraEntry { Model = languageOnly, Weight = 0, TextEncoderWeight = 1 })));
        Assert.Equal(languageOff, Song(Stack(new LoraEntry { Model = acousticOnly, Weight = 1, TextEncoderWeight = 0 })));
    }

    private static string Hash(float[] samples) => Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(samples.AsSpan())));

    [Fact]
    public void ABareStyleLoraSavedForAnotherModelEndsInAnErrorNamingTheFileNotInASilentNoOp()
    {
        // The Qwen-style spelling YuE2's native files use, at a hidden size this model does not have: every pair misses on shape.
        Dictionary<string, Tensor> tensors = new()
        {
            ["layers.0.self_attn.q_proj.lora_A"] = Yue2TinyLora.From(new float[2 * 12], 2, 12),
            ["layers.0.self_attn.q_proj.lora_B"] = Yue2TinyLora.From(new float[12 * 2], 12, 2),
        };
        string path = Path.Combine(_folder, "qwen-other-size.safetensors");
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor tensor in tensors.Values) tensor.Dispose();

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => Load(Stack(new LoraEntry { Model = path })));

        Assert.Contains("qwen-other-size.safetensors", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ALoraThatMatchesNothingIsAnErrorNamingTheFileAndTheFileCanBeDeletedAfterwards()
    {
        string path = Adapter("elsewhere", language: true, acoustic: true, layer: 9);

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => Load(Stack(new LoraEntry { Model = path })));

        Assert.Contains("elsewhere.safetensors", error.Message, StringComparison.Ordinal);
        File.Delete(path);
        Assert.False(File.Exists(path));
    }

    [Fact]
    public void ALoadThatFailsAfterTheMergeFreesTheStackAndEverythingBuiltAfterIt()
    {
        string path = Adapter("both", language: true, acoustic: true);
        Yue2Config config = TinyYue2.Config;
        Yue2Weights weights = Weights(config);
        // The acoustic stack is built after the merge and refuses a checkpoint without its time embedder.
        weights.Nar.Remove("time_embedder.mlp.0.weight");
        List<IDisposable> freed = [];
        LoadScope.Freed.Value = freed.Add;

        Assert.ThrowsAny<Exception>(() =>
        {
            using LoadScope scope = new();
            Yue2MusicModel.Build(Context(Stack(new LoraEntry { Model = path })), scope, null, weights, config, TinyOobleck.ConfigWith(4, config.LatentDim));
        });

        Assert.Contains(freed, part => part is HartsyInference.ModelAssets.Lora.LoraStack);
        Assert.Contains(freed, part => part is Yue2ArLm);
        Assert.Contains(freed, part => part is Yue2AcousticTransformer);
        // The adapter's mapping is closed with the stack: on Windows an open one cannot be deleted.
        File.Delete(path);
        Assert.False(File.Exists(path));
    }

    [Fact]
    public void ARunnerKeepsTheStackUntilItIsDisposed()
    {
        string path = Adapter("both", language: true, acoustic: true);
        IMusicRunner runner = Load(Stack(new LoraEntry { Model = path }));

        Assert.Throws<IOException>(() => File.Delete(path));
        runner.Dispose();
        File.Delete(path);
        Assert.False(File.Exists(path));
    }
}
