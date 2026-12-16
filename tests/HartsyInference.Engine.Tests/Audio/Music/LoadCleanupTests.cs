using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>A load that fails partway frees what it built. The scope's test seam names every part it freed; a checkpoint it freed
/// can be deleted again, which on Windows needs its mapping gone.</summary>
public sealed class LoadCleanupTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("load-cleanup").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    /// <summary>A real safetensors file of one-float tensors under the given names.</summary>
    private string Safetensors(string name, params string[] keys)
    {
        string header = "{" + string.Join(",", keys.Select((key, i) => $"\"{key}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{i * 4},{(i + 1) * 4}]}}")) + "}";
        byte[] json = System.Text.Encoding.UTF8.GetBytes(header);
        using FileStream file = File.Create(Path.Combine(_folder, name));
        file.Write(BitConverter.GetBytes((long)json.Length));
        file.Write(json);
        file.Write(new byte[keys.Length * 4]);
        return file.Name;
    }

    [Fact]
    public async Task AYue2CheckpointThatIsMissingItsStacksIsClosedAgainWhenTheLoadFails()
    {
        string path = Safetensors("yue2.safetensors", "text_encoders.yue2_tokenizer_json", "model.diffusion_model.vae2llm.weight",
            "model.diffusion_model.llm2vae.weight", "model.diffusion_model.latent_pos_embed.pe", "model.diffusion_model.time_embedder.mlp.0.weight");
        using CpuBackend cpu = new();
        List<IDisposable> freed = [];
        LoadScope.Freed.Value = freed.Add;

        await Assert.ThrowsAsync<InvalidOperationException>(() => Yue2MusicModel.Descriptor.LoadAsync(
            new MusicLoadContext { Backend = cpu },
            AudioModelSelector.Parse(new ModelSpec { Requested = "yue2", Modality = Modality.Music, LocalPath = path }),
            CancellationToken.None));

        Assert.Contains(freed, part => part is CheckpointSource);
        File.Delete(path);
        Assert.False(File.Exists(path));
    }

    /// <summary>The file has a whole tiny language model but not the second tokenizer, so the load fails after that model was built.</summary>
    [Fact]
    public void AnAceMusicFlashFileWithoutItsSecondTokenizerFreesTheLanguageModelItBuilt()
    {
        const string prefix = "text_encoders.lm";
        const int width = 8, positions = 64;
        string[] specials = ["<|endoftext|>", "<|im_end|>", "</think>", .. Enumerable.Range(0, 32_768).Select(code => $"<|{code:D5}|>")];
        Random random = new(1);
        Dictionary<string, Tensor> weights = [];
        TinyQwen35Weights.AddTrunk(weights, $"{prefix}.layers", $"{prefix}.norm.weight", width, 24, seed: 2);
        weights[$"{prefix}.embed_tokens.weight"] = TinyQwen35Weights.Random(random, TinyTokenizerJson.Bytes + specials.Length, width);
        weights[$"{prefix}.projection.weight"] = TinyQwen35Weights.Random(random, width, width);
        weights[$"{prefix}.scale"] = TinyQwen35Weights.Random(random, width);
        weights[$"{prefix}.decay"] = TinyQwen35Weights.Random(random, width);
        weights[$"{prefix}.initial_state.weight"] = TinyQwen35Weights.Random(random, positions, width);
        weights["model.diffusion_model.target_proj.weight"] = TinyQwen35Weights.Random(random, 1);
        byte[] json = TinyTokenizerJson.Build(specials);
        Tensor tokenizer = weights["text_encoders.ace_lm_tokenizer_json"] = new Tensor(new TensorShape(json.Length), DType.U8);
        json.CopyTo(tokenizer.AsSpan<byte>());
        string path = Path.Combine(_folder, "ace.safetensors");
        SafeTensorsWriter.Save(path, weights);
        foreach (Tensor tensor in weights.Values) tensor.Dispose();
        using CpuBackend cpu = new();
        List<IDisposable> freed = [];
        LoadScope.Freed.Value = freed.Add;

        InvalidDataException error = Assert.Throws<InvalidDataException>(() =>
        {
            using LoadScope scope = new();
            AceFlashMusicModel.LoadComfy(path, cpu, scope);
        });

        Assert.Contains("ace_dit_tokenizer_json", error.Message);
        Assert.Contains(freed, part => part is AceFlashLanguageModel);
        Assert.IsType<CheckpointSource>(freed[^1]);
        File.Delete(path);
    }

    [Fact]
    public void AStableAudioBuildThatFailsOnItsWeightsFreesTheDitItBuilt()
    {
        using CpuBackend cpu = new();
        List<IDisposable> freed = [];
        LoadScope.Freed.Value = freed.Add;

        Assert.ThrowsAny<Exception>(() => StableAudioMusicModel.BuildSmall(
            cpu, new Dictionary<string, Tensor>(), new Dictionary<string, Tensor>(), new Dictionary<string, Tensor>()));

        Assert.Contains(freed, part => part is StableAudioDit);
    }
}
