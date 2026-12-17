using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Audio.Models.Haru;

/// <summary>The Haru-122B GGUF release opened as the pipeline reads it: the Qwen3.5 mixture-of-experts trunk from its (possibly split)
/// GGUF, and everything else (the MeanFlow head, the audio projectors, the codec, the latent scale and bias) from safetensors files.
/// The trunk's layer count, expert count and quantization come from the GGUF, so a pruned release needs no other file to say how many
/// experts it kept.</summary>
internal sealed class HaruGgufCheckpoint : IDisposable
{
    private readonly List<SafeTensorsLoader> _loaders;
    private Qwen35Model? _trunk;

    private HaruGgufCheckpoint(Qwen35Model trunk, List<SafeTensorsLoader> loaders, Dictionary<string, Tensor> speech)
    {
        _trunk = trunk;
        _loaders = loaders;
        Speech = speech;
    }

    /// <summary>The tensors of the safetensors files, by name: <c>head.*</c>, <c>model_audio_proj.*</c>, <c>user_audio_proj.*</c>,
    /// <c>codec.*</c>, <c>latent_scale</c> and <c>latent_bias</c>. They stay valid until this is disposed.</summary>
    internal IReadOnlyDictionary<string, Tensor> Speech { get; }

    /// <summary>Opens the trunk from <paramref name="ggufPath"/> (the first part of a split file) and maps <paramref name="speechFiles"/>.
    /// <paramref name="dequantizeToF32"/> expands every quantized trunk weight to F32 at load, which the CPU backend needs and which applies the
    /// per-expert output scales of an NVFP4 file; a backend that multiplies by quantized weights leaves it off.</summary>
    internal static HaruGgufCheckpoint Open(string ggufPath, IReadOnlyList<string> speechFiles, int capacity, bool dequantizeToF32)
    {
        ArgumentException.ThrowIfNullOrEmpty(ggufPath);
        ArgumentNullException.ThrowIfNull(speechFiles);
        List<SafeTensorsLoader> loaders = [];
        Dictionary<string, Tensor> speech = new(StringComparer.Ordinal);
        Qwen35Model? trunk = null;
        try
        {
            foreach (string file in speechFiles)
            {
                SafeTensorsLoader loader = new();
                loaders.Add(loader);
                loader.Load(file);
                foreach (KeyValuePair<string, Tensor> entry in loader.GetAllTensors())
                {
                    if (!speech.TryAdd(entry.Key, entry.Value))
                    {
                        throw new InvalidDataException($"'{entry.Key}' is in more than one of the Haru speech files.");
                    }
                }
            }
            trunk = Qwen35Model.Load(ggufPath, capacity, dequantizeToF32);
            return new HaruGgufCheckpoint(trunk, loaders, speech);
        }
        catch
        {
            trunk?.Dispose();
            foreach (SafeTensorsLoader loader in loaders)
            {
                loader.Dispose();
            }
            throw;
        }
    }

    /// <summary>The trunk's GGUF metadata (its tokenizer among it); valid until the trunk is taken.</summary>
    internal GgufMetadata Metadata => (_trunk ?? throw new InvalidOperationException("The trunk was already taken.")).Metadata;

    /// <summary>The trunk, handed to the language model that disposes it. Taken once.</summary>
    internal Qwen35Model TakeTrunk()
    {
        Qwen35Model trunk = _trunk ?? throw new InvalidOperationException("The trunk was already taken.");
        _trunk = null;
        return trunk;
    }

    public void Dispose()
    {
        _trunk?.Dispose();
        _trunk = null;
        foreach (SafeTensorsLoader loader in _loaders)
        {
            loader.Dispose();
        }
    }
}
