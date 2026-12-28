using System.Text.Json;
using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Onnx;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio;

/// <summary>Local Piper checkpoint load costs. This covers the voice loader, before the
/// synthesizer binds the weights, widens any half projections or allocates utterance state.</summary>
internal static class PiperWeightInventory
{
    internal static AudioLoadProfile? Read(string variant) =>
        ReadLocal(AudioModelCache.RepoDirectoryPath(PiperModel.Descriptor.ResolveRepo(variant), "tts"), variant);

    /// <summary>Only inspect an already installed voice and its matching configuration. Neither
    /// a missing directory nor an unresolved stand-in should trigger any cache maintenance.</summary>
    internal static AudioLoadProfile? ReadLocal(string directory, string variant)
    {
        try
        {
            string stem = PiperPipeline.VoiceRepoPath(PiperModel.ResolveVoice(variant));
            string? config = AudioModelCache.FindLocalFile(directory, stem + ".onnx.json", []);
            if (config is null || LinkedFileLength.OrZero(config) == 0) return null;
            string? path = AudioModelCache.FindLocalFile(directory, stem + ".onnx", []);
            if (path is null || LinkedFileLength.OrZero(path) == 0) return null;
            if (!AnyFormatCheckpointLoader.IsSafeTensors(path)) return ReadOnnx(path);

            // The converted file retains its .onnx name. SafeTensorsLoader borrows its storage.
            SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
            if (header.Tensors.Count == 0 || header.Tensors.Values.Any(static t =>
                t.DType != DType.F32 || t.ByteLength == 0 || t.Name.EndsWith(".weight_g", StringComparison.Ordinal)
                || t.Name.EndsWith(".weight_v", StringComparison.Ordinal))) return null;
            return new AudioLoadProfile(header.FileLength, 0, 0, 0);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException or JsonException
            or HartsyInferenceException or NotSupportedException or ArgumentException or OverflowException or InvalidOperationException
            or IndexOutOfRangeException)
        {
            return null;
        }
    }

    private static unsafe AudioLoadProfile? ReadOnnx(string path)
    {
        // Parse skips raw_data. Only the actual loader reads the source into a managed byte[]
        // and holds that array through its last native initializer copy.
        using MmapHandle file = MmapHandle.OpenRead(path);
        if (file.ByteLength > Array.MaxLength) return null;
        int length = checked((int)file.ByteLength);
        OnnxModel model = OnnxModel.Parse(new ReadOnlySpan<byte>(file.BasePointer, length));
        HashSet<string> names = new(StringComparer.Ordinal);
        long owned = 0;
        foreach (OnnxTensor tensor in model.Initializers)
        {
            if (OnnxWeightLoader.InitializerLayout(tensor, length) is null) continue;
            if (string.IsNullOrEmpty(tensor.Name) || !names.Add(tensor.Name)) return null;
            owned = checked(owned + tensor.RawLength);
        }
        return owned == 0 ? null : new AudioLoadProfile(0, owned, 0, 0) { SourceBufferBytes = length };
    }
}
