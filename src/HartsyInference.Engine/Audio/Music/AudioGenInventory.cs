using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using ShapeTable = System.Collections.Generic.Dictionary<string,
    (HartsyInference.Core.Tensors.DType Type, HartsyInference.Core.Tensors.TensorShape Shape)>;

namespace HartsyInference.Engine.Audio;

/// <summary>Three eagerly copied .bin checkpoints, including converted safetensors installed at those paths.</summary>
internal static class AudioGenInventory
{
    internal const string Medium = "facebook/audiogen-medium";
    internal const string TextRepo = "google-t5/t5-large";

    /// <summary>Resolve the same files as the runner without touching the cache or contacting a hub.</summary>
    internal static MusicGenHostProfile? ReadLocal()
    {
        string folder = AudioModelCache.RepoDirectoryPath(Medium, "music");
        string textFolder = AudioModelCache.RepoDirectoryPath(TextRepo, "music");
        string? decoder = AudioModelCache.FindLocalFile(folder, "state_dict.bin", []);
        string? codec = AudioModelCache.FindLocalFile(folder, "compression_state_dict.bin", []);
        string? text = AudioModelCache.FindLocalFile(textFolder, "pytorch_model.bin", []);
        return decoder is null || codec is null || text is null ? null : Capture(decoder, codec, text)?.Profile;
    }

    /// <summary>Only the profile survives runner construction. The tables guard this particular cold load.</summary>
    internal sealed record Snapshot(MusicGenHostProfile Profile, Source Decoder, Source Codec, Source Text);

    /// <summary>Return no inventory for files beyond the bounded legacy metadata window.</summary>
    internal static Snapshot? Capture(string decoder, string codec, string text)
    {
        try
        {
            Source decoderFile = new(decoder);
            Source codecFile = new(codec);
            Source textFile = new(text);
            MusicGenHostProfile? profile = Measure(decoderFile.Shapes, codecFile.Shapes, textFile.Shapes);
            return profile is null ? null : new Snapshot(profile, decoderFile, codecFile, textFile);
        }
        catch (Exception ex) when (ex is InvalidOperationException or IndexOutOfRangeException or ArgumentOutOfRangeException
            or NotSupportedException)
        {
            return null;
        }
    }

    /// <summary>Bind the admitted tensor table to the resolved file, including cache links to converted weights.</summary>
    internal sealed class Source
    {
        private readonly string _path;
        private readonly (string Target, long Length, DateTime Written) _stamp;
        internal ShapeTable Shapes { get; }

        internal Source(string path)
        {
            _path = path;
            _stamp = Stamp();
            Shapes = Header(_stamp.Target);
            VerifyStamp();
        }

        private (string Target, long Length, DateTime Written) Stamp()
        {
            FileInfo file = new(FileSystemPathIdentity.Canonicalize(_path));
            return (file.FullName, file.Length, file.LastWriteTimeUtc);
        }

        private static InvalidDataException Changed() =>
            new("An AudioGen checkpoint changed after memory planning. Retry the request with stable files.");

        private void VerifyStamp()
        {
            if (Stamp() != _stamp) throw Changed();
        }

        private void Verify<T>(Dictionary<string, T> table, Func<T, (DType Type, TensorShape Shape)> describe)
        {
            VerifyStamp();
            if (table.Count != Shapes.Count) throw Changed();
            foreach ((string name, T value) in table)
            {
                if (!Shapes.TryGetValue(name, out (DType Type, TensorShape Shape) expected) || expected != describe(value))
                    throw Changed();
            }
        }

        /// <summary>Recheck before the first eager copy and before accepting the materialized tensors for conversion.</summary>
        internal Dictionary<string, Tensor> Open(LoadScope owner, CancellationToken cancel)
        {
            cancel.ThrowIfCancellationRequested();
            VerifyStamp();
            // Keep a read share across both path-based readers. A replacement can preserve file size and timestamp.
            using FileStream guard = File.OpenRead(_stamp.Target);
            Verify(Header(_stamp.Target), static entry => entry);
            cancel.ThrowIfCancellationRequested();
            // The three .bin sources always own their copies, even if a link target ends in .safetensors.
            AnyFormatCheckpointLoader loader = owner.Add(new AnyFormatCheckpointLoader());
            loader.Load(_stamp.Target);
            Dictionary<string, Tensor> raw = loader.GetAllTensors();
            Verify(raw, static tensor => (tensor.DType, tensor.Shape));
            cancel.ThrowIfCancellationRequested();
            return raw;
        }
    }

    private static ShapeTable Header(string path)
    {
        if (AnyFormatCheckpointLoader.IsSafeTensors(path))
            return SafeTensorHeaderReader.Read(path).Tensors.ToDictionary(pair => pair.Key, pair => (pair.Value.DType, pair.Value.Shape));
        using PytorchPickleLoader loader = new();
        bool zip = PytorchPickleLoader.IsZipCheckpoint(path);
        if (zip) loader.OpenLazy(path);
        IReadOnlyDictionary<string, PytorchTensorDescriptor> table = zip ? loader.Descriptors : PytorchPickleLoader.InspectLegacy(path);
        return table.ToDictionary(pair => pair.Key, pair => (pair.Value.DType, pair.Value.Shape));
    }

    /// <summary>Count every eager name, including aliases and unused T5 decoder tensors retained by the loaders.</summary>
    internal static MusicGenHostProfile? Measure(ShapeTable decoder, ShapeTable codec, ShapeTable text)
    {
        MusicGenConfig config = MusicGenConfig.AudioGen;
        int h = config.Hidden;
        if (!decoder.TryGetValue("out_norm.weight", out (DType Type, TensorShape Shape) norm) || norm.Shape != new TensorShape(h)
            || !decoder.ContainsKey($"transformer.layers.{config.NumLayers - 1}.self_attn.in_proj_weight")
            || !decoder.ContainsKey("emb.0.weight")
            || !decoder.TryGetValue("condition_provider.conditioners.description.output_proj.weight", out (DType, TensorShape Shape) proj)
            || proj.Shape != new TensorShape(h, config.TextDim)
            || !text.TryGetValue("encoder.final_layer_norm.weight", out (DType, TensorShape Shape) textNorm)
            || textNorm.Shape != new TensorShape(config.TextDim)
            || text.Keys.Any(key => key.StartsWith("text_encoder.", StringComparison.Ordinal))
            || codec.Keys.Any(key => key.StartsWith("audio_encoder.", StringComparison.Ordinal))) return null;

        long owned = 0, cast = 0;
        foreach ((string key, (DType type, TensorShape shape)) in decoder)
        {
            if (type != DType.F16 && type != DType.BF16 && type != DType.F32) return null;
            long bytes = Tensor.ComputeByteSize(shape, type);
            owned = checked(owned + bytes);
            if (key.StartsWith("transformer.layers.", StringComparison.Ordinal)
                && (key.EndsWith(".self_attn.in_proj_weight", StringComparison.Ordinal)
                    || key.EndsWith(".cross_attention.in_proj_weight", StringComparison.Ordinal)))
            {
                if (shape != new TensorShape(3 * h, h)) return null;
                owned = checked(owned + bytes);
            }
            else if (type != DType.F32 && MusicGenCheckpointConverter.MapAudioCraftDecoderKey(key) is string mapped)
            {
                if (!MusicGenCheckpointConverter.IsGpuMatmulWeight(mapped))
                    owned = checked(owned + Tensor.ComputeByteSize(shape, DType.F32));
            }
        }
        // LinearTransB widens one projection per call. All decoder rows share that temporary.
        for (int i = 0; i < config.NumLayers; i++)
        {
            if (NeedsCast($"transformer.layers.{i}.linear1.weight", config.FfnDim, h)
                || NeedsCast($"transformer.layers.{i}.linear2.weight", h, config.FfnDim))
            {
                cast = checked((long)config.FfnDim * h * sizeof(float));
                break;
            }
        }
        bool NeedsCast(string key, int rows, int columns) =>
            decoder.TryGetValue(key, out (DType Type, TensorShape Shape) projection) && projection.Type != DType.F32
            && projection.Shape == new TensorShape(rows, columns);

        foreach ((string name, (DType type, TensorShape shape)) in text)
        {
            owned = checked(owned + Tensor.ComputeByteSize(shape, type));
            if (type != DType.F32 && !MusicGenCheckpointConverter.IsGpuMatmulWeight(name))
                owned = checked(owned + Tensor.ComputeByteSize(shape, DType.F32));
        }
        foreach ((DType type, TensorShape shape) in codec.Values)
            owned = checked(owned + Tensor.ComputeByteSize(shape, type));
        ShapeTable converted = MusicGenCheckpointConverter.ConvertEnCodec(codec);
        foreach ((DType type, TensorShape shape) in converted.Values)
            if (type != DType.F32) owned = checked(owned + Tensor.ComputeByteSize(shape, DType.F32));
        MusicGenHostProfile? profile = MusicGenHostProfile.FromCodec(0, codec.ToDictionary(p => p.Key, p => p.Value.Shape), audioGen: true);
        return profile is null ? null : profile with { MaterializedBytes = owned, DecoderCastBytes = cast };
    }

    /// <summary>Track all native split rows and widened tensors independently of the raw checkpoint handles.</summary>
    internal static Dictionary<string, Tensor> PrepareDecoder(Dictionary<string, Tensor> raw, LoadScope owner) =>
        MusicGenCheckpointConverter.ConvertAudioCraftDecoder(raw, castToF32: true, own: tensor => owner.Add(tensor));

    /// <summary>Convert only routed tensors. Keep native T5 projections for the backend's per-call widening.</summary>
    internal static Dictionary<string, Tensor> PrepareTower(Dictionary<string, Tensor> raw, LoadScope owner, bool text)
    {
        Dictionary<string, Tensor> weights = text
            ? MusicGenCheckpointConverter.MapTextEncoderWeights(raw)
            : MusicGenCheckpointConverter.MapEnCodecWeights(raw);
        foreach ((string key, Tensor value) in weights)
        {
            if (value.DType == DType.F32 || text && MusicGenCheckpointConverter.IsGpuMatmulWeight(key)) continue;
            weights[key] = owner.Add(value.CastTo(DType.F32));
        }
        return weights;
    }
}
