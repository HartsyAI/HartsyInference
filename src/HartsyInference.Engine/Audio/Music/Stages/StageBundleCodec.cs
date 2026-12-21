using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio;

/// <summary>Writes and reads a stage bundle: one safetensors file with the arrays as tensors and everything else as JSON notes in its metadata. The reader checks the format,
/// the family, every hash, every type and shape, and the family's own content rules before it hands anything out, and names what is wrong.</summary>
internal static class StageBundleCodec
{
    /// <summary>The format this engine writes and reads.</summary>
    internal const int CurrentVersion = 1;

    private const string Prefix = "hartsy.stages.";
    private const string VersionKey = Prefix + "version", FamilyKey = Prefix + "family", EngineKey = Prefix + "engine", CheckpointKey = Prefix + "checkpoint",
        RequestKey = Prefix + "request", ScoreKey = Prefix + "score", LimitsKey = Prefix + "limits", HeldKey = Prefix + "held", HashesKey = Prefix + "hashes";
    private const string ScoreHashName = "score";

    /// <summary>The bundle for <paramref name="bundle"/>, laid out by <paramref name="schema"/>.</summary>
    internal static byte[] Write(StageSchema schema, StageBundle bundle)
    {
        ArgumentNullException.ThrowIfNull(schema);
        ArgumentNullException.ThrowIfNull(bundle);
        StageOutputs outputs = bundle.Outputs;
        List<StageArraySpec> specs = HeldSpecs(schema, outputs.Held, out List<StageOutput> held);
        List<SafeTensorsBlobEntry> entries = [];
        SortedDictionary<string, string> hashes = new(StringComparer.Ordinal);
        foreach (StageArraySpec spec in specs)
        {
            StageArray array = outputs.Arrays.TryGetValue(spec.Name, out StageArray? found)
                ? found : throw new ArgumentException($"The outputs have no array '{spec.Name}'.", nameof(bundle));
            entries.Add(new SafeTensorsBlobEntry(spec.Name, array.DType, array.Shape, array.Data));
            hashes[spec.Name] = Hash(array.Data);
        }
        if (held.Any(output => output.CarriesScore))
        {
            hashes[ScoreHashName] = Hash(Encoding.UTF8.GetBytes(outputs.ScoreText ?? string.Empty));
        }
        Dictionary<string, string> metadata = new(StringComparer.Ordinal)
        {
            [VersionKey] = bundle.FormatVersion.ToString(CultureInfo.InvariantCulture),
            [FamilyKey] = bundle.Family,
            [EngineKey] = bundle.EngineVersion,
            [CheckpointKey] = JsonSerializer.Serialize(bundle.Checkpoint, StageBundleJsonContext.Default.CheckpointIdentity),
            [RequestKey] = JsonSerializer.Serialize(new Dictionary<string, string>(bundle.Request), StageBundleJsonContext.Default.DictionaryStringString),
            [LimitsKey] = JsonSerializer.Serialize(new Dictionary<string, string>(outputs.Limits), StageBundleJsonContext.Default.DictionaryStringString),
            [HeldKey] = JsonSerializer.Serialize(outputs.Held.ToArray(), StageBundleJsonContext.Default.StringArray),
            [HashesKey] = JsonSerializer.Serialize(new Dictionary<string, string>(hashes), StageBundleJsonContext.Default.DictionaryStringString),
        };
        if (held.Any(output => output.CarriesScore)) metadata[ScoreKey] = outputs.ScoreText ?? string.Empty;
        return SafeTensorsBlob.Write(entries, metadata);
    }

    /// <summary>The bundle in <paramref name="bytes"/>, checked against <paramref name="schema"/>.</summary>
    /// <exception cref="StageBundleException">The bytes are damaged, made by another family or format, or hold something the family cannot continue from.</exception>
    internal static StageBundle Read(StageSchema schema, ReadOnlyMemory<byte> bytes)
    {
        ArgumentNullException.ThrowIfNull(schema);
        SafeTensorsBlobContents blob;
        try
        {
            blob = SafeTensorsBlob.Read(bytes, new SafeTensorsBlobLimits(schema.MaxBytes), "The stage bundle");
        }
        catch (HartsyInferenceException ex)
        {
            throw new StageBundleException($"The stage bundle cannot be read as a safetensors file: {ex.Message}");
        }
        IReadOnlyDictionary<string, string> notes = blob.Metadata;
        int version = int.TryParse(Note(notes, VersionKey), NumberStyles.None, CultureInfo.InvariantCulture, out int parsed)
            ? parsed : throw new StageBundleException($"The stage bundle's '{VersionKey}' is not a number.");
        if (version != CurrentVersion)
        {
            throw new StageBundleException($"The stage bundle is format {version}; this engine reads format {CurrentVersion}.");
        }
        string family = Note(notes, FamilyKey);
        if (!string.Equals(family, schema.Family, StringComparison.Ordinal))
        {
            throw new StageBundleException($"The stage bundle was made by the '{family}' family, not '{schema.Family}'.");
        }
        CheckpointIdentity checkpoint = Json(notes, CheckpointKey, StageBundleJsonContext.Default.CheckpointIdentity);
        Dictionary<string, string> request = Json(notes, RequestKey, StageBundleJsonContext.Default.DictionaryStringString);
        Dictionary<string, string> limits = Json(notes, LimitsKey, StageBundleJsonContext.Default.DictionaryStringString);
        Dictionary<string, string> hashes = Json(notes, HashesKey, StageBundleJsonContext.Default.DictionaryStringString);
        string[] heldNames = Json(notes, HeldKey, StageBundleJsonContext.Default.StringArray);
        foreach (string name in request.Keys)
        {
            if (!MusicRequestFields.IsKnown(name)) throw new StageBundleException($"The stage bundle's request holds '{name}', which is not a setting this engine knows.");
        }
        CheckHeld(schema, heldNames);
        List<StageArraySpec> specs = HeldSpecs(schema, heldNames, out List<StageOutput> held);
        foreach (string name in blob.Names)
        {
            if (specs.All(spec => spec.Name != name)) throw new StageBundleException($"The stage bundle holds an array '{name}' that its stages do not have.");
        }
        Dictionary<string, StageArray> arrays = new(StringComparer.Ordinal);
        foreach (StageArraySpec spec in specs)
        {
            if (!blob.TryGet(spec.Name, out SafeTensorDescriptor descriptor)) throw new StageBundleException($"The stage bundle has no array '{spec.Name}'.");
            if (descriptor.DType != spec.DType || descriptor.Shape.Rank != spec.Rank)
            {
                throw new StageBundleException($"The array '{spec.Name}' is {descriptor.DType.Name} of rank {descriptor.Shape.Rank}; it must be {spec.DType.Name} of rank {spec.Rank}.");
            }
            byte[] data = blob.Data(spec.Name).ToArray();
            if (!hashes.TryGetValue(spec.Name, out string? expected) || !string.Equals(expected, Hash(data), StringComparison.Ordinal))
            {
                throw new StageBundleException($"The array '{spec.Name}' does not match its hash: the bundle was changed or damaged.");
            }
            arrays[spec.Name] = new StageArray(descriptor.DType, [.. Enumerable.Range(0, descriptor.Shape.Rank).Select(d => descriptor.Shape[d])], data);
        }
        string? scoreText = null;
        if (held.Any(output => output.CarriesScore))
        {
            scoreText = Note(notes, ScoreKey);
            if (!hashes.TryGetValue(ScoreHashName, out string? expected) || !string.Equals(expected, Hash(Encoding.UTF8.GetBytes(scoreText)), StringComparison.Ordinal))
            {
                throw new StageBundleException("The score text does not match its hash: the bundle was changed or damaged.");
            }
        }
        StageOutputs outputs = new(heldNames, scoreText, arrays, limits);
        if (schema.CheckContent(outputs) is { } problem) throw new StageBundleException($"The stage bundle cannot be used: {problem}");
        return new StageBundle(version, family, checkpoint, Note(notes, EngineKey), request, outputs);
    }

    /// <summary>The family a bundle names, read from its notes alone, so the caller can pick the schema that reads it.</summary>
    /// <exception cref="StageBundleException">The bytes are no stage bundle.</exception>
    internal static string PeekFamily(ReadOnlyMemory<byte> bytes)
    {
        try
        {
            SafeTensorsBlobContents blob = SafeTensorsBlob.Read(bytes, new SafeTensorsBlobLimits(1L << 31), "The stage bundle");
            return Note(blob.Metadata, FamilyKey);
        }
        catch (HartsyInferenceException ex) when (ex is not StageBundleException)
        {
            throw new StageBundleException($"The stage bundle cannot be read as a safetensors file: {ex.Message}");
        }
    }

    private static void CheckHeld(StageSchema schema, string[] held)
    {
        bool leading = held.Length > 0 && held.Length <= schema.Outputs.Count
            && Enumerable.Range(0, held.Length).All(i => schema.Outputs[i].Name == held[i]);
        if (!leading)
        {
            throw new StageBundleException($"The stage bundle says it holds [{string.Join(", ", held)}]; a '{schema.Family}' bundle holds a leading run of [{string.Join(", ", schema.Outputs.Select(o => o.Name))}].");
        }
    }

    private static List<StageArraySpec> HeldSpecs(StageSchema schema, IReadOnlyList<string> heldNames, out List<StageOutput> held)
    {
        held = [];
        List<StageArraySpec> specs = [];
        foreach (string name in heldNames)
        {
            StageOutput output = schema.Outputs.FirstOrDefault(o => o.Name == name)
                ?? throw new ArgumentException($"'{name}' is not a stage of the '{schema.Family}' family.", nameof(heldNames));
            held.Add(output);
            specs.AddRange(output.Arrays);
        }
        return specs;
    }

    private static string Note(IReadOnlyDictionary<string, string> notes, string key)
        => notes.TryGetValue(key, out string? value) ? value : throw new StageBundleException($"The stage bundle has no '{key}' note, so it is not a bundle this engine wrote.");

    private static T Json<T>(IReadOnlyDictionary<string, string> notes, string key, System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> type)
    {
        try
        {
            return JsonSerializer.Deserialize(Note(notes, key), type) ?? throw new StageBundleException($"The stage bundle's '{key}' note is empty.");
        }
        catch (JsonException ex)
        {
            throw new StageBundleException($"The stage bundle's '{key}' note is not valid: {ex.Message}");
        }
    }

    private static string Hash(byte[] data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();
}
