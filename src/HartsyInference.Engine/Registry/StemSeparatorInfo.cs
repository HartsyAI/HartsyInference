namespace HartsyInference.Engine.Registry;

/// <summary>A single-checkpoint music separator. Sources follow the network's output order.</summary>
public sealed class StemSeparatorInfo
{
    internal StemSeparatorInfo(string family, string id, IEnumerable<string> sources, int sampleRate, params string[] extensions)
    {
        Family = family;
        Id = id;
        Sources = Array.AsReadOnly(sources.ToArray());
        SampleRate = sampleRate;
        CheckpointFiles = Array.AsReadOnly(extensions.Select(extension => id + extension).ToArray());
    }

    /// <summary>The model family in the engine catalog and its folder under Audio/fx.</summary>
    public string Family { get; }

    /// <summary>Variant name used for separation.</summary>
    public string Id { get; }

    /// <summary>Output channels grouped by instrument, in decoder order.</summary>
    public IReadOnlyList<string> Sources { get; }

    /// <summary>Required input and output sample rate in Hz.</summary>
    public int SampleRate { get; }

    /// <summary>Accepted local file names in search order. Inspecting this list never downloads or opens a checkpoint.</summary>
    public IReadOnlyList<string> CheckpointFiles { get; }
}
