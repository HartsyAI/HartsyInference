namespace HartsyInference.Core.Memory.Host;

/// <summary>A byte range of the file <see cref="Mapping"/> maps.</summary>
public readonly record struct MappedFileRange(MmapHandle Mapping, long Offset, long Length);
