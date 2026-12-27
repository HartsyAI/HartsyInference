namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One image resized to the encoder's square grid. Physical demand and private commit peak independently.
/// Available bytes already exclude other reservations and, for physical RAM, the requested reserve.</summary>
/// <param name="Cached">An existing mapping and any converted copies can be reused.</param>
/// <param name="ImageSize">Side in pixels after preprocessing.</param>
/// <param name="Tokens">Processed sequence including the class token and any registers.</param>
/// <param name="PeakPhase">Phase with the greatest incremental physical demand.</param>
/// <param name="RequiredBytes">Incremental physical peak. Mapped pages can fault back in on a cache hit.</param>
/// <param name="AvailableBytes">Physical room after reservations, or null if unavailable.</param>
/// <param name="ReserveBytes">Requested RAM reserve.</param>
/// <param name="CommitBytes">Private copies still to allocate plus forward workspace.</param>
/// <param name="CommitAvailableBytes">Remaining commit, or null if unavailable.</param>
/// <param name="WeightCopyBytes">Total F32 conversions, including cached copies.</param>
/// <param name="WorkspaceBytes">Embedding workspace including allocator margin.</param>
public sealed record ImageEmbeddingBudget(bool Cached, int ImageSize, int Tokens, string PeakPhase, long RequiredBytes,
    long? AvailableBytes, long ReserveBytes, long CommitBytes, long? CommitAvailableBytes, long WeightCopyBytes, long WorkspaceBytes);
