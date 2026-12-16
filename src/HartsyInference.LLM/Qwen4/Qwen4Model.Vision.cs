namespace HartsyInference.LLM.Qwen4;

public sealed partial class Qwen4Model
{
    /// <summary>The final hidden rows, <c>[seq, hidden]</c> row-major, of a prompt whose image placeholders take image feature rows. The
    /// placeholder ids stay in <paramref name="ids"/>, so the per-layer n-gram embedding hashes them as the reference does; only the embedding
    /// rows change. Full recompute over <paramref name="ids"/>.</summary>
    /// <param name="ids">The prompt ids. Every <paramref name="imageTokenId"/> is one image row, in order.</param>
    /// <param name="imageTokenId">The placeholder id.</param>
    /// <param name="imageRows">The feature rows, <c>[placeholders, hidden]</c> host F32.</param>
    /// <param name="positions">Axis-major M-RoPE positions, <c>[3 · ids.Length]</c> (temporal, height, width), e.g. from <c>MRopePositions.Build</c>.</param>
    /// <exception cref="ArgumentException">The rows or positions do not fit the ids.</exception>
    /// <exception cref="NotSupportedException">The checkpoint has no <c>mrope_section</c>, so an image's height and width axes are not defined.</exception>
    public float[] HiddenWithImages(int[] ids, int imageTokenId, float[] imageRows, int[] positions)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using Qwen4DecodeState fresh = NewState(reserve: false);
        try
        {
            return AdvanceWithImages(fresh, ids, imageTokenId, imageRows, positions);
        }
        finally
        {
            // Step graphs captured against this one-off state go with it rather than wait for the next step.
            ReleaseStepGraphs(fresh);
        }
    }

    /// <summary>Runs an image prompt on top of <paramref name="st"/> and returns its hidden rows; a long prompt runs in passes like text
    /// (<see cref="Advance"/>). The state keeps the position the
    /// image run left (<see cref="Qwen4DecodeState.PositionDelta"/>), so the text rows a later <see cref="Advance"/> appends resume after it.</summary>
    /// <exception cref="ArgumentException">The rows or positions do not fit the ids.</exception>
    /// <exception cref="NotSupportedException">The checkpoint has no <c>mrope_section</c>, so an image's height and width axes are not defined.</exception>
    internal float[] AdvanceWithImages(Qwen4DecodeState st, int[] ids, int imageTokenId, float[] imageRows, int[] positions,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(ids);
        ArgumentNullException.ThrowIfNull(imageRows);
        ArgumentNullException.ThrowIfNull(positions);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (positions.Length != 3 * ids.Length)
            throw new ArgumentException($"Expected {3 * ids.Length} axis-major positions, got {positions.Length}.", nameof(positions));
        int placeholders = 0;
        foreach (int id in ids) if (id == imageTokenId) placeholders++;
        if (imageRows.Length != placeholders * _d)
            throw new ArgumentException($"The prompt holds {placeholders} image placeholders; {imageRows.Length} feature values is not {placeholders} rows of {_d}.", nameof(imageRows));
        if (placeholders > 0 && _cfg.MropeSection.Length != 3)
            throw new NotSupportedException("This checkpoint has no mrope_section, so an image's height and width positions are not defined.");
        return Advance(st, ids, null, imageTokenId, imageRows, positions, cancel);
    }
}
