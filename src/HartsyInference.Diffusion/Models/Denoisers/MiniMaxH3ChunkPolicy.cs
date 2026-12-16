using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>Decides whether one <see cref="MiniMaxH3Transformer"/> forward should route
/// <see cref="MiniMaxH3Transformer.ForwardNamedBlock"/>'s attention/MLP through the chunked path — a cheap heuristic
/// that keeps every geometry that fits unchunked on the exact-legacy path and starts chunking before the unchunked
/// attention/MLP buffers would exceed free VRAM. It does not size a budget: pre-flight and placement call
/// <see cref="MiniMaxH3ActivationEstimate"/> with the width <see cref="ScratchRows"/> resolves here, so the two
/// classes work together and this one stays the only place the chunk width is decided.</summary>
public static class MiniMaxH3ChunkPolicy
{
    /// <summary>Base rows to a side once chunking is warranted — small enough to collapse the unchunked ~20 GiB
    /// projection-buffer peak to a few hundred MB, large enough that a 50-block, 30-step generation does not pay
    /// for thousands of tiny kernel launches per chunk. Not tuned against a measured budget. The width actually used
    /// is this times the VRAM tier's chunk scale, floored at 512 (<see cref="ScaledChunkRows"/>), unless
    /// <c>vram.h3ChunkRows</c> forces it.</summary>
    public const int DefaultChunkRows = 4096;

    /// <summary>Never chunk below this length even when the byte estimate says to — the token refiner's ~300 rows
    /// and any small-frame-count generation must always take the bit-exact legacy path, and a chunk count in the
    /// single digits buys nothing.</summary>
    public const int MinChunkableRows = 8192;

    /// <summary>The positive <c>vram.h3ChunkRows</c> setting, or null when it is unset. The one place that reads the knob.</summary>
    private static int? ForcedChunkRows() => EngineKnobs.H3ChunkRows.Value is int forced && forced > 0 ? forced : null;

    /// <summary>Whether <c>vram.h3ChunkRows</c> forces the chunk size. When it does, free VRAM does not decide chunking at all.</summary>
    public static bool ChunkRowsForced() => ForcedChunkRows() is not null;

    /// <summary>Returns <see cref="int.MaxValue"/> (never chunk — <see cref="MiniMaxH3Transformer.ForwardNamedBlock"/>'s
    /// <c>seq &gt; chunkRows</c> check then always takes the exact-legacy path) when the unchunked per-block peak
    /// comfortably fits <paramref name="freeBytes"/>, else a chunk scaled by the VRAM tier. The
    /// <c>vram.h3ChunkRows</c> setting overrides the decision outright (any positive integer) — the CPU backend's
    /// <c>GetVramInfo</c> always reports (0, 0), so that is also how a CPU-only test forces the chunked path.</summary>
    public static int ResolveChunkRows(
        int seq, MiniMaxH3Config config, DType bodyDType, long freeBytes, IBackend? backend = null)
    {
        if (ForcedChunkRows() is int forced)
        {
            return forced;
        }
        if (seq < MinChunkableRows || freeBytes <= 0)
        {
            return int.MaxValue;
        }
        // The VRAM tier's chunk lever: below 1 it both shrinks the chunk and makes the fit test stricter, so a
        // constrained card starts chunking at geometries a roomy one still runs whole.
        float chunkScale = ClampedScale(backend);

        int inner = config.NumAttentionHeads * config.AttentionHeadDim;
        int ffn = config.FfnHiddenSize;
        int hidden = config.HiddenSize;
        // Attention's peak instant: qkv [seq, inner*3] F32 simultaneously live with head-major q/k/v [1,H,seq,hd]
        // F32 (3× inner) — see MiniMaxH3Transformer.Attention. Mlp's peak: gateUp [seq, ffn*2] F32 simultaneously
        // live with act [seq, ffn] F32. Both run against the same resident h/x, so add that once.
        long attnBytesPerRow = (long)(inner * 3 + inner * 3) * DType.F32.SizeInBytes;
        long mlpBytesPerRow = (long)(ffn * 2 + ffn) * DType.F32.SizeInBytes;
        long residualBytesPerRow = (long)hidden * Math.Max(bodyDType.SizeInBytes, DType.F32.SizeInBytes);
        long peakBytesPerRow = Math.Max(attnBytesPerRow, mlpBytesPerRow) + residualBytesPerRow;

        // Generous safety margin: weights, KV/rope tables, and everything else already resident are not modeled
        // here — this heuristic only distinguishes "clearly fits" from "chunk to be safe", not a tight bound.
        const double safetyFactor = 0.5;
        long unchunkedPeak = seq * peakBytesPerRow;
        return unchunkedPeak <= (long)(freeBytes * safetyFactor * chunkScale)
            ? int.MaxValue
            : ScaledChunkRows(backend);
    }

    /// <summary>The chunk width the tier's <see cref="VramPolicy.ChunkScale"/> implies, or the forced
    /// <c>vram.h3ChunkRows</c> when it is set — the same two answers <see cref="ResolveChunkRows"/> gives once it
    /// has decided to chunk at all. Sizes the seq-independent reserve taken at construction.</summary>
    public static int ScaledChunkRows(IBackend? backend = null)
        => ForcedChunkRows() is int forced
            ? forced
            : Math.Max(512, (int)(DefaultChunkRows * ClampedScale(backend)));

    /// <summary>Rows one block's transient scratch actually spans for <paramref name="seq"/>: the width
    /// <see cref="ResolveChunkRows"/> resolves, or the whole sequence when this geometry runs unchunked. Pre-flight
    /// sizes its scratch term with this so an approval matches the branch the forward will take — assuming the
    /// tier-scaled chunk everywhere under-counts a short sequence (which runs whole, below
    /// <see cref="MinChunkableRows"/>) and a forced chunk wider than the tier's.</summary>
    public static int ScratchRows(
        int seq, MiniMaxH3Config config, DType bodyDType, long freeBytes, IBackend? backend = null)
    {
        int rows = ResolveChunkRows(seq, config, bodyDType, freeBytes, backend);
        return rows == int.MaxValue ? seq : Math.Min(rows, seq);
    }

    /// <summary>Resolves through <see cref="VramPolicyRegistry"/>, not the ambient scope alone: a host that pins a
    /// policy on the engine and leaves the request's overrides null gets no scope pushed, and reading the scope
    /// directly would silently ignore the tier it configured.</summary>
    private static float ClampedScale(IBackend? backend)
        => Math.Clamp(VramPolicyRegistry.Resolve(backend).ChunkScale, 0.05f, 1.0f);
}
