using System.Globalization;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>The host memory a Duo conversation's Intent needs beside what the Realization already holds, checked before the Intent loads. The
/// Realization's load-time LoRA merge keeps about 40 GB of merged copies on the host (54 GiB of RSS measured on released weights, JOB B1), and the
/// Intent then fuses its gate and up projections at the packed size and holds an F32 embedding, its cut copy and the vision tower on the host too.
/// A memory cgroup that kills the process for passing its limit does it during the Intent's load: the first both-card conversation on the
/// merge-at-load route died that way at a 58 GiB limit (box run G4, 2026-12-09), after minutes of loading, with no refusal. Worked out from the
/// released model's shapes (the figures of the Intent's host column in <c>DUO_V1_WEIGHTS.md</c>), not measured per run.</summary>
public static class DuoConversationHostPlan
{
    /// <summary>Host memory left to the system and the rest of the process beyond the Intent's copies.</summary>
    public const long ReserveBytes = 2L << 30;

    /// <summary>The weights of every layer's gate and up projections: 64 layers of 2 · 5,120 · 25,600.</summary>
    private const long GateUpWeights = 64L * 2 * 5120 * 25600;

    /// <summary>The F32 embedding (151,681 · 5,120 · 4 B), its BF16 cut copy (· 2 B) and the vision tower (about 1.2 GB of BF16, from the shard
    /// total).</summary>
    private const long EmbeddingBytes = 151_681L * 5120 * 4, CutCopyBytes = 151_681L * 5120 * 2, VisionBytes = 1_200_000_000L;

    /// <summary>The host bytes the released Intent holds once loaded with <paramref name="quant"/> projections: the fused gate and up copies at the
    /// packed size, the F32 embedding, its cut copy and the vision tower. A native (unquantized) Intent is mapped from its shards and is not
    /// counted: 0.</summary>
    public static long IntentHostBytes(DType? quant) => quant is null ? 0 : (long)(GateUpWeights * BytesPerWeight(quant.Value)) + EmbeddingBytes
        + CutCopyBytes + VisionBytes;

    /// <summary>Bytes per weight of <paramref name="quant"/>: its block's bytes over the elements the block holds (Q4_K 144 per 256, Q4_0 18 per 32, ...),
    /// so every block type the quantizer accepts is counted at its own size; a type with no block layout is counted at its element size.</summary>
    private static double BytesPerWeight(DType quant) =>
        quant.BlockByteSize > 0 ? quant.BlockByteSize / (double)quant.BlockElementCount : quant.SizeInBytes;

    /// <summary>Why the Intent cannot load beside what the host already holds, or null when it fits (or the host reports no figure).
    /// <paramref name="availableBytes"/> is the host's room for memory that dropping file pages cannot free (<see cref="HostMemoryInfo.AnonymousRoomBytes"/>:
    /// the memory cgroup's limit less the group's anonymous and shared memory, every process in it counted, capped by <c>MemAvailable</c> for the
    /// machine's other processes; Linux only, so null and no check elsewhere), read after the Realization is built so a load-time merge's copies are
    /// already in it. Mapped file pages, active or inactive, are not counted: they are re-read from disk when the group is short, and a merged-on-disk
    /// Realization's mapped shards would otherwise count against themselves.</summary>
    public static string? Refusal(DType? quant, long? availableBytes)
    {
        long need = IntentHostBytes(quant);
        if (need <= 0 || availableBytes is not long available || need + ReserveBytes <= available)
        {
            return null;
        }
        return $"The Duo Intent needs about {Gb(need)} of host memory once loaded ({quant!.Value.Name} gate and up copies, the F32 embedding and its cut "
            + $"copy, the vision tower) with {Gb(ReserveBytes)} left to the system, and the host has {Gb(available)} left for memory that reclaiming file pages cannot free "
            + "(the memory limit less the group's anonymous and shared memory, capped by the machine's available memory; mapped files are "
            + "not counted), after the Realization is loaded. A Realization loaded with the load-time LoRA "
            + "merge holds about 54 GiB of host memory; the merged-on-disk route (DuoRepack merge --drop-adaln, then DuoRepack tables) holds about 3 GiB. "
            + "Use it, give the process a larger memory limit, or quantize the Intent further.";
    }

    private static string Gb(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");
}
