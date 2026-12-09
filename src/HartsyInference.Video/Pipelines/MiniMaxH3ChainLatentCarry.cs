using HartsyInference.Core.Tensors;

namespace HartsyInference.Video.Pipelines;

/// <summary>The packed video rows a MiniMax-H3 chain hands from one segment to the next under
/// <c>numerics.h3ChainCarryLatents</c>: the last <see cref="LatentFrames"/> latent frames of a segment's final latent, which
/// condition the next segment's protected head in place of a VAE encode of the decoded tail.</summary>
/// <remarks><para>Well-defined because every segment and context length is on the <c>17k+5</c> grid: the carried tail starts
/// <c>17(a-b)</c> frames into its segment, which is <c>5(a-b)</c> latent tokens, a temporal chunk boundary of both the encoder
/// (which encodes each 17-frame chunk independently) and the decoder. So the suffix has the same chunk phase, its first token the
/// one-frame causal token, as a fresh encode of the carried frames. Rows are <c>t</c>-major (<c>PatchT</c> is 1), so the
/// suffix is contiguous.</para>
/// <para>The chain owns it and disposes it on every exit, which releases the held rows.</para></remarks>
internal sealed unsafe class MiniMaxH3ChainLatentCarry(int latentFrames) : IDisposable
{
    private Tensor? _rows;

    /// <summary>Latent frames carried: the chain context's.</summary>
    public int LatentFrames { get; } = latentFrames > 0 ? latentFrames
        : throw new ArgumentOutOfRangeException(nameof(latentFrames), latentFrames, "A latent carry needs at least one frame.");

    /// <summary>Whether a segment has handed rows on.</summary>
    public bool HasRows => Volatile.Read(ref _rows) is not null;

    /// <summary>Segments whose final latent was captured.</summary>
    public int Captures { get; private set; }

    /// <summary>Segments whose head was conditioned on the carried rows.</summary>
    public int Uses { get; private set; }

    /// <summary>Copies the last <see cref="LatentFrames"/> latent frames of <paramref name="videoRows"/> (packed
    /// <c>[latentT * frameRows, width]</c>), replacing any rows held before.</summary>
    internal void Capture(Tensor videoRows, int latentT, int frameRows)
    {
        ArgumentNullException.ThrowIfNull(videoRows);
        if (latentT < LatentFrames || videoRows.Shape.Rank != 2 || videoRows.Shape[0] != (long)latentT * frameRows
            || videoRows.DType != DType.F32)
        {
            throw new ArgumentException($"MiniMax-H3 latent carry of {LatentFrames} latent frames cannot be taken from "
                + $"{videoRows.DType} {videoRows.Shape} ({latentT} latent frames of {frameRows} rows).", nameof(videoRows));
        }
        long width = videoRows.Shape[1];
        long rows = (long)LatentFrames * frameRows;
        Tensor tail = new Tensor(new TensorShape(rows, width), DType.F32);
        try
        {
            float* source = (float*)videoRows.DataPointer + ((long)latentT * frameRows - rows) * width;
            long bytes = rows * width * sizeof(float);
            Buffer.MemoryCopy(source, (void*)tail.DataPointer, bytes, bytes);
        }
        catch
        {
            tail.Dispose();
            throw;
        }
        Interlocked.Exchange(ref _rows, tail)?.Dispose();
        Captures++;
    }

    /// <summary>A copy of the held rows the caller owns, checked against the head it conditions: <paramref name="frameRows"/>
    /// rows per latent frame of <paramref name="width"/> values each.</summary>
    internal Tensor CopyRows(int frameRows, long width)
    {
        Tensor rows = Volatile.Read(ref _rows) ?? throw new InvalidOperationException(
            "MiniMax-H3 latent carry has no rows: no earlier segment handed its latents on.");
        if (rows.Shape[0] != (long)LatentFrames * frameRows || rows.Shape[1] != width)
        {
            throw new InvalidOperationException($"MiniMax-H3 latent carry holds {rows.Shape}, but the head needs "
                + $"{LatentFrames} latent frames of {frameRows} rows x {width}: the segments' geometry differs.");
        }
        Tensor copy = new Tensor(rows.Shape, DType.F32);
        try
        {
            long bytes = rows.DType.ComputeByteCount(rows.ElementCount);
            Buffer.MemoryCopy((void*)rows.DataPointer, (void*)copy.DataPointer, bytes, bytes);
        }
        catch
        {
            copy.Dispose();
            throw;
        }
        Uses++;
        return copy;
    }

    public void Dispose() => Interlocked.Exchange(ref _rows, null)?.Dispose();
}
