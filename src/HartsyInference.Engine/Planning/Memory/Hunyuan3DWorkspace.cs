using HartsyInference.ThreeD.Models.Hunyuan3D;
using HartsyInference.ThreeD.Pipelines;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Lower bounds on simultaneously live host allocations beyond shape weights.
/// Excludes device storage, backend scratch, adaptive bands and data-dependent mesh output.</summary>
internal readonly record struct Hunyuan3DWorkspace(int FieldAxis, long DecodeBytes, long SurfaceBytes)
{
    internal long PeakBytes => Math.Max(DecodeBytes, SurfaceBytes);

    internal static bool ValidDimensions(Hunyuan3DConfig config) =>
        config.LatentTokens > 0 && config.LatentChannels > 0 && config.VaeWidth > 0
        && config.VaeNumHeads > 0 && config.GeoDownsample > 0 && config.GeoMlpRatio > 0
        && config.VaeWidth % config.VaeNumHeads == 0 && config.VaeNumHeads % config.GeoDownsample == 0
        && config.FourierBands >= 0;

    /// <summary>Use the effective ShapeVAE config and the dense decoder's chunk override, if set.
    /// For unprofiled weights only the actual scalar grids are independent of tensor representation.</summary>
    internal static Hunyuan3DWorkspace Estimate(Hunyuan3DConfig config, bool flashVdm, int gridResolution,
        bool cpu, int? chunkOverride = null, bool fieldOnly = false)
    {
        int grid = gridResolution > 0 ? gridResolution : config.GridResolution;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(grid);
        Hunyuan3DShapePipeline.ValidateGrid(grid, flashVdm);
        int[] levels = flashVdm ? Hunyuan3DFlashVdm.Resolutions(grid) : [];
        int axis = flashVdm ? levels[^1] + 1 : grid;
        if (!ValidDimensions(config))
            throw new ArgumentOutOfRangeException(nameof(config), "Invalid ShapeVAE dimensions.");
        if (!flashVdm && chunkOverride > Array.MaxLength / 3)
            throw new ArgumentOutOfRangeException(nameof(chunkOverride), "The dense ShapeVAE coordinate chunk exceeds one array.");
        if (fieldOnly)
        {
            // FlashVDM transposes its last grid into a second array. Only the result reaches extraction.
            long bytes = checked(sizeof(float) * Cube(axis));
            return new(axis, flashVdm ? checked(2 * bytes) : bytes, bytes);
        }

        // Count F32 elements until the final conversion. ProcessLatents disposes the input to
        // each block only after Forward returns. At GELU it overlaps x1 and two 4x MLP buffers.
        checked
        {
            long n = config.LatentTokens, width = config.VaeWidth / config.GeoDownsample;
            long scaled = cpu ? n * config.LatentChannels : 0;
            long process = cpu && config.VaeDepth > 0 ? 10 * n * config.VaeWidth : 0;
            long field = Cube(axis);
            // Permute0213 writes both CPU tensors. Flash reads both DataPointers even on GPU.
            // Decode and DecodeFlashVdm dispose this pair only after the field is complete.
            long kv = cpu || flashVdm ? 2 * n * width : 0;
            long decode = flashVdm
                ? Flash(config, cpu, levels[0] + 1, width, field, kv)
                : Dense(config, cpu, width, field, chunkOverride);
            // Surface extraction negates that same field in place after latents and KV are released.
            return new(axis, sizeof(float) * (scaled + Math.Max(process, kv + decode)), sizeof(float) * field);
        }
    }

    private static long Dense(Hunyuan3DConfig config, bool cpu, long width, long field, int? chunkOverride)
    {
        long chunk = chunkOverride is > 0 ? chunkOverride.Value : 4096;
        checked
        {
            long rows = Math.Min(chunk, field);
            // DecodeGrid always allocates the full managed coordinate chunk. Its copy into
            // coordsT has only as many rows as the query. On a single call the managed array
            // may die after that copy, otherwise the next iteration needs it again.
            long coordinates = 3 * chunk;
            long query = Query(config, cpu, rows, width);
            return field + 3 * rows + (field > chunk ? coordinates + query : Math.Max(coordinates, query));
        }
    }

    private static long Flash(Hunyuan3DConfig config, bool cpu, int first, long width, long field, long kv)
    {
        checked
        {
            // FlashVDM evaluates all 4^3 coarse blocks. Axis, grid, coordinates, logits,
            // coordsT and a managed mirror of both KV tensors survive the first query.
            long rows = Cube(first / 4);
            long coarse = first + Cube(first) + 7 * rows + kv;
            long n = config.LatentTokens;
            long topK = n == 3072 ? 1024 : n == 512 ? 256 : n / 3;
            // SelectTopK reads qP and writes selected K/V on host. Mean, similarity and
            // Int32 order arrays are live together. CPU also retains qEmb for the residual.
            long select = (cpu ? 2 : 1) * rows * width + 2 * topK * width
                + config.VaeWidth / config.VaeNumHeads + 2 * n;
            // The transpose reads the entire last grid into a distinct field. Coarse
            // buffers and the managed mirror may already be dead by then.
            return Math.Max(coarse + Math.Max(select, Query(config, cpu, rows, width)), 2 * field);
        }
    }

    private static long Query(Hunyuan3DConfig config, bool cpu, long rows, long width)
    {
        // GPU paths read occ and copy it into flatOut on host. On CPU the larger of
        // Fourier features + projection and the residual + two MLP buffers dominates.
        checked
        {
            return cpu ? rows * (width + Math.Max(3 + 6L * config.FourierBands, 2 * width * config.GeoMlpRatio)) : 2 * rows;
        }
    }

    private static long Cube(long axis) => checked(axis * axis * axis);
}
