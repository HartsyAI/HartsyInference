using System.Globalization;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>Precomputed AdaLN for the Duo forwards. With a fixed schedule a block's <c>adaln_proj</c> only ever sees a handful of times, so its
/// 13.0B-parameter set (26 GB BF16 over 50 blocks) reduces to one F32 table per block, <c>[times * 3, 6 * hidden]</c>, row
/// <c>time_index * 3 + modality</c>, as <see cref="DuoAdalnTables"/> builds it. A transformer that holds tables reads the block modulation of
/// <see cref="ForwardDuo"/> and <see cref="ForwardDuoCached"/> from them and needs no block <c>adaln_proj</c> weight. The final layer's
/// <c>adaln_proj</c> is small and still runs as a linear. The H3 forwards never read the tables.</summary>
public sealed unsafe partial class MiniMaxH3Transformer
{
    /// <summary>Block tables keyed by the block's <c>adaln_proj</c> prefix (<c>blocks.N.adaln_proj</c>). Host tensors: rows are copied out on the host,
    /// so the tables never go to the device.</summary>
    private readonly Dictionary<string, Tensor> _duoAdalnTables = new(StringComparer.Ordinal);
    private float[]? _duoAdalnTimes;

    /// <summary>The times the tables hold, in table order; empty when the transformer holds none.</summary>
    internal IReadOnlyList<float> DuoAdalnTimes => _duoAdalnTimes ?? [];

    /// <summary>Takes ownership of the AdaLN tables of every block (<c>blocks.N.adaln_proj.table</c>, F32 <c>[times * 3, 6 * hidden]</c>) and their
    /// times (<c>adaln_times</c>, F32 <c>[times]</c>), the keys <see cref="DuoRepacker.WriteAdalnTables"/> writes. From then on the Duo forwards read
    /// the block modulation from them. Every tensor is checked before any is kept; on a refusal the caller still owns them all.</summary>
    /// <exception cref="ArgumentException">A block's table is missing or has the wrong shape or dtype, a key is not a table of this model, or the times repeat.</exception>
    /// <exception cref="InvalidOperationException">Tables were already given.</exception>
    internal void UseDuoAdalnTables(IReadOnlyDictionary<string, Tensor> tables)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(tables);
        if (_duoAdalnTimes is not null)
        {
            throw new InvalidOperationException("This transformer already holds AdaLN tables.");
        }
        if (!tables.TryGetValue(DuoRepacker.AdalnTimesKey, out Tensor? timesTensor) || timesTensor.DType != DType.F32
            || timesTensor.Shape.Rank != 1 || timesTensor.Shape[0] == 0)
        {
            throw new ArgumentException($"The AdaLN tables need '{DuoRepacker.AdalnTimesKey}', F32 [times] with at least one time.", nameof(tables));
        }
        float[] times = timesTensor.AsReadOnlySpan<float>().ToArray();
        if (times.Select(BitConverter.SingleToInt32Bits).Distinct().Count() != times.Length)
        {
            throw new ArgumentException("The AdaLN table times repeat; each time must name one row block.", nameof(tables));
        }
        long rows = times.Length * 3L, width = 6L * _config.HiddenSize;
        for (int block = 0; block < _config.NumLayers; block++)
        {
            string key = BlockTableKey(block);
            if (!tables.TryGetValue(key, out Tensor? table) || table.DType != DType.F32 || table.Shape.Rank != 2
                || table.Shape[0] != rows || table.Shape[1] != width)
            {
                throw new ArgumentException($"'{key}' must be F32 [{rows}, {width}] ({times.Length} times, 3 modalities, 6 x hidden {_config.HiddenSize}); "
                    + (table is null ? "it is missing." : $"got {table.DType} {table.Shape}."), nameof(tables));
            }
        }
        if (tables.Count != _config.NumLayers + 1)
        {
            HashSet<string> expected = [DuoRepacker.AdalnTimesKey, .. Enumerable.Range(0, _config.NumLayers).Select(BlockTableKey)];
            string extra = tables.Keys.First(k => !expected.Contains(k));
            throw new ArgumentException($"'{extra}' is not an AdaLN table of this {_config.NumLayers}-block model.", nameof(tables));
        }

        foreach ((string key, Tensor table) in tables)
        {
            if (key != DuoRepacker.AdalnTimesKey)
            {
                _duoAdalnTables[key[..^".table".Length]] = table;
            }
        }
        timesTensor.Dispose();
        _duoAdalnTimes = times;
    }

    /// <summary>The table row block of each of <paramref name="times"/>, matched by exact bits, or null when the transformer holds no tables. The
    /// tables and the sampler both take their times from <see cref="DuoSchedule.Grid"/>, so equal times are equal bits; nearest-match would hide a
    /// schedule the tables were not built for.</summary>
    /// <exception cref="NotSupportedException">A time is not in the tables.</exception>
    private int[]? DuoAdalnTableRows(float[] times)
    {
        if (_duoAdalnTimes is null)
        {
            return null;
        }
        int[] rows = new int[times.Length];
        for (int i = 0; i < times.Length; i++)
        {
            int bits = BitConverter.SingleToInt32Bits(times[i]);
            rows[i] = -1;
            for (int j = 0; j < _duoAdalnTimes.Length && rows[i] < 0; j++)
            {
                if (BitConverter.SingleToInt32Bits(_duoAdalnTimes[j]) == bits)
                {
                    rows[i] = j;
                }
            }
            if (rows[i] < 0)
            {
                throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                    $"Time {times[i]:R} is not one of the {_duoAdalnTimes.Length} times the AdaLN tables hold; they cover one stage's schedule."));
            }
        }
        return rows;
    }

    /// <summary>The block projection <c>[rows * modalities, width]</c> gathered on the host from the block's table: output row <c>r * modalities + m</c>
    /// is table row <c>tableRows[r] * modalities + m</c>, the same values the linear would give in the same place.</summary>
    private Tensor DuoAdalnTableProjection(string prefix, int[] tableRows, int modalities, long width)
    {
        Tensor table = _duoAdalnTables.TryGetValue(prefix, out Tensor? found) ? found
            : throw new KeyNotFoundException($"No AdaLN table for '{prefix}'; only the Duo blocks read tables.");
        if (table.Shape[1] != width || table.Shape[0] != _duoAdalnTimes!.Length * (long)modalities)
        {
            throw new InvalidOperationException($"'{prefix}' table {table.Shape} does not hold {modalities} modalities of width {width}.");
        }
        Tensor proj = new Tensor(new TensorShape(tableRows.Length * (long)modalities, width), DType.F32);
        ReadOnlySpan<float> source = table.AsReadOnlySpan<float>();
        Span<float> target = proj.AsSpan<float>();
        for (int r = 0; r < tableRows.Length; r++)
        {
            for (int m = 0; m < modalities; m++)
            {
                source.Slice(checked((int)(((long)tableRows[r] * modalities + m) * width)), (int)width)
                    .CopyTo(target.Slice(checked((int)(((long)r * modalities + m) * width)), (int)width));
            }
        }
        return proj;
    }

    private static string BlockTableKey(int block) => $"blocks.{block}{DuoRepacker.BlockAdalnTableSuffix}";

    private void DisposeDuoAdalnTables()
    {
        foreach (Tensor table in _duoAdalnTables.Values)
        {
            table.Dispose();
        }
        _duoAdalnTables.Clear();
        _duoAdalnTimes = null;
    }
}
