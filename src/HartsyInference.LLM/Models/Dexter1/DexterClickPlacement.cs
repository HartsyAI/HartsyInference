namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Puts the recorded button presses of a cursor history onto the control grid the model steps on, the way the checkpoint's training
/// data was laid out: a press starts at the grid step nearest its source row, lasts until its release or at least the hold time, and ends before
/// the next press begins. It works on recorded rows only; nothing here presses a button.</summary>
public static class DexterClickPlacement
{
    /// <summary>Slack, in seconds, when comparing times against grid steps.</summary>
    public const double TimeEpsilonSeconds = 1e-3;

    /// <summary>The state rows with every button column cleared and then set on exactly the rows each placed press covers.</summary>
    /// <param name="states">Rows of <see cref="DexterConfig.ActionDim"/> values, row-major.</param>
    /// <param name="times">The time of each row in seconds, not going backward.</param>
    /// <param name="sourcePeriodSeconds">The source's own row period.</param>
    /// <param name="controlHz">The control grid's rate.</param>
    /// <param name="clickHoldMs">The shortest a placed press lasts.</param>
    /// <param name="originSeconds">Where the grid starts; the first row's time when null.</param>
    /// <exception cref="ArgumentException">The rows and times do not match, the times go backward, or a press hold is shorter than a grid
    /// step.</exception>
    public static float[] PlaceHistoryClicks(
        ReadOnlySpan<float> states, ReadOnlySpan<double> times, double sourcePeriodSeconds, int controlHz, int clickHoldMs,
        double? originSeconds = null)
    {
        float[] placed = states.ToArray();
        int rows = RowCount(states, times);
        for (int row = 0; row < rows; row++)
        {
            foreach (int dim in DexterButtons.ClickDims)
            {
                placed[(row * DexterConfig.ActionDim) + dim] = 0f;
            }
        }
        foreach ((DexterPlacedClick click, int first, int stop) in
            HistoryClickRows(states, times, sourcePeriodSeconds, controlHz, clickHoldMs, originSeconds))
        {
            for (int row = first; row < stop; row++)
            {
                placed[(row * DexterConfig.ActionDim) + click.Button] = 1f;
            }
        }
        return placed;
    }

    /// <summary>Every placed press with the range of source rows (<c>first</c> up to <c>stop</c>) whose grid step it covers.</summary>
    public static IReadOnlyList<(DexterPlacedClick Click, int FirstRow, int StopRow)> HistoryClickRows(
        ReadOnlySpan<float> states, ReadOnlySpan<double> times, double sourcePeriodSeconds, int controlHz, int clickHoldMs,
        double? originSeconds = null)
    {
        int rows = RowCount(states, times);
        double origin = originSeconds ?? times[0];
        long[] steps = new long[rows];
        for (int i = 0; i < rows; i++)
        {
            steps[i] = (long)Math.Round((times[i] - origin) * controlHz, MidpointRounding.ToEven);
            if (i > 0 && steps[i] < steps[i - 1])
            {
                throw new ArgumentException("History times must not go backward.", nameof(times));
            }
        }
        Placer placer = new(times.ToArray(), new Grid(origin, 1.0 / controlHz, (int)steps[^1] + 1), sourcePeriodSeconds, clickHoldMs);
        List<(DexterPlacedClick, int, int)> result = [];
        foreach (int button in DexterButtons.ClickDims)
        {
            bool[] down = new bool[rows];
            for (int i = 0; i < rows; i++)
            {
                down[i] = DexterButtons.IsDown(states[(i * DexterConfig.ActionDim) + button]);
            }
            foreach (DexterPlacedClick click in placer.PlaceButton(down, button))
            {
                result.Add((click, LeftmostAtLeast(steps, click.FirstStep), LeftmostAtLeast(steps, click.StopStep)));
            }
        }
        return result;
    }

    /// <summary>How long before a row a press can start and still reach it: the hold plus three grid steps.</summary>
    public static double HistoryClickReachSeconds(int clickHoldMs, int controlHz) => (clickHoldMs / 1000.0) + (3.0 / controlHz);

    private static int RowCount(ReadOnlySpan<float> states, ReadOnlySpan<double> times)
    {
        if (times.Length == 0 || states.Length != times.Length * DexterConfig.ActionDim)
        {
            throw new ArgumentException($"Expected {DexterConfig.ActionDim} values per row and one time per row, at least one row.", nameof(states));
        }
        return times.Length;
    }

    /// <summary>numpy's <c>searchsorted(values, target)</c> with the default left side.</summary>
    private static int LeftmostAtLeast(long[] sorted, long target)
    {
        int low = 0, high = sorted.Length;
        while (low < high)
        {
            int mid = (low + high) / 2;
            if (sorted[mid] < target)
            {
                low = mid + 1;
            }
            else
            {
                high = mid;
            }
        }
        return low;
    }

    private readonly record struct Grid(double StartSeconds, double PeriodSeconds, int Count);

    private sealed class Placer
    {
        private readonly double[] _times;
        private readonly Grid _grid;
        private readonly double _holdSeconds;
        private readonly int _holdSteps;
        private readonly double _sourcePeriod;

        public Placer(double[] times, Grid grid, double sourcePeriod, int clickHoldMs)
        {
            _times = times;
            _grid = grid;
            _sourcePeriod = sourcePeriod;
            _holdSeconds = clickHoldMs / 1000.0;
            _holdSteps = (int)Math.Floor((_holdSeconds + TimeEpsilonSeconds) / grid.PeriodSeconds);
            if (_holdSteps < 1)
            {
                throw new ArgumentException($"A {clickHoldMs} ms click is shorter than one grid step.", nameof(clickHoldMs));
            }
        }

        public List<DexterPlacedClick> PlaceButton(bool[] down, int button)
        {
            List<int> presses = [];
            List<int> ups = [];
            for (int i = 0; i < down.Length; i++)
            {
                if (down[i] && (i == 0 || !down[i - 1]))
                {
                    presses.Add(i);
                }
                if (!down[i])
                {
                    ups.Add(i);
                }
            }
            int[] firsts = presses.Select(NearestStep).ToArray();
            for (int index = firsts.Length - 2; index >= 0; index--)
            {
                firsts[index] = Math.Min(firsts[index], firsts[index + 1] - 2);
            }
            List<DexterPlacedClick> placed = [];
            for (int index = 0; index < presses.Count; index++)
            {
                int release = ups.FindIndex(u => u > presses[index]);
                int? releaseRow = release < 0 ? null : ups[release];
                int? following = index + 1 < firsts.Length ? firsts[index + 1] : null;
                placed.Add(PlacePress(button, presses[index], releaseRow, firsts[index], following));
            }
            return placed;
        }

        private DexterPlacedClick PlacePress(int button, int row, int? release, int first, int? following)
        {
            double upSeconds = release is null ? _times[^1] + _sourcePeriod : _times[release.Value];
            bool shortPress = upSeconds - _times[row] < _holdSeconds - TimeEpsilonSeconds;
            int stop = shortPress ? first + _holdSteps : (release is null ? _grid.Count : NearestStep(release.Value));
            if (following is not null)
            {
                stop = Math.Min(stop, following.Value - 1);
            }
            return new DexterPlacedClick(button, row, release, first, Math.Max(stop, first + 1));
        }

        private int NearestStep(int row)
        {
            int step = Snap(_times[row]);
            double firstSeconds = _times[0];
            double stopSeconds = _times[^1] + _sourcePeriod;
            if (_grid.StartSeconds + (step * _grid.PeriodSeconds) >= stopSeconds - TimeEpsilonSeconds)
            {
                step--;
            }
            if (_grid.StartSeconds + (step * _grid.PeriodSeconds) < firstSeconds - TimeEpsilonSeconds)
            {
                step++;
            }
            return Math.Max(step, 0);
        }

        private int Snap(double seconds) =>
            (int)Math.Floor(((seconds - _grid.StartSeconds + TimeEpsilonSeconds) / _grid.PeriodSeconds) + 0.5);
    }
}
