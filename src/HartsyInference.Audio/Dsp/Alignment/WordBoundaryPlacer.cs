namespace HartsyInference.Audio.Dsp.Alignment;

/// <summary>Moves the start and end of every word of a timed text to where a boundary classifier scores them highest, as a dynamic program over the
/// boundaries in order: <c>start1 &lt; end1 &lt;= start2 &lt; end2 &lt;= ...</c>, each word at least a minimum number of frames long, each boundary within a window
/// of its anchor (for example the time a CTC alignment gave), and a penalty per frame moved away from the anchor. Not specific to any model: the start and end
/// scores come from whatever head is used.</summary>
public static class WordBoundaryPlacer
{
    private const double Unreachable = -1e18;

    /// <summary>Places the start and end of every word, <c>start1 &lt; end1 &lt;= start2 &lt; end2 &lt;= ...</c>, each word at least <paramref name="minDuration"/>
    /// frames long and each boundary within <paramref name="window"/> frames of its anchor, to maximize the boundary scores less <paramref name="penalty"/> per frame
    /// from the anchors. Null when no placement satisfies the constraints.</summary>
    public static (int Start, int End)[]? Place(double[] startScores, double[] endScores, (double Start, double End)[] anchors, int window, double penalty,
        int minDuration)
    {
        if (anchors.Length == 0)
        {
            return [];
        }
        int positionsCount = startScores.Length;
        int boundaries = 2 * anchors.Length;
        (int Start, int[] Index)[] back = new (int, int[])[boundaries];
        int previousStart = 0;
        double[] previousValues = [];
        double[] previousBest = [];
        int[] previousBestIndex = [];

        for (int boundary = 0; boundary < boundaries; boundary++)
        {
            double anchor = boundary % 2 == 0 ? anchors[boundary / 2].Start : anchors[boundary / 2].End;
            int low = (int)Math.Max(0, Math.Floor(anchor - window));
            int high = (int)Math.Min(positionsCount - 1, Math.Ceiling(anchor + window));
            if (low > high)
            {
                return null;
            }
            int length = high - low + 1;
            double[] source = boundary % 2 == 0 ? startScores : endScores;
            double[] scores = new double[length];
            for (int i = 0; i < length; i++)
            {
                scores[i] = source[low + i] - penalty * Math.Abs(low + i - anchor);
            }

            double[] values;
            if (boundary == 0)
            {
                values = scores;
            }
            else
            {
                // An end comes at least minDuration frames after its start, a start no earlier than the previous end.
                int gap = boundary % 2 == 1 ? minDuration : 0;
                values = new double[length];
                int[] pointer = new int[length];
                for (int i = 0; i < length; i++)
                {
                    int latest = Math.Min(low + i - gap, previousStart + previousValues.Length - 1) - previousStart;
                    bool reachable = latest >= 0;
                    double best = reachable ? previousBest[latest] : Unreachable;
                    values[i] = best > Unreachable / 2 ? scores[i] + best : Unreachable;
                    pointer[i] = reachable ? previousBestIndex[latest] : 0;
                }
                back[boundary] = (previousStart, pointer);
            }
            double maximum = double.NegativeInfinity;
            foreach (double v in values)
            {
                maximum = Math.Max(maximum, v);
            }
            if (maximum < Unreachable / 2)
            {
                return null;
            }

            previousStart = low;
            previousValues = values;
            previousBest = new double[length];
            previousBestIndex = new int[length];
            double running = double.NegativeInfinity;
            int runningIndex = 0;
            for (int i = 0; i < length; i++)
            {
                running = Math.Max(running, values[i]);
                // Among equal running maxima, the latest position.
                if (values[i] >= running)
                {
                    runningIndex = i;
                }
                previousBest[i] = running;
                previousBestIndex[i] = runningIndex;
            }
        }

        int argMax = 0;
        for (int i = 1; i < previousValues.Length; i++)
        {
            if (previousValues[i] > previousValues[argMax])
            {
                argMax = i;
            }
        }
        int position = previousStart + argMax;
        int[] path = new int[boundaries];
        path[boundaries - 1] = position;
        int windowStart = previousStart;
        for (int boundary = boundaries - 1; boundary > 0; boundary--)
        {
            (int start, int[] index) = back[boundary];
            position = start + index[position - windowStart];
            windowStart = start;
            path[boundary - 1] = position;
        }
        (int, int)[] result = new (int, int)[anchors.Length];
        for (int word = 0; word < anchors.Length; word++)
        {
            result[word] = (path[2 * word], path[2 * word + 1]);
        }
        return result;
    }
}
