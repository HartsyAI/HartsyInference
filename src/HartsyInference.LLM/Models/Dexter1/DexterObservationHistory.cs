namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The observations of one episode, newest last: a frame handle (dropped once it is older than the frames kept), the cursor and button
/// row, the frame id and the time of each. It answers which rows and frames a step reads, with the recorded button presses placed on the control
/// grid, and which task text is in force at a frame. It keeps recorded data and returns data; it never acts on a screen.</summary>
/// <typeparam name="TFrame">What the caller keeps for a frame.</typeparam>
public sealed class DexterObservationHistory<TFrame>
    where TFrame : class
{
    private readonly int[] _offsets;
    private readonly int _inputFrameStrideMs;
    private readonly int _framesKept;
    private readonly int _controlHz;
    private readonly List<TFrame?> _frames = [];
    private readonly List<float[]> _states = [];
    private readonly List<int> _frameIds = [];
    private readonly List<double> _times = [];
    private readonly List<(int FrameId, string Task)> _taskSwitches = [];
    private readonly List<int> _buttonDownRows = [];

    /// <param name="offsets">Source-frame offsets of the history rows (<see cref="DexterEpisodeTiming.NativeOffsets"/>).</param>
    /// <param name="inputFrameStrideMs">How far before the newest frame the earlier input frame is taken.</param>
    /// <param name="framesKept">How many of the newest frames are kept; older ones are released.</param>
    /// <param name="controlHz">The control grid's rate.</param>
    /// <exception cref="ArgumentOutOfRangeException">The history keeps no frame. Upstream would set the newest frame to None at zero or below,
    /// which is an accident of its indexing rather than a meaning, so the port refuses it.</exception>
    public DexterObservationHistory(IReadOnlyList<int> offsets, int inputFrameStrideMs, int framesKept, int controlHz)
    {
        ArgumentNullException.ThrowIfNull(offsets);
        if (framesKept < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(framesKept), framesKept, "The history keeps at least one frame.");
        }
        _offsets = [.. offsets];
        _inputFrameStrideMs = inputFrameStrideMs;
        _framesKept = framesKept;
        _controlHz = controlHz;
    }

    /// <summary>How many observations are held.</summary>
    public int Count => _frames.Count;

    /// <summary>The frame ids, oldest first.</summary>
    public IReadOnlyList<int> FrameIds => _frameIds;

    /// <summary>The newest row, or null when empty.</summary>
    public float[]? NewestState => _states.Count == 0 ? null : _states[^1];

    /// <summary>Adds an observation. <paramref name="frame"/> may be null for one the model will not read.</summary>
    /// <exception cref="ArgumentException">The time is before the newest one's.</exception>
    public void Append(TFrame? frame, float[] state, int frameId, double seconds)
    {
        ArgumentNullException.ThrowIfNull(state);
        if (_times.Count > 0 && seconds < _times[^1])
        {
            throw new ArgumentException($"Observation {frameId} at t={seconds} is before the newest one at t={_times[^1]}.", nameof(seconds));
        }
        _frames.Add(frame);
        if (_frames.Count > _framesKept)
        {
            _frames[_frames.Count - _framesKept - 1] = null;
        }
        if (DexterButtons.ClickDims.Any(dim => !WasDown(dim) && DexterButtons.IsDown(state, dim)))
        {
            _buttonDownRows.Add(_states.Count);
        }
        _states.Add(state);
        _frameIds.Add(frameId);
        _times.Add(seconds);
    }

    /// <summary>Removes the newest observation.</summary>
    public void DropNewest()
    {
        _frames.RemoveAt(_frames.Count - 1);
        _states.RemoveAt(_states.Count - 1);
        _frameIds.RemoveAt(_frameIds.Count - 1);
        _times.RemoveAt(_times.Count - 1);
        if (_buttonDownRows.Count > 0 && _buttonDownRows[^1] == _states.Count)
        {
            _buttonDownRows.RemoveAt(_buttonDownRows.Count - 1);
        }
    }

    /// <summary>Forgets every observation and every task switch.</summary>
    public void Clear()
    {
        _frames.Clear();
        _states.Clear();
        _frameIds.Clear();
        _times.Clear();
        _buttonDownRows.Clear();
        ForgetTaskSwitches();
    }

    /// <summary>From frame <paramref name="frameId"/> on, the task is <paramref name="task"/>.</summary>
    /// <exception cref="ArgumentException">A switch at an earlier frame than the last one.</exception>
    public void SwitchTask(string task, int frameId)
    {
        ArgumentNullException.ThrowIfNull(task);
        if (_taskSwitches.Count > 0 && frameId < _taskSwitches[^1].FrameId)
        {
            throw new ArgumentException($"Task switch at frame {frameId} precedes the one at frame {_taskSwitches[^1].FrameId}.", nameof(frameId));
        }
        _taskSwitches.Add((frameId, task));
    }

    /// <summary>Forgets the task switches.</summary>
    public void ForgetTaskSwitches() => _taskSwitches.Clear();

    /// <summary>The task text in force at <paramref name="frameId"/>: the latest switch at or before it, or <paramref name="configured"/>.</summary>
    public string TaskInForce(string configured, int frameId)
    {
        string task = configured;
        foreach ((int switchFrame, string switched) in _taskSwitches)
        {
            if (frameId >= switchFrame)
            {
                task = switched;
            }
        }
        return task;
    }

    /// <summary>The time of the first observation of the instruction in force at <paramref name="frameId"/>.</summary>
    /// <exception cref="InvalidOperationException">The history is empty, or the instruction starts after the newest observation.</exception>
    public double InstructionStart(int frameId)
    {
        RequireRows("InstructionStart");
        int startFrame = _taskSwitches.Where(s => s.FrameId <= frameId).Select(s => s.FrameId).DefaultIfEmpty(_frameIds[0]).Max();
        int row = DexterEpisodeTiming.LeftmostAtLeast(_frameIds, startFrame);
        if (row == _frameIds.Count)
        {
            throw new InvalidOperationException(
                $"The instruction in force at frame {frameId} starts at frame {startFrame}, after the newest observation {_frameIds[^1]}.");
        }
        return _times[row];
    }

    /// <summary>What a step ending at row <paramref name="end"/> reads.</summary>
    /// <exception cref="InvalidOperationException">An input frame was released or never given.</exception>
    public DexterHistoryWindow<TFrame> ReadWindow(int end, int clickHoldMs)
    {
        int[] rows = Rows(end);
        int start = PlacementStart(rows[0], clickHoldMs);
        float[] placedRows = PlaceButtons(start, end, clickHoldMs, out int width);
        (int earlier, int newest) = DexterEpisodeTiming.InputFrameSlots(rows.Select(r => _times[r]).ToArray(), _inputFrameStrideMs);
        int[] inputs = [rows[earlier], rows[newest]];
        return new DexterHistoryWindow<TFrame>(
            inputs.Select(RequireFrame).ToArray(),
            inputs.Select(r => _frameIds[r]).ToArray(),
            rows.Select(r => placedRows.AsSpan((r - start) * width, width).ToArray()).ToArray(),
            rows.Select(r => _frameIds[r]).ToArray(),
            rows.Select(r => _times[r]).ToArray());
    }

    private bool WasDown(int dim) => _states.Count > 0 && DexterButtons.IsDown(_states[^1], dim);

    private void RequireRows(string what)
    {
        if (_frameIds.Count == 0)
        {
            throw new InvalidOperationException($"{what} needs an observation, and the history is empty.");
        }
    }

    private int[] Rows(int end)
    {
        if (end < 0 || end >= _frames.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(end), end, "The step must end at an observation that exists.");
        }
        return DexterEpisodeTiming.HistoryRows(end, _offsets);
    }

    private TFrame RequireFrame(int row) =>
        _frames[row] ?? throw new InvalidOperationException($"Observation {_frameIds[row]} has no frame, and the model reads it.");

    /// <summary>The first row whose recorded buttons can still reach the first history row, moved back past a press that is still held.</summary>
    private int PlacementStart(int firstRead, int clickHoldMs)
    {
        double period = 1.0 / _controlHz;
        int lastPress = DexterEpisodeTiming.RightmostAtMost(_buttonDownRows, firstRead) - 1;
        double reach = _times[firstRead] - DexterClickPlacement.HistoryClickReachSeconds(clickHoldMs, _controlHz);
        if (lastPress >= 0)
        {
            reach = Math.Min(reach, _times[_buttonDownRows[lastPress]] - period);
        }
        int start = DexterEpisodeTiming.RightmostAtMost(_times, reach) - 1;
        while (start > 0 && DexterButtons.ClickDims.Any(dim => DexterButtons.IsDown(_states[start], dim)))
        {
            start = _buttonDownRows[DexterEpisodeTiming.RightmostAtMost(_buttonDownRows, start) - 1] - 1;
        }
        return Math.Max(start, 0);
    }

    /// <summary>The rows <paramref name="start"/> to <paramref name="end"/> with their buttons placed on the grid, as the recorded width.</summary>
    private float[] PlaceButtons(int start, int end, int clickHoldMs, out int width)
    {
        width = _states[start].Length;
        if (width > DexterConfig.ActionDim)
        {
            throw new InvalidOperationException($"A state row has {width} values; at most {DexterConfig.ActionDim} are read.");
        }
        int count = end - start + 1;
        float[] rows = new float[count * DexterConfig.ActionDim];
        for (int i = 0; i < count; i++)
        {
            _states[start + i].AsSpan(0, width).CopyTo(rows.AsSpan(i * DexterConfig.ActionDim));
        }
        double[] times = _times.GetRange(start, count).ToArray();
        float[] placed = DexterClickPlacement.PlaceHistoryClicks(rows, times, 1.0 / _controlHz, _controlHz, clickHoldMs, _times[0]);
        float[] narrow = new float[count * width];
        for (int i = 0; i < count; i++)
        {
            Array.Copy(placed, i * DexterConfig.ActionDim, narrow, i * width, width);
        }
        return narrow;
    }
}
