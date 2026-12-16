namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Lays out the prefix of one step: prompt, frame, zoomed crop, history rows with their time markers, head tokens. The crop and
/// every history row sit at the frame patch they look at, so the model reads where the cursor was by position.</summary>
public sealed class DexterPrefixLayoutBuilder
{
    private readonly DexterConfig _config;
    private readonly int _visionStart;
    private readonly int _visionEnd;
    private readonly Func<string, IReadOnlyList<int>> _encodeMarker;
    private readonly Dictionary<string, IReadOnlyList<int>> _markers = new(StringComparer.Ordinal);

    /// <param name="encodeMarker">Token ids of a time marker text, without special tokens.</param>
    public DexterPrefixLayoutBuilder(DexterConfig config, int visionStartId, int visionEndId, Func<string, IReadOnlyList<int>> encodeMarker)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _encodeMarker = encodeMarker ?? throw new ArgumentNullException(nameof(encodeMarker));
        _visionStart = visionStartId;
        _visionEnd = visionEndId;
    }

    /// <summary>Whether a time marker precedes the history row that lies <paramref name="rowsBeforeNewest"/> rows before the newest.</summary>
    public bool HasMarker(int rowsBeforeNewest) => rowsBeforeNewest > 0 && ((rowsBeforeNewest - _config.ActionOffset) % _config.ChunkSize + _config.ChunkSize) % _config.ChunkSize == 0;

    /// <summary>The layout for <paramref name="inputs"/>.</summary>
    public DexterPrefixLayout Build(DexterLayoutInputs inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        Validate(inputs);
        Slots slots = new();
        slots.AddText(inputs.PromptIds);
        int promptLength = inputs.PromptIds.Count;
        slots.AddText([_visionStart]);
        (int Start, int Rows, int Cols) frame = slots.AddImage(DexterSegment.Frame, inputs.FrameRows, inputs.FrameCols, [0f, 0f, 1f, 1f], null);
        slots.AddText([_visionEnd]);
        slots.AddText([_visionStart]);
        float[] box = [.. inputs.FoveaBox];
        slots.AddImage(DexterSegment.Fovea, inputs.FoveaRows, inputs.FoveaCols, box, frame);
        slots.AddText([_visionEnd]);
        float[] relative = DexterTimestamp.Relative(inputs.RowTimes);
        int rows = inputs.RowTimes.Count;
        List<int> stateSlots = new(rows);
        for (int row = 0; row < rows; row++)
        {
            int beforeNewest = rows - 1 - row;
            if (HasMarker(beforeNewest))
            {
                slots.AddText(Marker(relative[row]));
            }
            stateSlots.Add(slots.AddState(row));
        }
        slots.AddHead(_config.HeadTokens.Total);
        for (int row = 0; row < rows; row++)
        {
            (int r, int c) = DexterPatchGeometry.PatchUnder(inputs.CursorUnitXy[2 * row], inputs.CursorUnitXy[(2 * row) + 1], frame.Rows, frame.Cols);
            slots.Place(stateSlots[row], frame.Start, frame.Start + r, frame.Start + c);
        }
        return slots.Finish(promptLength);
    }

    private IReadOnlyList<int> Marker(float seconds)
    {
        string text = DexterTimestamp.Format(seconds);
        if (!_markers.TryGetValue(text, out IReadOnlyList<int>? ids))
        {
            ids = _encodeMarker(text);
            if (ids.Count == 0)
            {
                throw new InvalidDataException($"The tokenizer gave no ids for the time marker '{text}'.");
            }
            _markers[text] = ids;
        }
        return ids;
    }

    private void Validate(DexterLayoutInputs inputs)
    {
        int rows = inputs.RowTimes.Count;
        if (rows != _config.HistoryRows || inputs.CursorUnitXy.Count != 2 * rows)
        {
            throw new ArgumentException($"A step reads {_config.HistoryRows} history rows with a time and a cursor each; got {rows} times and {inputs.CursorUnitXy.Count} cursor values.");
        }
        if (inputs.PromptIds.Count == 0)
        {
            throw new ArgumentException("The pointer head scores against the prompt, so the prompt needs at least one token.");
        }
        if (inputs.FrameRows < 1 || inputs.FrameCols < 1 || inputs.FoveaRows < 1 || inputs.FoveaCols < 1 || inputs.FoveaBox.Count != 4)
        {
            throw new ArgumentException("The frame and the crop need positive grids, and the crop a four-value box.");
        }
    }

    private sealed class Slots
    {
        private readonly List<DexterSegment> _segments = [];
        private readonly List<int> _indices = [];
        private readonly List<int> _textIds = [];
        private readonly List<int> _time = [];
        private readonly List<int> _height = [];
        private readonly List<int> _width = [];
        private readonly List<float> _centres = [];
        private readonly List<float> _sizes = [];
        private int _next;

        public void AddText(IReadOnlyList<int> ids)
        {
            int first = _textIds.Count;
            for (int i = 0; i < ids.Count; i++)
            {
                Append(DexterSegment.Text, first + i, _next + i, _next + i, _next + i, 0f, 0f, 0f, 0f);
                _textIds.Add(ids[i]);
            }
            _next += ids.Count;
        }

        public void AddHead(int count)
        {
            for (int i = 0; i < count; i++)
            {
                Append(DexterSegment.Head, i, _next + i, _next + i, _next + i, 0f, 0f, 0f, 0f);
            }
            _next += count;
        }

        public int AddState(int row)
        {
            int slot = _segments.Count;
            Append(DexterSegment.State, row, 0, 0, 0, 0f, 0f, 0f, 0f);
            return slot;
        }

        public void Place(int slot, int time, int height, int width)
        {
            _time[slot] = time;
            _height[slot] = height;
            _width[slot] = width;
        }

        /// <summary>A grid of patches; inside another image it takes that image's positions at the patch under each of its centres.</summary>
        public (int Start, int Rows, int Cols) AddImage(DexterSegment segment, int rows, int cols, float[] box, (int Start, int Rows, int Cols)? inside)
        {
            float[] centres = new float[2 * rows * cols], sizes = new float[2 * rows * cols];
            DexterPatchGeometry.Fill(rows, cols, box, centres, sizes);
            int start = _next;
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    int i = (r * cols) + c;
                    int time = start, height = start + r, width = start + c;
                    if (inside is { } frame)
                    {
                        (int pr, int pc) = DexterPatchGeometry.PatchUnder(centres[2 * i], centres[(2 * i) + 1], frame.Rows, frame.Cols);
                        time = frame.Start;
                        height = frame.Start + pr;
                        width = frame.Start + pc;
                    }
                    Append(segment, i, time, height, width, centres[2 * i], centres[(2 * i) + 1], sizes[2 * i], sizes[(2 * i) + 1]);
                }
            }
            _next += Math.Max(rows, cols);
            return (start, rows, cols);
        }

        public DexterPrefixLayout Finish(int promptLength)
        {
            int length = _segments.Count;
            int[] positions = new int[3 * length];
            _time.CopyTo(positions);
            _height.CopyTo(positions, length);
            _width.CopyTo(positions, 2 * length);
            return new DexterPrefixLayout([.. _segments], [.. _indices], [.. _textIds], positions, [.. _centres], [.. _sizes], promptLength);
        }

        private void Append(DexterSegment segment, int index, int time, int height, int width, float cx, float cy, float sx, float sy)
        {
            _segments.Add(segment);
            _indices.Add(index);
            _time.Add(time);
            _height.Add(height);
            _width.Add(width);
            _centres.Add(cx);
            _centres.Add(cy);
            _sizes.Add(sx);
            _sizes.Add(sy);
        }
    }
}
