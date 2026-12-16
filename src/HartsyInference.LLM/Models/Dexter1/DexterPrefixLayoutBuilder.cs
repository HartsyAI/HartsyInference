using HartsyInference.Core.Imaging;
using HartsyInference.Core.Rope;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Lays out the prefix of one step: prompt, frame, zoomed crop, history rows with their time markers, head tokens. The crop and
/// every history row sit at the frame patch they look at, so the model reads where the cursor was by position.</summary>
public sealed class DexterPrefixLayoutBuilder
{
    private readonly DexterConfig _config;
    private readonly int _visionStart;
    private readonly int _visionEnd;
    private readonly Func<string, IReadOnlyList<int>> _encodeMarker;

    /// <param name="encodeMarker">Token ids of a time marker text, without special tokens.</param>
    public DexterPrefixLayoutBuilder(DexterConfig config, int visionStartId, int visionEndId, Func<string, IReadOnlyList<int>> encodeMarker)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _encodeMarker = encodeMarker ?? throw new ArgumentNullException(nameof(encodeMarker));
        _visionStart = visionStartId;
        _visionEnd = visionEndId;
    }

    /// <summary>Whether a time marker precedes the history row that lies <paramref name="rowsBeforeNewest"/> rows before the newest.</summary>
    public bool HasMarker(int rowsBeforeNewest) =>
        rowsBeforeNewest > 0 && (((rowsBeforeNewest - _config.ActionOffset) % _config.ChunkSize) + _config.ChunkSize) % _config.ChunkSize == 0;

    /// <summary>The layout for <paramref name="inputs"/>.</summary>
    public DexterPrefixLayout Build(DexterLayoutInputs inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        Validate(inputs);
        Slots slots = new();
        slots.AddText(inputs.PromptIds);
        int promptLength = inputs.PromptIds.Count;
        slots.AddText([_visionStart]);
        MRopeGridSlots frame = slots.AddImage(DexterSegment.Frame, inputs.FrameRows, inputs.FrameCols, [0f, 0f, 1f, 1f], null);
        slots.AddText([_visionEnd]);
        slots.AddText([_visionStart]);
        slots.AddImage(DexterSegment.Fovea, inputs.FoveaRows, inputs.FoveaCols, [.. inputs.FoveaBox], frame);
        slots.AddText([_visionEnd]);
        float[] relative = DexterTimestamp.Relative(inputs.RowTimes);
        int rows = inputs.RowTimes.Count;
        List<int> stateSlots = new(rows);
        for (int row = 0; row < rows; row++)
        {
            if (HasMarker(rows - 1 - row))
            {
                slots.AddText(Marker(relative[row]));
            }
            stateSlots.Add(slots.AddState(row));
        }
        slots.AddHead(_config.HeadTokens.Total);
        for (int row = 0; row < rows; row++)
        {
            (int r, int c) = UnitPatchGrid.PatchUnder(inputs.CursorUnitXy[2 * row], inputs.CursorUnitXy[(2 * row) + 1], frame.Rows, frame.Cols);
            slots.PlaceAtPatch(stateSlots[row], frame, r, c);
        }
        return slots.Finish(promptLength);
    }

    private IReadOnlyList<int> Marker(float seconds)
    {
        string text = DexterTimestamp.Format(seconds);
        IReadOnlyList<int> ids = _encodeMarker(text);
        if (ids.Count == 0)
        {
            throw new InvalidDataException($"The tokenizer gave no ids for the time marker '{text}'.");
        }
        return ids;
    }

    private void Validate(DexterLayoutInputs inputs)
    {
        int rows = inputs.RowTimes.Count;
        if (rows != _config.HistoryRows || inputs.CursorUnitXy.Count != 2 * rows)
        {
            throw new ArgumentException($"A step reads {_config.HistoryRows} history rows with a time and a cursor each; "
                + $"got {rows} times and {inputs.CursorUnitXy.Count} cursor values.");
        }
        if (inputs.PromptIds.Count == 0)
        {
            throw new ArgumentException("The pointer head scores against the prompt, so the prompt needs at least one token.");
        }
        if (inputs.FrameRows < 1 || inputs.FrameCols < 1 || inputs.FoveaRows < 1 || inputs.FoveaCols < 1 || inputs.FoveaBox.Count != 4)
        {
            throw new ArgumentException("The frame and the crop need positive grids, and the crop a four-value box.");
        }
        if (inputs.RowTimes.Any(time => !double.IsFinite(time)) || inputs.CursorUnitXy.Any(value => !float.IsFinite(value))
            || inputs.FoveaBox.Any(value => !float.IsFinite(value)))
        {
            throw new ArgumentException("Row times, cursors and the crop box must be finite numbers.");
        }
    }

    private sealed class Slots
    {
        private readonly MRopeSlotBuilder _rope = new();
        private readonly List<DexterSegment> _segments = [];
        private readonly List<int> _indices = [];
        private readonly List<int> _textIds = [];
        private readonly List<float> _centres = [];
        private readonly List<float> _sizes = [];

        public void AddText(IReadOnlyList<int> ids)
        {
            int first = _textIds.Count;
            _rope.AddText(ids.Count);
            for (int i = 0; i < ids.Count; i++)
            {
                Append(DexterSegment.Text, first + i, 0f, 0f, 0f, 0f);
                _textIds.Add(ids[i]);
            }
        }

        public void AddHead(int count)
        {
            _rope.AddText(count);
            for (int i = 0; i < count; i++)
            {
                Append(DexterSegment.Head, i, 0f, 0f, 0f, 0f);
            }
        }

        public int AddState(int row)
        {
            Append(DexterSegment.State, row, 0f, 0f, 0f, 0f);
            return _rope.AddFloating();
        }

        public void PlaceAtPatch(int slot, MRopeGridSlots grid, int row, int col) => _rope.PlaceAtPatch(slot, grid, row, col);

        /// <summary>A grid of patches; inside another image it takes that image's positions at the patch under each of its centres.</summary>
        public MRopeGridSlots AddImage(DexterSegment segment, int rows, int cols, float[] box, MRopeGridSlots? inside)
        {
            float[] centres = new float[2 * rows * cols], sizes = new float[2 * rows * cols];
            UnitPatchGrid.Fill(rows, cols, box, centres, sizes);
            MRopeGridSlots grid = _rope.AddGrid(rows, cols, inside, box);
            for (int i = 0; i < rows * cols; i++)
            {
                Append(segment, i, centres[2 * i], centres[(2 * i) + 1], sizes[2 * i], sizes[(2 * i) + 1]);
            }
            return grid;
        }

        public DexterPrefixLayout Finish(int promptLength) =>
            new([.. _segments], [.. _indices], [.. _textIds], _rope.ToPositions(), [.. _centres], [.. _sizes], promptLength);

        private void Append(DexterSegment segment, int index, float cx, float cy, float sx, float sy)
        {
            _segments.Add(segment);
            _indices.Add(index);
            _centres.Add(cx);
            _centres.Add(cy);
            _sizes.Add(sx);
            _sizes.Add(sy);
        }
    }
}
