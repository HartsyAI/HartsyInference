using HartsyInference.Core.Imaging;

namespace HartsyInference.Core.Rope;

/// <summary>Where one image grid sits among the slots of an <see cref="MRopeSlotBuilder"/>.</summary>
/// <param name="FirstSlot">Slot of the grid's first patch; patches follow in row-major order.</param>
/// <param name="Start">The position the grid started at: its time axis, and the base of its row and column axes.</param>
/// <param name="Rows">Patch rows.</param>
/// <param name="Cols">Patch columns.</param>
public readonly record struct MRopeGridSlots(int FirstSlot, int Start, int Rows, int Cols);

/// <summary>Three-axis position ids for a prefix built slot by slot, where the slots are not one image and its text (see
/// <see cref="MRopePositions"/> for that): text and head tokens advance the three axes together; an image grid takes <c>(start, start + row,
/// start + col)</c> and moves the next position on by <c>max(rows, cols)</c>; a grid laid inside another takes the position of the outer patch under
/// each of its own centres; a floating slot (a cursor state, say) takes a position later and moves nothing.</summary>
public sealed class MRopeSlotBuilder
{
    private readonly List<int> _time = [];
    private readonly List<int> _height = [];
    private readonly List<int> _width = [];
    private int _next;

    /// <summary>Slots added so far.</summary>
    public int Count => _time.Count;

    /// <summary>The position the next text slot would take.</summary>
    public int NextPosition => _next;

    /// <summary>Adds <paramref name="count"/> slots that each advance all three axes by one; returns the first slot.</summary>
    public int AddText(int count)
    {
        if (count < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }
        int first = Count;
        for (int i = 0; i < count; i++)
        {
            Append(_next + i, _next + i, _next + i);
        }
        _next += count;
        return first;
    }

    /// <summary>Adds a slot with no position yet and no advance; <see cref="Place"/> gives it one. Returns the slot.</summary>
    public int AddFloating()
    {
        Append(0, 0, 0);
        return Count - 1;
    }

    /// <summary>Gives a slot its three positions.</summary>
    public void Place(int slot, int time, int height, int width)
    {
        _time[slot] = time;
        _height[slot] = height;
        _width[slot] = width;
    }

    /// <summary>Gives a slot the position of the patch (<paramref name="row"/>, <paramref name="col"/>) of <paramref name="grid"/>.</summary>
    public void PlaceAtPatch(int slot, MRopeGridSlots grid, int row, int col) => Place(slot, grid.Start, grid.Start + row, grid.Start + col);

    /// <summary>Adds a <paramref name="rows"/> x <paramref name="cols"/> grid. Inside another grid, <paramref name="box"/> (x, y, width, height in
    /// the unit square of the outer grid) places it: each patch takes the position of the outer patch under its centre. Otherwise it is read as
    /// the whole unit square and <paramref name="box"/> is ignored.</summary>
    public MRopeGridSlots AddGrid(int rows, int cols, MRopeGridSlots? inside = null, ReadOnlySpan<float> box = default)
    {
        if (rows < 1 || cols < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(rows), "A grid needs at least one patch.");
        }
        int first = Count, start = _next;
        float[] centres = new float[2 * rows * cols];
        if (inside is not null)
        {
            UnitPatchGrid.Fill(rows, cols, box, centres, new float[centres.Length]);
        }
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                int i = (r * cols) + c;
                if (inside is { } outer)
                {
                    (int outerRow, int outerCol) = UnitPatchGrid.PatchUnder(centres[2 * i], centres[(2 * i) + 1], outer.Rows, outer.Cols);
                    Append(outer.Start, outer.Start + outerRow, outer.Start + outerCol);
                }
                else
                {
                    Append(start, start + r, start + c);
                }
            }
        }
        _next += Math.Max(rows, cols);
        return new MRopeGridSlots(first, start, rows, cols);
    }

    /// <summary>The positions, axis-major: <c>[3 * Count]</c> (time, height, width).</summary>
    public int[] ToPositions()
    {
        int length = Count;
        int[] positions = new int[3 * length];
        _time.CopyTo(positions);
        _height.CopyTo(positions, length);
        _width.CopyTo(positions, 2 * length);
        return positions;
    }

    private void Append(int time, int height, int width)
    {
        _time.Add(time);
        _height.Add(height);
        _width.Add(width);
    }
}
