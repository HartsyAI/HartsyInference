namespace HartsyInference.Core.Backends.Attention;

/// <summary>Counts, on the calling thread, which attention rows actually ran between <see cref="Begin"/> and <see cref="End"/>: the
/// row each backend reports to <see cref="AttentionEvidence.Executed"/> once a call has completed, so a caller can log the row that ran
/// rather than one planned earlier (a CUDA row's admission can read free VRAM at the call). Always on, host-only and allocation-free per
/// call: outside a window the cost is one thread-static read.</summary>
/// <remarks>Rows are told apart by their capability id; a window keeps the first <see cref="Capacity"/> distinct ids and counts the
/// rest as other. Windows do not nest: <see cref="Begin"/> resets any window already open on the thread, so a caller opens one only
/// around work no other window spans. A window left open by a throw is simply reset by the next <see cref="Begin"/>.</remarks>
public static class AttentionRowTally
{
    /// <summary>Distinct row ids one window names.</summary>
    public const int Capacity = 4;

    [ThreadStatic] private static Window? t_window;

    /// <summary>Opens a window on this thread, dropping whatever an earlier window counted.</summary>
    public static void Begin()
    {
        Window window = t_window ??= new Window();
        Array.Clear(window.Ids);
        Array.Clear(window.Counts);
        window.Other = 0;
        window.Open = true;
    }

    /// <summary>Closes this thread's window and returns what ran in it; an empty snapshot when no window was open.</summary>
    public static AttentionRowSnapshot End()
    {
        Window? window = t_window;
        if (window is not { Open: true }) return default;
        window.Open = false;
        return new AttentionRowSnapshot(window.Ids[0], window.Ids[1], window.Ids[2], window.Ids[3],
            window.Counts[0], window.Counts[1], window.Counts[2], window.Counts[3], window.Other);
    }

    /// <summary>Counts one completed call on <paramref name="rowId"/> in this thread's open window, if any.</summary>
    internal static void Ran(string rowId)
    {
        Window? window = t_window;
        if (window is not { Open: true }) return;
        for (int i = 0; i < Capacity; i++)
        {
            if (window.Ids[i] is null)
            {
                window.Ids[i] = rowId;
                window.Counts[i] = 1;
                return;
            }
            if (string.Equals(window.Ids[i], rowId, StringComparison.Ordinal))
            {
                window.Counts[i]++;
                return;
            }
        }
        window.Other++;
    }

    private sealed class Window
    {
        public readonly string?[] Ids = new string?[Capacity];
        public readonly int[] Counts = new int[Capacity];
        public int Other;
        public bool Open;
    }
}

/// <summary>The attention rows one <see cref="AttentionRowTally"/> window saw, in first-run order, with their call counts. Equality
/// compares the ids only, so a caller can key on which rows ran without the counts.</summary>
public readonly record struct AttentionRowSnapshot(string? Id0, string? Id1, string? Id2, string? Id3,
    int Count0, int Count1, int Count2, int Count3, int Other)
{
    /// <summary>The ids alone, for keying on which rows ran.</summary>
    public (string?, string?, string?, string?, bool) Rows => (Id0, Id1, Id2, Id3, Other > 0);

    /// <summary>Whether no attention call completed in the window.</summary>
    public bool IsEmpty => Id0 is null;

    /// <summary>"row ×n, row ×n", or "none" for an empty window.</summary>
    public string Describe()
    {
        if (IsEmpty) return "none";
        System.Text.StringBuilder text = new();
        Append(text, Id0, Count0);
        Append(text, Id1, Count1);
        Append(text, Id2, Count2);
        Append(text, Id3, Count3);
        if (Other > 0) text.Append($", other rows ×{Other}");
        return text.ToString();
    }

    private static void Append(System.Text.StringBuilder text, string? id, int count)
    {
        if (id is null) return;
        if (text.Length > 0) text.Append(", ");
        text.Append(id).Append(" ×").Append(count);
    }
}
