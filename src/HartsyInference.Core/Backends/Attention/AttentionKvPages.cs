using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Attention;

/// <summary>Keys and values reached through a page table (docs/ATTENTION_CONTRACT.md §2): the call's key and value operands
/// are one layer's page buffers, <c>[1, kvHeads, pages × PageSize, D]</c>, and row <c>r</c> of the sequence is buffer row
/// <c>Table[r / PageSize] × PageSize + r mod PageSize</c>. A call with sequence lengths holds one line of the table per sequence,
/// all sequences sharing the page buffers (<see cref="AttentionCall.FromPagedDecodeWithLengths"/>).</summary>
/// <param name="Table">I32, one page index per <paramref name="PageSize"/> rows of the sequence, in order (with sequence lengths,
/// <c>[B, pages per line]</c>, a line per sequence). It covers at least the call's valid key length, or each sequence's. The owner
/// replaces the tensor when the table changes, so a reader never sees it edited in place, and a backend may keep its device copy
/// between calls.</param>
/// <param name="PageSize">Rows per page.</param>
/// <param name="HighestPage">The largest page index in <paramref name="Table"/>, stated by the owner so a call is checked
/// against the page buffers without reading the table back from a device.</param>
public readonly record struct AttentionKvPages(Tensor Table, int PageSize, int HighestPage)
{
    /// <summary>Pages the table lists.</summary>
    public int Pages => (int)Table.ElementCount;

    /// <summary>The owner states that no line lists a page twice among the pages its sequence's length reads (a top-k selection and
    /// its own tail group). Each key then counts once per sequence whatever order the pages are read in, so a backend may attend
    /// several sequences against the union of their pages. False (the default) promises nothing, and such a backend declines. It is
    /// not checked (reading a device table back would cost a sync on every call): a line that lists a page twice while this is set has
    /// that page's keys counted twice by such a backend.</summary>
    public bool DistinctPages { get; init; }
}
