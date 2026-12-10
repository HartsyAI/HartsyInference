namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>The Intent's system prefix and the rows of it the Realization reads: the tokens that overlap the assistant description and the
/// speech cue.</summary>
/// <remarks>Transcribed from inclusionAI/Duo <c>duo/models/intent/streaming.py::system_prefix</c> at 068e357. The whole system message is
/// rendered and tokenized once; a row is selected when its character span overlaps the description (inside its quotes) or the cue, so a token
/// that spans the opening quote and the description's first letters is selected. The two spans are the shared rows, description first.</remarks>
/// <param name="SystemContent">The system message content.</param>
/// <param name="InputIds">The rendered system message's ids.</param>
/// <param name="Keep">Per id, whether it is a shared row.</param>
/// <param name="DescriptionRows">Selected rows of the description.</param>
/// <param name="CueRows">Selected rows of the speech cue.</param>
public sealed record DuoIntentPrefix(string SystemContent, int[] InputIds, bool[] Keep, int DescriptionRows, int CueRows)
{
    /// <summary>The selected row indices, in order.</summary>
    public int[] SelectedRows => [.. Enumerable.Range(0, Keep.Length).Where(i => Keep[i])];

    /// <summary>Builds the prefix for <paramref name="description"/> (trimmed, as upstream strips it).</summary>
    /// <exception cref="ArgumentException">The description is empty.</exception>
    /// <exception cref="InvalidDataException">A section selects no row, or the two overlap.</exception>
    public static DuoIntentPrefix Build(DuoIntentTokens tokens, string chunkToken, string description)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(description);
        description = description.Trim();
        if (description.Length == 0) throw new ArgumentException("The assistant description is empty.", nameof(description));
        string system = DuoIntentText.SystemContent(chunkToken, description);
        string rendered = DuoIntentText.Render([new DuoIntentMessage("system", system)], generationPrompt: false);
        (int[] ids, (int Start, int End)[] offsets) = tokens.EncodeWithOffsets(rendered);
        int origin = rendered.IndexOf(system, StringComparison.Ordinal);
        int descriptionStart = origin + system.IndexOf('"' + description + '"', StringComparison.Ordinal) + 1;
        int cueStart = origin + system.LastIndexOf(DuoIntentText.SpeechCue, StringComparison.Ordinal);
        bool[] keep = new bool[ids.Length];
        int descriptionRows = Select(keep, offsets, descriptionStart, descriptionStart + description.Length);
        int cueRows = Select(keep, offsets, cueStart, cueStart + DuoIntentText.SpeechCue.Length);
        return new DuoIntentPrefix(system, ids, keep, descriptionRows, cueRows);
    }

    private static int Select(bool[] keep, (int Start, int End)[] offsets, int start, int stop)
    {
        List<int> rows = [];
        for (int i = 0; i < offsets.Length; i++)
        {
            if (offsets[i].Start < stop && offsets[i].End > start) rows.Add(i);
        }
        if (rows.Count == 0 || rows.Any(r => keep[r])) throw new InvalidDataException("Missing or overlapping shared P rows.");
        foreach (int r in rows) keep[r] = true;
        return rows.Count;
    }
}
