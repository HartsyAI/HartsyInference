using HartsyInference.Diffusion.Models.Duo;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>Packed JiT-World conditioning for one target and optional scene history.
/// Omit private label padding since no live row can read it.</summary>
internal sealed class JitWorldBlock
{
    private (int Height, int Width) Grid { get; }
    internal bool IsContinuation { get; }
    internal int HistoryCount { get; }
    internal int FrameRows { get; }
    internal DuoLayout Layout { get; }
    internal IReadOnlyList<DuoGroup> Prompts { get; }
    internal IReadOnlyList<DuoMaskRect> Attention { get; }
    internal int[] OutputRows { get; }

    /// <summary>Text lengths start with the global prompt, then one independent prompt per track. Regions
    /// are row-major [five patch grids, tracks]. Each stereo audio position occupies two rows.</summary>
    internal JitWorldBlock(ReadOnlySpan<int> lengths, ReadOnlySpan<int> tags, ReadOnlySpan<bool> regions,
        int audioSteps, bool firstFrame, int height = 30, int width = 52)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(audioSteps);
        if (height <= 0 || width <= 0 || (height | width) % 2 != 0)
            throw new ArgumentException("Expected positive even H3 latent dimensions.");
        int frame = checked(height / 2 * (width / 2));
        Grid = (height, width);
        FrameRows = firstFrame ? frame : 0;
        int patches = checked(5 * frame);
        int tracks = lengths.Length - 1;
        if (tracks < 0 || tracks > 512 || regions.Length != (long)patches * tracks)
            throw new ArgumentException("Expected one mask column per label and at most 512 labels.", nameof(regions));
        List<DuoGroup> prompts = new List<DuoGroup>(lengths.Length);
        int text = 0;
        foreach (int length in lengths)
        {
            if (length <= 0 || length > tags.Length - text)
                throw new ArgumentException("Each prompt needs its own nonempty tag span.", nameof(lengths));
            prompts.Add(new DuoGroup(0, prompts.Count, DuoGroupKind.Text, DuoModality.None, text, text + length));
            text += length;
        }
        if (text != tags.Length || tags.ContainsAnyExcept(0, 1, 2))
            throw new ArgumentException("Expected one H3 modality tag per token.", nameof(tags));

        int audio = checked(text + patches);
        int target = checked(audio + audioSteps * 2);
        int memory = checked(target + patches);
        int end = checked(memory + (firstFrame ? frame : 0));
        double[] positions = new double[checked(end * 3)];
        MiniMaxH3RefBlock boxes = new MiniMaxH3RefBlock { Kind = "video", LatentT = 5, LatentH = height, LatentW = width };
        MiniMaxH3PackedLayout packed = new MiniMaxH3PackedLayout(text, 5, height, width, audioSteps, refs: [boxes]);
        packed.PositionIds.CopyTo(positions, 0);
        // The first-frame memory uses the target XY grid one unit before the video's origin.
        for (int row = memory; row < end; row++)
        {
            int src = (target + row - memory) * 3;
            positions[row * 3] = positions[target * 3] - 1;
            positions[row * 3 + 1] = positions[src + 1];
            positions[row * 3 + 2] = positions[src + 2];
        }

        int[] modalities = new int[end];
        tags.CopyTo(modalities);
        Array.Fill(modalities, 2, audio, target - audio);
        int[] times = new int[end];
        Array.Fill(times, 1, text, patches);
        Array.Fill(times, 2, audio, target - audio);
        Array.Fill(times, 3, target, patches);
        Array.Fill(times, 1, memory, end - memory);
        int[] textRows = Enumerable.Range(0, text).ToArray();
        int[] videoRows = [.. Enumerable.Range(text, patches), .. Enumerable.Range(target, end - target)];
        int[] audioRows = Enumerable.Range(audio, target - audio).ToArray();
        Layout = new DuoLayout([], end, end, positions, modalities, times, videoRows, audioRows, textRows, textRows, []);
        Prompts = prompts;
        OutputRows = Enumerable.Range(target, patches).ToArray();
        Attention = BuildAttention(prompts, regions, text, audio, target, memory, end);
    }

    /// <summary>Keep the previous clean output and current noisy output. Only the current condition
    /// supplies first-frame memory. Older scenes use separate slots independent of source age.</summary>
    internal JitWorldBlock(JitWorldBlock previous, JitWorldBlock current, int historyCount)
    {
        ArgumentNullException.ThrowIfNull(previous);
        ArgumentNullException.ThrowIfNull(current);
        ArgumentOutOfRangeException.ThrowIfNegative(historyCount);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(historyCount, 2);
        if (previous.IsContinuation || current.IsContinuation || previous.Grid != current.Grid)
            throw new ArgumentException("Expected two individual conditions on the same patch grid.");
        Grid = current.Grid;
        IsContinuation = true;
        HistoryCount = historyCount;
        FrameRows = current.FrameRows;
        DuoLayout a = previous.Layout;
        DuoLayout b = current.Layout;
        int patches = current.OutputRows.Length;
        int offset = a.Length - previous.FrameRows;
        int memory = checked(offset + b.Length);
        int end = checked(memory + patches * historyCount);
        int clean = previous.OutputRows[0];
        int target = offset + current.OutputRows[0];
        OutputRows = Enumerable.Range(target, patches).ToArray();

        // Translate the complete current condition as a unit, including its prompt and audio.
        double origin = a.Positions[clean * 3];
        double span = origin - a.TextRows.Length;
        double delta = origin + span - b.Positions[current.OutputRows[0] * 3];
        double[] positions = new double[checked(end * 3)];
        a.Positions.AsSpan(0, offset * 3).CopyTo(positions);
        b.Positions.CopyTo(positions, offset * 3);
        for (int i = offset; i < memory - FrameRows; i++) positions[i * 3] += delta;
        for (int i = memory - FrameRows; i < memory; i++) positions[i * 3] = origin - 1;

        int[] tags = new int[end];
        a.Tags.AsSpan(0, offset).CopyTo(tags);
        b.Tags.CopyTo(tags, offset);
        int[] times = new int[end];
        a.TimeIds.AsSpan(0, clean).CopyTo(times);
        b.TimeIds.CopyTo(times, offset);
        Array.Fill(times, 1, memory, end - memory);
        int[] text = [.. a.TextRows, .. b.TextRows.Select(i => offset + i)];
        int[] audio = [.. a.AudioRows, .. b.AudioRows.Select(i => offset + i)];
        int[] video = [.. a.VideoRows.Take(patches * 2), .. b.VideoRows.Select(i => offset + i),
            .. Enumerable.Range(memory, end - memory)];
        Layout = new DuoLayout([], end, end, positions, tags, times, video, audio, text,
            Enumerable.Range(0, text.Length).ToArray(), []);
        Prompts = [.. previous.Prompts, .. current.Prompts.Select(p => p with
        {
            Sample = 1, Start = p.Start + a.TextRows.Length, End = p.End + a.TextRows.Length,
        })];

        List<DuoMaskRect> rects = [];
        foreach (DuoMaskRect r in previous.Attention)
        {
            if (r.QStart < offset && r.KStart < offset)
                rects.Add(r with { KEnd = Math.Min(r.KEnd, offset) });
        }
        foreach (DuoMaskRect r in current.Attention)
            rects.Add(new(offset + r.QStart, offset + r.QEnd, offset + r.KStart, offset + r.KEnd));
        rects.Add(new(target, target + patches, clean, offset));
        for (int slot = 0; slot < historyCount; slot++)
        {
            int start = memory + slot * patches;
            a.Positions.AsSpan(clean * 3, patches * 3).CopyTo(positions.AsSpan(start * 3));
            for (int i = start; i < start + patches; i++) positions[i * 3] += (slot - 3) * span;
            rects.Add(new(start, start + patches, start, start + patches));
            rects.Add(new(target, target + patches, start, start + patches));
        }
        Attention = rects;
    }

    private static List<DuoMaskRect> BuildAttention(List<DuoGroup> prompts, ReadOnlySpan<bool> regions,
        int text, int audio, int target, int memory, int end)
    {
        // Text and boxes can read the global prompt and boxes. Audio adds itself. The target adds
        // itself and the first frame, while the first frame reads only itself.
        int global = prompts[0].End;
        List<DuoMaskRect> rects =
        [
            new(0, global, 0, global), new(0, global, text, audio),
            new(text, memory, 0, global), new(text, audio, text, audio),
            new(audio, target, text, target), new(target, memory, text, end),
        ];
        if (memory < end) rects.Add(new(memory, end, memory, end));
        int tracks = prompts.Count - 1;
        for (int track = 0; track < tracks; track++)
        {
            DuoGroup label = prompts[track + 1];
            rects.Add(new(label.Start, label.End, label.Start, label.End));
            // Only target queries inside this track's boxes may read its label. Merge adjacent
            // patches to keep the mask sparse, including when several labels overlap.
            int row = 0;
            while (row < memory - target)
            {
                if (!regions[row * tracks + track])
                {
                    row++;
                    continue;
                }
                int start = row++;
                while (row < memory - target && regions[row * tracks + track]) row++;
                rects.Add(new(target + start, target + row, label.Start, label.End));
            }
        }
        return rects;
    }
}
