using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Duo;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>Duo joint-media denoise pass on the H3 block stack, without a KV cache (PR 2f).
/// The graph is H3's block, token refiner and output head under the upstream names. What differs is the packed layout:
/// Duo rows arrive in any order, each with its own timestep index and modality tag, so the stream is gathered from the
/// three modality sources rather than spliced segment by segment. Padding rows stay zero, as upstream's zero buffer does.
/// RoPE comes from <see cref="DuoRope"/>, which casts positions to F32 before the angle, as upstream does.
/// The Duo attention bias is the square [S, S] mask of the live layout; the refiner has its own graph.</summary>
public sealed unsafe partial class MiniMaxH3Transformer
{
    /// <summary>The longest packed layout that takes one dense [S, S] bias (4·S² bytes). Longer layouts take the chunked route with a
    /// per-tile bias instead; the dense bias is never built past this length. The cached forward has no bias and uses it as the bound of its
    /// unchunked attention.</summary>
    internal const int MaxDuoDenseBiasRows = 32768;

    /// <summary>Byte budget for one query tile's bias ([rows, S] F32). Tile rows are this budget divided by 4·S, so a longer layout
    /// gets a narrower tile rather than a larger mask. 256 MiB is 1024 rows at S = 65536.</summary>
    internal const long DuoTileBudgetBytes = 256L * 1024 * 1024;

    // A query-dependent mask needs materialized scores on CUDA. Beyond the 32-bit index range,
    // keep each [heads, rows, seq] F32 score buffer within 2 GiB, leaving room for K/V and projections.
    private const long MaxDuoDenseScores = 1L << 32;
    private const long DuoScoreTileBudgetBytes = 2L << 30;

    /// <summary>The narrowest tile the budget may force. Below it the layout is refused rather than tiled into slivers.</summary>
    internal const int MinDuoTileRows = 64;

    /// <summary>The route one Duo forward takes: the chunk width attention runs at, and whether that width is a bias tile.</summary>
    internal readonly record struct DuoRoute(int ChunkRows, bool Tiled);

    /// <summary>Bounds the policy's chunk width by the mask budget and, when the full score matrix
    /// exceeds the index range, the score budget across all heads. The mask is shared across heads.</summary>
    /// <exception cref="NotSupportedException">The budget leaves fewer than <see cref="MinDuoTileRows"/> rows per tile.</exception>
    internal static DuoRoute ResolveDuoRoute(int seq, int chunkRows, int heads)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seq);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkRows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(heads);
        long scoresPerRow = (long)heads * seq;
        bool oversized = seq > MaxDuoDenseScores / scoresPerRow;
        if (!oversized && seq <= chunkRows && seq <= MaxDuoDenseBiasRows)
        {
            return new DuoRoute(chunkRows, false);
        }
        int budgetRows = DuoTileRowsFor(seq);
        if (oversized)
        {
            budgetRows = (int)Math.Min(budgetRows, DuoScoreTileBudgetBytes / sizeof(float) / scoresPerRow);
        }
        if (budgetRows < MinDuoTileRows)
        {
            throw new NotSupportedException(
                $"A Duo layout of {seq} rows and {heads} heads leaves {budgetRows} tile rows within the mask and score budgets. "
                + $"The minimum is {MinDuoTileRows}. Shorten the clip or the reference.");
        }
        return new DuoRoute(Math.Min(chunkRows, budgetRows), true);
    }

    /// <summary>Query rows one [rows, seq] F32 mask may take inside <see cref="DuoTileBudgetBytes"/>.</summary>
    internal static int DuoTileRowsFor(int seq) => (int)Math.Min(int.MaxValue, DuoTileBudgetBytes / ((long)seq * sizeof(float)));

    /// <summary>Borrowed query masks for one forward. Refill by height unless all tiles fit the recording budget.</summary>
    internal sealed class DuoTileMasks(IReadOnlyList<DuoMaskRect> rects, int seq) : IDisposable
    {
        private readonly Dictionary<int, Tensor> _byRows = new();
        private readonly List<Tensor> _tiles = [];
        private IBackend? _owner;
        private int _stride;

        /// <summary>Holds the exact mask tile for each query range across all layers of this prediction.</summary>
        internal void Prepare(IBackend backend, int stride, CancellationToken cancel)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stride);
            if (_stride != 0)
                throw new InvalidOperationException("Mask tiles have already been prepared.");
            _stride = stride;
            for (int first = 0; first < seq; first += stride)
            {
                cancel.ThrowIfCancellationRequested();
                int rows = Math.Min(stride, seq - first);
                Tensor tile = new Tensor(new TensorShape(rows, seq), DType.F32);
                _tiles.Add(tile);
                DuoAttentionBias.BuildRowsInto(rects, seq, first, rows, seq, tile.AsSpan<float>());
            }
            cancel.ThrowIfCancellationRequested();
            _owner = backend;
            backend.PreloadWeights(_tiles);
        }

        /// <summary>Borrowed until the next call or disposal. A prepared tile never changes its query range.</summary>
        public Tensor Tile(int rowStart, int rows)
        {
            if (_stride != 0)
            {
                if (rowStart < 0 || rowStart >= seq || rowStart % _stride != 0 || rows != Math.Min(_stride, seq - rowStart))
                    throw new ArgumentOutOfRangeException(nameof(rowStart), "The query range is outside the prepared tile layout.");
                return _tiles[rowStart / _stride];
            }
            if (!_byRows.TryGetValue(rows, out Tensor? tile))
            {
                tile = new Tensor(new TensorShape(rows, seq), DType.F32);
                _byRows[rows] = tile;
            }
            DuoAttentionBias.BuildRowsInto(rects, seq, rowStart, rows, seq, tile.AsSpan<float>());
            return tile;
        }

        public void Dispose()
        {
            try
            {
                _owner?.FreeWeights(_tiles);
            }
            finally
            {
                _owner = null;
                foreach (Tensor tile in _tiles)
                    tile.Dispose();
                _tiles.Clear();
                foreach (Tensor tile in _byRows.Values)
                    tile.Dispose();
                _byRows.Clear();
            }
        }
    }

    /// <summary>Runs one Duo denoise evaluation over <paramref name="layout"/>.</summary>
    /// <param name="mode">The visibility rule: causal for a denoise against a committed history, bidirectional for a full-context pass.</param>
    /// <param name="refinerGroups">The text groups over the refiner's own rows (<paramref name="textStates"/>), in source coordinates.</param>
    /// <param name="textStates">Text conditioning rows [T, textDim] before <c>context_embedder</c> (upstream <c>refiner_text</c>).</param>
    /// <param name="videoRows">Patchified video rows [layout.VideoRows.Length, videoPatchDim], in <c>VideoRows</c> order.</param>
    /// <param name="audioRows">Audio rows [layout.AudioRows.Length, audioDim], in <c>AudioRows</c> order; null only when the layout has none.</param>
    /// <param name="times">The distinct timesteps in [0, 1], unscaled; <c>layout.TimeIds</c> indexes this array.</param>
    /// <param name="roleEmbeddingEnabled">Upstream keeps role embeddings disabled and zero-initialised. Passing true is refused, not ignored.</param>
    /// <param name="chunkRowsOverride">Test seam: forces the chunk width instead of the VRAM policy. A width below the sequence takes the
    /// tiled route, so the tiled bias can be checked against the dense bias on a small layout.</param>
    /// <remarks><see cref="ResolveDuoRoute"/> chooses one dense bias or a bias per query tile based on
    /// sequence length, head count and chunk width. All inputs are validated before the first device allocation.
    /// The body is F32. The bias and index
    /// tensors are written through host pointers, as <c>BuildModulationIndex</c> does, so they must live where the host can write. The tiled
    /// bias is applied through the chunked path's score mask, which CPU SDPA reads; the GPU backends' mask support is not verified here.</remarks>
    internal (Tensor Video, Tensor? Audio) ForwardDuo(IBackend backend, DuoLayout layout, DuoAttentionMode mode,
        IReadOnlyList<DuoGroup> refinerGroups, Tensor textStates, Tensor videoRows, Tensor? audioRows,
        float[] times, bool roleEmbeddingEnabled = false, int? chunkRowsOverride = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(refinerGroups);
        ArgumentNullException.ThrowIfNull(textStates);
        ArgumentNullException.ThrowIfNull(videoRows);
        ArgumentNullException.ThrowIfNull(times);
        if (roleEmbeddingEnabled)
        {
            throw new NotSupportedException("Duo role embeddings are disabled upstream and are not ported; refusing rather than ignoring them.");
        }
        return ForwardPacked(backend, layout, mode, refinerGroups, textStates, videoRows, audioRows, times, chunkRowsOverride, null);
    }

    /// <summary>One endpoint-conditioned JiT-World velocity prediction. Pack previous boxes and clean rows when
    /// continuing, then current boxes, target and memory. Only the target goes through the output head.</summary>
    internal Tensor ForwardJitWorld(IBackend backend, JitWorldBlock block, Tensor text, Tensor video, Tensor audio,
        float time, float audioTime = 1f, int? chunkRowsOverride = null, MiniMaxH3Transformer.JitSession? session = null,
        int step = -1, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(block);
        cancel.ThrowIfCancellationRequested();
        if (!(time >= 0 && time <= 1)) throw new ArgumentOutOfRangeException(nameof(time));
        if (!(audioTime >= 0 && audioTime <= 1)) throw new ArgumentOutOfRangeException(nameof(audioTime));
        if (_config.UseAdalnCurves || DuoAdalnTimes.Count > 0)
            throw new NotSupportedException("JiT-World requires the original H3 time embedder and block projections.");
        session?.Validate(this, backend, step, time, audioTime);
        DuoLayout layout = block.Layout;
        CheckRows(text, layout.TextRows.Length, _config.TextDim, nameof(text));
        CheckRows(video, layout.VideoRows.Length, _config.VideoPatchDim, nameof(video));
        CheckRows(audio, layout.AudioRows.Length, _config.AudioChannels, nameof(audio));
        return ForwardPacked(backend, layout, DuoAttentionMode.Causal, block.Prompts, text, video, audio,
            [1f, 0.999f, audioTime, time], chunkRowsOverride, block, session, step, cancel).Video;

        static void CheckRows(Tensor tensor, int rows, int cols, string name)
        {
            ArgumentNullException.ThrowIfNull(tensor, name);
            if (tensor.Shape != new TensorShape(rows, cols) || tensor.DType != DType.F32)
                throw new ArgumentException($"Expected F32 [{rows}, {cols}].", name);
        }
    }

    private (Tensor Video, Tensor? Audio) ForwardPacked(IBackend backend, DuoLayout layout, DuoAttentionMode mode,
        IReadOnlyList<DuoGroup> refinerGroups, Tensor textStates, Tensor videoRows, Tensor? audioRows,
        float[] times, int? chunkRowsOverride, JitWorldBlock? scene, JitSession? session = null, int step = -1,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ValidateDuoInputs(layout, refinerGroups, (int)textStates.Shape[0], videoRows, audioRows, times.Length);
        if (chunkRowsOverride is int forcedRows)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(forcedRows);
        }
        int[]? adalnRows = DuoAdalnTableRows(times);

        int hidden = _config.HiddenSize;
        int seq = layout.Length;
        int headDim = _config.AttentionHeadDim;
        int textCount = layout.TextRows.Length, videoCount = layout.VideoRows.Length, audioCount = layout.AudioRows.Length;

        // Route first: one dense bias for a sequence that fits, a reused per-tile bias for anything longer. No S x S matrix is built
        // on the tiled route. Every allocation below is a `using`, so a throw disposes whatever was already built.
        (long freeBytes, _) = backend.GetVramInfo();
        int chunkRows = chunkRowsOverride ?? MiniMaxH3ChunkPolicy.ResolveChunkRows(seq, _config, BodyDType, freeBytes, backend);
        DuoRoute route = ResolveDuoRoute(seq, chunkRows, _config.NumAttentionHeads);
        IReadOnlyList<DuoMaskRect> rects = scene?.Attention ?? DuoMask.Build(layout.Groups, layout.Groups, mode);
        DuoAttentionBias.ValidateRows(rects, seq, seq);
        using Tensor? bias = route.Tiled ? null : DuoDeviceWindow.Upload(new TensorShape(seq, seq), DuoAttentionBias.BuildRows(rects, seq, 0, seq, seq));
        using DuoTileMasks? tiles = route.Tiled ? new DuoTileMasks(rects, seq) : null;
        BlockAttention attention = route.Tiled ? BlockAttention.Tiled(tiles!.Tile) : BlockAttention.Dense(bias!);
        using Tensor tEmb = scene is null ? BuildTimeEmbedding(backend, times) : JitWorldEmbedding(backend, times);
        using Tensor modIndex = BuildDuoModulationIndex(layout);
        (float[] cosValues, float[] sinValues) = DuoRope.Tables(layout.Positions, headDim);
        using Tensor cos = DuoDeviceWindow.Upload(new TensorShape(seq, headDim), cosValues);
        using Tensor sin = DuoDeviceWindow.Upload(new TensorShape(seq, headDim), sinValues);

        Tensor stream = BuildDuoStream(backend, layout, refinerGroups, mode, textStates, videoRows, audioRows, hidden,
            textCount, videoCount, audioCount);
        try
        {
            if (session is not null)
            {
                session.BeginBody(route);
                if (tiles is not null && backend.StreamingCache is not null
                    && JitSession.CanRetainMasks(backend.GetDeviceMemoryUsage(), HostMemoryInfo.AvailableBytes(), _config, seq, route))
                {
                    tiles.Prepare(backend, route.ChunkRows, cancel);
                }
                session.Run(ref stream, tEmb, modIndex, cos, sin, route, attention, step, cancel);
            }
            else
            {
                for (int i = 0; i < _config.NumLayers; i++)
                {
                    cancel.ThrowIfCancellationRequested();
                    ForwardNamedBlock(backend, ref stream, tEmb, modIndex, cos, sin, $"blocks.{i}", route.ChunkRows, attention, adalnRows);
                }
            }

            // norm_out and the output heads: shared with the cached forward.
            return DuoHead(backend, stream, tEmb, layout, times.Length, scene is null && audioCount > 0, scene?.OutputRows);
        }
        finally
        {
            stream.Dispose();
        }
    }

    /// <summary>The frozen delta embedder is a copy of the time embedder. Only the last (target) time
    /// changes to the clean endpoint. Blend after the nonlinear projections.</summary>
    private Tensor JitWorldEmbedding(IBackend backend, float[] times)
    {
        float[] endpoint = (float[])times.Clone();
        endpoint[^1] = 1f;
        using Tensor current = BuildTimeEmbedding(backend, times);
        using Tensor clean = BuildTimeEmbedding(backend, endpoint);
        backend.Scale(current, current, 0.75f);
        backend.Scale(clean, clean, 0.25f);
        Tensor result = new Tensor(current.Shape, DType.F32);
        try
        {
            backend.Add(result, current, clean);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    /// <summary>The input checks both Duo forwards share, run before any allocation. The caller has already refused null arguments and
    /// the roles flag; <paramref name="textRows"/> is 0 when there is no text stream.</summary>
    private void ValidateDuoInputs(DuoLayout layout, IReadOnlyList<DuoGroup> refinerGroups, int textRows, Tensor videoRows,
        Tensor? audioRows, int timestepCount)
    {
        if (BodyDType != DType.F32)
        {
            throw new NotSupportedException("The Duo forward runs an F32 body; its zero-row gather is F32-only.");
        }
        if (layout.VideoRows.Length == 0)
        {
            throw new NotSupportedException("A Duo layout with no video rows is not supported; every target carries video.");
        }
        if (audioRows is null && layout.AudioRows.Length > 0)
        {
            throw new ArgumentException("The layout has audio rows, so audioRows must be given.", nameof(audioRows));
        }
        if (audioRows is not null && !_config.HasAudio)
        {
            throw new ArgumentException("This checkpoint has no audio stream, so audioRows must be null.", nameof(audioRows));
        }
        if (videoRows.Shape[0] != layout.VideoRows.Length)
        {
            throw new ArgumentException($"Video rows {videoRows.Shape[0]} do not match the layout's {layout.VideoRows.Length}.", nameof(videoRows));
        }
        if (audioRows is not null && audioRows.Shape[0] != layout.AudioRows.Length)
        {
            throw new ArgumentException($"Audio rows {audioRows.Shape[0]} do not match the layout's {layout.AudioRows.Length}.", nameof(audioRows));
        }
        if (timestepCount == 0)
        {
            throw new ArgumentException("At least one timestep is needed.", "times");
        }
        if (textRows == 0 && layout.TextRows.Length > 0)
        {
            throw new ArgumentException("The layout has text rows, so textStates must be given with at least one row.", "textStates");
        }
        ValidateDuoRefinerGroups(refinerGroups, textRows);
        ValidateDuoTimeIds(layout, timestepCount);
    }

    /// <summary>Bounds-checks each refiner group against the text rows it names, before any allocation.</summary>
    private static void ValidateDuoRefinerGroups(IReadOnlyList<DuoGroup> refinerGroups, int textRows)
    {
        foreach (DuoGroup group in refinerGroups)
        {
            if (group.Start < 0 || group.End < group.Start || group.End > textRows)
            {
                throw new ArgumentException($"Refiner group [{group.Start}, {group.End}) lies outside the {textRows} text rows.", nameof(refinerGroups));
            }
        }
    }

    /// <summary>Refuses a timestep index beyond <paramref name="timestepCount"/>, before any allocation.</summary>
    private static void ValidateDuoTimeIds(DuoLayout layout, int timestepCount)
    {
        for (int r = 0; r < layout.Length; r++)
        {
            int time = layout.TimeIds[r];
            if (time < 0 || time >= timestepCount)
            {
                throw new ArgumentOutOfRangeException(nameof(layout), time, $"Row {r} names timestep {time}; only {timestepCount} were given.");
            }
        }
    }

    /// <summary>Refines the text rows, projects video and audio, and gathers all three into the packed stream [S, hidden].
    /// Source row <c>k</c> of the concatenation is text <c>k</c>, then video, then audio; the last source row is zero for padding.</summary>
    private Tensor BuildDuoStream(IBackend backend, DuoLayout layout, IReadOnlyList<DuoGroup> refinerGroups,
        DuoAttentionMode mode, Tensor? textStates, Tensor videoRows, Tensor? audioRows, int hidden,
        int textCount, int videoCount, int audioCount)
    {
        // Text is optional: a layout with no text rows, or an empty text stream, skips the refiner.
        using Tensor? refined = textStates is not null && textStates.Shape[0] > 0
            ? DuoRefinedText(backend, textStates, refinerGroups, mode)
            : null;
        using Tensor? selected = textCount > 0 ? Gather(backend, refined!, layout.TextSourceRows) : null;
        using Tensor videoEmbed = ProjectIntoStream(backend, videoRows, "video_patch_proj", hidden);
        using Tensor? audioEmbed = audioCount > 0 ? ProjectIntoStream(backend, audioRows!, "audio_patch_proj", hidden) : null;
        using Tensor zero = new Tensor(new TensorShape(1, hidden), DType.F32);
        zero.AsSpan<float>().Clear();

        List<Tensor> pieces = new List<Tensor>(4);
        if (selected is not null) pieces.Add(selected);
        if (videoCount > 0) pieces.Add(videoEmbed);
        if (audioEmbed is not null) pieces.Add(audioEmbed);
        pieces.Add(zero);

        int sourceRows = textCount + videoCount + audioCount + 1;
        using Tensor source = new Tensor(new TensorShape(sourceRows, hidden), DType.F32);
        backend.Concat(source, CollectionsMarshal.AsSpan(pieces), 0);

        int zeroRow = sourceRows - 1;
        int[] packed = new int[layout.Length];
        Array.Fill(packed, zeroRow);
        for (int k = 0; k < textCount; k++) packed[layout.TextRows[k]] = k;
        for (int k = 0; k < videoCount; k++) packed[layout.VideoRows[k]] = textCount + k;
        for (int k = 0; k < audioCount; k++) packed[layout.AudioRows[k]] = textCount + videoCount + k;
        return Gather(backend, source, packed);
    }

    /// <summary>The Duo token refiner: the shared <see cref="RefineText"/> body, masked by the refiner's own graph built from
    /// <paramref name="refinerGroups"/>, not from the packed layout. Projects always, so H3's hidden-width shortcut is off.
    /// Only called with at least one text row.</summary>
    private Tensor DuoRefinedText(IBackend backend, Tensor textStates, IReadOnlyList<DuoGroup> refinerGroups, DuoAttentionMode mode)
    {
        using Tensor? bias = DuoRefinerBias(refinerGroups, (int)textStates.Shape[0], mode);
        return RefineText(backend, textStates, bias, passthroughWhenHidden: false);
    }

    /// <summary>The refiner's visibility bias over its own rows, or null when the refiner has no blocks, as upstream builds the graph only for blocks.</summary>
    private Tensor? DuoRefinerBias(IReadOnlyList<DuoGroup> refinerGroups, int rows, DuoAttentionMode mode) =>
        _config.TokenRefinerNumLayers > 0
            ? DuoDeviceWindow.Upload(new TensorShape(rows, rows),
                DuoAttentionBias.Build(DuoMask.Build(refinerGroups, refinerGroups, mode, refiner: true), rows, rows))
            : null;

    /// <summary>Per-row AdaLN index <c>timeIds * 3 + max(tag, 0)</c>, the row layout the block tables are built for.
    /// Same definition as <see cref="DuoLayout.AdalnRow"/>; the layout's time ids must already be validated.</summary>
    private static Tensor BuildDuoModulationIndex(DuoLayout layout)
    {
        Tensor index = new Tensor(new TensorShape(layout.Length), DType.I32);
        int* p = (int*)index.DataPointer;
        for (int r = 0; r < layout.Length; r++)
        {
            p[r] = layout.AdalnRow(r);
        }
        return index;
    }

    /// <summary>Per-row time index for norm_out, which has one table row per timestep and no modality.</summary>
    private static Tensor BuildDuoTimeIndex(DuoLayout layout)
    {
        Tensor index = new Tensor(new TensorShape(layout.Length), DType.I32);
        int* p = (int*)index.DataPointer;
        for (int r = 0; r < layout.Length; r++)
        {
            p[r] = layout.TimeIds[r];
        }
        return index;
    }

    /// <summary>Gathers the rows at <paramref name="rows"/> into a fresh [rows.Length, cols] tensor of <paramref name="src"/>'s dtype.</summary>
    private static Tensor Gather(IBackend backend, Tensor src, int[] rows)
    {
        Tensor outT = new Tensor(new TensorShape(rows.Length, src.Shape[1]), src.DType);
        backend.GatherRows(outT, src, rows);
        return outT;
    }

    /// <summary>Output head: a bias-carrying linear from the stream to one modality's patch width. Takes ownership of <paramref name="x"/>.</summary>
    private Tensor LinearDuoHead(IBackend backend, Tensor x, string prefix)
    {
        try
        {
            Tensor weight = Require($"{prefix}.weight");
            Tensor outT = new Tensor(new TensorShape(x.Shape[0], weight.Shape[0]), DType.F32);
            backend.Linear(outT, x, weight, Optional($"{prefix}.bias"));
            return outT;
        }
        finally
        {
            x.Dispose();
        }
    }

}
