using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Models.Heads;

/// <summary>The weights of one up block: a 1x2x2 transposed convolution and a 3x3x3 causal convolution. Shapes follow the
/// PyTorch layouts, <c>[Cin, Cmid, 2, 2]</c> or <c>[Cin, Cmid, 1, 2, 2]</c> for the transposed convolution and <c>[Cout, Cmid, 3, 3, 3]</c> for the other.</summary>
public sealed record ConvPixelUpBlockWeights(Tensor TransposeWeight, Tensor? TransposeBias, Tensor ConvWeight, Tensor? ConvBias);

/// <summary>The weights of a <see cref="ConvPixelHead"/>: a 3x1x1 bottleneck convolution, the up blocks in the order they run,
/// and a 3x1x1 output convolution. The caller keeps ownership of the tensors.</summary>
public sealed record ConvPixelHeadWeights(Tensor BottleneckWeight, Tensor? BottleneckBias,
    IReadOnlyList<ConvPixelUpBlockWeights> UpBlocks, Tensor OutputWeight, Tensor? OutputBias)
{
    /// <summary>Engine name of the bottleneck weight, which marks a converted checkpoint that carries this head.</summary>
    public const string BottleneckKey = "pixel_head.bottleneck.weight";

    /// <summary>Engine name of the output convolution's weight.</summary>
    public const string OutputKey = "pixel_head.output.weight";

    /// <summary>Picks the head's weights out of a converted checkpoint by their engine names (<c>pixel_head.bottleneck</c>,
    /// <c>pixel_head.up_blocks.N.transpose</c> and <c>.conv</c>, <c>pixel_head.output</c>); a checkpoint converter maps a release's own names
    /// to these. The tensors stay the checkpoint's.</summary>
    public static ConvPixelHeadWeights FromCheckpoint(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        List<ConvPixelUpBlockWeights> blocks = [];
        for (int i = 0; weights.TryGetValue($"pixel_head.up_blocks.{i}.transpose.weight", out Tensor? up); i++)
        {
            blocks.Add(new ConvPixelUpBlockWeights(up, weights.GetValueOrDefault($"pixel_head.up_blocks.{i}.transpose.bias"),
                weights[$"pixel_head.up_blocks.{i}.conv.weight"], weights.GetValueOrDefault($"pixel_head.up_blocks.{i}.conv.bias")));
        }
        return new ConvPixelHeadWeights(weights[BottleneckKey], weights.GetValueOrDefault("pixel_head.bottleneck.bias"), blocks,
            weights[OutputKey], weights.GetValueOrDefault("pixel_head.output.bias"));
    }
}

/// <summary>A convolutional head that renders a DiT's token grid to pixels: the timestep embedding is added to the tokens and a SiLU
/// applied, a 3x1x1 causal convolution mixes the grid, followed by a SiLU, each up block doubles the height and width (a 1x2x2
/// transposed convolution, a 3x3x3 causal convolution, SiLU), and a 3x1x1 causal convolution writes the output channels. Every
/// temporal kernel has size 3 and pads the past side only, with zeros, so a frame reads itself and the two before it.
/// <para>Follows the released code of "Back to Pixels" (Roblox/PixVid, <c>head_dip</c>). The paper (arXiv 2611.17336, App. A.2) does not
/// mention the SiLU after the bottleneck.</para>
/// <para>Runs in F32. The activations of the last up block dominate its memory, so <see cref="FramesPerChunk"/> renders a clip a few
/// frames at a time with the convolutions' history carried over, which gives the same result.</para></summary>
public sealed class ConvPixelHead : IDitOutputHead, IDisposable
{
    private const int FrameAxis = 2;
    // What a backend holds beside the tensors of a step, fitted to the measurements in FramesPerChunk: a second copy of each, and a constant.
    private const int WorkspaceFactor = 2;
    private const long WorkspaceFixedBytes = 1280L << 20;
    private readonly int _inputDim;
    private readonly CausalConv3d _bottleneck;
    private readonly List<UpBlock> _blocks = [];
    private readonly CausalConv3d _output;
    private int _framesPerChunk;
    private int _disposed;

    /// <summary>Validates the weight shapes against <paramref name="inputDim"/> and builds the head, with its own F32 copies of the weights.</summary>
    /// <param name="inputDim">The DiT width D.</param>
    public ConvPixelHead(int inputDim, ConvPixelHeadWeights weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        if (weights.UpBlocks.Count == 0) throw new ArgumentException("A pixel head needs at least one up block.", nameof(weights));
        _inputDim = inputDim;
        Expect(weights.BottleneckWeight, "bottleneck", inputDim, inputDim, 3, 1, 1);
        int channels = inputDim;
        for (int i = 0; i < weights.UpBlocks.Count; i++)
        {
            ConvPixelUpBlockWeights block = weights.UpBlocks[i];
            TensorShape up = block.TransposeWeight.Shape;
            bool spatial = up.Rank == 4 || (up.Rank == 5 && up[2] == 1);
            if (!spatial || up[0] != channels || up[up.Rank - 2] != 2 || up[up.Rank - 1] != 2)
                throw new ArgumentException($"Up block {i}: the transposed convolution weight must be [{channels}, C, 2, 2] or [{channels}, C, 1, 2, 2]; got {up}.");
            int mid = (int)up[1];
            if (block.ConvWeight.Shape.Rank != 5 || block.ConvWeight.Shape[1] != mid
                || block.ConvWeight.Shape[2] != 3 || block.ConvWeight.Shape[3] != 3 || block.ConvWeight.Shape[4] != 3)
                throw new ArgumentException($"Up block {i}: the convolution weight must be [C, {mid}, 3, 3, 3]; got {block.ConvWeight.Shape}.");
            channels = (int)block.ConvWeight.Shape[0];
        }
        if (weights.OutputWeight.Shape.Rank != 5 || weights.OutputWeight.Shape[1] != channels
            || weights.OutputWeight.Shape[2] != 3 || weights.OutputWeight.Shape[3] != 1 || weights.OutputWeight.Shape[4] != 1)
            throw new ArgumentException($"The output convolution weight must be [C, {channels}, 3, 1, 1]; got {weights.OutputWeight.Shape}.");

        // The constructor does not return when a copy fails, so no Dispose of the caller's could reach the earlier ones.
        try
        {
            _bottleneck = new CausalConv3d(weights.BottleneckWeight, weights.BottleneckBias, padT: 1);
            foreach (ConvPixelUpBlockWeights block in weights.UpBlocks) _blocks.Add(UpBlock.CopyOf(block));
            _output = new CausalConv3d(weights.OutputWeight, weights.OutputBias, padT: 1);
        }
        catch
        {
            _bottleneck?.Dispose();
            foreach (UpBlock block in _blocks) block.Dispose();
            throw;
        }
        OutputChannels = (int)weights.OutputWeight.Shape[0];
        UpBlockCount = weights.UpBlocks.Count;
    }

    /// <summary>Output channels (3 for an RGB-like space).</summary>
    public int OutputChannels { get; }

    /// <summary>How many times the head doubles the height and width: a patch of 2^N pixels needs N up blocks.</summary>
    public int UpBlockCount { get; }

    /// <summary>The most frames <see cref="Forward"/> renders at once; 0 renders the whole clip at once. The result is the same.
    /// <para>The last up block sets the memory: its convolution holds its input, a padded copy of it and its output at full size, and a
    /// backend adds its own copies and workspace. For 21 frames of 480x832 with the 1.3B model's widths, CUDA used 2.9 GiB above the weights
    /// with 1 frame a chunk, 4.5 GiB with 3 and 5.4 GiB with 6 (RTX 3060, F32). The whole clip at once was not measured; those three
    /// tensors alone are 10.4 GiB. <see cref="ChunkFramesFor"/> picks a size from the free memory. Do not change it during a forward.</para></summary>
    public int FramesPerChunk
    {
        get => _framesPerChunk;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            _framesPerChunk = value;
        }
    }

    /// <summary>The device memory one chunk of <paramref name="frames"/> frames needs above the weights, for a token grid of
    /// <paramref name="gridHeight"/> x <paramref name="gridWidth"/>: the largest up block's convolution (its input, the copy padded with two frames
    /// of history, its output), with the backend's share. An upper estimate of the CUDA use measured in <c>TheEstimateCoversWhatCudaUsed</c>.</summary>
    public long WorkspaceBytes(int gridHeight, int gridWidth, int frames) => WorkspaceBytes(BlockWidths(), gridHeight, gridWidth, frames);

    /// <summary>The largest <see cref="FramesPerChunk"/> whose <see cref="WorkspaceBytes"/> is inside <paramref name="budgetBytes"/>; 0 when the
    /// whole clip of <paramref name="frames"/> frames fits at once.</summary>
    /// <param name="refuseBelowOneFrame">True for a streamed run: when not even one frame fits <paramref name="budgetBytes"/>, the head refuses
    /// rather than run over the budget. False, the default, for a preloaded run (Vulkan, or a policy that forbids streaming): the head renders
    /// one frame, as main did.</param>
    /// <exception cref="OutOfMemoryException">Not even one frame fits, and <paramref name="refuseBelowOneFrame"/> is true.</exception>
    public int ChunkFramesFor(int gridHeight, int gridWidth, int frames, long budgetBytes, bool refuseBelowOneFrame = false) =>
        ChunkFramesFor(BlockWidths(), gridHeight, gridWidth, frames, budgetBytes, refuseBelowOneFrame);

    /// <summary>The workspace of a head whose up blocks have the given widths, as <see cref="WorkspaceBytes(int, int, int)"/>.</summary>
    /// <param name="blocks">Per up block, its transposed convolution's output channels and its convolution's output channels.</param>
    internal static long WorkspaceBytes(IReadOnlyList<(int Mid, int Out)> blocks, int gridHeight, int gridWidth, int frames)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(frames);
        long largest = 0, pixels = (long)gridHeight * gridWidth;
        foreach ((int mid, int output) in blocks)
        {
            pixels *= 4;
            long padded = mid * (2L * frames + 2), outputs = (long)output * frames;
            largest = Math.Max(largest, (padded + outputs) * pixels * sizeof(float));
        }
        return WorkspaceFactor * largest + WorkspaceFixedBytes;
    }

    /// <summary><see cref="ChunkFramesFor(int, int, int, long)"/> for a head of the given widths.</summary>
    internal static int ChunkFramesFor(IReadOnlyList<(int Mid, int Out)> blocks, int gridHeight, int gridWidth, int frames, long budgetBytes,
        bool refuseBelowOneFrame = false)
    {
        long history = WorkspaceBytes(blocks, gridHeight, gridWidth, 0), one = WorkspaceBytes(blocks, gridHeight, gridWidth, 1);
        if (one > budgetBytes)
        {
            if (!refuseBelowOneFrame) return 1;
            throw new OutOfMemoryException(
                $"The pixel head needs {one >> 20} MB for one frame at a {gridHeight}x{gridWidth} grid, and {Math.Max(0, budgetBytes) >> 20} MB is free for it.");
        }
        int chunk = ChunkPlanner.FramesThatFit(budgetBytes, one - history, frames, history);
        return chunk == frames && WorkspaceBytes(blocks, gridHeight, gridWidth, frames) <= budgetBytes ? 0 : chunk;
    }

    private IReadOnlyList<(int Mid, int Out)> BlockWidths() =>
        [.. _blocks.Select(block => (Mid: block.Up.Channels, Out: block.Conv.OutChannels))];

    /// <inheritdoc/>
    public (int T, int H, int W) Upsample => (1, 1 << UpBlockCount, 1 << UpBlockCount);

    /// <inheritdoc/>
    public Tensor Forward(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid)
    {
        Validate(backend, hidden, timestepEmbedding, grid);
        using StageProfiler.Scope _ = StageProfiler.Begin(backend, "pixelHead", "forward");
        if (_framesPerChunk == 0 || grid.T <= _framesPerChunk)
            return Render(backend, hidden, timestepEmbedding, grid, 0, grid.T, null);

        using CausalStreamCache cache = new(backend, FrameAxis);
        List<Tensor> parts = [];
        try
        {
            for (int first = 0; first < grid.T; first += _framesPerChunk)
            {
                cache.BeginPass();
                parts.Add(Render(backend, hidden, timestepEmbedding, grid, first, Math.Min(_framesPerChunk, grid.T - first), cache));
                cache.Commit();
            }
            return StreamingTensors.Concat(backend, parts.ToArray(), FrameAxis);
        }
        finally
        {
            foreach (Tensor part in parts) part.Dispose();
        }
    }

    /// <summary>Renders the next frames of a stream: <see cref="Forward"/> for frames that follow the ones <paramref name="cache"/> has seen.
    /// The new history is staged; the caller commits or discards it.</summary>
    /// <param name="cache">A cache over frame axis 2, used by this head alone.</param>
    public Tensor ForwardStreaming(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid, CausalStreamCache cache)
    {
        ArgumentNullException.ThrowIfNull(cache);
        Validate(backend, hidden, timestepEmbedding, grid);
        cache.BeginPass();
        return Render(backend, hidden, timestepEmbedding, grid, 0, grid.T, cache);
    }

    /// <inheritdoc/>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor tensor in _bottleneck.EnumerateWeights()) yield return tensor;
        foreach (UpBlock block in _blocks)
        {
            foreach (Tensor tensor in block.Up.EnumerateWeights()) yield return tensor;
            foreach (Tensor tensor in block.Conv.EnumerateWeights()) yield return tensor;
        }
        foreach (Tensor tensor in _output.EnumerateWeights()) yield return tensor;
    }

    private void Validate(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (hidden.DType != DType.F32 || timestepEmbedding.DType != DType.F32)
            throw new ArgumentException($"The head runs in F32; got hidden {hidden.DType} and timestep embedding {timestepEmbedding.DType}.");
        int tokens = grid.T * grid.H * grid.W;
        if (hidden.Shape.Rank != 2 || hidden.Shape[0] != tokens || hidden.Shape[1] != _inputDim)
            throw new ArgumentException($"hidden must be [{tokens}, {_inputDim}] for a {grid.T}x{grid.H}x{grid.W} grid; got {hidden.Shape}.", nameof(hidden));
        TensorShape embedding = timestepEmbedding.Shape;
        if (embedding.Rank != 2 || embedding[1] != _inputDim || (embedding[0] != 1 && embedding[0] != grid.T))
            throw new ArgumentException($"The timestep embedding must be [1, {_inputDim}] or [{grid.T}, {_inputDim}]; got {embedding}.", nameof(timestepEmbedding));
    }

    // Frames first..first+frames of the grid -> [1, C, frames, H, W]; a cache supplies and stages the convolutions' history. Every step
    // takes over the tensor it reads, so the peak is one step's input and output and a step that fails leaves nothing behind.
    private Tensor Render(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid, int first, int frames, CausalStreamCache? cache)
    {
        int height = grid.H, width = grid.W;
        Tensor current = ConsumingOps.Silu(backend, EmbeddedFrames(backend, hidden, timestepEmbedding, grid, first, frames));
        current = Convolve(backend, _bottleneck, current, cache, "head.bottleneck");
        current = ConsumingOps.Silu(backend, current);
        for (int i = 0; i < _blocks.Count; i++)
        {
            current = TransposeFrames(backend, current, _blocks[i].Up, frames, height, width);
            WanVideoDebugDump.Dump($"head.up.{i}", current);
            height *= 2;
            width *= 2;
            current = Convolve(backend, _blocks[i].Conv, current, cache, $"head.conv.{i}");
            current = ConsumingOps.Silu(backend, current);
        }
        return Convolve(backend, _output, current, cache, null);
    }

    // The tokens of frames first..first+frames as [1, D, frames, H, W], with the timestep embedding added.
    private Tensor EmbeddedFrames(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid, int first, int frames)
    {
        int tokensPerFrame = grid.H * grid.W, tokens = frames * tokensPerFrame;
        Tensor channelFirst = new(new TensorShape([1L, _inputDim, frames, grid.H, grid.W]), DType.F32);
        try
        {
            if (frames == grid.T)
            {
                backend.Transpose2D(channelFirst, hidden, tokens, _inputDim);
            }
            else
            {
                using Tensor rows = new(new TensorShape(tokens, _inputDim), DType.F32);
                backend.SliceRows(rows, hidden, first * tokensPerFrame);
                backend.Transpose2D(channelFirst, rows, tokens, _inputDim);
            }
            AddEmbedding(backend, channelFirst, timestepEmbedding, first, frames, tokensPerFrame);
            return channelFirst;
        }
        catch
        {
            channelFirst.Dispose();
            throw;
        }
    }

    private static Tensor Convolve(IBackend backend, CausalConv3d conv, Tensor input, CausalStreamCache? cache, string? stage)
    {
        using (input)
        {
            Tensor output = conv.ForwardStreaming(backend, input, cache);
            if (stage is not null) WanVideoDebugDump.Dump(stage, output);
            return output;
        }
    }

    // x[:, c, t] += embedding[t or 0, c] over a frame's positions.
    private void AddEmbedding(IBackend backend, Tensor channelFirst, Tensor timestepEmbedding, int first, int frames, int tokensPerFrame)
    {
        StridedView rows = StridedView.Of(timestepEmbedding.Shape);
        StridedView perFrame = timestepEmbedding.Shape[0] == 1 ? rows.Select(0, 0).Broadcast(1, frames) : rows.Slice(0, first, frames).Permute([1, 0]);
        StridedView target = StridedView.Of([_inputDim, frames, tokensPerFrame]);
        backend.AccumulateStrided(channelFirst, timestepEmbedding, new StridedCopySpec(target, perFrame.Broadcast(2, tokensPerFrame)));
    }

    // The transposed convolution as an owned F32 [Cin, Cout, 2, 2], whether or not the checkpoint keeps its temporal axis of 1.
    private static Tensor SpatialWeight(Tensor weight)
    {
        using Tensor wide = weight.CastTo(DType.F32);
        TensorShape shape = weight.Shape;
        Tensor spatial = new(new TensorShape([shape[0], shape[1], shape[shape.Rank - 2], shape[shape.Rank - 1]]), DType.F32);
        try
        {
            wide.AsReadOnlySpan<float>().CopyTo(spatial.AsSpan<float>());
            return spatial;
        }
        catch
        {
            spatial.Dispose();
            throw;
        }
    }

    // [1, C, T, h, w] -> a 2x2 stride-2 transposed convolution on every frame -> [1, Cmid, T, 2h, 2w]. The frames ride the
    // batch dimension of the 2-D op, so the layout is permuted to [T, C, h, w] and back.
    private static Tensor TransposeFrames(IBackend backend, Tensor input, SubpixelConvTranspose2d up, int frames, int height, int width)
    {
        int inChannels = (int)input.Shape[1], midChannels = up.Channels;
        Tensor perFrame = SwapLeadingAxes(backend, input, new TensorShape([(long)frames, inChannels, height, width]), inChannels, frames, height * width);
        Tensor convolved;
        using (perFrame) convolved = up.Forward(backend, perFrame);
        return SwapLeadingAxes(backend, convolved, new TensorShape([1L, midChannels, frames, 2 * height, 2 * width]), frames, midChannels, 4 * height * width);
    }

    // [rows, columns, inner] -> [columns, rows, inner] under the given shape; takes over the input.
    private static Tensor SwapLeadingAxes(IBackend backend, Tensor input, TensorShape shape, int rows, int columns, int inner)
    {
        using (input)
        {
            Tensor output = new(shape, DType.F32);
            try
            {
                backend.Permute0213(output, input, rows, columns, inner);
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }
    }

    private static void Expect(Tensor weight, string name, int cOut, int cIn, int kt, int kh, int kw)
    {
        if (weight.Shape.Rank != 5 || weight.Shape[0] != cOut || weight.Shape[1] != cIn || weight.Shape[2] != kt
            || weight.Shape[3] != kh || weight.Shape[4] != kw)
            throw new ArgumentException($"The {name} convolution weight must be [{cOut}, {cIn}, {kt}, {kh}, {kw}]; got {weight.Shape}.");
    }

    /// <summary>Releases the head's weights.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _bottleneck.Dispose();
        foreach (UpBlock block in _blocks) block.Dispose();
        _output.Dispose();
    }

    // One up block's own copies of its weights.
    private sealed record UpBlock(SubpixelConvTranspose2d Up, CausalConv3d Conv) : IDisposable
    {
        public static UpBlock CopyOf(ConvPixelUpBlockWeights weights)
        {
            using Tensor weight = SpatialWeight(weights.TransposeWeight);
            using Tensor? bias = weights.TransposeBias?.CastTo(DType.F32);
            SubpixelConvTranspose2d up = new(weight, bias, 2, 2, 0, 0);
            try
            {
                return new UpBlock(up, new CausalConv3d(weights.ConvWeight, weights.ConvBias, padT: 1, padH: 1, padW: 1));
            }
            catch
            {
                up.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            Up.Dispose();
            Conv.Dispose();
        }
    }
}
