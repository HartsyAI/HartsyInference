using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Streaming;

namespace HartsyInference.Diffusion.Models.Heads;

/// <summary>The weights of one up block: a 1x2x2 transposed convolution and a 3x3x3 causal convolution. Shapes follow the
/// PyTorch layouts, <c>[Cin, Cmid, 2, 2]</c> or <c>[Cin, Cmid, 1, 2, 2]</c> for the transposed convolution and <c>[Cout, Cmid, 3, 3, 3]</c> for the other.</summary>
public sealed record ConvPixelUpBlockWeights(Tensor TransposeWeight, Tensor? TransposeBias, Tensor ConvWeight, Tensor? ConvBias);

/// <summary>The weights of a <see cref="ConvPixelHead"/>: a 3x1x1 bottleneck convolution, the up blocks in the order they run,
/// and a 3x1x1 output convolution. The caller keeps ownership of the tensors.</summary>
public sealed record ConvPixelHeadWeights(Tensor BottleneckWeight, Tensor? BottleneckBias,
    IReadOnlyList<ConvPixelUpBlockWeights> UpBlocks, Tensor OutputWeight, Tensor? OutputBias)
{
    /// <summary>Checkpoint key of the bottleneck weight, which marks a checkpoint that carries this head.</summary>
    public const string BottleneckKey = "head.bottleneck.weight";

    /// <summary>Checkpoint key of the output convolution's weight.</summary>
    public const string OutputKey = "head.out.weight";

    /// <summary>Picks the head's weights out of a checkpoint by their released names (<c>head.bottleneck</c>, <c>head.up_list.N</c>,
    /// <c>head.conv_list.N</c>, <c>head.out</c>). The tensors stay the checkpoint's.</summary>
    public static ConvPixelHeadWeights FromCheckpoint(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        List<ConvPixelUpBlockWeights> blocks = [];
        for (int i = 0; weights.TryGetValue($"head.up_list.{i}.weight", out Tensor? up); i++)
        {
            blocks.Add(new ConvPixelUpBlockWeights(up, weights.GetValueOrDefault($"head.up_list.{i}.bias"),
                weights[$"head.conv_list.{i}.weight"], weights.GetValueOrDefault($"head.conv_list.{i}.bias")));
        }
        return new ConvPixelHeadWeights(weights[BottleneckKey], weights.GetValueOrDefault("head.bottleneck.bias"), blocks,
            weights[OutputKey], weights.GetValueOrDefault("head.out.bias"));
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
    private readonly int _inputDim;
    private readonly CausalConv3d _bottleneck;
    private readonly List<UpBlock> _blocks = [];
    private readonly CausalConv3d _output;
    private readonly int _framesPerChunk;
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

        _bottleneck = new CausalConv3d(weights.BottleneckWeight, weights.BottleneckBias, padT: 1);
        foreach (ConvPixelUpBlockWeights block in weights.UpBlocks)
        {
            _blocks.Add(new UpBlock(SpatialWeight(block.TransposeWeight), block.TransposeBias?.CastTo(DType.F32),
                new CausalConv3d(block.ConvWeight, block.ConvBias, padT: 1, padH: 1, padW: 1)));
        }
        _output = new CausalConv3d(weights.OutputWeight, weights.OutputBias, padT: 1);
        OutputChannels = (int)weights.OutputWeight.Shape[0];
        UpBlockCount = weights.UpBlocks.Count;
    }

    /// <summary>Output channels (3 for an RGB-like space).</summary>
    public int OutputChannels { get; }

    /// <summary>How many times the head doubles the height and width: a patch of 2^N pixels needs N up blocks.</summary>
    public int UpBlockCount { get; }

    /// <summary>The most frames <see cref="Forward"/> renders at once; 0 renders the whole clip at once. The result is the same.</summary>
    public int FramesPerChunk
    {
        get => _framesPerChunk;
        init
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            _framesPerChunk = value;
        }
    }

    /// <inheritdoc/>
    public (int T, int H, int W) Upsample => (1, 1 << UpBlockCount, 1 << UpBlockCount);

    /// <inheritdoc/>
    public Tensor Forward(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid)
    {
        Validate(backend, hidden, timestepEmbedding, grid);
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
            yield return block.Weight;
            if (block.Bias is not null) yield return block.Bias;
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

    // Frames first..first+frames of the grid -> [1, C, frames, H, W]; a cache supplies and stages the convolutions' history.
    private Tensor Render(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid, int first, int frames, CausalStreamCache? cache)
    {
        int height = grid.H, width = grid.W, tokensPerFrame = height * width, tokens = frames * tokensPerFrame;
        Tensor channelFirst = new(new TensorShape([1L, _inputDim, frames, height, width]), DType.F32);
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
        Tensor activated = Silu(backend, channelFirst);
        Tensor mixed = _bottleneck.ForwardStreaming(backend, activated, cache);
        activated.Dispose();
        WanVideoDebugDump.Dump("head.bottleneck", mixed);
        Tensor current = Silu(backend, mixed);

        for (int i = 0; i < _blocks.Count; i++)
        {
            Tensor upsampled = TransposeFrames(backend, current, _blocks[i].Weight, _blocks[i].Bias, frames, height, width);
            current.Dispose();
            WanVideoDebugDump.Dump($"head.up.{i}", upsampled);
            height *= 2;
            width *= 2;
            mixed = _blocks[i].Conv.ForwardStreaming(backend, upsampled, cache);
            upsampled.Dispose();
            WanVideoDebugDump.Dump($"head.conv.{i}", mixed);
            current = Silu(backend, mixed);
        }
        Tensor result = _output.ForwardStreaming(backend, current, cache);
        current.Dispose();
        return result;
    }

    // x[:, c, t] += embedding[t or 0, c] over a frame's positions.
    private void AddEmbedding(IBackend backend, Tensor channelFirst, Tensor timestepEmbedding, int first, int frames, int tokensPerFrame)
    {
        StridedView rows = StridedView.Of(timestepEmbedding.Shape);
        StridedView perFrame = timestepEmbedding.Shape[0] == 1 ? rows.Select(0, 0).Broadcast(1, frames) : rows.Slice(0, first, frames).Permute([1, 0]);
        StridedView target = StridedView.Of([_inputDim, frames, tokensPerFrame]);
        backend.AccumulateStrided(channelFirst, timestepEmbedding, new StridedCopySpec(target, perFrame.Broadcast(2, tokensPerFrame)));
    }

    // SiLU of a tensor the head is done with.
    private static Tensor Silu(IBackend backend, Tensor input)
    {
        Tensor output = new(input.Shape, DType.F32);
        backend.Silu(output, input);
        input.Dispose();
        return output;
    }

    // The transposed convolution as an owned F32 [Cin, Cout, 2, 2], whether or not the checkpoint keeps its temporal axis of 1.
    private static Tensor SpatialWeight(Tensor weight)
    {
        using Tensor wide = weight.CastTo(DType.F32);
        TensorShape shape = weight.Shape;
        Tensor spatial = new(new TensorShape([shape[0], shape[1], shape[shape.Rank - 2], shape[shape.Rank - 1]]), DType.F32);
        wide.AsReadOnlySpan<float>().CopyTo(spatial.AsSpan<float>());
        return spatial;
    }

    // [1, C, T, h, w] -> a 2x2 stride-2 transposed convolution on every frame -> [1, Cmid, T, 2h, 2w]. The frames ride the
    // batch dimension of the 2-D op, so the layout is permuted to [T, C, h, w] and back.
    private static Tensor TransposeFrames(IBackend backend, Tensor input, Tensor weight, Tensor? bias, int frames, int height, int width)
    {
        int inChannels = (int)weight.Shape[0], midChannels = (int)weight.Shape[1];
        Tensor perFrame = new(new TensorShape([(long)frames, inChannels, height, width]), DType.F32);
        backend.Permute0213(perFrame, input, inChannels, frames, height * width);
        Tensor convolved = new(new TensorShape([(long)frames, midChannels, 2 * height, 2 * width]), DType.F32);
        backend.ConvTranspose2d(convolved, perFrame, weight, bias, 2, 2, 0, 0);
        perFrame.Dispose();
        Tensor channelFirst = new(new TensorShape([1L, midChannels, frames, 2 * height, 2 * width]), DType.F32);
        backend.Permute0213(channelFirst, convolved, frames, midChannels, 4 * height * width);
        convolved.Dispose();
        return channelFirst;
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
        foreach (UpBlock block in _blocks)
        {
            block.Weight.Dispose();
            block.Bias?.Dispose();
            block.Conv.Dispose();
        }
        _output.Dispose();
    }

    private sealed record UpBlock(Tensor Weight, Tensor? Bias, CausalConv3d Conv);
}
