using HartsyInference.Audio.Io;
using HartsyInference.Audio.Layers;
using HartsyInference.Audio.Preprocessing;
using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Audio.Models.Codecs.SpectroStream;

/// <summary>The streaming SpectroStream decoder, codes to waveform, as upstream's <c>codes_to_waveform_layer</c> steps it:
/// RVQ embedding sum, a three-convolution input projection reshaped to a (frequency, channel) grid, pre-activated
/// residual blocks that upsample time and frequency with causal transposed convolutions, the late blocks run once per
/// channel group with shared weights, an output convolution to (real, imaginary) per audio channel, the decoder
/// lookahead, and an inverse STFT with DC kept and Nyquist zero. Output is interleaved, a token frame at a time.</summary>
/// <remarks>Weights are the Flax checkpoint's (<c>params/decoder/...</c>, HWIO kernels) converted once to F32 at load.
/// On the CPU backend, decoding a stream in any split of its frames gives the same bits.</remarks>
public sealed class SpectroStreamDecoder : IDisposable
{
    /// <summary>Key prefix of the decoder in <c>resources/spectrostream/decoder.safetensors</c>.</summary>
    public const string DefaultDecoderPrefix = "params/decoder/";

    /// <summary>Key of the stacked RVQ codebooks in the same file.</summary>
    public const string DefaultQuantizerKey = "params/quantizer/embedding";

    private const float EluAlpha = 1f;

    private readonly SpectroStreamConfig _config;
    private readonly ResidualVectorQuantizer _quantizer;
    private readonly StreamingCausalConv2d _inputFirst, _inputBranch, _inputBranchOut;
    private readonly Block[] _blocks;
    private readonly StreamingCausalConv2d _output;
    private readonly int _inputBins, _gridChannels, _groups, _historySlots, _tailSlots;
    private readonly float[] _synthesisWindow;
    private int _disposed;

    /// <summary>Builds the decoder from Flax weights. The tensors are copied; the dictionary stays the caller's.</summary>
    public SpectroStreamDecoder(SpectroStreamConfig config, IReadOnlyDictionary<string, Tensor> weights,
        string decoderPrefix = DefaultDecoderPrefix, string quantizerKey = DefaultQuantizerKey)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        _config = config;
        Validate(config);
        List<IDisposable> built = [];
        try
        {
            _quantizer = new ResidualVectorQuantizer(config.RvqTruncation, config.CodebookSize, config.NumFeatures);
            built.Add(_quantizer);
            _quantizer.LoadStacked(Require(weights, quantizerKey, QuantizerShape(config)));

            Layout layout = Plan(config);
            _inputBins = layout.InputBins;
            _gridChannels = layout.GridChannels;
            _groups = config.ChannelSplits;
            ConvLoader load = new(weights, decoderPrefix, built);
            _inputFirst = load.Conv(layout.InputFirst);
            _inputBranch = load.Conv(layout.InputBranch);
            _inputBranchOut = load.Conv(layout.InputBranchOut);

            List<Block> blocks = [];
            int histories = 0, tails = 0;
            foreach (BlockPlan p in layout.Blocks)
            {
                StreamingConvTranspose2d? up = null;
                StreamingCausalConv2d? first = null;
                int tailSlot = -1, firstSlot = -1;
                if (p.Resamples)
                {
                    up = load.Transposed(p.First, p.StrideTime, p.StrideFreq);
                    tailSlot = up.TailFrames > 0 ? tails++ : -1;
                }
                else
                {
                    first = load.Conv(p.First);
                    firstSlot = histories++;
                }
                StreamingCausalConv2d conv = load.Conv(p.Second);
                StreamingCausalConv2d? shortcut = p.HasShortcut ? load.Conv(p.Shortcut) : null;
                blocks.Add(new Block(p.Lanes, p.Width, up, tailSlot, first, firstSlot, conv, histories++, shortcut,
                    p.StrideTime, p.StrideFreq));
            }
            _blocks = [.. blocks];
            _output = load.Conv(layout.Output);
            _historySlots = histories + 1;
            _tailSlots = tails;
            _synthesisWindow = StreamingIstft.OverlapCompensatedWindow(HannWindow.Get(config.StftFrameLength), config.StftFrameStep);
        }
        catch
        {
            foreach (IDisposable owned in built) owned.Dispose();
            throw;
        }
    }

    /// <summary>The configuration the decoder was built for.</summary>
    public SpectroStreamConfig Config => _config;

    /// <summary>Loads <c>decoder.safetensors</c> (decoder and quantizer) from <paramref name="path"/>.</summary>
    public static SpectroStreamDecoder Load(SpectroStreamConfig config, string path)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(path);
        return Load(config, loader);
    }

    /// <summary>Copies weights from the caller's open mapping, checking payload sizes before borrowing any tensor.</summary>
    internal static SpectroStreamDecoder Load(SpectroStreamConfig config, SafeTensorsLoader loader)
    {
        ArgumentNullException.ThrowIfNull(loader);
        WeightBytes(config, loader.Descriptors);
        Dictionary<string, Tensor> tensors = loader.GetAllTensors();
        try
        {
            return new SpectroStreamDecoder(config, tensors);
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        }
    }

    /// <summary>Retained F32 tensors and the subset read by the backend. The CPU alone reads the truncated codebooks.</summary>
    internal static (long PrivateBytes, long PreloadBytes) WeightBytes(SpectroStreamConfig config,
        IReadOnlyDictionary<string, SafeTensorDescriptor> tensors) => WeightBytes(config, tensors, out _);

    /// <summary>Includes the simultaneous F32 cast and reordered kernel in the private tensor peak during conversion.</summary>
    internal static (long PrivateBytes, long PreloadBytes) WeightBytes(SpectroStreamConfig config,
        IReadOnlyDictionary<string, SafeTensorDescriptor> tensors, out long loadPeakBytes)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);
        Validate(config);
        Layout layout = Plan(config);
        Check(DefaultQuantizerKey, QuantizerShape(config));
        checked
        {
            long rvq = (long)config.RvqTruncation * config.CodebookSize * config.NumFeatures * sizeof(float);
            long retained = rvq;
            loadPeakBytes = rvq;
            foreach (ConvPlan layer in layout.InLoadOrder())
            {
                DType source = Check(layer.KernelKey(DefaultDecoderPrefix), layer.KernelShape);
                Check(layer.BiasKey(DefaultDecoderPrefix), layer.BiasShape);
                long kernel = layer.KernelShape.ElementCount * sizeof(float);
                retained += kernel + layer.BiasShape.ElementCount * sizeof(float);
                loadPeakBytes = Math.Max(loadPeakBytes, retained + (source == DType.F32 ? 0 : kernel));
            }
            return (retained, retained - rvq);
        }

        DType Check(string key, TensorShape expected)
        {
            if (!tensors.TryGetValue(key, out SafeTensorDescriptor? descriptor))
                throw new InvalidDataException($"The SpectroStream checkpoint has no '{key}'.");
            if (descriptor.Shape != expected)
                throw new InvalidDataException($"'{key}' is {descriptor.Shape}, not {expected}.");
            DType dtype = descriptor.DType;
            if (!dtype.IsFloatingPoint && dtype != DType.F64)
                throw new NotSupportedException($"SpectroStream cannot convert '{key}' from {dtype.Name} to F32.");
            if (descriptor.ByteLength != checked(expected.ElementCount * dtype.SizeInBytes))
                throw new InvalidDataException($"'{key}' has an invalid byte length for {expected} {dtype.Name}.");
            return dtype;
        }
    }

    /// <summary>The tensors the backend reads, for preloading.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (StreamingCausalConv2d conv in new[] { _inputFirst, _inputBranch, _inputBranchOut, _output })
            foreach (Tensor t in conv.EnumerateWeights()) yield return t;
        foreach (Block block in _blocks)
            foreach (Tensor t in block.EnumerateWeights()) yield return t;
    }

    /// <summary>A new stream at its start: zero histories and tails, the lookahead still to come.</summary>
    public SpectroStreamDecoderStream CreateStream(IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        Tensor?[] histories = new Tensor?[_historySlots];
        Tensor?[] tails = new Tensor?[_tailSlots];
        try
        {
            foreach (Block block in _blocks)
            {
                if (block.Up is { } up && block.TailSlot >= 0) tails[block.TailSlot] = up.CreateTail(backend, block.Lanes, block.Width);
                if (block.First is { } first) histories[block.FirstSlot] = first.CreateHistory(backend, block.Lanes, block.Width);
                histories[block.ConvSlot] = block.Conv.CreateHistory(backend, block.Lanes, block.Width * block.UpFreq);
            }
            histories[^1] = _output.CreateHistory(backend, _groups, _config.NumBins);
            StreamingIstft[] synthesizers = new StreamingIstft[_config.AudioChannels];
            for (int a = 0; a < synthesizers.Length; a++)
                synthesizers[a] = new StreamingIstft(_config.FftLength, _config.StftFrameStep, _synthesisWindow, normalizeOverlap: false);
            return new SpectroStreamDecoderStream(histories, tails, _config.DecoderLookahead * _config.TimeStride, synthesizers,
                _config.NumBins);
        }
        catch
        {
            foreach (Tensor? t in histories) t?.Dispose();
            foreach (Tensor? t in tails) t?.Dispose();
            throw;
        }
    }

    /// <summary>Decodes token frames, <paramref name="codes"/> frame-major <c>[frames, levels]</c> (codeword indices, not
    /// offset by level), into <c>frames · SamplesPerFrame</c> interleaved samples per audio channel, continuing
    /// <paramref name="stream"/>. The first <c>DecoderLookahead</c> frames of a stream come out silent. Unless
    /// <paramref name="raw"/>, the output is snapped to the 16-bit grid when the config asks for it.</summary>
    /// <returns>Samples written.</returns>
    public int Decode(IBackend backend, SpectroStreamDecoderStream stream, ReadOnlySpan<int> codes, int levels,
        Span<float> output, bool raw = false)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(stream);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        stream.ThrowIfDisposed();
        if (levels <= 0 || levels > _config.RvqTruncation)
            throw new ArgumentOutOfRangeException(nameof(levels), levels, $"Levels must be in [1, {_config.RvqTruncation}].");
        if (codes.Length % levels != 0)
            throw new ArgumentException($"{codes.Length} codes do not make whole frames of {levels} levels.", nameof(codes));
        int frames = codes.Length / levels;
        int samples = frames * _config.SamplesPerFrame * _config.AudioChannels;
        if (output.Length < samples)
            throw new ArgumentException($"The output holds {output.Length} samples; {samples} are needed.", nameof(output));
        if (frames == 0)
            return 0;

        // Upstream decodes in float32. CUDA's default TF32 put the real decoder 5.9e-4 from it on an RTX 3060, and the tiny
        // one 4.8e-4 from the CPU on an RTX 4090. Exact F32 is 1.5e-5 from upstream at the same real-time factor on the
        // 3060 (0.424 against 0.435 with TF32).
        using ExactGemmScope exact = new(backend);
        Tensor x = new(new TensorShape(frames, _config.NumFeatures, 1, 1), DType.F32);
        try
        {
            _quantizer.DecodeFrameMajor(codes, frames, levels, x.AsSpan<float>());
            Swap(ref x, InputLayer(backend, x, frames));
            for (int i = 0; i < _blocks.Length; i++)
            {
                Block block = _blocks[i];
                if (i > 0 && block.Lanes != _blocks[i - 1].Lanes)
                {
                    long rows = x.Shape[0] * _groups;
                    x = x.IntoShape(new TensorShape(rows, x.Shape[1] / _groups, 1, x.Shape[3]));
                }
                Swap(ref x, Residual(backend, block, x, stream));
            }
            using (Tensor activated = Elu(backend, x))
            {
                Swap(ref x, _output.Forward(backend, activated, stream.Histories[^1], _groups));
            }
            Synthesize(x.AsReadOnlySpan<float>(), frames * _config.TimeStride, stream, output[..samples]);
        }
        finally
        {
            x.Dispose();
        }
        stream.FramesDecoded += frames;
        if (!raw && _config.OutputPcm16Gain is { } gain)
            Pcm16Grid.Apply(output[..samples], gain);
        return samples;
    }

    /// <summary>The stream state in upstream's order and layout (<c>[lanes, frames, width, channels]</c> per buffer, the
    /// lookahead counter <c>[1]</c>, the inverse STFT overlap <c>[1, frame - hop, audio channels]</c>), without masks.</summary>
    internal static IReadOnlyList<(string Name, int[] Shape)> DescribeState(SpectroStreamConfig config)
    {
        List<(string, int[])> state = DescribeHistories(config);
        state.Add(("lookahead countdown", [1]));
        state.Add(("inverse stft overlap", [1, config.StftFrameLength - config.StftFrameStep, config.AudioChannels]));
        return state;
    }

    /// <summary>F32 tensor bytes of one stream's convolution histories and transposed tails, excluding managed FFT state.</summary>
    internal static long HistoryBytes(SpectroStreamConfig config)
    {
        long bytes = 0;
        foreach ((_, int[] shape) in DescribeHistories(config))
            bytes = checked(bytes + (long)shape[0] * shape[1] * shape[2] * shape[3] * sizeof(float));
        return bytes;
    }

    private static List<(string, int[])> DescribeHistories(SpectroStreamConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        Validate(config);
        Layout layout = Plan(config);
        List<(string, int[])> state = [];
        foreach (BlockPlan b in layout.Blocks)
        {
            int outWidth = checked(b.Width * b.StrideFreq);
            if (b.Resamples && b.KernelTime > b.StrideTime)
                state.Add(($"{b.Name}/transposed tail", [b.Lanes, b.KernelTime - b.StrideTime, outWidth, b.LaneOut]));
            if (!b.Resamples)
                state.Add(($"{b.Name}/conv2d_3x3_a history", [b.Lanes, 2, b.Width, b.LaneIn]));
            state.Add(($"{b.Name}/conv2d_3x3 history", [b.Lanes, 2, outWidth, b.LaneOut]));
        }
        state.Add(("output_layer/base_conv_last history",
            [config.ChannelSplits, config.DecoderBaseKernel - 1, config.NumBins, layout.OutputLaneIn]));
        return state;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _quantizer.Dispose();
        _inputFirst.Dispose();
        _inputBranch.Dispose();
        _inputBranchOut.Dispose();
        _output.Dispose();
        foreach (Block block in _blocks) block.Dispose();
    }

    private Tensor InputLayer(IBackend backend, Tensor x, int frames)
    {
        using Tensor first = _inputFirst.Forward(backend, x, null, 1);
        using Tensor branch = _inputBranch.Forward(backend, x, null, 1);
        using Tensor activated = Elu(backend, branch);
        using Tensor branchOut = _inputBranchOut.Forward(backend, activated, null, 1);
        using Tensor sum = new(first.Shape, DType.F32);
        backend.Add(sum, first, branchOut);
        // The projection is (frequency, channel) frequency-major; the grid is channel-major per frame.
        Tensor grid = new(new TensorShape(frames, _gridChannels, 1, _inputBins), DType.F32);
        long projection = (long)_inputBins * _gridChannels;
        StridedView source = new([frames, _gridChannels, _inputBins], [projection, 1, _gridChannels]);
        backend.CopyStrided(grid, sum, StridedCopySpec.Gather(source));
        return grid;
    }

    private static Tensor Residual(IBackend backend, Block block, Tensor x, SpectroStreamDecoderStream stream)
    {
        Tensor main;
        using (Tensor activated = Elu(backend, x))
        {
            main = block.Up is { } up
                ? up.Forward(backend, activated, block.TailSlot >= 0 ? stream.Tails[block.TailSlot] : null, block.Lanes)
                : block.First!.Forward(backend, activated, stream.Histories[block.FirstSlot], block.Lanes);
        }
        Tensor body;
        using (main)
        using (Tensor activated = Elu(backend, main))
        {
            body = block.Conv.Forward(backend, activated, stream.Histories[block.ConvSlot], block.Lanes);
        }
        using (body)
        {
            using Tensor? projected = block.Shortcut?.Forward(backend, x, null, block.Lanes);
            Tensor shortcut = projected ?? x;
            bool upsample = block.UpTime != 1 || block.UpFreq != 1;
            using Tensor? repeated = upsample ? FrameMajor.Repeat(backend, shortcut, block.Lanes, block.UpTime, block.UpFreq) : null;
            shortcut = repeated ?? shortcut;
            if (shortcut.Shape != body.Shape)
                throw new InvalidOperationException($"The shortcut {shortcut.Shape} does not match the block output {body.Shape}.");
            Tensor result = new(body.Shape, DType.F32);
            backend.Add(result, body, shortcut);
            return result;
        }
    }

    private void Synthesize(ReadOnlySpan<float> spectra, int stftFrames, SpectroStreamDecoderStream stream, Span<float> output)
    {
        int bins = _config.NumBins, channels = _config.AudioChannels, hop = _config.StftFrameStep;
        float[] re = stream.Real, im = stream.Imaginary, block = stream.Hop;
        for (int f = 0; f < stftFrames; f++)
        {
            bool withheld = stream.LookaheadRemaining > 0;
            if (withheld) stream.LookaheadRemaining--;
            for (int a = 0; a < channels; a++)
            {
                if (withheld)
                {
                    Array.Clear(re);
                    Array.Clear(im);
                }
                else
                {
                    spectra.Slice((f * _config.NumChannels + 2 * a) * bins, bins).CopyTo(re);
                    spectra.Slice((f * _config.NumChannels + 2 * a + 1) * bins, bins).CopyTo(im);
                    re[bins] = 0f;
                    im[bins] = 0f;
                }
                stream.Synthesizers[a].PushFrame(re, im, block);
                for (int j = 0; j < hop; j++) output[(f * hop + j) * channels + a] = block[j];
            }
        }
    }

    private static Tensor Elu(IBackend backend, Tensor x)
    {
        Tensor y = new(x.Shape, DType.F32);
        backend.Elu(y, x, EluAlpha);
        return y;
    }

    private static void Swap(ref Tensor x, Tensor next)
    {
        x.Dispose();
        x = next;
    }

    private static int Modulo(int value, int count) => ((value % count) + count) % count;

    /// <summary>Upstream's block plan: blocks in decode order (the input residual unit, then one per ratio, reversed),
    /// with upstream's channel bookkeeping. The block at the recombination index widens to every group's channels; the
    /// blocks after it run per group.</summary>
    private static Layout Plan(SpectroStreamConfig config)
    {
        int freqStride = 1, depth = config.DecoderBaseDepth;
        foreach ((_, int frequency) in config.Ratios) freqStride *= frequency;
        foreach (int mult in config.Mults) depth *= mult;
        int inputBins = config.NumBins / freqStride;
        int groups = config.ChannelSplits;
        int blockCount = config.Ratios.Count + 1;
        int splitAfter = groups > 1 ? blockCount - 2 - Modulo(config.ChannelRecomboBlock, blockCount) : int.MaxValue;
        List<BlockPlan> blocks = [new("input_layers_residual_unit", 1, inputBins, depth, depth, 1, 1, false)];
        int lanes = 1, width = inputBins, inChannels = depth, outChannels = depth, laneIn = depth;
        for (int i = 0; i < config.Ratios.Count; i++)
        {
            (int strideTime, int strideFreq) = config.Ratios[config.Ratios.Count - 1 - i];
            outChannels = (int)Math.Round(outChannels / (double)config.Mults[config.Mults.Count - 1 - i]);
            if (i == splitAfter) outChannels *= groups;
            blocks.Add(new BlockPlan($"decoder_{i}", lanes, width, laneIn, outChannels, strideTime, strideFreq,
                inChannels != outChannels));
            inChannels = outChannels;
            laneIn = outChannels;
            width *= strideFreq;
            if (i == splitAfter)
            {
                lanes = groups;
                outChannels /= groups;
                laneIn = outChannels;
            }
        }
        if (width != config.NumBins)
            throw new InvalidDataException($"The ratios reach {width} bins, not {config.NumBins}.");
        return new Layout(config, inputBins, depth, [.. blocks], laneIn);
    }

    private static TensorShape QuantizerShape(SpectroStreamConfig config) =>
        new(config.NumQuantizers, config.CodebookSize, config.NumFeatures);

    private readonly record struct ConvPlan(string Name, int Input, int Output, int Time, int Frequency)
    {
        public TensorShape KernelShape => new(Time, Frequency, Input, Output);
        public TensorShape BiasShape => new(Output);
        public string KernelKey(string prefix) => $"{prefix}{Name}/conv/kernel";
        public string BiasKey(string prefix) => $"{prefix}{Name}/conv/bias";
    }

    /// <summary>The decoder's shape plan.</summary>
    private sealed record Layout(SpectroStreamConfig Config, int InputBins, int GridChannels, BlockPlan[] Blocks, int OutputLaneIn)
    {
        private int Projection => checked(InputBins * GridChannels);
        public ConvPlan InputFirst => new("input_layer/conv1x1_first", Config.NumFeatures, Projection, 1, 1);
        public ConvPlan InputBranch => new("input_layer/shortcut_layer/conv1x1_b1", Config.NumFeatures, Projection, 1, 1);
        public ConvPlan InputBranchOut => new("input_layer/shortcut_layer/conv1x1_b2", Projection, Projection, 1, 1);
        public ConvPlan Output => new("output_layer/base_conv_last", OutputLaneIn,
            Config.NumChannels / Config.ChannelSplits, Config.DecoderBaseKernel, Config.DecoderBaseKernel);

        public IEnumerable<ConvPlan> InLoadOrder()
        {
            yield return InputFirst;
            yield return InputBranch;
            yield return InputBranchOut;
            foreach (BlockPlan block in Blocks)
            {
                yield return block.First;
                yield return block.Second;
                if (block.HasShortcut) yield return block.Shortcut;
            }
            yield return Output;
        }
    }

    /// <summary>One residual block's shapes, per lane.</summary>
    private sealed record BlockPlan(string Name, int Lanes, int Width, int LaneIn, int LaneOut, int StrideTime,
        int StrideFreq, bool HasShortcut)
    {
        public bool Resamples => StrideTime != 1 || StrideFreq != 1;

        public int KernelTime => Math.Max(3, 2 * StrideTime);

        public int KernelFreq => Math.Max(3, 2 * StrideFreq);

        public ConvPlan First => Resamples
            ? new($"{Name}/conv2dtranspose_{KernelTime}x{KernelFreq}", LaneIn, LaneOut, KernelTime, KernelFreq)
            : new($"{Name}/conv2d_3x3_a", LaneIn, LaneOut, 3, 3);
        public ConvPlan Second => new($"{Name}/conv2d_3x3", LaneOut, LaneOut, 3, 3);
        public ConvPlan Shortcut => new($"{Name}/shortcut_layer/conv1x1", LaneIn, LaneOut, 1, 1);
    }

    private static void Validate(SpectroStreamConfig config)
    {
        if (config.Ratios.Count == 0 || config.Ratios.Count != config.Mults.Count)
            throw new ArgumentException("A SpectroStream config needs one multiplier per ratio.", nameof(config));
        if (config.NumBins * 2 != config.FftLength || config.StftFrameLength != config.FftLength)
            throw new NotSupportedException("The decoder keeps DC and drops Nyquist of a frame-length FFT: NumBins must be FftLength / 2.");
        if (config.NumChannels % 2 != 0 || config.ChannelSplits <= 0 || config.NumChannels % config.ChannelSplits != 0)
        {
            throw new ArgumentException(
                $"{config.NumChannels} channels do not split into (re, im) pairs over {config.ChannelSplits} groups.", nameof(config));
        }
        int blockCount = config.Ratios.Count + 1;
        if (config.ChannelSplits > 1 && Modulo(config.ChannelRecomboBlock, blockCount) == blockCount - 1)
            throw new NotSupportedException("Splitting the channel groups before the first decoder block is not supported.");
        if (config.DecoderLookahead < 0 || config.RvqTruncation <= 0 || config.RvqTruncation > config.NumQuantizers)
            throw new ArgumentException("The lookahead must be non-negative and the RVQ truncation within the codebook levels.", nameof(config));
    }

    private static Tensor Require(IReadOnlyDictionary<string, Tensor> weights, string key, TensorShape shape)
    {
        if (!weights.TryGetValue(key, out Tensor? tensor))
            throw new InvalidDataException($"The SpectroStream checkpoint has no '{key}'.");
        if (tensor.Shape != shape)
            throw new InvalidDataException($"'{key}' is {tensor.Shape}, not {shape}.");
        return tensor;
    }

    /// <summary>Reads one convolution's HWIO kernel and bias, checks the shape, converts and records it for cleanup.</summary>
    private sealed class ConvLoader(IReadOnlyDictionary<string, Tensor> weights, string prefix, List<IDisposable> built)
    {
        public StreamingCausalConv2d Conv(ConvPlan plan) =>
            Build(plan, HwioKernels.ToConv2d, static (kernel, bias) => new StreamingCausalConv2d(kernel, bias));

        public StreamingConvTranspose2d Transposed(ConvPlan plan, int st, int sf) =>
            Build(plan, HwioKernels.ToConvTranspose2d, (kernel, bias) => new StreamingConvTranspose2d(kernel, bias, st, sf,
                StreamingConvTranspose2d.SameCropLeft(plan.Frequency, sf)));

        private T Build<T>(ConvPlan plan, Func<Tensor, Tensor> convert, Func<Tensor, Tensor, T> create) where T : IDisposable
        {
            Tensor source = Require(weights, plan.KernelKey(prefix), plan.KernelShape);
            Tensor? bias = Require(weights, plan.BiasKey(prefix), plan.BiasShape).CastTo(DType.F32);
            Tensor? kernel = null;
            try
            {
                kernel = convert(source);
                T layer = create(kernel, bias);
                built.Add(layer);
                kernel = bias = null;
                return layer;
            }
            finally
            {
                kernel?.Dispose();
                bias?.Dispose();
            }
        }
    }

    /// <summary>One pre-activated residual block: transposed (or 3x3) convolution, 3x3 convolution, optional 1x1
    /// shortcut, nearest upsampling of the shortcut by the block's strides.</summary>
    private sealed record Block(int Lanes, int Width, StreamingConvTranspose2d? Up, int TailSlot, StreamingCausalConv2d? First,
        int FirstSlot, StreamingCausalConv2d Conv, int ConvSlot, StreamingCausalConv2d? Shortcut, int UpTime, int UpFreq)
        : IDisposable
    {
        public IEnumerable<Tensor> EnumerateWeights()
        {
            IEnumerable<Tensor> all = Conv.EnumerateWeights();
            if (Up is not null) all = all.Concat(Up.EnumerateWeights());
            if (First is not null) all = all.Concat(First.EnumerateWeights());
            if (Shortcut is not null) all = all.Concat(Shortcut.EnumerateWeights());
            return all;
        }

        public void Dispose()
        {
            Up?.Dispose();
            First?.Dispose();
            Conv.Dispose();
            Shortcut?.Dispose();
        }
    }
}
