using HartsyInference.Audio.Models.Vocoders;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The audio decoder of ACE Music V1 Flash: 25 latents a second to 48 kHz stereo. It predicts the left and the right spectrum with the same weights, and an inverse
/// Fourier transform turns them into samples.</summary>
/// <remarks>A song is decoded in chunks that overlap, and a sample always comes from the first chunk that holds it away from its end. The decoder owns copies of its weights.</remarks>
public sealed class AceFlashDecoder : IDisposable
{
    /// <summary>Output samples a second.</summary>
    public const int SampleRate = 48000;

    /// <summary>Output samples for one latent frame.</summary>
    public const int SamplesPerFrame = 1920;

    private const string InverseBeta = "inverse_beta";

    private const int FftSize = 4096, Hop = 480, Bins = FftSize / 2, FirstBins = 8, RowsPerFrame = SamplesPerFrame / Hop;

    private readonly Dictionary<string, Tensor> _weights = [];
    private readonly Block _first;
    private readonly Block[] _stages;
    private int _disposed;

    private AceFlashDecoder(IReadOnlyDictionary<string, Tensor> weights, bool channelsLast)
    {
        _first = new Block("pre_split_block", 1, 1);
        (int Rows, int Columns)[] strides = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)];
        _stages = [.. strides.Select((s, i) => new Block($"decoder_stream.{i}", s.Rows, s.Columns))];
        foreach ((string key, Tensor tensor) in weights)
        {
            if (key.EndsWith("weight", StringComparison.Ordinal)) _weights[key] = Convolution(tensor, channelsLast, key);
            else if (key.EndsWith(InverseBeta, StringComparison.Ordinal)) _weights[key[..^InverseBeta.Length] + "beta"] = Inverted(tensor);
            else _weights[key] = Copy(tensor, tensor.Shape);
        }
        foreach (Block block in _stages.Prepend(_first))
        {
            string name = block.Name + ".transposed_conv.";
            using Tensor kernel = _weights[name + "weight"], bias = _weights[name + "bias"];
            _weights[name + "weight"] = Phases(kernel, block);
            _weights[name + "bias"] = Repeated(bias, block.Rows * block.Columns);
        }
    }

    private readonly record struct Block(string Name, int Rows, int Columns);

    /// <summary>Latent frames decoded at once.</summary>
    internal int ChunkFrames { get; init; } = 128;

    /// <summary>Latent frames two chunks share.</summary>
    internal int OverlapFrames { get; init; } = 32;

    /// <summary>Builds the decoder from a checkpoint's tensors: the release's <c>decoder/weights.safetensors</c> (channels last) or the ComfyUI file (<c>vae.*</c>).</summary>
    public static AceFlashDecoder Load(IReadOnlyDictionary<string, Tensor> weights) => Load(weights, 128, 32);

    internal static AceFlashDecoder Load(IReadOnlyDictionary<string, Tensor> weights, int chunk, int overlap)
    {
        ArgumentNullException.ThrowIfNull(weights);
        bool release = weights.ContainsKey("bottleneck_block.conv1.weight");
        return new AceFlashDecoder(release ? AceFlashFlowModel.Under(weights, "", "") : AceFlashFlowModel.Under(weights, "vae.", ""), release)
        {
            ChunkFrames = chunk,
            OverlapFrames = overlap,
        };
    }

    /// <summary>The weights, to place on a device first.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _weights.Values;

    /// <summary>Decodes latents <c>[1, frames, 128]</c>.</summary>
    public (float[] Left, float[] Right) Decode(IBackend backend, Tensor latents, Action<int, int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(latents);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (latents.Shape.Rank != 3 || latents.Shape[0] != 1 || latents.Shape[2] != AceFlashFlowModel.Channels)
            throw new ArgumentException($"The decoder takes [1, frames, {AceFlashFlowModel.Channels}] latents, not {latents.Shape}.", nameof(latents));
        int frames = (int)latents.Shape[1], last = Math.Max(0, frames - ChunkFrames), step = ChunkFrames - OverlapFrames;
        float[][] output = [new float[frames * SamplesPerFrame], new float[frames * SamplesPerFrame]];
        int chunks = (last + step - 1) / step + 1, written = 0;
        for (int i = 0; i < chunks; i++)
        {
            cancel.ThrowIfCancellationRequested();
            int start = Math.Min(i * step, last), end = Math.Min(frames, start + ChunkFrames);
            int stable = (start == last ? end : end - OverlapFrames / 2) * SamplesPerFrame;
            using Tensor part = new(new TensorShape(end - start, AceFlashFlowModel.Channels), DType.F32);
            latents.AsReadOnlySpan<float>().Slice(start * AceFlashFlowModel.Channels, (end - start) * AceFlashFlowModel.Channels).CopyTo(part.AsSpan<float>());
            float[][] decoded = DecodeChunk(backend, part);
            for (int side = 0; side < 2; side++)
                decoded[side].AsSpan(written - start * SamplesPerFrame, stable - written).CopyTo(output[side].AsSpan(written));
            written = stable;
            progress?.Invoke(i + 1, chunks);
        }
        return (output[0], output[1]);
    }

    private float[][] DecodeChunk(IBackend backend, Tensor latents)
    {
        int frames = (int)latents.Shape[0];
        Tensor both = RunBlock(backend, Bottleneck(backend, latents), _first);
        int half = (int)both.Shape[1] / 2;
        Tensor[] sides = [new(new TensorShape(1, half, frames, FirstBins), DType.F32), new(new TensorShape(1, half, frames, FirstBins), DType.F32)];
        backend.Split(sides, both, 1);
        both.Dispose();
        float[][] samples = new float[2][];
        for (int side = 0; side < 2; side++)
        {
            Tensor x = sides[side];
            foreach (Block stage in _stages) x = RunBlock(backend, x, stage);
            using Tensor spectrum = new(new TensorShape(1, 2, x.Shape[2], Bins), DType.F32);
            backend.Conv2D(spectrum, x, _weights["output_conv.weight"], _weights["output_conv.bias"], 1, 1, 3, 3);
            x.Dispose();
            backend.Sync();
            samples[side] = Samples(spectrum.AsReadOnlySpan<float>(), frames);
        }
        return samples;
    }

    /// <summary>The residual pair of 1x1 convolutions, as linear layers over the frames; <c>[1, channels, frames, 8]</c>.</summary>
    private Tensor Bottleneck(IBackend backend, Tensor latents)
    {
        int frames = (int)latents.Shape[0], inner = (int)_weights["bottleneck_block.conv1.weight"].Shape[0], wide = (int)_weights["bottleneck_block.conv2.weight"].Shape[0];
        Tensor Row(int width) => new(new TensorShape(frames, width), DType.F32);
        using Tensor shortcut = Row(wide), first = Row(inner), second = Row(wide), sum = Row(wide);
        Project(shortcut, latents, "bottleneck_block.shortcut");
        using (Tensor bent = Snake(backend, latents, "bottleneck_block.act", keep: true)) Project(first, bent, "bottleneck_block.conv1");
        using (Tensor bent = Snake(backend, first, "bottleneck_block.act2", keep: true)) Project(second, bent, "bottleneck_block.conv2");
        backend.Add(sum, second, shortcut);
        int channels = wide / FirstBins;
        Tensor result = new(new TensorShape(1, channels, frames, FirstBins), DType.F32);
        backend.Permute0213(result, sum, frames, channels, FirstBins);
        return result;

        void Project(Tensor output, Tensor input, string name) => backend.Linear(output, input, _weights[name + ".weight"], _weights[name + ".bias"]);
    }

    /// <summary>One residual block. Takes <paramref name="x"/> over.</summary>
    private Tensor RunBlock(IBackend backend, Tensor x, Block block)
    {
        long rows = x.Shape[2], columns = x.Shape[3];
        Tensor convolution = _weights[block.Name + ".conv1.weight"];
        long channels = convolution.Shape[0];
        TensorShape small = new(1, channels, rows, columns), large = new(1, channels, rows * block.Rows, columns * block.Columns);
        Tensor shortcut = x;
        if (_weights.TryGetValue(block.Name + ".projection.weight", out Tensor? projection))
        {
            // Projecting before the upsampling is the same for a 1x1 convolution, and smaller.
            shortcut = new Tensor(small, DType.F32);
            backend.Conv2D(shortcut, x, projection, _weights[block.Name + ".projection.bias"], 1, 1, 0, 0);
        }
        if (block is not { Rows: 1, Columns: 1 })
        {
            Tensor upsampled = new(large, DType.F32);
            backend.UpsampleNearest2D(upsampled, shortcut, block.Rows, block.Columns);
            if (!ReferenceEquals(shortcut, x)) shortcut.Dispose();
            shortcut = upsampled;
        }
        Tensor hidden = new(small, DType.F32);
        using (Tensor bent = Snake(backend, x, block.Name + ".act", keep: ReferenceEquals(shortcut, x)))
            backend.Conv2D(hidden, bent, convolution, _weights[block.Name + ".conv1.bias"], 1, 1, 1, 1);
        Tensor phases = new(new TensorShape(1, channels * block.Rows * block.Columns, rows, columns), DType.F32);
        using (Tensor bent = Snake(backend, hidden, block.Name + ".act", keep: false))
            backend.Conv2D(phases, bent, _weights[block.Name + ".transposed_conv.weight"], _weights[block.Name + ".transposed_conv.bias"], 1, 1, 1, 1);
        Tensor grown = Interleave(backend, phases, block, large);
        backend.Add(grown, grown, shortcut);
        shortcut.Dispose();
        return grown;
    }

    /// <summary>Puts the phases of <see cref="Phases"/> next to each other: <c>[1, channels · phases, rows, columns]</c> to <paramref name="large"/>. Takes <paramref name="phases"/> over.</summary>
    private static Tensor Interleave(IBackend backend, Tensor phases, Block block, TensorShape large)
    {
        int channels = (int)large[1], rows = (int)phases.Shape[2], columns = (int)phases.Shape[3], wide = columns * block.Columns;
        Tensor result = phases;
        if (block.Columns > 1)
        {
            using Tensor input = result.IntoShape(new TensorShape((long)channels * block.Rows, block.Columns, (long)rows * columns));
            result = new Tensor(new TensorShape((long)channels * block.Rows, (long)rows * columns, block.Columns), DType.F32);
            backend.Transpose2D(result, input, block.Columns, rows * columns);
        }
        if (block.Rows > 1)
        {
            using Tensor input = result.IntoShape(new TensorShape(channels, block.Rows, rows, wide));
            result = new Tensor(new TensorShape(channels, rows, block.Rows, wide), DType.F32);
            backend.Permute0213(result, input, block.Rows, rows, wide);
        }
        return result.IntoShape(large);
    }

    /// <summary><c>x + sin²(alpha x) / beta</c> with one alpha and one beta for each element of the last dimension. Takes <paramref name="x"/> over unless
    /// <paramref name="keep"/>.</summary>
    private Tensor Snake(IBackend backend, Tensor x, string name, bool keep)
    {
        TensorShape shape = x.Shape;
        long width = shape[shape.Rank - 1];
        // The op reads [batch, channel, time] with one alpha a channel, so every row is a batch entry of one time step.
        TensorShape flat = new(x.ElementCount / width, width, 1);
        Tensor output = new(flat, DType.F32);
        Tensor alpha = _weights[name + ".alpha"], beta = _weights[name + ".beta"];
        if (keep)
        {
            using Tensor copy = new(shape, DType.F32);
            backend.Scale(copy, x, 1f);
            using Tensor input = copy.IntoShape(flat);
            backend.Snake(output, input, alpha, beta);
        }
        else
        {
            using Tensor input = x.IntoShape(flat);
            backend.Snake(output, input, alpha, beta);
        }
        return output.IntoShape(shape);
    }

    /// <summary>The inverse transform of one side: <paramref name="spectrum"/> is <c>[2, rows, 2048]</c>, real then imaginary, without the top bin, which is zero.</summary>
    private static float[] Samples(ReadOnlySpan<float> spectrum, int frames)
    {
        int rows = frames * RowsPerFrame, width = Bins + 1;
        float[] real = new float[rows * width], imaginary = new float[rows * width];
        for (int row = 0; row < rows; row++)
        {
            spectrum.Slice(row * Bins, Bins).CopyTo(real.AsSpan(row * width));
            spectrum.Slice((rows + row) * Bins, Bins).CopyTo(imaginary.AsSpan(row * width));
        }
        return IStft.Apply(real, imaginary, rows, FftSize, Hop, edgePad: 0).AsSpan(FftSize / 2, frames * SamplesPerFrame).ToArray();
    }

    /// <summary>A weight in this engine's layout: linear <c>[out, in]</c>, convolution <c>[out, in, rows, columns]</c>, transposed convolution <c>[in, out, rows, columns]</c>.</summary>
    private static Tensor Convolution(Tensor weight, bool channelsLast, string name)
    {
        Tensor source = weight;
        bool linear = name.StartsWith("bottleneck_block.", StringComparison.Ordinal);
        long outer = source.Shape[0];
        if (linear || source.Shape.Rank == 2)
            return Copy(source, linear ? new TensorShape(outer, source.ElementCount / outer) : new TensorShape(outer, source.Shape[1], 1, 1));
        if (!channelsLast) return Copy(source, source.Shape);
        if (source.DType != DType.F32) throw new NotSupportedException($"The audio decoder's weights are F32, not {source.DType.Name}.");
        long rows = source.Shape[1], columns = source.Shape[2], inner = source.Shape[3];
        bool transposed = name.Contains(".transposed_conv.", StringComparison.Ordinal);
        Tensor result = new(transposed ? new TensorShape(inner, outer, rows, columns) : new TensorShape(outer, inner, rows, columns), DType.F32);
        ReadOnlySpan<float> from = source.AsReadOnlySpan<float>();
        Span<float> to = result.AsSpan<float>();
        long taps = rows * columns;
        for (long o = 0; o < outer; o++)
        {
            for (long tap = 0; tap < taps; tap++)
            {
                for (long i = 0; i < inner; i++)
                    to[(int)(((transposed ? i * outer + o : o * inner + i) * taps) + tap)] = from[(int)((o * taps + tap) * inner + i)];
            }
        }
        return result;
    }

    /// <summary>A transposed convolution as a plain 3x3 convolution with one output for each of the <c>Rows · Columns</c> samples an input position grows into. The result is the
    /// same; the plain convolution is the one every backend has a fast route for (CUDA's transposed convolution took 49 s for 12 s of audio).</summary>
    private static Tensor Phases(Tensor kernel, Block block)
    {
        int inner = (int)kernel.Shape[0], outer = (int)kernel.Shape[1], height = (int)kernel.Shape[2], width = (int)kernel.Shape[3];
        int padRows = (height - block.Rows) / 2, padColumns = (width - block.Columns) / 2;
        // An input position reaches the output samples of its own step and of one step to either side, so three taps hold every weight.
        if ((block.Rows - 1 + padRows) / block.Rows > 1 || (height - 1 - padRows) / block.Rows > 1 || (block.Columns - 1 + padColumns) / block.Columns > 1 || (width - 1 - padColumns) / block.Columns > 1)
            throw new NotSupportedException($"The audio decoder's transposed convolution {block.Name} has an unexpected kernel of {height}x{width}.");
        Tensor result = new(new TensorShape((long)outer * block.Rows * block.Columns, inner, 3, 3), DType.F32);
        ReadOnlySpan<float> from = kernel.AsReadOnlySpan<float>();
        Span<float> to = result.AsSpan<float>();
        to.Clear();
        for (int o = 0; o < outer; o++)
        {
            for (int phase = 0; phase < block.Rows * block.Columns; phase++)
            {
                for (int tap = 0; tap < 9; tap++)
                {
                    int y = phase / block.Columns + padRows - block.Rows * (tap / 3 - 1), x = phase % block.Columns + padColumns - block.Columns * (tap % 3 - 1);
                    if (y < 0 || y >= height || x < 0 || x >= width) continue;
                    int target = (o * block.Rows * block.Columns + phase) * inner * 9 + tap, source = (o * height + y) * width + x, step = outer * height * width;
                    for (int i = 0; i < inner; i++) to[target + i * 9] = from[source + i * step];
                }
            }
        }
        return result;
    }

    private static Tensor Repeated(Tensor bias, int times)
    {
        Tensor result = new(new TensorShape(bias.ElementCount * times), DType.F32);
        ReadOnlySpan<float> from = bias.AsReadOnlySpan<float>();
        Span<float> to = result.AsSpan<float>();
        for (int i = 0; i < from.Length; i++) to.Slice(i * times, times).Fill(from[i]);
        return result;
    }

    /// <summary>The divisor of the engine's activation, which adds 1e-8 to it itself.</summary>
    private static Tensor Inverted(Tensor inverse)
    {
        Tensor result = Copy(inverse, inverse.Shape);
        foreach (ref float value in result.AsSpan<float>()) value = (float)(1.0 / value - 1e-8);
        return result;
    }

    private static Tensor Copy(Tensor source, TensorShape shape)
    {
        if (source.DType != DType.F32) throw new NotSupportedException($"The audio decoder's weights are F32, not {source.DType.Name}.");
        Tensor result = new(shape, DType.F32);
        source.AsReadOnlySpan<float>().CopyTo(result.AsSpan<float>());
        return result;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (Tensor tensor in _weights.Values) tensor.Dispose();
    }
}
