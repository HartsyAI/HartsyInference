using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Audio.Layers;
using HartsyInference.Audio.Models.Vocoders;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The audio decoder of ACE Music V1 Flash: 25 latents a second to 48 kHz stereo. It predicts the left and the right spectrum with
/// the same weights, and an inverse Fourier transform turns them into samples.</summary>
/// <remarks>A song is decoded in chunks that overlap, and a sample always comes from the first chunk that holds it away from its end. The
/// decoder owns copies of its weights. Follows <c>audio_decoder.py</c> and <c>audio_decoder_model.py</c> in
/// github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0), whose network is the decoder of
/// github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE2 (Apache-2.0).</remarks>
public sealed class AceFlashDecoder : IDisposable
{
    /// <summary>Output samples a second.</summary>
    public const int SampleRate = 48000;

    /// <summary>Output samples for one latent frame.</summary>
    public const int SamplesPerFrame = 1920;

    private const string InverseBeta = "inverse_beta";

    private const int FftSize = 4096, Hop = 480, Bins = FftSize / 2, FirstBins = 8, RowsPerFrame = SamplesPerFrame / Hop;

    private readonly Dictionary<string, Tensor> _weights = [];
    private readonly Dictionary<string, SubpixelConvTranspose2d> _upsamplers = [];
    private readonly Block _first;
    private readonly Block[] _stages;
    private int _disposed;

    private AceFlashDecoder(IReadOnlyDictionary<string, Tensor> weights, bool channelsLast)
    {
        _first = new Block("pre_split_block", 1, 1);
        (int Rows, int Columns)[] strides = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)];
        _stages = [.. strides.Select((s, i) => new Block($"decoder_stream.{i}", s.Rows, s.Columns))];
        Block[] blocks = [_first, .. _stages];
        string[] missing = [.. TensorNames(blocks).Where(name => !weights.ContainsKey(name))];
        if (missing.Length > 0)
        {
            string names = string.Join(", ", missing.Take(5));
            throw new InvalidDataException($"The audio decoder of ACE Music V1 Flash misses {missing.Length} tensors: {names}.");
        }
        try
        {
            foreach (string key in TensorNames(blocks))
            {
                Tensor tensor = weights[key];
                if (key.EndsWith("weight", StringComparison.Ordinal)) _weights[key] = Convolution(tensor, channelsLast, key);
                else if (key.EndsWith(InverseBeta, StringComparison.Ordinal))
                    _weights[key[..^InverseBeta.Length] + "beta"] = SnakeLastAxis.BetaFromInverse(tensor);
                else _weights[key] = Copy(tensor, tensor.Shape);
            }
            foreach (Block block in blocks)
            {
                _weights.Remove(block.Name + ".transposed_conv.weight", out Tensor? kernel);
                _weights.Remove(block.Name + ".transposed_conv.bias", out Tensor? bias);
                using (kernel)
                using (bias)
                {
                    int padH = ((int)kernel!.Shape[2] - block.Rows) / 2, padW = ((int)kernel.Shape[3] - block.Columns) / 2;
                    _upsamplers[block.Name] = new SubpixelConvTranspose2d(kernel, bias, block.Rows, block.Columns, padH, padW);
                }
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Every tensor of the decoder. All blocks have a projection, also where the channels stay the same.</summary>
    private static IEnumerable<string> TensorNames(Block[] blocks)
    {
        string[] layers =
        [
            "bottleneck_block.conv1", "bottleneck_block.conv2", "bottleneck_block.shortcut", "output_conv",
            .. blocks.SelectMany(b => new[] { b.Name + ".conv1", b.Name + ".transposed_conv", b.Name + ".projection" }),
        ];
        string[] activations = ["bottleneck_block.act", "bottleneck_block.act2", .. blocks.Select(b => b.Name + ".act")];
        return layers.SelectMany(n => new[] { n + ".weight", n + ".bias" })
            .Concat(activations.SelectMany(n => new[] { n + ".alpha", n + "." + InverseBeta }));
    }

    private readonly record struct Block(string Name, int Rows, int Columns);

    /// <summary>Latent frames decoded at once.</summary>
    internal int ChunkFrames { get; init; } = 128;

    /// <summary>Latent frames two chunks share.</summary>
    internal int OverlapFrames { get; init; } = 32;

    /// <summary>Builds the decoder from a checkpoint's tensors: the release's <c>decoder/weights.safetensors</c> (channels last) or the
    /// ComfyUI file (<c>vae.*</c>).</summary>
    /// <exception cref="InvalidDataException">A tensor of the decoder is missing.</exception>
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
    public IEnumerable<Tensor> EnumerateWeights() => _weights.Values.Concat(_upsamplers.Values.SelectMany(u => u.EnumerateWeights()));

    /// <summary>Decodes latents <c>[1, frames, 128]</c>.</summary>
    public (float[] Left, float[] Right) Decode(IBackend backend, Tensor latents, Action<int, int>? progress = null,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(latents);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (latents.Shape.Rank != 3 || latents.Shape[0] != 1 || latents.Shape[1] < 1 || latents.Shape[2] != AceFlashFlowModel.Channels)
            throw new ArgumentException($"The decoder takes [1, frames, {AceFlashFlowModel.Channels}] latents, not {latents.Shape}.", nameof(latents));
        if (latents.DType != DType.F32) throw new NotSupportedException($"The decoder takes F32 latents, not {latents.DType.Name}.");
        int frames = (int)latents.Shape[1];
        float[][] output = [new float[frames * SamplesPerFrame], new float[frames * SamplesPerFrame]];
        OverlapChunk[] chunks = OverlapChunk.Plan(frames, ChunkFrames, OverlapFrames);
        for (int i = 0; i < chunks.Length; i++)
        {
            cancel.ThrowIfCancellationRequested();
            OverlapChunk chunk = chunks[i];
            using Tensor part = new(new TensorShape(chunk.End - chunk.Start, AceFlashFlowModel.Channels), DType.F32);
            Span<float> rows = part.AsSpan<float>();
            latents.AsReadOnlySpan<float>().Slice(chunk.Start * AceFlashFlowModel.Channels, rows.Length).CopyTo(rows);
            float[][] decoded = DecodeChunk(backend, part);
            for (int side = 0; side < 2; side++)
            {
                decoded[side].AsSpan((chunk.KeepFrom - chunk.Start) * SamplesPerFrame, (chunk.KeepTo - chunk.KeepFrom) * SamplesPerFrame)
                    .CopyTo(output[side].AsSpan(chunk.KeepFrom * SamplesPerFrame));
            }
            progress?.Invoke(i + 1, chunks.Length);
        }
        return (output[0], output[1]);
    }

    private float[][] DecodeChunk(IBackend backend, Tensor latents)
    {
        int frames = (int)latents.Shape[0];
        TensorShape side = new(1, _weights["pre_split_block.conv1.bias"].ElementCount / 2, frames, FirstBins);
        using Tensor left = new(side, DType.F32), right = new(side, DType.F32);
        // Shared features feed both channels before temporal upsampling.
        using (new F32ProjectionScope(backend))
        using (Tensor both = RunBlock(backend, Bottleneck(backend, latents), _first))
        {
            backend.Split([left, right], both, 1);
        }
        return [Side(backend, left, frames), Side(backend, right, frames)];
    }

    /// <summary>One channel's samples. Takes <paramref name="x"/> over.</summary>
    private float[] Side(IBackend backend, Tensor x, int frames)
    {
        foreach (Block stage in _stages) x = RunBlock(backend, x, stage);
        using Tensor last = x, spectrum = new(new TensorShape(1, 2, x.Shape[2], Bins), DType.F32);
        backend.Conv2D(spectrum, x, _weights["output_conv.weight"], _weights["output_conv.bias"], 1, 1, 3, 3);
        x.Dispose();
        backend.Sync();
        return Samples(spectrum.AsReadOnlySpan<float>(), frames);
    }

    /// <summary>The residual pair of 1x1 convolutions, as linear layers over the frames; <c>[1, channels, frames, 8]</c>.</summary>
    private Tensor Bottleneck(IBackend backend, Tensor latents)
    {
        int frames = (int)latents.Shape[0], inner = (int)_weights["bottleneck_block.conv1.weight"].Shape[0];
        int wide = (int)_weights["bottleneck_block.conv2.weight"].Shape[0];
        Tensor Row(int width) => new(new TensorShape(frames, width), DType.F32);
        using Tensor shortcut = Row(wide), first = Row(inner), second = Row(wide), sum = Row(wide);
        Project(shortcut, latents, "bottleneck_block.shortcut");
        using (Tensor bent = Snake(backend, latents, "bottleneck_block.act", keep: true)) Project(first, bent, "bottleneck_block.conv1");
        using (Tensor bent = Snake(backend, first, "bottleneck_block.act2", keep: true)) Project(second, bent, "bottleneck_block.conv2");
        backend.Add(sum, second, shortcut);
        int channels = wide / FirstBins;
        Tensor result = new(new TensorShape(1, channels, frames, FirstBins), DType.F32);
        try
        {
            backend.Permute0213(result, sum, frames, channels, FirstBins);
        }
        catch
        {
            result.Dispose();
            throw;
        }
        return result;

        void Project(Tensor output, Tensor input, string name) =>
            backend.Linear(output, input, _weights[name + ".weight"], _weights[name + ".bias"]);
    }

    /// <summary>One residual block. Takes <paramref name="x"/> over.</summary>
    private Tensor RunBlock(IBackend backend, Tensor x, Block block)
    {
        using Tensor input = x;
        long rows = x.Shape[2], columns = x.Shape[3], channels = _weights[block.Name + ".conv1.bias"].ElementCount;
        TensorShape small = new(1, channels, rows, columns);
        // Projecting before the upsampling is the same for a 1x1 convolution, and smaller.
        Tensor shortcut;
        // Temporal expansion repeats the shortcut error across adjacent audio frames.
        using (new F32ProjectionScope(backend, block.Rows > 1))
        {
            shortcut = Convolve(backend, x, block.Name + ".projection", small, 0);
        }
        try
        {
            if (block is not { Rows: 1, Columns: 1 })
            {
                using Tensor projected = shortcut;
                shortcut = new Tensor(new TensorShape(1, channels, rows * block.Rows, columns * block.Columns), DType.F32);
                backend.UpsampleNearest2D(shortcut, projected, block.Rows, block.Columns);
            }
            Tensor hidden;
            using (Tensor bent = Snake(backend, x, block.Name + ".act", keep: false))
                hidden = Convolve(backend, bent, block.Name + ".conv1", small, 1);
            using (hidden)
            using (Tensor bent = Snake(backend, hidden, block.Name + ".act", keep: false))
            {
                Tensor grown = _upsamplers[block.Name].Forward(backend, bent);
                try
                {
                    backend.Add(grown, grown, shortcut);
                    return grown;
                }
                catch
                {
                    grown.Dispose();
                    throw;
                }
            }
        }
        finally
        {
            shortcut.Dispose();
        }
    }

    private Tensor Convolve(IBackend backend, Tensor x, string name, TensorShape shape, int pad)
    {
        Tensor result = new(shape, DType.F32);
        try
        {
            backend.Conv2D(result, x, _weights[name + ".weight"], _weights[name + ".bias"], 1, 1, pad, pad);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    private Tensor Snake(IBackend backend, Tensor x, string name, bool keep)
    {
        Tensor alpha = _weights[name + ".alpha"], beta = _weights[name + ".beta"];
        return keep ? SnakeLastAxis.Apply(backend, x, alpha, beta) : SnakeLastAxis.Consume(backend, x, alpha, beta);
    }

    /// <summary>The inverse transform of one side: <paramref name="spectrum"/> is <c>[2, rows, 2048]</c>, real then imaginary, without the top
    /// bin, which is zero.</summary>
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

    /// <summary>A weight in this engine's layout: linear <c>[out, in]</c>, convolution <c>[out, in, rows, columns]</c>, transposed
    /// convolution <c>[in, out, rows, columns]</c>.</summary>
    private static Tensor Convolution(Tensor weight, bool channelsLast, string name)
    {
        Tensor source = weight;
        bool linear = name.StartsWith("bottleneck_block.", StringComparison.Ordinal);
        long outer = source.Shape[0];
        if (linear || source.Shape.Rank == 2)
            return Copy(source, linear ? new TensorShape(outer, source.ElementCount / outer) : new TensorShape(outer, source.Shape[1], 1, 1));
        if (!channelsLast) return Copy(source, source.Shape);
        long rows = source.Shape[1], columns = source.Shape[2], inner = source.Shape[3];
        bool transposed = name.Contains(".transposed_conv.", StringComparison.Ordinal);
        Tensor result = new(transposed ? new TensorShape(inner, outer, rows, columns) : new TensorShape(outer, inner, rows, columns), DType.F32);
        ReadOnlySpan<float> from = F32(source).AsReadOnlySpan<float>();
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

    private static Tensor F32(Tensor source) =>
        source.DType == DType.F32 ? source : throw new NotSupportedException($"The audio decoder's weights are F32, not {source.DType.Name}.");

    private static Tensor Copy(Tensor source, TensorShape shape)
    {
        Tensor result = new(shape, DType.F32);
        F32(source).AsReadOnlySpan<float>().CopyTo(result.AsSpan<float>());
        return result;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (Tensor tensor in _weights.Values) tensor.Dispose();
        foreach (SubpixelConvTranspose2d upsampler in _upsamplers.Values) upsampler.Dispose();
    }
}
