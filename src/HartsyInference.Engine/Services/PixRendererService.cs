using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Video;
using VideoFrame = HartsyInference.Engine.Requests.VideoFrame;

namespace HartsyInference.Engine.Services;

/// <summary>Renders a short clip with the streaming PixRenderer checkpoint on a caller-reserved CUDA backend.</summary>
public sealed class PixRendererService
{
    private const int Width = 1280;
    private const int Height = 704;
    private const int FrameBytes = Height * Width * 3;
    private const int GridH = Height / 32;
    private const int GridW = Width / 32;
    private readonly IBackend _backend;
    private readonly string _directory;
    private readonly string _textPath;
    private int _busy;

    /// <summary>Supply a packed PixRenderer safetensors file or the original streaming snapshot directory,
    /// plus Wan's original BF16 umT5 encoder repacked as safetensors.</summary>
    public PixRendererService(IBackend backend, string directory, string textPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentException.ThrowIfNullOrWhiteSpace(textPath);
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _directory = Path.GetFullPath(directory);
        _textPath = Path.GetFullPath(textPath);
    }

    /// <summary>Emit ordered RGB frames as each block completes. Discard provisional frames on failure or cancellation.</summary>
    public void Render(PixRendererRequest request, Action<VideoFrame> write, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(write);
        cancel.ThrowIfCancellationRequested();
        Validate(request);
        request = request with { Structure = request.Structure.ToArray() };
        if (_backend.LaunchLimits is null)
            throw new NotSupportedException("PixRenderer requires CUDA launch geometry.");
        if (Interlocked.Exchange(ref _busy, 1) != 0)
            throw new InvalidOperationException("Another clip is using this renderer.");
        try
        {
            using Tensor context = PixRendererText.Encode(_backend, _textPath, request.Prompt, cancel);
            RenderEncoded(request, context, write, cancel);
        }
        finally
        {
            Volatile.Write(ref _busy, 0);
        }
    }

    /// <summary>Check the entire RGB clip before opening checkpoint files.</summary>
    internal static void Validate(PixRendererRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Prompt);
        if (request.Structure is not { Count: >= 1 and <= 161 })
            throw new ArgumentException("Expected 1 to 161 driving frames.", nameof(request));
        if (request.FirstFrame is not null && request.Appearance is not null)
            throw new ArgumentException("Choose either a first frame or an appearance image.", nameof(request));
        if (request.Strength != 0 && !(request.Strength >= 0.25f && request.Strength <= 1))
            throw new ArgumentOutOfRangeException(nameof(request), "Strength is zero or in [0.25,1].");
        if ((request.FirstFrame ?? request.Appearance) is { Length: not FrameBytes })
            throw new ArgumentException("Expected a 1280 × 704 RGB24 reference.", nameof(request));
        for (int i = 0; i < request.Structure.Count; i++)
            if (request.Structure[i] is not { Length: FrameBytes })
                throw new ArgumentException($"Expected a 1280 × 704 RGB24 driving frame at index {i}.", nameof(request));
    }

    /// <summary>Run from an existing prompt embedding for component comparisons. Borrows text and the input frames.</summary>
    internal void RenderEncoded(PixRendererRequest request, Tensor context, Action<VideoFrame> write, CancellationToken cancel)
    {
        Validate(request);
        ArgumentNullException.ThrowIfNull(write);
        GpuLaunchLimits limits = _backend.LaunchLimits ?? throw new NotSupportedException("Expected CUDA launch geometry.");
        byte[]? image = request.FirstFrame ?? request.Appearance;
        using PixRendererWeights weights = new(_directory, image is not null, cancel);
        using WanVideoTransformer model = new(new WanVideoConfig());
        model.LoadBackbone(weights.Transformer);
        try
        {
            using Tensor? appearance = image is null ? null : Appearance(weights.Appearance!, image, cancel);
            using PixRendererEncoder encoder = new(_backend, weights.Structure, appearance: false);
            using PixRendererReadout decoder = new(_backend, weights.Readout);
            _backend.TrimMemoryPool();
            using BlockStreamingScope placement = BlockStreamingScope.Open(new BlockStreamingOptions
            {
                Backend = _backend,
                Denoiser = model,
                ModelName = "PixRenderer",
                HeadroomBytes = 4L << 30,
                PrefetchAhead = 1,
                StreamingWindowBytes = StreamingWindow.Bytes(model, 1),
            });
            using WanVideoTransformer.PixRendererSession stream = new(model, _backend, weights.Transformer, context,
                GridH, GridW, request.Fast, offload: true);
            int role = image is null ? 3 : request.FirstFrame is null ? 5 : 0;
            stream.Prime(appearance ?? weights.Transformer["no_reference"], role, cancel);
            placement.EndStep();

            int count = request.Structure.Count;
            int total = (count + 2) / 4 + 1;
            TensorShape shape = new([1, 48, total, GridH * 2, GridW * 2]);
            TorchCudaNoise.Stream generator = new(request.Seed, new(limits.MultiprocessorCount, limits.MaxThreadsPerMultiprocessor));
            using Tensor noise = generator.Randn(shape);
            float relax = request.Strength == 0 ? 0 : 1 - request.Strength;
            using Tensor? extra = relax > 0 ? generator.Randn(shape) : null;
            int start = 0;
            for (int first = 0; first < total; first += 3)
            {
                cancel.ThrowIfCancellationRequested();
                int n = Math.Min(3, total - first);
                int frames = 4 * n - (first == 0 ? 3 : 0);
                using Tensor block = Slice(noise, first, n);
                using Tensor control = Control(request, weights.Transformer["no_structure"], encoder, start, frames, n, cancel);
                if (extra is not null)
                {
                    using Tensor jitter = Slice(extra, first, n);
                    _backend.Scale(jitter, jitter, relax);
                    _backend.Scale(control, control, 1 - relax);
                    _backend.Add(control, control, jitter);
                }
                using Tensor hidden = stream.Render(control, block, relax, request.Strength > 0, cancel);
                placement.EndStep();
                using Tensor pixels = decoder.Decode(hidden, n, GridH, GridW, cancel);
                Emit(pixels, start, Math.Min(frames, count - start), write, cancel);
                start += frames;
            }
        }
        finally
        {
            _backend.Sync();
            _backend.FreeWeights(model.EnumerateWeights());
            _backend.FreeWeights(weights.Readout.Values);
        }
    }

    private Tensor Appearance(IReadOnlyDictionary<string, Tensor> weights, byte[] image, CancellationToken cancel)
    {
        using PixRendererEncoder encoder = new(_backend, weights, appearance: true);
        using Tensor input = VideoRecipeUtils.PackRgbFramesToClip([image], Width, Height);
        return encoder.Encode(input, cancel);
    }

    private Tensor Control(PixRendererRequest request, Tensor empty, PixRendererEncoder encoder, int start, int frames,
        int n, CancellationToken cancel)
    {
        if (request.Strength == 0)
        {
            Tensor blank = new(new TensorShape([1, 48, n, GridH * 2, GridW * 2]), DType.F32);
            try
            {
                StridedCopies.RepeatInterleave(_backend, blank, empty, 2, n);
                return blank;
            }
            catch
            {
                blank.Dispose();
                throw;
            }
        }
        byte[][] group = new byte[frames][];
        for (int i = 0; i < frames; i++)
            group[i] = request.Structure[Math.Min(start + i, request.Structure.Count - 1)];
        using Tensor input = VideoRecipeUtils.PackRgbFramesToClip(group, Width, Height);
        return encoder.Encode(input, cancel);
    }

    private Tensor Slice(Tensor tape, int first, int frames)
    {
        Tensor slice = new(new TensorShape([1, 48, frames, GridH * 2, GridW * 2]), DType.F32);
        try
        {
            StridedCopies.SliceAxis(_backend, slice, tape, 2, first, frames);
            return slice;
        }
        catch
        {
            slice.Dispose();
            throw;
        }
    }

    private void Emit(Tensor pixels, int start, int count, Action<VideoFrame> write, CancellationToken cancel)
    {
        using Tensor frame = new(new TensorShape([1, 3, 1, Height, Width]), DType.F32);
        for (int i = 0; i < count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            StridedCopies.SliceAxis(_backend, frame, pixels, 0, i, 1);
            write(new VideoFrame { Index = start + i, Width = Width, Height = Height, Rgb = VideoRgbFrames.ExtractFrame(frame, 0) });
        }
    }
}
