using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video;
using VideoFrame = HartsyInference.Engine.Requests.VideoFrame;

namespace HartsyInference.Engine.Services;

/// <summary>Runs the three WearAct stages with one resident weight set at a time.</summary>
internal sealed class WearActModels(IBackend backend, string checkpoint, string vae, string umt5)
{
    private static readonly WanVideoConfig Config = WanVideoConfig.Ti2V5B;

    internal void Run(WearActPlan plan, string prompt, IReadOnlyList<ImageData> images, Tensor clip, int seed,
        Action<VideoFrame> write, CancellationToken cancel)
    {
        Stopwatch clock = Stopwatch.StartNew();
        using Tensor context = EncodePrompt(prompt, cancel);
        LogStage("Prompt", clock);
        (Tensor source, Tensor garments) = EncodeInputs(plan, images, clip, cancel);
        using (source)
        using (garments)
        {
            LogStage("Input encode", clock);
            using Tensor result = Sample(plan, context, source, garments, seed, cancel);
            LogStage("Denoising", clock);
            Decode(plan, result, write, cancel);
            LogStage("Output decode", clock);
        }
    }

    private (Tensor Source, Tensor Garments) EncodeInputs(WearActPlan plan, IReadOnlyList<ImageData> images,
        Tensor clip, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        List<IDisposable> owners = [];
        Tensor? garments = null;
        Tensor? source = null;
        try
        {
            Wan22VaeEncoder encoder = new();
            encoder.LoadWeights(LoadCodecWeights("encoder.", "conv1.", owners));
            try
            {
                garments = EncodeGarments(plan, images, encoder, cancel);
                cancel.ThrowIfCancellationRequested();
                source = encoder.Encode(backend, clip);
            }
            finally
            {
                ReleaseGpu(encoder.EnumerateWeights());
            }
            return (source, garments);
        }
        catch
        {
            garments?.Dispose();
            source?.Dispose();
            throw;
        }
        finally
        {
            new CompositeDisposable(owners.AsEnumerable().Reverse().ToArray()).Dispose();
        }
    }

    private Tensor EncodePrompt(string prompt, CancellationToken cancel)
    {
        List<IDisposable> loaders = [];
        try
        {
            cancel.ThrowIfCancellationRequested();
            (T5TextEncoder encoder, T5Tokenizer tokenizer) = VideoRecipeUtils.LoadUmt5(umt5, loaders);
            using (tokenizer)
            {
                try
                {
                    cancel.ThrowIfCancellationRequested();
                    int[] tokens = tokenizer.Encode(PythonTextClean.PromptClean(prompt));
                    return VideoRecipeUtils.EncodeWanPromptBatch(backend, encoder, Config.TextDim, tokens)[0];
                }
                finally
                {
                    ReleaseGpu(encoder.EnumerateWeights());
                }
            }
        }
        finally
        {
            new CompositeDisposable(loaders.AsEnumerable().Reverse().ToArray()).Dispose();
        }
    }

    private Tensor EncodeGarments(WearActPlan plan, IReadOnlyList<ImageData> images, IWanVaeEncoder encoder,
        CancellationToken cancel)
    {
        List<Tensor> parts = new(images.Count);
        try
        {
            foreach (ImageData image in images)
            {
                cancel.ThrowIfCancellationRequested();
                byte[] rgb = WearActImagePreprocessing.PadGarment(image, plan.Width, plan.Height);
                parts.Add(encoder.EncodeRgbFrame(backend, rgb, plan.Width, plan.Height));
            }
            return Vae3dLayout.ConcatFrames(backend, parts);
        }
        finally
        {
            foreach (Tensor part in parts) part.Dispose();
        }
    }

    private Tensor Sample(WearActPlan plan, Tensor context, Tensor source, Tensor garments, int seed,
        CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        using CheckpointSource weights = CheckpointSource.Open(checkpoint);
        using WanVideoTransformer model = new(Config);
        model.LoadWeights(WanVideoCheckpointConverter.Convert(weights.Weights, weights.Header.Metadata).Transformer);

        Func<TensorShape, Tensor> initial = CreateNoiseStream(seed);
        Func<TensorShape, Tensor> intermediate = CreateNoiseStream((long)seed + 1);
        List<Tensor> parts = new(plan.Blocks);
        try
        {
            using BlockStreamingScope placement = PlaceDenoiser(plan, (int)garments.Shape[2], model);
            using WanVideoTransformer.WearActSession session = new(backend, model, context, garments, plan.Frames,
                placement.EndStep, cancel);
            int blockLatents = plan.Frames == 1 ? 1 : 2;
            for (int block = 0; block < plan.Blocks; block++)
            {
                cancel.ThrowIfCancellationRequested();
                using Tensor clean = Vae3dLayout.SliceFrames(source, block * blockLatents, blockLatents);
                parts.Add(session.Sample(clean, DrawInitial, DrawIntermediate, cancel));
            }
            return Vae3dLayout.ConcatFrames(parts);
        }
        finally
        {
            try { ReleaseGpu(model.EnumerateWeights()); }
            finally { foreach (Tensor part in parts) part.Dispose(); }
        }

        void DrawInitial(Tensor target, CancellationToken token) => DrawNoise(target, initial, token);

        void DrawIntermediate(Tensor target, CancellationToken token) => DrawNoise(target, intermediate, token);
    }

    private Func<TensorShape, Tensor> CreateNoiseStream(long seed)
    {
        if (backend.LaunchLimits is GpuLaunchLimits limits)
        {
            TorchCudaNoise.Geometry geometry = new(limits.MultiprocessorCount, limits.MaxThreadsPerMultiprocessor);
            return new TorchCudaNoise.Stream(seed, geometry).Randn;
        }
        return new TorchCompatibleNoise.Stream(seed).Randn;
    }

    /// <summary>Draw in WearAct's frame-major order and preserve BF16 rounding before the host sampler.</summary>
    internal static void DrawNoise(Tensor target, Func<TensorShape, Tensor> draw, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        int channels = (int)target.Shape[1], frames = (int)target.Shape[2];
        int height = (int)target.Shape[3], width = (int)target.Shape[4];
        using Tensor frameMajor = draw(new TensorShape([1L, frames, channels, height, width]));
        Span<float> values = frameMajor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(values[i]));
        }
        using Tensor channelMajor = Vae3dLayout.FromFrames(frameMajor, 1, channels, frames, height, width);
        channelMajor.AsReadOnlySpan<float>().CopyTo(target.AsSpan<float>());
    }

    private BlockStreamingScope PlaceDenoiser(WearActPlan plan, int references, WanVideoTransformer model)
    {
        long positions = (long)(plan.Width / 32) * (plan.Height / 32);
        int retained = references + (plan.Frames == 1 ? 1 : Math.Min(plan.Blocks * 2, 6));
        long kv = positions * retained * Config.InnerDim * Config.NumLayers * 2 * sizeof(float);
        long rowBytes = (long)(Config.InnerDim * 8 + Config.FfnDim * 2) * sizeof(float);
        long activationBytes = positions * Math.Max(references, 4) * rowBytes;
        long windowBytes = 0;
        for (int layer = 0; layer < model.BlockCount; layer++)
        {
            windowBytes = Math.Max(windowBytes, model.GetBlock(layer).EstimatedWeightBytes);
        }
        return BlockStreamingScope.Open(new BlockStreamingOptions
        {
            Backend = backend, Denoiser = model, ModelName = "WearAct",
            HeadroomBytes = kv + activationBytes + (512L << 20),
            StreamingWindowBytes = 2 * windowBytes, PrefetchAhead = 1,
        });
    }

    private Dictionary<string, Tensor> LoadCodecWeights(string stage, string projection, List<IDisposable> owners)
    {
        (Dictionary<string, Tensor> raw, CheckpointSource checkpointSource) = LanceCheckpointConverter.LoadVae(vae);
        owners.Add(checkpointSource);
        Dictionary<string, Tensor> selected = new(StringComparer.Ordinal);
        foreach ((string name, Tensor weight) in raw)
        {
            if (name.StartsWith(stage, StringComparison.Ordinal) || name.StartsWith(projection, StringComparison.Ordinal))
                selected.Add(name, weight);
        }
        return TensorCasts.EnsureF32(selected, owners);
    }

    private void Decode(WearActPlan plan, Tensor result, Action<VideoFrame> write, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        List<IDisposable> owners = [];
        try
        {
            Wan22VaeDecoder decoder = new();
            decoder.LoadWeights(LoadCodecWeights("decoder.", "conv2.", owners));
            try
            {
                WriteFrames(plan, decoder, result, write, cancel);
            }
            finally
            {
                ReleaseGpu(decoder.EnumerateWeights());
            }
        }
        finally
        {
            new CompositeDisposable(owners.AsEnumerable().Reverse().ToArray()).Dispose();
        }
    }

    private void WriteFrames(WearActPlan plan, Wan22VaeDecoder decoder, Tensor result, Action<VideoFrame> write,
        CancellationToken cancel)
    {
        int frame = 0;
        cancel.ThrowIfCancellationRequested();
        foreach (Tensor group in decoder.DecodeStreaming(backend, result))
        {
            using (group)
            {
                backend.Sync();
                for (int i = 0; i < group.Shape[2] && frame < plan.Frames; i++)
                {
                    cancel.ThrowIfCancellationRequested();
                    write(new VideoFrame
                    {
                        Index = frame++, Width = plan.Width, Height = plan.Height,
                        Rgb = VideoRgbFrames.ExtractFrame(group, i),
                    });
                }
                if (frame == plan.Frames) return;
                cancel.ThrowIfCancellationRequested();
            }
        }
        throw new InvalidDataException($"WearAct decoded {frame} of {plan.Frames} expected frames.");
    }

    private static void LogStage(string stage, Stopwatch clock)
    {
        Logs.Info($"[WearAct] {stage}: {clock.Elapsed.TotalSeconds:F3} s.");
        clock.Restart();
    }

    private void ReleaseGpu(IEnumerable<Tensor> weights)
    {
        backend.Sync();
        backend.FreeWeights(weights);
        backend.TrimMemoryPool();
    }
}
