using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Services;

public sealed partial class VideoService
{
    /// <inheritdoc/>
    public async Task<VideoGenerationResult> GenerateMagi2Async(Magi2Request request, IProgress<int>? progress = null,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancel.ThrowIfCancellationRequested();
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Prompt);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(request.Steps);
        if (request.Width <= 0 || request.Height <= 0 || request.Width % 16 != 0 || request.Height % 16 != 0)
            throw new ArgumentException("MAGI-2 dimensions must be positive multiples of 16.", nameof(request));
        (int frames, int hops) = Magi2Sampler.Lengths(request.Seconds);
        using InferenceEngine.RecipeOperation opening = _engine.BeginRecipeOperation();
        MemoryPolicy memory = _engine.ResolvePrimaryMemory(request.Memory);
        if (!memory.AllowsCpuCompute || !memory.AllowsCpuOffload || !memory.AllowsStorage ||
            memory.ConstrainsVram || memory.RamLimitBytes.HasValue || memory.RamReserveBytes > 0 ||
            memory.SplitRatios is not null || memory.Mode is "gpu" or "split" || memory.SplitMode is not null)
            throw new NotSupportedException("MAGI-2 needs CPU and storage access and supports expert cache limits only.");
        long ram = memory.ExpertCacheRamBytes ?? 0;
        long vram = memory.ExpertCacheVramBytes ?? 0;
        if (vram > 0 && (vram < Magi2Residency.ExpertBytes || ram < vram))
            throw new ArgumentException("GPU experts require at least one 6 MiB slot and a backing RAM cache of equal or greater size.");
        foreach (string file in new[] { request.Transformer, request.TextGguf, request.WanVae, request.EarVae, request.AudioStats })
            if (!File.Exists(file))
                throw new FileNotFoundException("Missing MAGI-2 checkpoint.", file);

        return await Task.Run(() => _engine.GenerateWithVramCleanup(Generate, cancel: cancel), cancel).ConfigureAwait(false);

        VideoGenerationResult Generate()
        {
            IBackend backend = _engine.ComputeBackend;
            if (backend is not CudaBackend cuda)
                throw new NotSupportedException("MAGI-2 currently requires CUDA for the packed Qwen3.5 encoder.");
            using CpuBackend host = new();
            using Tensor video = new(new TensorShape([1, 48, frames, request.Height / 16, request.Width / 16]), DType.F32);
            using Tensor audio = new(new TensorShape(hops, 64), DType.F32);
            bool cacheCasts = cuda.CacheWeightCasts;
            try
            {
                cuda.CacheWeightCasts = false;
                using Tensor text = Encode(cuda);
                cancel.ThrowIfCancellationRequested();
                using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([request.Transformer],
                    new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(request.Transformer)] });
                MoeExpertOffload? device = vram > 0 ? CudaMoeOffload.CreateDeviceOnly(cuda, vram, []) : null;
                using Magi2Residency? residency = ram > 0 ? new(host, ram, device, cuda) : null;
                if (device is not null)
                    ExpertOffloadSetup.ApplyPrefetch(device, memory);
                Magi2Sampler.Sample(host, source, text, video, audio, request.Seed, request.Steps, residency,
                    cancel, step => progress?.Report(step), memory.Prefetch != "off", cuda);
            }
            finally
            {
                cuda.CacheWeightCasts = cacheCasts;
            }
            cancel.ThrowIfCancellationRequested();
            return Magi2Media.Decode(host, cuda, video, audio, request.WanVae, request.EarVae, request.AudioStats, cancel);
        }

        Tensor Encode(IBackend backend)
        {
            using Qwen35Model model = Qwen35Model.Load(request.TextGguf, 256);
            return Magi2PromptEncoder.Encode(backend, model, request.Prompt);
        }
    }
}
