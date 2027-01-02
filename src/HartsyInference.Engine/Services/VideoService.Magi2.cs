using System.Security.Cryptography;
using System.Text;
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
using HartsyInference.ModelAssets.Checkpoints;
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
        if (request.PreviewCheckpoint && request.CheckpointDirectory is null)
            throw new ArgumentException("Preview requires a sampling checkpoint directory.");
        (int frames, int hops) = Magi2Sampler.Lengths(request.Seconds);
        using InferenceEngine.RecipeOperation opening = _engine.BeginRecipeOperation();
        MemoryPolicy memory = _engine.ResolvePrimaryMemory(request.Memory);
        if (!memory.AllowsCpuCompute || !memory.AllowsCpuOffload || !memory.AllowsStorage ||
            memory.ConstrainsVram || memory.RamLimitBytes.HasValue || memory.RamReserveBytes > 0 ||
            memory.SplitRatios is not null || memory.Mode is "gpu" or "split" || memory.SplitMode is not null)
            throw new NotSupportedException("MAGI-2 needs CPU and storage access and supports expert cache limits only.");
        long ram = memory.ExpertCacheRamBytes ?? 0;
        long vram = memory.ExpertCacheVramBytes ?? 0;
        int windows = request.PackedReadAheadBytes;
        if (windows < 0 || windows % ShardedSafeTensorSet.ReadChunkBytes != 0 || windows > ram ||
            (windows > 0 && memory.Prefetch == "off"))
            throw new ArgumentException("Packed reads require prefetch and a multiple of 16 MiB within ExpertCacheRam.");
        ram -= windows;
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
            using SamplingCheckpoint? checkpoint = request.CheckpointDirectory is null ? null :
                new(request.CheckpointDirectory, SamplingIdentity(request), request.Steps, new() { ["video"] = video, ["audio"] = audio });
            int start = checkpoint?.Restore() ?? 0;
            if (request.PreviewCheckpoint && start == 0)
                throw new FileNotFoundException("No sampling checkpoint to preview.");
            if (!request.PreviewCheckpoint && start < request.Steps)
                Sample(cuda, host, video, audio, checkpoint, start);
            cancel.ThrowIfCancellationRequested();
            return Magi2Media.Decode(host, cuda, video, audio, request.WanVae, request.EarVae, request.AudioStats, cancel);
        }

        void Sample(CudaBackend cuda, CpuBackend host, Tensor video, Tensor audio, SamplingCheckpoint? checkpoint, int start)
        {
            bool cacheCasts = cuda.CacheWeightCasts;
            try
            {
                cuda.CacheWeightCasts = false;
                using Tensor text = Encode(cuda);
                cancel.ThrowIfCancellationRequested();
                using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([request.Transformer],
                    new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(request.Transformer)], ReadWindowBytes = windows });
                MoeExpertOffload? device = vram > 0 ? CudaMoeOffload.CreateDeviceOnly(cuda, vram, []) : null;
                using Magi2Residency? residency = ram > 0 ? new(host, ram, device, cuda) : null;
                if (device is not null)
                    ExpertOffloadSetup.ApplyPrefetch(device, memory);
                Magi2Sampler.Sample(host, source, text, video, audio, request.Seed, request.Steps, residency,
                    cancel, Completed, memory.Prefetch != "off", cuda, start);
            }
            finally
            {
                cuda.CacheWeightCasts = cacheCasts;
            }

            void Completed(int step)
            {
                checkpoint?.Save(step);
                progress?.Report(step);
            }
        }

        Tensor Encode(IBackend backend)
        {
            using Qwen35Model model = Qwen35Model.Load(request.TextGguf, 256);
            return Magi2PromptEncoder.Encode(backend, model, request.Prompt);
        }
    }

    /// <summary>Bind schedule inputs and local model identities independently of placement budgets.</summary>
    internal static string SamplingIdentity(Magi2Request request)
    {
        using MemoryStream bytes = new();
        using BinaryWriter writer = new(bytes, Encoding.UTF8);
        writer.Write("magi2-euler-v1");
        writer.Write(request.Prompt);
        writer.Write(request.Width);
        writer.Write(request.Height);
        writer.Write(request.Seconds);
        writer.Write(request.Seed);
        writer.Write(request.Steps);
        foreach (string path in new[] { request.Transformer, request.TextGguf, request.WanVae, request.EarVae, request.AudioStats })
        {
            CheckpointIdentity model = CheckpointIdentity.Of(path);
            writer.Write(model.FileName);
            writer.Write(model.Size);
            writer.Write(model.HeaderSha256);
            writer.Write(File.GetLastWriteTimeUtc(path).Ticks);
        }
        return Convert.ToHexString(SHA256.HashData(bytes.ToArray()));
    }
}
