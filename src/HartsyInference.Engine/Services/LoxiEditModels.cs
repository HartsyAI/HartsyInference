using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Services;

/// <summary>One clip owns its two expert mappings and causal codec. Stage only the active expert.</summary>
internal sealed class LoxiEditModels(IBackend backend, LoxiEditFiles files)
{
    internal void Run(LoxiEditPlan plan, Tensor reference, int seed, Func<int, int, Tensor> read,
        Action<int, Tensor> write, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        files.RequireUnchanged();
        using Tensor context = files.ReadContext();
        using ShardedSafeTensorSet highSource = ShardedSafeTensorSet.OpenFiles([files.High]);
        using ShardedSafeTensorSet lowSource = ShardedSafeTensorSet.OpenFiles([files.Low]);
        using PytorchPickleLoader loader = new();
        loader.Load(files.Vae);
        files.RequireUnchanged();
        cancel.ThrowIfCancellationRequested();

        Dictionary<string, Tensor> stored = loader.GetAllTensors();
        Dictionary<string, Tensor> weights = VaePrecisionHelper.CastVaeWeights(stored, DType.F32);
        List<Tensor> views = [];
        using WanVideoTransformer high = new(WanVideoConfig.T2V_1_3B);
        using WanVideoTransformer low = new(WanVideoConfig.T2V_1_3B);
        Wan21VaeEncoder encoder = new();
        Wan21VaeDecoder decoder = new();
        WanVideoTransformer? active = null;
        bool loaded = false;
        try
        {
            LoadExpert(high, highSource);
            LoadExpert(low, lowSource);
            encoder.LoadWeights(weights);
            decoder.LoadWeights(weights);
            loaded = true;
            NumpyRandomState noise = new((uint)seed);
            LoxiClipPipeline pipeline = new(backend, encoder, decoder, high, low, Stage);
            pipeline.Run(reference, context, 512, plan.Frames, read, write, Draw, cancel);

            void Draw(Tensor target, CancellationToken token)
            {
                token.ThrowIfCancellationRequested();
                noise.FillStandardNormal(target.AsSpan<float>());
            }
        }
        finally
        {
            try
            {
                if (loaded)
                {
                    backend.Sync();
                    backend.FreeWeights(high.EnumerateWeights().Concat(low.EnumerateWeights())
                        .Concat(encoder.EnumerateWeights()).Concat(decoder.EnumerateWeights()));
                }
            }
            finally
            {
                foreach (Tensor view in views)
                {
                    view.Dispose();
                }
                foreach ((string key, Tensor tensor) in weights)
                {
                    if (!ReferenceEquals(tensor, stored[key])) tensor.Dispose();
                }
            }
        }

        void LoadExpert(WanVideoTransformer expert, ShardedSafeTensorSet source)
        {
            Dictionary<string, Tensor> mapped = new(StringComparer.Ordinal);
            foreach (string key in source.Inventory.Keys)
            {
                cancel.ThrowIfCancellationRequested();
                string name = WanVideoCheckpointConverter.MapKey(key, fromOriginalNaming: true)
                    ?? throw new InvalidDataException($"Unknown Loxi weight '{key}'.");
                Tensor view = source.GetTensor(key);
                views.Add(view);
                mapped.Add(name, view);
            }
            expert.LoadWeights(mapped);
        }

        void Stage(WanVideoTransformer? next)
        {
            if (ReferenceEquals(next, active)) return;
            cancel.ThrowIfCancellationRequested();
            backend.Sync();
            if (active is null) backend.FreeWeights(encoder.EnumerateWeights());
            else backend.FreeWeights(active.EnumerateWeights());
            active = next;
            if (active is not null) backend.PreloadWeights(active.EnumerateWeights());
        }
    }
}
