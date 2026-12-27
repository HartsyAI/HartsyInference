using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

public sealed unsafe partial class MiniMaxH3Transformer
{
    /// <summary>Owns endpoint-conditioned block projections for one recording with a fixed DMD schedule.</summary>
    internal sealed class JitSession : IDisposable
    {
        private readonly MiniMaxH3Transformer _model;
        private readonly IBackend _backend;
        private readonly AttentionLayer _tiledAttention;
        private readonly Layer[] _layers;
        private readonly Tensor?[] _times = new Tensor?[JitWorldSampler.Steps];
        private bool _denseWorkspace;
        private bool _disposed;

        internal JitSession(MiniMaxH3Transformer model, IBackend backend)
        {
            _model = model;
            _backend = backend;
            // Keep the shared transformer, the text refiner and dense calls on their original contract.
            _tiledAttention = EngineKnobs.JitWorldBf16.Value
                ? new AttentionLayer(model.SelfAttention.Config with { AllowBf16 = true })
                : model.SelfAttention;
            _layers = new Layer[model.Config.NumLayers];
            for (int i = 0; i < _layers.Length; i++)
            {
                string prefix = $"blocks.{i}";
                Tensor projection = model.Require($"{prefix}.adaln_proj.linear.weight");
                Tensor[] body = model.EnumerateBlockRangeWeights(i, i + 1)
                    .Where(t => t.Shape.Rank == 2 && !ReferenceEquals(t, projection)).ToArray();
                _layers[i] = new Layer(prefix, projection, body);
            }
        }

        /// <summary>Rejects reuse outside the model, backend and exact audio and video times of this recording.</summary>
        internal void Validate(MiniMaxH3Transformer model, IBackend backend, int step, float time, float audioTime)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (model != _model || backend != _backend || audioTime != 1f || (uint)step >= _times.Length
                || time != JitWorldSampler.Time(step))
            {
                throw new ArgumentException("The recording session requires its original model, backend and DMD schedule.");
            }
        }

        /// <summary>Release idle dense scores once before the smaller tiled BF16 workspace takes over.</summary>
        internal void BeginBody(DuoRoute route)
        {
            // Preloads need driver-free memory. An idle dense pool can otherwise strand a body matrix
            // on the host, so each query tile reads it again even when the BF16 working set fits.
            if (_denseWorkspace && route.Tiled && _tiledAttention.Config.AllowBf16)
                _backend.TrimMemoryPool();
            _denseWorkspace = !route.Tiled;
        }

        /// <summary>Reuses each tiled block's matrices and releases only this call's uploads, even on cancellation.</summary>
        internal void Run(ref Tensor stream, Tensor time, Tensor indices, Tensor cos, Tensor sin, DuoRoute route,
            BlockAttention attention, int step, CancellationToken cancel)
        {
            bool preload = _backend.StreamingCache is not null
                && CanStage(_backend.GetDeviceMemoryUsage(), _model.Config, (int)stream.Shape[0], route);
            for (int i = 0; i < _layers.Length; i++)
            {
                cancel.ThrowIfCancellationRequested();
                Layer layer = _layers[i];
                if (!layer.Ready)
                    Build(layer, preload, cancel);
                List<Tensor> staged = layer.Staged;
                staged.Clear();
                if (preload && route.Tiled)
                {
                    foreach (Tensor matrix in layer.Body)
                    {
                        if (matrix.LowRankAdjunct is null && !_backend.IsWeightResident(matrix))
                            staged.Add(matrix);
                    }
                }
                try
                {
                    if (staged.Count != 0)
                        _backend.PreloadWeights(staged);
                    cancel.ThrowIfCancellationRequested();
                    using MappedTensorPrefetch.Batch read = staged.Count > 0 && i + 1 < _layers.Length && _layers[i + 1].Ready
                        ? MappedTensorPrefetch.Begin(_layers[i + 1].Body, 1) : default;
                    _model.ForwardNamedBlock(_backend, ref stream, time, indices, cos, sin, layer.Prefix,
                        route.ChunkRows, attention, projected: layer.Rows[step], tiledAttention: _tiledAttention);
                }
                finally
                {
                    if (staged.Count != 0)
                        _backend.FreeWeights(staged);
                }
            }
        }

        /// <summary>Retain at most three tile budgets and leave room for the streamed block on both devices.</summary>
        internal static bool CanRetainMasks(DeviceMemoryUsage memory, long? hostBytes, MiniMaxH3Config config, int seq, DuoRoute route)
        {
            if (!route.Tiled || seq > MaxDuoDenseBiasRows || route.ChunkRows < MinDuoTileRows)
                return false;
            long bytes = (long)seq * seq * sizeof(float);
            return bytes <= 3 * DuoTileBudgetBytes && hostBytes > bytes + (4L << 30)
                && CanStage(memory, config, seq, route, bytes);
        }

        /// <summary>Include idle pool pages returned by earlier attention tiles, but never pages still in use.</summary>
        internal static bool CanStage(DeviceMemoryUsage memory, MiniMaxH3Config config, int seq, DuoRoute route,
            long retainedBytes = 0)
        {
            long inner = (long)config.NumAttentionHeads * config.AttentionHeadDim;
            long scores = (long)config.NumAttentionHeads * seq * Math.Min(seq, route.ChunkRows) * sizeof(float);
            long activations = seq * (4L * config.HiddenSize + 3 * inner) * sizeof(float);
            // Reserve cast copies, workspace and the unchunked output projection as well as attention scores.
            return memory.AvailableBytes > scores + activations + retainedBytes + (4L << 30);
        }

        private void Build(Layer layer, bool preload, CancellationToken cancel)
        {
            bool stage = preload && layer.Projection[0].LowRankAdjunct is null && !_backend.IsWeightResident(layer.Projection[0]);
            try
            {
                if (stage)
                    _backend.PreloadWeights(layer.Projection);
                for (int step = 0; step < _times.Length; step++)
                {
                    cancel.ThrowIfCancellationRequested();
                    Tensor embedding = _times[step] ??= _model.JitWorldEmbedding(_backend, [1f, 0.999f, 1f, JitWorldSampler.Time(step)]);
                    using Tensor projected = _model.AdalnProjection(_backend, embedding, layer.Modulation, 12, 6L * _model.Config.HiddenSize);
                    Tensor host = layer.Rows[step] ??= new Tensor(projected.Shape, DType.F32);
                    projected.AsReadOnlySpan<float>().CopyTo(host.AsSpan<float>());
                }
                layer.Ready = true;
            }
            finally
            {
                if (stage)
                    _backend.FreeWeights(layer.Projection);
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            foreach (Tensor? time in _times)
                time?.Dispose();
            foreach (Layer layer in _layers)
                foreach (Tensor? row in layer.Rows)
                    row?.Dispose();
        }

        private sealed class Layer(string prefix, Tensor projection, Tensor[] body)
        {
            internal readonly string Prefix = prefix;
            internal readonly string Modulation = $"{prefix}.adaln_proj";
            internal readonly Tensor[] Projection = [projection];
            internal readonly Tensor[] Body = body;
            internal readonly List<Tensor> Staged = new(body.Length);
            internal readonly Tensor?[] Rows = new Tensor?[JitWorldSampler.Steps];
            internal bool Ready;
        }
    }
}
