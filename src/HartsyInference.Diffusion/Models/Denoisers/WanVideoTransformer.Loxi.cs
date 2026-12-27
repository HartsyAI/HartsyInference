using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Schedulers;

namespace HartsyInference.Diffusion.Models.Denoisers;

public sealed partial class WanVideoTransformer
{
    /// <summary>Single-threaded F32 Loxi-Edit rollout. Owns one clip's projected contexts, positions and layer histories.</summary>
    internal sealed class LoxiVideoSession : IDisposable
    {
        private readonly IBackend _backend;
        private readonly int _gridH;
        private readonly int _gridW;
        private readonly LoxiAttentionCache[] _layers;
        private readonly Tensor _highContext;
        private readonly Tensor _lowContext;
        private readonly Func<Tensor, int, float, CancellationToken, Tensor> _high;
        private readonly Func<Tensor, int, float, CancellationToken, Tensor> _low;
        private readonly float[] _time = new float[1];
        private readonly WanRope _rope;
        private Positions? _positions;
        private int _start;
        private bool _busy;
        private bool _disposed;

        /// <summary>Borrow two loaded experts. Project the borrowed F32 editing context once per expert before the first step.</summary>
        internal LoxiVideoSession(IBackend backend, WanVideoTransformer high, WanVideoTransformer low,
            Tensor context, int textLength, int latentHeight, int latentWidth, Action<WanVideoTransformer?>? stage = null)
        {
            ArgumentNullException.ThrowIfNull(backend);
            ArgumentNullException.ThrowIfNull(high);
            ArgumentNullException.ThrowIfNull(low);
            ArgumentNullException.ThrowIfNull(context);
            CheckExpert(high);
            CheckExpert(low);
            WanVideoConfig config = high.Config;
            if (ReferenceEquals(high, low) || config != low.Config)
                throw new ArgumentException("Loxi requires separate high and low experts with matching configurations.");
            if (latentHeight <= 0 || latentWidth <= 0 || (latentHeight | latentWidth) % 2 != 0)
                throw new ArgumentException("Latent dimensions must be positive multiples of two.");
            _gridH = latentHeight / 2;
            _gridW = latentWidth / 2;
            int tokens = checked(_gridH * _gridW);
            if (tokens > int.MaxValue / 8 / config.InnerDim || tokens > int.MaxValue / (5 * 16 * 4))
                throw new ArgumentException("The Loxi window exceeds the tensor element limit.");
            TensorShape shape = context.Shape;
            int axis = shape.Rank - 2;
            if (context.DType != DType.F32 || !(shape.Rank == 2 || shape.Rank == 3 && shape[0] == 1) ||
                shape[axis] <= 0 || shape[axis] > textLength || shape[axis + 1] != config.TextDim ||
                textLength > int.MaxValue / Math.Max(config.InnerDim, config.TextDim))
                throw new ArgumentException("Expected F32 [L, textDim] or [1, L, textDim] within the text length.", nameof(context));

            _backend = backend;
            _rope = high._rope;
            _layers = new LoxiAttentionCache[config.NumLayers];
            using Tensor? padded = PadContext(context, axis, textLength);
            _highContext = Project(high, padded ?? context);
            try
            {
                _lowContext = Project(low, padded ?? context);
                _high = (x, step, time, cancel) =>
                {
                    stage?.Invoke(high);
                    return Predict(high, _highContext, x, step, time, cancel);
                };
                _low = (x, step, time, cancel) =>
                {
                    stage?.Invoke(low);
                    return Predict(low, _lowContext, x, step, time, cancel);
                };
                for (int i = 0; i < _layers.Length; i++)
                    _layers[i] = new LoxiAttentionCache(backend, tokens, config.NumHeads, config.HeadDim);
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>Next generated latent index, independent of the capped rotary time.</summary>
        internal int Start => _start;

        /// <summary>Persistent K/V storage across both experts, excluding the current window.</summary>
        internal long HistoryBytes
        {
            get
            {
                long bytes = 0;
                foreach (LoxiAttentionCache layer in _layers)
                    bytes += layer.Bytes;
                return bytes;
            }
        }

        /// <summary>Return owned generated latents. Failure or cancellation invalidates this clip and releases all layers.</summary>
        internal Tensor Sample(Tensor? reference, Tensor driving, Action<Tensor, CancellationToken> draw, CancellationToken cancel = default)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_busy)
                throw new InvalidOperationException("Loxi sampling is already in progress.");
            _busy = true;
            try
            {
                cancel.ThrowIfCancellationRequested();
                ArgumentNullException.ThrowIfNull(driving);
                if (driving.Shape[3] != _gridH * 2 || driving.Shape[4] != _gridW * 2)
                    throw new ArgumentException("Driving grid changed within a Loxi clip.", nameof(driving));
                int next = _start == 0 ? 2 : checked(_start + 1);
                Tensor generated = LoxiChunkSampler.Sample(_backend, _start, reference, driving, draw, _high, _low, cancel);
                _start = next;
                return generated;
            }
            catch
            {
                Release();
                throw;
            }
            finally
            {
                _busy = false;
            }
        }

        private static void CheckExpert(WanVideoTransformer model)
        {
            ObjectDisposedException.ThrowIf(model._disposed != 0, model);
            WanVideoConfig c = model.Config;
            if (model._patchW2d is null || model._projOutW is null || model.OutputHead is not null ||
                c.NumLayers <= 0 || c.NumHeads <= 0 || c.HeadDim != 128 || c.TextDim <= 0 || c.InnerDim <= 0 ||
                c.InChannels != 16 || c.OutChannels != 16 || c.PatchSize != (1, 2, 2) || c.HasImageConditioning)
                throw new ArgumentException("Loxi requires a loaded 16-channel latent Wan expert with 128-wide heads.");
        }

        private Tensor? PadContext(Tensor context, int axis, int length)
        {
            long extra = length - context.Shape[axis];
            if (extra == 0)
                return null;
            TensorShape target = axis == 0 ? new(length, context.Shape[1]) : new(1, length, context.Shape[2]);
            Tensor padded = new(target, DType.F32);
            try
            {
                _backend.Pad(padded, context, PadSpec.Axis(PadMode.Zero, target.Rank, axis, 0, extra));
                return padded;
            }
            catch
            {
                padded.Dispose();
                throw;
            }
        }

        private Tensor Project(WanVideoTransformer model, Tensor context) =>
            WanDitOps.TextEmbed(_backend, context, model.Config.InnerDim, model._textW1!, model._textB1, model._textW2!, model._textB2);

        private Tensor Predict(WanVideoTransformer model, Tensor context, Tensor input, int step, float time, CancellationToken cancel)
        {
            ObjectDisposedException.ThrowIf(model._disposed != 0, model);
            int position = Math.Min(_start, 5);
            if (_positions?.Time != position)
            {
                Positions replacement = new(_rope, _gridH, _gridW, position);
                _positions?.Dispose();
                _positions = replacement;
            }
            Positions tables = _positions;
            WanVideoConfig c = model.Config;
            int frames = (int)input.Shape[2];
            int rows = frames * _gridH * _gridW;
            _time[0] = time;
            (Tensor embedding, Tensor modulation) = WanDitOps.ConditionTimeGroups(_backend, _time, c.FreqDim, c.InnerDim,
                model._timeEmb1W!, model._timeEmb1B, model._timeEmb2W!, model._timeEmb2B, model._timeProjW!, model._timeProjB);
            using (embedding)
            using (modulation)
            {
                Tensor hidden = WanDitOps.Patchify(_backend, input, c.InChannels, c.InnerDim, c.PatchSize, model._patchW2d!, model._patchB);
                try
                {
                    for (int i = 0; i < _layers.Length; i++)
                    {
                        cancel.ThrowIfCancellationRequested();
                        model.BeforeBlockForward?.Invoke(i);
                        cancel.ThrowIfCancellationRequested();
                        LoxiAttentionCache.Window window = _layers[i].ForStep(_start, step, tables.KeyCos, tables.KeySin);
                        Tensor next = model._blocks[i].Forward(_backend, hidden, context, modulation, _rope,
                            tables.QueryCos, tables.QuerySin, rows, selfAttnKvRewrite: window);
                        hidden.Dispose();
                        hidden = next;
                    }
                    cancel.ThrowIfCancellationRequested();
                    using Tensor projected = WanDitOps.FinalLayer(_backend, hidden, embedding, model._finalScaleShift!,
                        model._projOutW!, model._projOutB, rows, c.InnerDim, c.Eps, rows);
                    return WanDitOps.Unpatchify(projected, c.OutChannels, frames, _gridH, _gridW, c.PatchSize);
                }
                finally
                {
                    hidden.Dispose();
                }
            }
        }

        private void Release()
        {
            _disposed = true;
            _positions?.Dispose();
            foreach (LoxiAttentionCache? layer in _layers)
                layer?.Dispose();
            _lowContext?.Dispose();
            _highContext.Dispose();
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_busy)
                throw new InvalidOperationException("Cannot dispose a clip during sampling.");
            if (!_disposed)
                Release();
        }

        private sealed class Positions : IDisposable
        {
            internal Positions(WanRope rope, int height, int width, int time)
            {
                Time = time;
                int tokens = height * width;
                int generated = time == 0 ? 2 : time + 1;
                int driving = time == 0 ? 2 : 1;
                int rows = (1 + generated + driving) * tokens;
                int queryRows = time == 0 ? rows : 2 * tokens;
                TensorShape shape = new(rows, rope.HeadDim);
                KeyCos = new Tensor(shape, DType.F32);
                try
                {
                    KeySin = new Tensor(shape, DType.F32);
                    Copy(rope, height, width, 2, 0, 1, 0);
                    Copy(rope, height, width, 0, 0, generated, 1);
                    Copy(rope, height, width, 1, time, driving, 1 + generated);
                    // Later queries are the final generated and driving frames of the assembled key window.
                    QueryCos = KeyCos.SliceRows(rows - queryRows, queryRows);
                    QuerySin = KeySin.SliceRows(rows - queryRows, queryRows);
                }
                catch
                {
                    Dispose();
                    throw;
                }
            }

            internal int Time { get; }
            internal Tensor KeyCos { get; }
            internal Tensor KeySin { get; }
            internal Tensor QueryCos { get; }
            internal Tensor QuerySin { get; }

            private void Copy(WanRope rope, int height, int width, int source, int start, int count, int destination)
            {
                int size = height * width * rope.HeadDim;
                (Tensor cos, Tensor sin) = rope.BuildSourceCosSin(start + count, height, width, source);
                using (cos)
                using (sin)
                {
                    cos.AsReadOnlySpan<float>().Slice(start * size, count * size).CopyTo(KeyCos.AsSpan<float>()[(destination * size)..]);
                    sin.AsReadOnlySpan<float>().Slice(start * size, count * size).CopyTo(KeySin.AsSpan<float>()[(destination * size)..]);
                }
            }

            public void Dispose()
            {
                QueryCos?.Dispose();
                QuerySin?.Dispose();
                KeyCos.Dispose();
                KeySin?.Dispose();
            }
        }
    }
}
