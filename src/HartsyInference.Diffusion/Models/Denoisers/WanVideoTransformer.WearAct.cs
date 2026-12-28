using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Schedulers;

namespace HartsyInference.Diffusion.Models.Denoisers;

public sealed partial class WanVideoTransformer
{
    /// <summary>One single-threaded WearAct rollout. Owns projected text and the clean history at each layer.
    /// The caller supplies encoded garment and source latents and an already padded text context.</summary>
    internal sealed class WearActSession : IDisposable
    {
        private readonly IBackend _backend;
        private readonly WanVideoTransformer _model;
        private readonly WearActHistory[] _layers;
        private readonly Tensor _context;
        private readonly Action? _afterForward;
        private readonly int _height, _width, _frames, _references;
        private int _index;
        private bool _busy;
        private bool _disposed;

        /// <summary>Prime the clip once. Borrow the loaded Wan model for the session and the input tensors for this call.</summary>
        internal WearActSession(IBackend backend, WanVideoTransformer model, Tensor context,
            Tensor garments, int frames, Action? afterForward = null, CancellationToken cancel = default)
        {
            cancel.ThrowIfCancellationRequested();
            ArgumentNullException.ThrowIfNull(backend);
            ArgumentNullException.ThrowIfNull(model);
            ArgumentNullException.ThrowIfNull(context);
            ArgumentNullException.ThrowIfNull(garments);
            ObjectDisposedException.ThrowIf(model._disposed != 0, model);
            WanVideoConfig c = model.Config;
            if (model._patchW2d is null || model._projOutW is null || model.OutputHead is not null ||
                c.NumLayers <= 0 || c.NumHeads <= 0 || c.HeadDim != 128 || c.InnerDim <= 0 || c.TextDim <= 0 ||
                c.InChannels != 48 || c.OutChannels != 48 || c.PatchSize != (1, 2, 2) || c.HasImageConditioning)
                throw new ArgumentException("WearAct requires a loaded 48-channel Wan transformer.", nameof(model));
            TensorShape text = context.Shape;
            if (context.DType != DType.F32 || !(text.Rank == 2 || text.Rank == 3 && text[0] == 1) ||
                text[text.Rank - 1] != c.TextDim || text[text.Rank - 2] <= 0 ||
                text[text.Rank - 2] > int.MaxValue / Math.Max(c.InnerDim, c.TextDim))
                throw new ArgumentException("Expected padded F32 [L, textDim] or [1, L, textDim].", nameof(context));
            TensorShape g = garments.Shape;
            if (garments.DType != DType.F32 || g.Rank != 5 || g[0] != 1 || g[1] != 48 || g[2] is < 1 or > 8 ||
                g[3] <= 0 || g[4] <= 0 || (g[3] | g[4]) % 2 != 0 || g.ElementCount > int.MaxValue)
                throw new ArgumentException("Expected F32 [1,48,1..8,H,W] garments on a 2×2 patch grid.", nameof(garments));
            _height = (int)g[3] / 2;
            _width = (int)g[4] / 2;
            _references = (int)g[2];
            _frames = frames;
            _ = new WearActBlock(frames, _references, 0);
            // At most six committed video frames and two two-frame streams follow the references.
            if (_height * _width > int.MaxValue / (_references + 10) / c.InnerDim)
                throw new ArgumentException("The WearAct attention window exceeds the tensor element limit.", nameof(garments));

            _backend = backend;
            _model = model;
            _afterForward = afterForward;
            _layers = new WearActHistory[c.NumLayers];
            _context = WanDitOps.TextEmbed(backend, context, c.InnerDim, model._textW1!, model._textB1, model._textW2!, model._textB2);
            try
            {
                for (int i = 0; i < _layers.Length; i++)
                    _layers[i] = new WearActHistory(backend, model._rope, _height, _width, c.NumHeads, _references, frames);
                _index = -1;
                Forward(garments, null, 0, null, cancel);
                _index = 0;
            }
            catch
            {
                Release();
                throw;
            }
        }

        internal long HistoryBytes => _layers.Sum(layer => layer.Bytes);

        /// <summary>Borrow the next clean source block. Return owned generated latents after committing the clean result.
        /// A failed or cancelled pass invalidates the entire history, including partially written layers.</summary>
        internal Tensor Sample(Tensor source, Action<Tensor, CancellationToken> initialNoise,
            Action<Tensor, CancellationToken> stepNoise, CancellationToken cancel = default)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_busy)
                throw new InvalidOperationException("WearAct sampling is already in progress.");
            _busy = true;
            try
            {
                cancel.ThrowIfCancellationRequested();
                ArgumentNullException.ThrowIfNull(source);
                if (source.Shape.Rank != 5 || source.Shape[3] != _height * 2 || source.Shape[4] != _width * 2)
                    throw new ArgumentException("The source grid must match the garment grid.", nameof(source));
                WearActBlock block = new(_frames, _references, _index);
                Tensor result = block.Sample(source, initialNoise, stepNoise, Forward, Commit, cancel);
                _index++;
                return result;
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

        private void Commit(Tensor clean, CancellationToken cancel) => Forward(clean, null, 0, null, cancel);

        private void Forward(Tensor input, Tensor? source, int time, Tensor? velocity, CancellationToken cancel)
        {
            cancel.ThrowIfCancellationRequested();
            ObjectDisposedException.ThrowIf(_model._disposed != 0, _model);
            WanVideoConfig c = _model.Config;
            int frames = (int)input.Shape[2];
            int rows = frames * _height * _width;
            // Each stream shares one time group. The source always uses time zero.
            (Tensor embedding, Tensor modulation) = WanDitOps.ConditionTimeGroups(_backend,
                source is null ? [0] : [time, 0], c.FreqDim, c.InnerDim, _model._timeEmb1W!, _model._timeEmb1B,
                _model._timeEmb2W!, _model._timeEmb2B, _model._timeProjW!, _model._timeProjB);
            using (embedding)
            using (modulation)
            {
                Tensor hidden = Tokens(input, source, rows);
                try
                {
                    for (int i = 0; i < _layers.Length; i++)
                    {
                        cancel.ThrowIfCancellationRequested();
                        _model.BeforeBlockForward?.Invoke(i);
                        WearActHistory layer = _layers[i];
                        using WearActHistory.Window window = _index < 0 ? layer.Prime(cancel)
                            : source is null ? layer.Commit(_index, cancel) : layer.Denoise(_index, true, cancel);
                        Tensor next = _model._blocks[i].Forward(_backend, hidden, _context, modulation, _model._rope,
                            window.Cos, window.Sin, rows, selfAttnKvRewrite: window);
                        hidden.Dispose();
                        hidden = next;
                    }
                    cancel.ThrowIfCancellationRequested();
                    if (velocity is not null)
                    {
                        using Tensor noisy = new(new TensorShape(rows, c.InnerDim), DType.F32);
                        using Tensor timeRow = new(new TensorShape(1, c.InnerDim), DType.F32);
                        _backend.SliceRows(noisy, hidden, 0);
                        _backend.SliceRows(timeRow, embedding, 0);
                        using Tensor projected = WanDitOps.FinalLayer(_backend, noisy, timeRow, _model._finalScaleShift!,
                            _model._projOutW!, _model._projOutB, rows, c.InnerDim, c.Eps, rows);
                        using Tensor output = WanDitOps.Unpatchify(projected, c.OutChannels, frames, _height, _width, c.PatchSize);
                        output.AsReadOnlySpan<float>().CopyTo(velocity.AsSpan<float>());
                    }
                }
                finally
                {
                    hidden.Dispose();
                }
            }
            _afterForward?.Invoke();
        }

        private Tensor Tokens(Tensor input, Tensor? source, int rows)
        {
            if (source is null)
                return _model.PatchEmbedFrame(_backend, input);
            using Tensor noisy = _model.PatchEmbedFrame(_backend, input);
            using Tensor clean = _model.PatchEmbedFrame(_backend, source);
            Tensor joined = new(new TensorShape(2 * rows, _model.Config.InnerDim), DType.F32);
            try
            {
                _backend.Concat(joined, [noisy, clean], 0);
                return joined;
            }
            catch
            {
                joined.Dispose();
                throw;
            }
        }

        private void Release()
        {
            _disposed = true;
            foreach (WearActHistory? layer in _layers)
                layer?.Dispose();
            _context.Dispose();
        }

        public void Dispose()
        {
            if (_busy)
                throw new InvalidOperationException("Cannot dispose a clip during sampling.");
            if (!_disposed)
                Release();
        }
    }
}
