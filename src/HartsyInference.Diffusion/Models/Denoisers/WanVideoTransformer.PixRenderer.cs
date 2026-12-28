using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Schedulers;
using Segment = HartsyInference.Diffusion.Models.Denoisers.DiTBlocks.PixRendererMemory.Segment;

namespace HartsyInference.Diffusion.Models.Denoisers;

public sealed partial class WanVideoTransformer
{
    /// <summary>One PixRenderer stream over a borrowed Wan backbone and a fixed text context.</summary>
    internal sealed class PixRendererSession : IDisposable
    {
        private const int Structure = 1;
        private const int Video = 2;
        private const int NoStructure = 4;
        private const int VideoPosition = 16;
        private readonly WanVideoTransformer _model;
        private readonly IBackend _backend;
        private readonly int _height;
        private readonly int _width;
        private readonly Tensor _context;
        private readonly Tensor[] _bias = new Tensor[6];
        private readonly float[] _uniform = new float[1];
        private readonly float[][] _anchored = [[], new float[1], new float[2], new float[3]];
        private readonly PixRendererMemory _memory;
        private readonly PixRendererIntervalHead _standard;
        private readonly PixRendererIntervalHead? _fast;
        private readonly float[] _firstTimes = PixRendererSchedule.Times(false);
        private readonly float[] _laterTimes;
        private readonly IDisposable _textCache;
        private Tensor? _anchor;
        private Tensor? _clean;
        private int _position;
        private bool _ended;
        private bool _disposed;

        /// <summary>Weights use the Wan checkpoint converter names with F32 vectors and role embeddings.</summary>
        internal PixRendererSession(WanVideoTransformer model, IBackend backend, IReadOnlyDictionary<string, Tensor> weights,
            Tensor text, int height, int width, bool fast, bool offload)
        {
            ArgumentNullException.ThrowIfNull(model);
            ArgumentNullException.ThrowIfNull(backend);
            ArgumentNullException.ThrowIfNull(weights);
            ArgumentNullException.ThrowIfNull(text);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
            WanVideoConfig config = model.Config;
            int dim = config.InnerDim;
            if (config.PatchSize != (1, 2, 2) || config.InChannels != config.OutChannels ||
                model._patchB is not { } patchBias || patchBias.DType != DType.F32 || patchBias.Shape != new TensorShape(dim))
                throw new ArgumentException("Expected a loaded PixRenderer backbone.", nameof(model));
            if (text.DType != DType.F32 || text.Shape.Rank != 2 || text.Shape[0] is < 1 or > 512 || text.Shape[1] != config.TextDim)
                throw new ArgumentException("Expected up to 512 unpadded F32 text rows.", nameof(text));
            Tensor roles = weights["role_embedding.weight"];
            Tensor basis = weights["proj_out.basis_proj.weight"];
            Tensor offsets = weights["proj_out.basis_proj.bias"];
            Tensor modulation = weights["scale_shift_table"];
            if (roles.Shape != new TensorShape(6, dim) || roles.DType != DType.F32 ||
                basis.Shape != new TensorShape(128 * 4 * config.OutChannels, dim))
                throw new ArgumentException("Unexpected PixRenderer role or interval projection dimensions.", nameof(weights));

            _height = height;
            _width = width;
            _model = model;
            _backend = backend;
            _laterTimes = PixRendererSchedule.Times(fast);
            _memory = new PixRendererMemory(backend, config.NumLayers, checked(height * width), dim, fast, offload);
            try
            {
                _standard = new PixRendererIntervalHead(backend, basis, offsets, modulation, false);
                if (fast)
                    _fast = new PixRendererIntervalHead(backend, basis, offsets, modulation, true);
                for (int i = 0; i < _bias.Length; i++)
                {
                    using Tensor role = new(new TensorShape(dim), DType.F32);
                    backend.SliceRows(role, roles, i);
                    _bias[i] = new Tensor(new TensorShape(dim), DType.F32);
                    backend.Add(_bias[i], role, patchBias);
                }
                using Tensor padded = new(new TensorShape(512, config.TextDim), DType.F32);
                backend.Pad(padded, text, PadSpec.Axis(PadMode.Zero, 2, 0, 0, 512 - text.Shape[0]));
                _context = WanDitOps.TextEmbed(backend, padded, dim, model._textW1!, model._textB1, model._textW2!, model._textB2);
                _textCache = model.CacheTextCrossAttentionKv(DType.F32);
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>Prime with a first frame, the learned null reference, or an appearance image. Borrow until disposal.</summary>
        internal void Prime(Tensor reference, int role, CancellationToken cancel)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (role is not (0 or 3 or 5))
                throw new ArgumentOutOfRangeException(nameof(role));
            CheckLatent(reference, 1);
            if (role == 0)
                _anchor = reference;
            using Tensor ignored = Run(reference, role, Segment.Reference, 0, 0, false, null, cancel);
        }

        /// <summary>Borrow structure and noise. Return the last hidden states for the pixel decoder.</summary>
        internal Tensor Render(Tensor structure, Tensor noise, float relaxation, bool useStructure, CancellationToken cancel)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_ended)
                throw new InvalidOperationException("A partial block ended the clip.");
            if (!(relaxation >= 0 && relaxation <= 0.75f) || !useStructure && relaxation != 0)
                throw new ArgumentOutOfRangeException(nameof(relaxation));
            ArgumentNullException.ThrowIfNull(noise);
            if (noise.Shape.Rank != 5 || noise.Shape[2] is < 1 or > 3)
                throw new ArgumentException("Expected one to three noise frames.", nameof(noise));
            int frames = (int)noise.Shape[2];
            CheckLatent(noise, frames);
            CheckLatent(structure, frames);
            if (_position + frames > 41)
                throw new ArgumentOutOfRangeException(nameof(noise), "This clip exceeds 41 latent frames.");
            cancel.ThrowIfCancellationRequested();
            if (_clean is not null)
            {
                using Tensor saved = Run(_clean, Video, Segment.Clean, _position - 3, 0, false, null, cancel);
                _clean.Dispose();
                _clean = null;
            }
            Run(structure, useStructure ? Structure : NoStructure, Segment.Structure, _position,
                relaxation * 1000, false, null, cancel).Dispose();
            bool pin = _position == 0 && _anchor is not null;
            float[] grid = _position == 0 ? _firstTimes : _laterTimes;
            PixRendererIntervalHead head = _position == 0 ? _standard : _fast ?? _standard;
            Tensor latent = new(noise.Shape, DType.F32);
            Tensor? hidden = null;
            try
            {
                _backend.CopyInto(latent, noise);
                if (pin)
                    StridedCopies.ScatterAxis(_backend, latent, _anchor!, 2, 0);
                for (int step = 0; step < grid.Length - 1; step++)
                {
                    hidden?.Dispose();
                    hidden = Run(latent, Video, Segment.Noisy, _position, (float)(grid[step] * 1000.0), pin, head, cancel,
                        step, grid[step + 1] - grid[step]);
                    if (pin)
                        StridedCopies.ScatterAxis(_backend, latent, _anchor!, 2, 0);
                }
                _position += frames;
                _ended = frames < 3;
                _clean = latent;
                return hidden!;
            }
            catch
            {
                hidden?.Dispose();
                latent.Dispose();
                throw;
            }
        }

        private void CheckLatent(Tensor latent, int frames)
        {
            ArgumentNullException.ThrowIfNull(latent);
            if (latent.DType != DType.F32 ||
                latent.Shape != new TensorShape([1, _model.Config.InChannels, frames, _height * 2, _width * 2]))
                throw new ArgumentException("Latent must match the F32 PixRenderer patch grid.", nameof(latent));
        }

        private Tensor Run(Tensor latent, int role, Segment phase, int position, float time, bool pin,
            PixRendererIntervalHead? head, CancellationToken cancel, int step = 0, float delta = 0)
        {
            cancel.ThrowIfCancellationRequested();
            int frames = (int)latent.Shape[2];
            _memory.Begin(phase, frames);
            int start = phase == Segment.Reference ? 0 : VideoPosition + position;
            WanVideoConfig config = _model.Config;
            float[] times = pin ? _anchored[frames] : _uniform;
            times.AsSpan(pin ? 1 : 0).Fill(time);
            (Tensor embedding, Tensor modulation) = WanDitOps.ConditionTimeGroups(_backend, times, config.FreqDim,
                config.InnerDim, _model._timeEmb1W!, _model._timeEmb1B, _model._timeEmb2W!, _model._timeEmb2B,
                _model._timeProjW!, _model._timeProjB, doublePrecision: true);
            using (embedding)
            using (modulation)
            {
                (Tensor cos, Tensor sin) = _model._rope.BuildCosSin(frames, _height, _width, start);
                using (cos)
                using (sin)
                {
                    Tensor hidden = WanDitOps.Patchify(_backend, latent, config.InChannels, config.InnerDim,
                        config.PatchSize, _model._patchW2d!, _bias[role]);
                    try
                    {
                        int group = _height * _width * (pin ? 1 : frames);
                        for (int layer = 0; layer < _model.BlockCount; layer++)
                        {
                            cancel.ThrowIfCancellationRequested();
                            _model.BeforeBlockForward?.Invoke(layer);
                            Tensor next = _model._blocks[layer].Forward(_backend, hidden, _context, modulation,
                                _model._rope, cos, sin, group, selfAttnKvRewrite: _memory, textKv: _model._textKv!.Caches[layer]);
                            hidden.Dispose();
                            hidden = next;
                        }
                        if (head is not null)
                            Advance(head, latent, hidden, embedding, frames, step, delta);
                        return hidden;
                    }
                    catch
                    {
                        hidden.Dispose();
                        throw;
                    }
                }
            }
        }

        private void Advance(PixRendererIntervalHead head, Tensor latent, Tensor hidden, Tensor embedding,
            int frames, int step, float delta)
        {
            using Tensor? expanded = frames != embedding.Shape[0]
                ? new Tensor(new TensorShape(frames, _model.Config.InnerDim), DType.F32) : null;
            if (expanded is not null)
                StridedCopies.RepeatInterleave(_backend, expanded, embedding, 0, frames);
            using Tensor velocity = head.Velocity(_backend, hidden, expanded ?? embedding, step, _height, _width);
            using Tensor change = new(latent.Shape, DType.F32);
            _backend.Scale(change, velocity, delta);
            _backend.Add(latent, latent, change);
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;
            _textCache?.Dispose();
            _memory.Dispose();
            _clean?.Dispose();
            _context?.Dispose();
            _standard?.Dispose();
            _fast?.Dispose();
            foreach (Tensor? row in _bias)
                row?.Dispose();
        }
    }
}
