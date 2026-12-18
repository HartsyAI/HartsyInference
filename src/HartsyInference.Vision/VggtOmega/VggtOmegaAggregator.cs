using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Vision.VggtOmega;

/// <summary>The VGGT-Omega aggregator: a DINOv3-style ViT embeds every view, each view gets a camera token and register tokens, and the views then alternate between a
/// frame block (each view on its own, RoPE on the patches) and an inter-frame block (all views as one sequence, no RoPE; in the register blocks only the camera and
/// register tokens attend to each other). Frame and inter-frame blocks are separate weights with a per-head LayerNorm on Q and K.
/// <para>The blocks are <c>Dinov3Layer</c>s and the ViT is <c>Dinov3VisionEncoder</c>, read from VGGT-Omega's own key names.</para>
/// <para>Non-commercial: VGGT-Omega is released under a research-only licence (see docs/Research/GROG3D_ARCHITECTURE.md); this code is for research use, not for a hosted service.</para></summary>
public sealed class VggtOmegaAggregator : IDisposable
{
    private static readonly float[] ImageMean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] ImageStd = [0.229f, 0.224f, 0.225f];

    private readonly VggtOmegaConfig _config;
    private readonly Dinov3VisionEncoder _patchEmbed;
    private readonly Dinov3Layer[] _frameBlocks;
    private readonly Dinov3Layer[] _interBlocks;
    private readonly List<Tensor> _owned = [];
    private Tensor? _cameraToken;     // [2, dim]: the first view's, then every other view's
    private Tensor? _registerTokens;  // [2, registers, dim]
    private float[]? _ropePeriods;    // the checkpoint's aggregator.rope_embed.periods (float32 values)
    private bool _loaded;
    private bool _disposed;

    /// <summary>Builds the aggregator without weights.</summary>
    public VggtOmegaAggregator(VggtOmegaConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        if (config.Dim % config.Heads != 0 || config.Dim / config.Heads != 64)
        {
            throw new ArgumentException($"VGGT-Omega heads are 64 wide; got dim {config.Dim} over {config.Heads} heads.", nameof(config));
        }

        _config = config;
        _patchEmbed = new Dinov3VisionEncoder(PatchEmbedPreset(config));
        _frameBlocks = [.. Enumerable.Range(0, config.Depth).Select(_ => Block(config))];
        _interBlocks = [.. Enumerable.Range(0, config.Depth).Select(_ => Block(config))];
    }

    private static Dinov3Layer Block(VggtOmegaConfig c) =>
        new(c.Dim, c.Heads, 4 * c.Dim, c.Eps, gated: false, qvBias: true, Dinov3AttentionPrecision.Exact, qkNorm: true);

    private static Dinov2Preset PatchEmbedPreset(VggtOmegaConfig c) => new()
    {
        Name = "vggt-omega-patch-embed",
        HiddenSize = c.Dim,
        NumLayers = c.VitDepth,
        NumHeads = c.Heads,
        IntermediateSize = 4 * c.Dim,
        ImageSize = 224,
        PatchSize = c.PatchSize,
        NumRegisterTokens = c.StorageTokens,
        UsesRotaryPositionEmbedding = true,
        RoundRopePeriodsToBf16 = false,
        RopeNormalizesByLongSide = true,
        LayerNormEps = c.Eps,
    };

    /// <summary>Loads the <c>aggregator.*</c> tensors of a VGGT-Omega checkpoint under <paramref name="prefix"/>; shapes are checked, and a key the loader does not know is refused.</summary>
    /// <exception cref="InvalidOperationException">A tensor is missing, has another shape or type, or the file holds a key this loader does not know.</exception>
    /// <exception cref="NotSupportedException">A weight is quantized, or a key-bias mask leaves a key bias.</exception>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "aggregator.")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(weights);
        VggtOmegaKeys.RequireNoOthers(weights.Keys, prefix, VggtOmegaKeys.Aggregator(_config));
        Release();
        int d = _config.Dim;
        _patchEmbed.LoadWeights(Dinov3TimmKeys.ToHuggingFace(weights, prefix + "patch_embed.", PatchEmbedPreset(_config), VggtOmegaKeys.TimmNames, _owned));
        Dinov3TimmKeys.Names names = VggtOmegaKeys.TimmNames;
        for (int i = 0; i < _config.Depth; i++)
        {
            Dictionary<string, Tensor> frame = new(StringComparer.Ordinal);
            Dinov3TimmKeys.AddBlock(frame, weights, $"{prefix}frame_blocks.{i}.", "b.", d, 4 * d, false, true, true, names, _owned);
            _frameBlocks[i].LoadWeights(frame, "b", _owned);
            Dictionary<string, Tensor> inter = new(StringComparer.Ordinal);
            Dinov3TimmKeys.AddBlock(inter, weights, $"{prefix}inter_frame_blocks.{i}.", "b.", d, 4 * d, false, true, true, names, _owned);
            _interBlocks[i].LoadWeights(inter, "b", _owned);
        }

        // The released file stores both rope tables as buffers and upstream uses them: the ViT's are rounded to bfloat16 (up to 0.08 off the computed ones), the
        // aggregator's are float32.
        _patchEmbed.RopePeriods = ReadPeriods(weights, prefix + "patch_embed.rope_embed.periods");
        _ropePeriods = ReadPeriods(weights, prefix + "rope_embed.periods");
        _cameraToken = Require(weights, prefix + "camera_token", 1, 2, 1, d).Reshape(new TensorShape(2, d));
        _registerTokens = Require(weights, prefix + "register_token", 1, 2, _config.Registers, d).Reshape(new TensorShape(2, _config.Registers, d));
        _loaded = true;
    }

    private float[] ReadPeriods(IReadOnlyDictionary<string, Tensor> weights, string key)
    {
        int count = _config.Dim / _config.Heads / 4;
        Tensor periods = Require(weights, key, count);
        float[] values = periods.AsReadOnlySpan<float>().ToArray();
        if (values.Any(v => !float.IsFinite(v) || v <= 0f))
        {
            throw new InvalidOperationException($"VGGT-Omega weight '{key}' holds a period that is not a positive number.");
        }

        return values;
    }

    private static Tensor Require(IReadOnlyDictionary<string, Tensor> weights, string key, params long[] shape)
    {
        if (!weights.TryGetValue(key, out Tensor? tensor))
        {
            throw new InvalidOperationException($"VGGT-Omega weight '{key}' is missing.");
        }

        if (!tensor.Shape.Equals(new TensorShape(shape)) || tensor.DType != DType.F32)
        {
            throw new InvalidOperationException($"VGGT-Omega weight '{key}' is {tensor.DType} {tensor.Shape}, expected F32 {new TensorShape(shape)}.");
        }

        return tensor;
    }

    /// <summary>Every tensor the aggregator reads, for preloading on a device.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _patchEmbed.EnumerateWeights())
        {
            yield return t;
        }

        foreach (Dinov3Layer layer in _frameBlocks.Concat(_interBlocks))
        {
            foreach (Tensor t in layer.EnumerateWeights())
            {
                yield return t;
            }
        }

        if (_cameraToken is not null)
        {
            yield return _cameraToken;
        }

        if (_registerTokens is not null)
        {
            yield return _registerTokens;
        }
    }

    /// <summary>Runs the scene: <paramref name="pixels"/> is <c>[views, 3, H, W]</c> in [0, 1] (H and W multiples of the patch size). The caller owns the result.
    /// <para>No view limit is enforced. The inter-frame blocks attend over all views' tokens as one sequence, so memory and time grow with the number of views times the
    /// tokens per view, and the attention part with its square. Checked with four views on the released weights and with ten on the tiny fixture; the dense head runs the
    /// views in chunks of <see cref="VggtOmegaDenseHead.ViewsPerChunk"/>.</para></summary>
    /// <param name="tap">Receives named intermediates for the parity harness: <c>patch_embed</c> (the ViT's patch tokens), <c>frame{i}</c> and <c>inter{i}</c> (the block outputs; a
    /// register block's is the camera and register rows of every view only). Borrowed for the call.</param>
    /// <param name="cancellationToken">Checked before every block; a cancelled run frees what it holds and throws.</param>
    public VggtOmegaTokens Encode(IBackend backend, Tensor pixels, Action<string, Tensor>? tap = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(backend);
        if (!_loaded)
        {
            throw new InvalidOperationException("Call LoadWeights first.");
        }

        int patch = _config.PatchSize;
        if (pixels.Shape.Rank != 4 || pixels.Shape[1] != 3 || pixels.Shape[2] % patch != 0 || pixels.Shape[3] % patch != 0 || pixels.Shape[2] == 0 || pixels.Shape[3] == 0)
        {
            throw new ArgumentException($"pixels must be [views,3,H,W] with H and W multiples of {patch}; got {pixels.Shape}.", nameof(pixels));
        }

        int views = (int)pixels.Shape[0], gridH = (int)pixels.Shape[2] / patch, gridW = (int)pixels.Shape[3] / patch;
        int d = _config.Dim, start = _config.PatchStart, patches = gridH * gridW, tokens = start + patches;
        int last = _config.Taps.Max();
        Tensor[] taps = new Tensor[_config.Taps.Count];
        Tensor? cos = null, sin = null, x = null;
        try
        {
            (cos, sin) = Dinov3RopeTables.Build(views, start, gridH, gridW, d / _config.Heads, roundPeriodsToBf16: false, normalizeByLongSide: true, storedPeriods: _ropePeriods);
            x = Embed(backend, pixels, views, patches, tokens, tap);
            for (int b = 0; b <= last; b++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                using Tensor frame = _frameBlocks[b].Forward(backend, x, cos, sin);
                x.Dispose();
                tap?.Invoke($"frame{b}", frame);
                x = _config.RegisterBlocks.Contains(b) ? RegisterBlock(backend, b, frame, views, patches, tap) : GlobalBlock(backend, b, frame, views, tokens, tap);
                int slot = IndexOf(_config.Taps, b);
                if (slot >= 0)
                {
                    taps[slot] = new Tensor(new TensorShape(views, tokens, 2 * d), DType.F32);
                    backend.Concat(taps[slot], [frame, x], 2);
                }
            }

            return new VggtOmegaTokens(taps, views, gridH, gridW, start);
        }
        catch
        {
            foreach (Tensor? t in taps)
            {
                t?.Dispose();
            }

            throw;
        }
        finally
        {
            x?.Dispose();
            cos?.Dispose();
            sin?.Dispose();
        }
    }

    private static int IndexOf(IReadOnlyList<int> list, int value)
    {
        for (int i = 0; i < list.Count; i++)
        {
            if (list[i] == value)
            {
                return i;
            }
        }

        return -1;
    }

    // ImageNet-normalised views through the ViT, then [camera, registers, patches] per view.
    private unsafe Tensor Embed(IBackend backend, Tensor pixels, int views, int patches, int tokens, Action<string, Tensor>? tap)
    {
        int d = _config.Dim, start = _config.PatchStart, storage = _config.StorageTokens, pixelCount = (int)(pixels.Shape[2] * pixels.Shape[3]);
        using Tensor normalised = new(pixels.Shape, DType.F32);
        float* src = (float*)pixels.DataPointer, dst = (float*)normalised.DataPointer;
        for (int v = 0; v < views; v++)
        {
            for (int c = 0; c < 3; c++)
            {
                long offset = ((long)v * 3 + c) * pixelCount;
                for (int i = 0; i < pixelCount; i++)
                {
                    dst[offset + i] = (src[offset + i] - ImageMean[c]) / ImageStd[c];
                }
            }
        }

        using Tensor encoded = _patchEmbed.Encode(backend, normalised);
        using Tensor patchRows = new(new TensorShape(views, patches, d), DType.F32);
        StridedCopies.SliceAxis(backend, patchRows, encoded, 1, 1 + storage, patches);
        tap?.Invoke("patch_embed", patchRows);

        using Tensor special = new(new TensorShape(views, start, d), DType.F32);
        float* sp = (float*)special.DataPointer, camera = (float*)_cameraToken!.DataPointer, register = (float*)_registerTokens!.DataPointer;
        for (int v = 0; v < views; v++)
        {
            int which = v == 0 ? 0 : 1;
            float* row = sp + (long)v * start * d;
            new ReadOnlySpan<float>(camera + (long)which * d, d).CopyTo(new Span<float>(row, d));
            new ReadOnlySpan<float>(register + (long)which * _config.Registers * d, _config.Registers * d).CopyTo(new Span<float>(row + d, _config.Registers * d));
        }

        Tensor x = new(new TensorShape(views, tokens, d), DType.F32);
        backend.Concat(x, [special, patchRows], 1);
        return x;
    }

    // All views' tokens as one sequence, no rotation.
    private Tensor GlobalBlock(IBackend backend, int block, Tensor frame, int views, int tokens, Action<string, Tensor>? tap)
    {
        int d = _config.Dim;
        // A copy made on the device under the joint shape: Reshape of a resident tensor reads it back and uploads it again, and the frame is still needed.
        using Tensor copy = new(frame.Shape, DType.F32);
        backend.CopyInto(copy, frame);
        using Tensor joint = copy.IntoShape(new TensorShape(1, (long)views * tokens, d));
        Tensor output = _interBlocks[block].Forward(backend, joint, null, null);
        tap?.Invoke($"inter{block}", output);
        return output.IntoShape(new TensorShape(views, tokens, d));
    }

    // Only the camera and register tokens of every view attend to each other; the patch tokens pass through.
    private Tensor RegisterBlock(IBackend backend, int block, Tensor frame, int views, int patches, Action<string, Tensor>? tap)
    {
        int d = _config.Dim, start = _config.PatchStart;
        using Tensor special = new(new TensorShape(views, start, d), DType.F32);
        using Tensor patchRows = new(new TensorShape(views, patches, d), DType.F32);
        StridedCopies.SliceAxis(backend, special, frame, 1, 0, start);
        StridedCopies.SliceAxis(backend, patchRows, frame, 1, start, patches);
        using Tensor joint = special.IntoShape(new TensorShape(1, (long)views * start, d));
        Tensor attended = _interBlocks[block].Forward(backend, joint, null, null);
        tap?.Invoke($"inter{block}", attended);
        using Tensor back = attended.IntoShape(new TensorShape(views, start, d));
        Tensor x = new(new TensorShape(views, start + patches, d), DType.F32);
        backend.Concat(x, [back, patchRows], 1);
        return x;
    }

    private void Release()
    {
        _loaded = false;
        _cameraToken = null;
        _registerTokens = null;
        foreach (Dinov3Layer layer in _frameBlocks.Concat(_interBlocks))
        {
            layer.ReleaseWeights();
        }

        foreach (Tensor copy in _owned)
        {
            copy.Dispose();
        }

        _owned.Clear();
    }

    /// <summary>Frees the copies made at load; the loader's tensors stay with their owner. Free the weights from a device first.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        Release();
        _patchEmbed.Dispose();
    }
}
