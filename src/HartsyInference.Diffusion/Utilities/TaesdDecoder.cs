using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Utilities;

/// <summary>"Tiny AutoEncoder for Stable Diffusion" preview decoder (<see href="https://github.com/madebyollin/taesd"/>): takes a noisy in-flight latent <c>[1, C, H, W]</c> and produces an 8×-upscaled <c>[1, 3, H*8, W*8]</c> RGB tensor in <c>[0, 1]</c>, ~30–80 ms per call on GPU — much higher fidelity than <see cref="LatentPreview"/> at the cost of a ~10 MB safetensors file per architecture.
///
/// <para><b>Reference architecture</b> — a single <c>nn.Sequential</c>, exactly:
/// <code>
///   [0] Clamp                          # x ← tanh(x/3) * 3
///   [1] Conv2d(latent_C → 64, 3×3, padding=1)
///   [2] ReLU
///   [3..5] Block × 3                   # 3 ResBlocks at native latent resolution
///   [6] Upsample(2×, nearest)
///   [7] Conv2d(64 → 64, 3×3, padding=1, bias=False)
///   [8..10] Block × 3                  # 3 ResBlocks at 2× resolution
///   [11] Upsample(2×)
///   [12] Conv2d(64 → 64, bias=False)
///   [13..15] Block × 3                 # 3 ResBlocks at 4×
///   [16] Upsample(2×)
///   [17] Conv2d(64 → 64, bias=False)
///   [18] Block                         # final ResBlock at 8×
///   [19] Conv2d(64 → 3, 3×3, padding=1)
/// </code>
/// Each <c>Block</c> is <c>x → fuse(conv(x) + skip(x))</c> where <c>conv</c> is
/// <c>Conv→ReLU→Conv→ReLU→Conv</c>, <c>skip</c> is <c>Identity</c> (all blocks are
/// 64→64 so the 1×1 skip conv is omitted), and <c>fuse</c> is a final <c>ReLU</c>.
/// Final output is clamped to <c>[0, 1]</c>.</para>
///
/// <para><b>Latent channel count</b> varies by family — SD/SDXL = 4, SD3/Flux/etc = 16, Flux.2 = 32. The safetensors weight files are family-specific (taesd / taesdxl / taesd3 / taef1). Pass the matching <see cref="LatentArchitecture"/> at load time; the loader validates the conv-in weight shape against the expected channel count.</para>
///
/// <para><b>Weight key naming</b> follows PyTorch's <c>nn.Sequential</c> state-dict convention, i.e. flat numeric indices: <c>1.weight</c> / <c>1.bias</c> for conv_in, <c>3.conv.0.weight</c> for the first conv inside Block-1, <c>19.weight</c> / <c>19.bias</c> for conv_out, etc. This matches the format Comfy loads via <c>taesd_decoder.load_state_dict(...)</c> directly.</para></summary>
public sealed unsafe class TaesdDecoder : IDisposable
{
    /// <summary>Sequential indices where the 10 ResBlocks live in the decoder graph.</summary>
    private static readonly int[] _blockSeqIndices = [3, 4, 5, 8, 9, 10, 13, 14, 15, 18];

    /// <summary>Sequential indices of the post-upsample 3×3 convs (no bias).</summary>
    private static readonly int[] _upsampleConvSeqIndices = [7, 12, 17];

    private readonly LatentArchitecture _arch;
    private readonly int _latentChannels;

    // The safetensors loader keeps the file mmap'd. Disposing it invalidates every
    // borrowed Tensor below — keep it alive for the decoder's lifetime.
    private SafeTensorsLoader? _loader;
    private readonly List<Tensor> _casts = [];
    private bool _halfDecoder;

    // 1×1 conv_in: shape [64, latent_C, 3, 3] + bias [64]
    private Tensor? _convInW;
    private Tensor? _convInB;

    // 10 blocks × 3 convs each, all 3×3 → 30 weight tensors + 30 bias tensors.
    private Tensor[] _blockConv0W = [];
    private Tensor[] _blockConv0B = [];
    private Tensor[] _blockConv2W = [];
    private Tensor[] _blockConv2B = [];
    private Tensor[] _blockConv4W = [];
    private Tensor[] _blockConv4B = [];

    // 3 post-upsample convs (no biases — bias=False in the reference).
    private Tensor[] _upsampleConvW = [];

    // conv_out: shape [3, 64, 3, 3] + bias [3]
    private Tensor? _convOutW;
    private Tensor? _convOutB;

    private int _disposed;

    private TaesdDecoder(LatentArchitecture arch, int latentChannels)
    {
        _arch = arch;
        _latentChannels = latentChannels;
    }

    public int LatentChannels => _latentChannels;
    public LatentArchitecture Architecture => _arch;

    /// <summary>Latent channel count expected for each architecture family: SD/SDXL/AuraFlow use the 4-channel SD VAE, SD3/Flux/Chroma/FLite/ZImage use 16-channel VAEs, and Flux.2 uses a 32-channel VAE.</summary>
    public static int GetLatentChannels(LatentArchitecture arch) => arch switch
    {
        LatentArchitecture.Sd15 or LatentArchitecture.Sdxl or LatentArchitecture.AuraFlow => 4,
        LatentArchitecture.Sd3 or LatentArchitecture.Flux or LatentArchitecture.Chroma
            or LatentArchitecture.FLite or LatentArchitecture.ZImage or LatentArchitecture.Anima => 16,
        LatentArchitecture.Flux2 => 32,
        _ => throw new ArgumentException($"TAESD not defined for arch {arch}.", nameof(arch)),
    };

    /// <summary>Loads a TAESD decoder from a safetensors file containing the decoder-only state dict (taesd_decoder.safetensors, taesdxl_decoder.safetensors, etc.); throws if the conv_in channel count doesn't match the architecture's expected latent channels (e.g. loading a 4-channel SD checkpoint for SD3 which expects 16).</summary>
    public static TaesdDecoder LoadFromSafetensors(LatentArchitecture arch, string path) =>
        LoadFromSafetensors(arch, path, false);

    /// <summary>Optionally runs the Diffusers decoder in F16 while retaining F32 input and output.</summary>
    public static TaesdDecoder LoadFromSafetensors(LatentArchitecture arch, string path, bool halfDecoder)
    {
        int expectedChannels = GetLatentChannels(arch);
        TaesdDecoder dec = new(arch, expectedChannels);
        SafeTensorsLoader loader = new();
        try
        {
            dec._loader = loader;
            loader.Load(path);

            bool diffusers = loader.Descriptors.ContainsKey("decoder.layers.0.weight");
            dec._halfDecoder = halfDecoder && diffusers;
            Tensor Read(string key)
            {
                if (!diffusers) return loader.GetTensor(key);
                int dot = key.IndexOf('.');
                int index = int.Parse(key.AsSpan(0, dot), System.Globalization.CultureInfo.InvariantCulture);
                Tensor tensor = loader.GetTensor($"decoder.layers.{index - 1}{key[dot..]}");
                if (!halfDecoder || tensor.DType == DType.F16) return tensor;
                Tensor half = tensor.CastTo(DType.F16);
                dec._casts.Add(half);
                return half;
            }

            dec._convInW = Read("1.weight");
            dec._convInB = Read("1.bias");

            // Sanity-check the conv_in weight: [64, latent_C, 3, 3]. Wrong arch ↔ wrong file
            // mismatch is the most common user error here — fail fast with a clear message.
            if (dec._convInW.Shape.Rank != 4 || dec._convInW.Shape[1] != expectedChannels)
            {
                throw new InvalidOperationException(
                    $"TAESD weight shape mismatch for arch {arch}: conv_in weight has shape " +
                    $"{dec._convInW.Shape}, expected [64, {expectedChannels}, 3, 3]. " +
                    $"Most likely a TAESD checkpoint for a different architecture was passed.");
            }

            dec._blockConv0W = new Tensor[_blockSeqIndices.Length];
            dec._blockConv0B = new Tensor[_blockSeqIndices.Length];
            dec._blockConv2W = new Tensor[_blockSeqIndices.Length];
            dec._blockConv2B = new Tensor[_blockSeqIndices.Length];
            dec._blockConv4W = new Tensor[_blockSeqIndices.Length];
            dec._blockConv4B = new Tensor[_blockSeqIndices.Length];
            for (int b = 0; b < _blockSeqIndices.Length; b++)
            {
                int i = _blockSeqIndices[b];
                dec._blockConv0W[b] = Read($"{i}.conv.0.weight");
                dec._blockConv0B[b] = Read($"{i}.conv.0.bias");
                dec._blockConv2W[b] = Read($"{i}.conv.2.weight");
                dec._blockConv2B[b] = Read($"{i}.conv.2.bias");
                dec._blockConv4W[b] = Read($"{i}.conv.4.weight");
                dec._blockConv4B[b] = Read($"{i}.conv.4.bias");
            }

            dec._upsampleConvW = new Tensor[_upsampleConvSeqIndices.Length];
            for (int u = 0; u < _upsampleConvSeqIndices.Length; u++)
            {
                dec._upsampleConvW[u] = Read($"{_upsampleConvSeqIndices[u]}.weight");
            }

            dec._convOutW = Read("19.weight");
            dec._convOutB = Read("19.bias");
        }
        catch
        {
            dec.Dispose();
            throw;
        }
        return dec;
    }

    /// <summary>Encodes [0,1] RGB with the encoder in a complete Diffusers TAEF2 file. Returns unscaled latents.</summary>
    public Tensor EncodeFlux2(IBackend backend, Tensor pixels)
    {
        ThrowIfDisposed();
        if (_arch != LatentArchitecture.Flux2 || !_loader!.Descriptors.ContainsKey("encoder.layers.14.weight"))
            throw new NotSupportedException("A complete TAEF2 checkpoint is required for encoding.");
        if (pixels.DType != DType.F32 || pixels.Shape.Rank != 4 || pixels.Shape[0] != 1 || pixels.Shape[1] != 3
            || pixels.Shape[2] % 8 != 0 || pixels.Shape[3] % 8 != 0)
            throw new ArgumentException("Expected [1,3,H,W] F32 with dimensions divisible by eight.", nameof(pixels));
        Tensor Conv(Tensor input, string key, int stride, bool bias)
        {
            string prefix = "encoder.layers." + key;
            Tensor weight = _loader.GetTensor(prefix + ".weight");
            Tensor output = new(new TensorShape(1, weight.Shape[0], input.Shape[2] / stride, input.Shape[3] / stride), DType.F32);
            try
            {
                backend.Conv2D(output, input, weight, bias ? _loader.GetTensor(prefix + ".bias") : null, stride, stride, 1, 1);
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }
        Tensor current = Conv(pixels, "0", 1, true);
        try
        {
            for (int i = 1; i <= 13; i++)
            {
                if (i is 2 or 6 or 10)
                {
                    Tensor down = Conv(current, $"{i}", 2, false);
                    current.Dispose();
                    current = down;
                    continue;
                }
                using Tensor first = Conv(current, $"{i}.conv.0", 1, true);
                backend.Clamp(first, first, 0f, float.PositiveInfinity);
                using Tensor second = Conv(first, $"{i}.conv.2", 1, true);
                backend.Clamp(second, second, 0f, float.PositiveInfinity);
                using Tensor third = Conv(second, $"{i}.conv.4", 1, true);
                backend.Add(current, current, third);
                backend.Clamp(current, current, 0f, float.PositiveInfinity);
            }
            return Conv(current, "14", 1, true);
        }
        finally
        {
            current.Dispose();
        }
    }

    /// <summary>Runs the tiny decoder over <paramref name="latent"/> and returns an RGB tensor <c>[1, 3, H*8, W*8]</c> in <c>[0, 1]</c>. The caller owns the result and must dispose it.</summary>
    public Tensor Forward(IBackend backend, Tensor latent)
    {
        ThrowIfDisposed();
        if (latent.Shape.Rank != 4 || latent.Shape[1] != _latentChannels)
        {
            throw new ArgumentException(
                $"Latent shape {latent.Shape} doesn't match expected [B, {_latentChannels}, H, W] for arch {_arch}.",
                nameof(latent));
        }

        int batch = (int)latent.Shape[0];
        int h = (int)latent.Shape[2];
        int w = (int)latent.Shape[3];
        DType dtype = DType.F32;

        // Sequential[0] = Clamp: x ← tanh(x/3) * 3. Done in-place on a fresh F32 copy of the
        // latent so we never mutate the caller's tensor.
        Tensor x = new(new TensorShape(batch, _latentChannels, h, w), dtype);
        if (_halfDecoder && latent.DType == DType.F32)
        {
            // Keep the host tanh rounding before the half cast and avoid a separate copy.
            float* src = (float*)latent.DataPointer;
            float* dst = (float*)x.DataPointer;
            int plane = checked(h * w);
            Parallel.For(0, batch * _latentChannels, channel =>
            {
                int end = (channel + 1) * plane;
                for (int i = channel * plane; i < end; i++)
                    dst[i] = MathF.Tanh(src[i] * (1f / 3f)) * 3f;
            });
        }
        else
        {
            CopyLatentToF32(x, latent);
            SoftClampInPlace(x);
        }

        // Sequential[1] = conv_in (3×3 padding=1, latent_C → 64)
        using Tensor? half = !_halfDecoder ? null : new Tensor(x.Shape, DType.F16);
        if (half != null) backend.CastToF16(half, x);
        Tensor hidden = new(new TensorShape(batch, 64, h, w), half?.DType ?? dtype);
        backend.Conv2D(hidden, half ?? x, _convInW!, _convInB, 1, 1, 1, 1);
        x.Dispose();
        // [2] ReLU
        backend.Clamp(hidden, hidden, 0f, float.PositiveInfinity);

        // [3..5] three blocks at native res, [6] upsample, [7] post-upsample conv (no bias)
        for (int b = 0; b < 3; b++) hidden = ApplyBlock(backend, hidden, b);
        hidden = Upsample2xAndConv(backend, hidden, 0);

        // [8..10] three blocks at 2×, [11] upsample, [12] post-upsample conv
        for (int b = 3; b < 6; b++) hidden = ApplyBlock(backend, hidden, b);
        hidden = Upsample2xAndConv(backend, hidden, 1);

        // [13..15] three blocks at 4×, [16] upsample, [17] post-upsample conv
        for (int b = 6; b < 9; b++) hidden = ApplyBlock(backend, hidden, b);
        hidden = Upsample2xAndConv(backend, hidden, 2);

        // [18] one final block at 8×
        hidden = ApplyBlock(backend, hidden, 9);

        // [19] conv_out (3×3 padding=1, 64 → 3)
        int finalH = h * 8;
        int finalW = w * 8;
        Tensor rgb = new(new TensorShape(batch, 3, finalH, finalW), dtype);
        using Tensor? halfRgb = half == null ? null : new Tensor(rgb.Shape, DType.F16);
        backend.Conv2D(halfRgb ?? rgb, hidden, _convOutW!, _convOutB, 1, 1, 1, 1);
        hidden.Dispose();

        if (halfRgb != null) backend.CastToF32(rgb, halfRgb);
        // Decoder is trained against [0, 1] RGB targets — clamp residual overshoot for display.
        backend.Clamp(rgb, rgb, 0f, 1f);
        return rgb;
    }

    /// <summary>Runs one ResBlock at the current resolution. Returns a fresh tensor and disposes <paramref name="input"/>. All 10 blocks are 64→64 so no shape change.</summary>
    private Tensor ApplyBlock(IBackend backend, Tensor input, int blockIdx)
    {
        TensorShape shape = input.Shape;
        DType dtype = input.DType;

        // conv.0 → ReLU
        Tensor c0 = new(shape, dtype);
        backend.Conv2D(c0, input, _blockConv0W[blockIdx], _blockConv0B[blockIdx], 1, 1, 1, 1);
        backend.Clamp(c0, c0, 0f, float.PositiveInfinity);
        // conv.2 → ReLU
        Tensor c2 = new(shape, dtype);
        backend.Conv2D(c2, c0, _blockConv2W[blockIdx], _blockConv2B[blockIdx], 1, 1, 1, 1);
        c0.Dispose();
        backend.Clamp(c2, c2, 0f, float.PositiveInfinity);
        // conv.4 (no activation; the post-skip "fuse" ReLU comes next)
        Tensor c4 = new(shape, dtype);
        backend.Conv2D(c4, c2, _blockConv4W[blockIdx], _blockConv4B[blockIdx], 1, 1, 1, 1);
        c2.Dispose();

        // Residual: out = ReLU(conv(x) + skip(x)) — skip is identity since channels match.
        Tensor sum = new(shape, dtype);
        backend.Add(sum, c4, input);
        c4.Dispose();
        input.Dispose();
        backend.Clamp(sum, sum, 0f, float.PositiveInfinity);
        return sum;
    }

    /// <summary>Sequential pattern <c>Upsample(2×) → Conv(3×3, no bias)</c>. Returns a tensor at 2× spatial resolution; disposes <paramref name="input"/>.</summary>
    private Tensor Upsample2xAndConv(IBackend backend, Tensor input, int upIdx)
    {
        int batch = (int)input.Shape[0];
        int channels = (int)input.Shape[1];
        int inH = (int)input.Shape[2];
        int inW = (int)input.Shape[3];
        DType dtype = input.DType;

        Tensor upsampled = new(new TensorShape(batch, channels, inH * 2, inW * 2), dtype);
        backend.UpsampleNearest2D(upsampled, input, 2, 2);
        input.Dispose();

        Tensor convOut = new(upsampled.Shape, dtype);
        backend.Conv2D(convOut, upsampled, _upsampleConvW[upIdx], bias: null, 1, 1, 1, 1);
        upsampled.Dispose();
        return convOut;
    }

    /// <summary>Copies <paramref name="src"/> into <paramref name="dst"/>, casting from F16/BF16 to F32 if needed — the forward pass runs in F32, but the source latent might be F16 when it comes from a half-precision pipeline.</summary>
    private static void CopyLatentToF32(Tensor dst, Tensor src)
    {
        if (src.DType == DType.F32)
        {
            long bytes = src.ElementCount * sizeof(float);
            Buffer.MemoryCopy((void*)src.DataPointer, (void*)dst.DataPointer, bytes, bytes);
            return;
        }
        // Half / BF16 → F32 element-wise. Small tensor, so the scalar loop is fine.
        if (src.DType == DType.F16)
        {
            Half* sp = (Half*)src.DataPointer;
            float* dp = (float*)dst.DataPointer;
            long n = src.ElementCount;
            for (long i = 0; i < n; i++) dp[i] = (float)sp[i];
            return;
        }
        throw new NotSupportedException($"Unsupported latent dtype for TAESD preview: {src.DType}.");
    }

    /// <summary>The published TAESD's input <c>Clamp()</c> module: <c>x ← tanh(x/3) * 3</c>. Acts as a soft saturation: leaves <c>|x| &lt; 1</c> nearly unchanged, smoothly compresses larger magnitudes so an outlier noisy latent can't drive the decoder to nonsense.</summary>
    private static void SoftClampInPlace(Tensor t)
    {
        float* p = (float*)t.DataPointer;
        long n = t.ElementCount;
        for (long i = 0; i < n; i++)
        {
            p[i] = MathF.Tanh(p[i] * (1.0f / 3.0f)) * 3.0f;
        }
    }

    /// <summary>Reads the <c>[0, 1]</c>-valued RGB tensor that <see cref="Forward"/> returned and emits HWC bytes (the layout <c>RgbToImage.FromHwcRgb</c> consumes on the SwarmUI side). Saves a redundant clamp+scale pass vs <see cref="ImagePostProcessor.TensorToRgbBytes"/> which expects <c>[-1, 1]</c> input.</summary>
    public static byte[] ToHwcRgbBytes(Tensor rgb01, out int width, out int height)
    {
        height = (int)rgb01.Shape[2];
        width = (int)rgb01.Shape[3];
        byte[] result = new byte[height * width * 3];
        float* p = (float*)rgb01.DataPointer;
        int plane = height * width;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int pix = y * width + x;
                int outOff = pix * 3;
                float r = p[0 * plane + pix];
                float g = p[1 * plane + pix];
                float b = p[2 * plane + pix];
                result[outOff + 0] = (byte)(MathF.Min(MathF.Max(r, 0f), 1f) * 255f + 0.5f);
                result[outOff + 1] = (byte)(MathF.Min(MathF.Max(g, 0f), 1f) * 255f + 0.5f);
                result[outOff + 2] = (byte)(MathF.Min(MathF.Max(b, 0f), 1f) * 255f + 0.5f);
            }
        }
        return result;
    }

    /// <summary>Decodes the first image and transfers only packed RGB bytes for the half-precision CUDA decoder.</summary>
    public byte[] DecodeRgb(IBackend backend, Tensor latent, out int width, out int height)
    {
        using Tensor rgb = Forward(backend, latent);
        if (!_halfDecoder || !backend.Device.IsCuda) return ToHwcRgbBytes(rgb, out width, out height);
        height = (int)rgb.Shape[2];
        width = (int)rgb.Shape[3];
        // Every clamped F16 value survives the image kernel's [-1,1] round trip exactly in F32.
        backend.Scale(rgb, rgb, 2f);
        backend.AddScalar(rgb, rgb, -1f);
        using Tensor packed = new(new TensorShape(height, width, 3), DType.U8);
        backend.ChwF32ToHwcU8(packed, rgb);
        return packed.AsSpan<byte>().ToArray();
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        // Only converted tensors own their storage. All other weights borrow the loader's mapping.
        foreach (Tensor cast in _casts) cast.Dispose();
        _loader?.Dispose();
        _loader = null;
    }
}
