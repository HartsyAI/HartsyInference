using System.Text.Json.Nodes;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features;

/// <summary>Bria RMBG 3.0 as a matte: the Fibo 2.0 edit path draws a greyscale picture of the subject, and this turns it into an
/// 8-bit alpha at the source size, as the model card does (<c>result.convert("L").resize(source.size, LANCZOS)</c>).</summary>
public static class Rmbg3Matte
{
    /// <summary>The one instruction the model was trained on; a changed or missing one gives a coloured picture (model card).</summary>
    public const string Instruction = "Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background "
        + "to black. Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.";

    /// <summary>The card's seed, so a cutout is reproducible.</summary>
    public const int Seed = 0;

    /// <summary>The layout the starting noise follows when the device exposes no multiprocessor count (see <see cref="LayoutFor"/>): an NVIDIA L40S (142 multiprocessors, 1,536 threads each), the card the model card quotes its
    /// memory and speed on. PyTorch's CUDA <c>randn</c> lays a large tensor out by the card (see <see cref="TorchCudaNoise"/>), so "seed 0" is one tensor per card model; this is
    /// the one for the card the card's figures come from, and it is also the layout of every card with at least 85 multiprocessors of 1,536 threads or 64 of 2,048 on a 1 MP latent
    /// whose block count it does not cap. It is an assumption about which card produced any given upstream output, not a measurement.</summary>
    public static readonly TorchCudaNoise.Geometry UpstreamGpu = new(142, 1536);

    /// <summary>The layout the noise follows on a device with the given <paramref name="limits"/>: the card's own (so seed 0 is what torch draws on that card), or
    /// <see cref="UpstreamGpu"/> when the device exposes none (CPU, Vulkan). <paramref name="own"/> says which was taken.</summary>
    public static TorchCudaNoise.Geometry LayoutFor(GpuLaunchLimits? limits, out bool own)
    {
        own = limits is { MultiprocessorCount: > 0, MaxThreadsPerMultiprocessor: >= 256 };
        return own ? new TorchCudaNoise.Geometry(limits!.Value.MultiprocessorCount, limits.Value.MaxThreadsPerMultiprocessor) : UpstreamGpu;
    }

    /// <summary>The starting noise of a matte for <paramref name="seed"/>: torch's CUDA generator in the layout of the card the denoiser runs on
    /// (<paramref name="limits"/>), else on <see cref="UpstreamGpu"/>; the layout used is logged. The caller disposes the tensor.</summary>
    public static Tensor Noise(TensorShape shape, int seed, GpuLaunchLimits? limits = null)
    {
        TorchCudaNoise.Geometry layout = LayoutFor(limits, out bool own);
        Logs.Info(own
            ? $"[Rmbg3] Matte noise: torch's CUDA generator in this card's layout ({layout.MultiProcessorCount} multiprocessors x {layout.MaxThreadsPerMultiProcessor} threads), seed {seed}."
            : $"[Rmbg3] Matte noise: torch's CUDA generator in the fixed layout of an L40S ({layout.MultiProcessorCount} multiprocessors x {layout.MaxThreadsPerMultiProcessor} threads; "
              + $"this device reports no multiprocessor count), seed {seed}.");
        return TorchCudaNoise.Randn(shape, seed, layout);
    }

    /// <summary>Whether <paramref name="spec"/> is one of the RMBG 3.0 catalog entries.</summary>
    public static bool Handles(ModelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        return spec.Catalog?.Features.HasFlag(CatalogFeatures.AlphaMatte) == true;
    }

    /// <summary>Generates the matte for <paramref name="image"/> and returns it as straight 8-bit alpha, <c>width × height</c>.</summary>
    public static Task<byte[]> AlphaAsync(InferenceEngine engine, ModelSpec spec, ImageData image, CancellationToken cancel, int seed = Seed)
        => AlphaAsync(engine, spec, image, cancel, seed, null);

    internal static async Task<byte[]> AlphaAsync(InferenceEngine engine, ModelSpec spec, ImageData image, CancellationToken cancel,
        int seed, VisionRequest? controls)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(image);
        if (!Handles(spec))
            throw new ArgumentException($"'{spec.Requested}' is not an RMBG 3.0 model.", nameof(spec));
        (int width, int height) = Fibo2EditImages.TrainedSize(image.Width, image.Height);
        ImageRequest request = new()
        {
            Prompt = Instruction,
            Memory = controls?.Memory,
            Vram = controls?.Vram,
            Width = width,
            Height = height,
            Seed = seed,
            Img2Img = new Img2Img { InitImage = image, Mode = Img2ImgMode.Reference },
        };
        ImageResult matte = await engine.Images.GenerateAsync(spec with { Modality = Modality.Image }, request, null, cancel)
            .ConfigureAwait(false);
        return AlphaFromPicture(matte.Rgb, matte.Width, matte.Height, image.Width, image.Height);
    }

    /// <summary>Grey level of each pixel of the generated RGB picture (PIL's integer ITU-R 601 <c>convert("L")</c>), resized to the
    /// source size with PIL's Lanczos.</summary>
    public static byte[] AlphaFromPicture(ReadOnlySpan<byte> rgb, int width, int height, int sourceWidth, int sourceHeight)
    {
        if (width <= 0 || height <= 0 || sourceWidth <= 0 || sourceHeight <= 0)
            throw new ArgumentException($"Sizes must be positive; got {width}x{height} and {sourceWidth}x{sourceHeight}.");
        if (rgb.Length < (long)width * height * 3)
            throw new ArgumentException($"RGB buffer holds {rgb.Length} bytes; a {width}x{height} picture needs {(long)width * height * 3}.", nameof(rgb));
        byte[] grey = new byte[width * height];
        for (int i = 0; i < grey.Length; i++)
            grey[i] = (byte)((rgb[i * 3] * 19595 + rgb[i * 3 + 1] * 38470 + rgb[i * 3 + 2] * 7471 + 0x8000) >> 16);
        if (width == sourceWidth && height == sourceHeight)
            return grey;
        byte[] alpha = new byte[sourceWidth * sourceHeight];
        Resample.LanczosPil8(grey, width, height, 1, alpha, sourceWidth, sourceHeight);
        return alpha;
    }

    /// <summary>Accepts a prompt that is blank, the fixed instruction, or a JSON object whose <c>edit_instruction</c> is it.</summary>
    /// <exception cref="NotSupportedException">The prompt asks for something else: the model only draws its one trained matte.</exception>
    public static void RequireInstruction(string? prompt)
    {
        if (string.IsNullOrWhiteSpace(prompt) || string.Equals(prompt.Trim(), Instruction, StringComparison.Ordinal))
            return;
        if (TryReadInstruction(prompt, out string? text) && string.Equals(text, Instruction, StringComparison.Ordinal))
            return;
        throw new NotSupportedException("RMBG 3.0 was trained on one fixed instruction and gives a coloured picture for any other; "
            + "leave the prompt empty.");
    }

    private static bool TryReadInstruction(string prompt, out string? text)
    {
        text = null;
        try
        {
            if (JsonNode.Parse(prompt) is JsonObject json && json["edit_instruction"] is JsonValue value)
                return value.TryGetValue(out text);
        }
        catch (System.Text.Json.JsonException)
        {
            // Not JSON: the caller refuses it as an unknown instruction.
        }
        return false;
    }
}
