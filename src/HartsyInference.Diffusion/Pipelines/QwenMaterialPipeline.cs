using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae.QwenImage;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>Marigold image-to-image velocity inference with a stored Qwen embedding and a single conditional step.</summary>
public sealed class QwenMaterialPipeline(IBackend backend) : DiffusionPipelineBase(backend)
{
    /// <summary>Encodes once per Marigold VAE. The returned host tensor can be reused with several adapters.</summary>
    public Tensor Encode(QwenImageVaeEncoder encoder, Tensor pixels)
    {
        using IDisposable tiling = BeginSeamlessTiling("true");
        try
        {
            Backend.PreloadWeights(encoder.EnumerateWeights());
            using Tensor latent = encoder.Encode(Backend, pixels);
            return QwenImagePipeline.PackLatent(latent, (int)latent.Shape[2], (int)latent.Shape[3], 16, 2);
        }
        finally
        {
            Backend.FreeWeights(encoder.EnumerateWeights());
            Backend.FreeActivations();
        }
    }

    /// <summary>Runs the adapter on the encoded texture, then decodes its prediction to planar RGB floats in [-1,1].</summary>
    public Tensor Predict(QwenImageTransformer transformer, QwenImageVaeDecoder decoder, Tensor packed, Tensor conditioning,
        int width, int height, CancellationToken cancel)
    {
        using IDisposable tiling = BeginSeamlessTiling("true");
        using Tensor latent = Denoise(transformer, packed, conditioning, width, height, cancel);
        cancel.ThrowIfCancellationRequested();
        try
        {
            Backend.PreloadWeights(decoder.EnumerateWeights());
            Tensor decoded = decoder.Decode(Backend, latent);
            _ = decoded.AsSpan<float>();
            return decoded;
        }
        finally
        {
            Backend.FreeWeights(decoder.EnumerateWeights());
            Backend.FreeActivations();
        }
    }

    private Tensor Denoise(QwenImageTransformer transformer, Tensor packed, Tensor conditioning,
        int width, int height, CancellationToken cancel)
    {
        BlockStreamingController? stream = null;
        try
        {
            if (Backend.StreamingCache is { } cache)
            {
                IStreamingBlock[] blocks = new IStreamingBlock[transformer.BlockCount];
                for (int i = 0; i < blocks.Length; i++) blocks[i] = transformer.GetBlock(i);
                Backend.PreloadWeights(transformer.EnumerateSharedWeights());
                stream = new BlockStreamingController(cache, blocks, prefetchAhead: 1, retainBehind: 0, backend: Backend);
                stream.Prime();
            }
            else
            {
                Backend.PreloadWeights(transformer.EnumerateWeights());
            }
            transformer.BeforeBlockForward = index =>
            {
                cancel.ThrowIfCancellationRequested();
                stream?.BeforeBlockForward(index);
            };
            transformer.SetMaterialWindows(true);
            using Tensor velocity = transformer.Forward(Backend, packed, conditioning, 0.5f, height / 16, width / 16);
            // IMG_TO_IMG_VELOCITY uses the unscaled input and subtracts the entire prediction at sigma 0.5.
            Span<float> output = velocity.AsSpan<float>();
            ReadOnlySpan<float> source = packed.AsSpan<float>();
            if (output.Length != source.Length) throw new InvalidDataException("Unexpected Qwen velocity shape.");
            for (int i = 0; i < output.Length; i++) output[i] = source[i] - output[i];
            return QwenImagePipeline.UnpackLatent(velocity, height / 8, width / 8, 16, 2);
        }
        finally
        {
            transformer.SetMaterialWindows(false);
            transformer.BeforeBlockForward = null;
            stream?.EvictAll();
            stream?.Dispose();
            Backend.FreeWeights(transformer.EnumerateWeights());
            Backend.FreeActivations(trimPool: true);
        }
    }
}
