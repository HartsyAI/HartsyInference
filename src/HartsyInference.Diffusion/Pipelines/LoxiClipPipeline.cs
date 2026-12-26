using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>Offline F32 Loxi-Edit with a bounded RGB working set. Borrows loaded models and backend.
/// Each run owns its clip's attention and causal codec histories.</summary>
internal sealed class LoxiClipPipeline(IBackend backend, Wan21VaeEncoder encoder, Wan21VaeDecoder decoder,
    WanVideoTransformer high, WanVideoTransformer low, Action<WanVideoTransformer?>? stage = null)
{
    /// <summary>The initial latent pair needs five frames. Only complete groups of four may follow.</summary>
    internal static (int Frames, int Trailing) Plan(int frameCount)
    {
        if (frameCount < 5)
            throw new ArgumentOutOfRangeException(nameof(frameCount), "Loxi requires at least five driving frames.");
        int trailing = (frameCount - 1) % 4;
        return (frameCount - trailing, trailing);
    }

    /// <summary>Borrow one reference image and the fixed editing context. Read transfers ownership of each
    /// requested RGB group at (start, count). Write borrows each decoded group at its original start index
    /// for the duration of the call. RGB is F32 [1,3,T,H,W] in [-1,1]. Unused trailing frames are never read.
    /// On failure or cancellation discard any output already written.</summary>
    internal (int Frames, int Trailing) Run(Tensor reference, Tensor context, int textLength, int frameCount,
        Func<int, int, Tensor> read, Action<int, Tensor> write, Action<Tensor, CancellationToken> draw,
        CancellationToken cancel = default)
    {
        cancel.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(reference);
        ArgumentNullException.ThrowIfNull(read);
        ArgumentNullException.ThrowIfNull(write);
        ArgumentNullException.ThrowIfNull(draw);
        (int frames, int trailing) = Plan(frameCount);
        TensorShape shape = reference.Shape;
        if (reference.DType != DType.F32 || shape.Rank != 5 || shape[0] != 1 || shape[1] != 3 || shape[2] != 1 ||
            shape[3] <= 0 || shape[4] <= 0 || (shape[3] | shape[4]) % 16 != 0)
            throw new ArgumentException("Expected F32 [1,3,1,H,W] with sides divisible by 16.", nameof(reference));

        using Wan21VaeStream encode = encoder.OpenStream(backend);
        using Wan21VaeStream decode = decoder.OpenStream(backend);
        using WanVideoTransformer.LoxiVideoSession session = new(backend, high, low, context, textLength,
            checked((int)shape[3]) / 8, checked((int)shape[4]) / 8, stage);

        // The reference must not enter the driving stream's temporal convolutions.
        using (Tensor image = encoder.EncodeFrame(backend, reference))
        using (Tensor first = ReadLatent(0, 1))
        using (Tensor next = ReadLatent(1, 4))
        using (Tensor pair = Vae3dLayout.ConcatFrames(backend, [first, next]))
        using (Tensor generated = session.Sample(image, pair, draw, cancel))
        {
            for (int i = 0; i < 2; i++)
            {
                using Tensor latent = Vae3dLayout.SliceFrames(backend, generated, i, 1);
                WriteLatent(i, latent);
            }
        }
        for (int start = 5; start < frames; start += 4)
        {
            using Tensor driving = ReadLatent(start, 4);
            using Tensor generated = session.Sample(null, driving, draw, cancel);
            WriteLatent(start, generated);
        }
        return (frames, trailing);

        Tensor ReadLatent(int start, int count)
        {
            cancel.ThrowIfCancellationRequested();
            using Tensor rgb = read(start, count) ?? throw new EndOfStreamException($"No RGB group at frame {start}.");
            if (rgb.Shape != new TensorShape([1, 3, count, shape[3], shape[4]]))
                throw new ArgumentException($"Driving frames at {start} do not match the requested grid.", nameof(read));
            return encode.Push(rgb, cancel);
        }

        void WriteLatent(int start, Tensor latent)
        {
            stage?.Invoke(null);
            using Tensor rgb = decode.Push(latent, cancel);
            write(start, rgb);
            cancel.ThrowIfCancellationRequested();
        }
    }
}
