using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>Copies the last frame of each sequence into a new host F32 tensor.</summary>
internal static unsafe class LastFrame
{
    /// <summary>Copies <c>[batch, frames, width]</c> to an owned <c>[batch, 1, width]</c> tensor.</summary>
    public static Tensor Copy(Tensor hidden, int width)
    {
        int batch = (int)hidden.Shape[0];
        int frames = (int)hidden.Shape[1];
        Tensor result = new(new TensorShape(batch, 1, width), DType.F32);
        float* source = (float*)hidden.DataPointer;
        float* destination = (float*)result.DataPointer;
        for (int b = 0; b < batch; b++)
        {
            long sourceOffset = ((long)b * frames + (frames - 1)) * width;
            long destinationOffset = (long)b * width;
            Buffer.MemoryCopy(source + sourceOffset, destination + destinationOffset, width * 4, width * 4);
        }
        return result;
    }
}
