using HartsyInference.Core.Backends.Cpu.Kernels;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Preprocessing;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Two disjoint CPU stages common to Idol, Turbo and both Budget3D denoisers. Mapped bytes are
/// whole files. The VAE workspace is a lower bound that includes the surviving DINO feature tensor.</summary>
internal readonly record struct IdolConditioningProfile(long DinoOwnedBytes, long DinoMappedBytes, long FeatureBytes,
    long VaeMappedBytes, long VaeWorkspaceBytes, long DinoWorkspaceBytes = 0)
{
    internal static IdolConditioningProfile? Read(string directory)
    {
        string dino = Path.Combine(directory, IdolImageTo3DPipeline.DinoFile);
        string vae = Path.Combine(directory, IdolImageTo3DPipeline.VaeFile);
        if (!File.Exists(dino) || !File.Exists(vae)) return null;
        return FromHeaders(Header(dino), Header(vae));

        static SafeTensorHeader Header(string path)
        {
            try { return SafeTensorHeaderReader.Read(path); }
            catch (HartsyInferenceException ex)
            {
                throw new InvalidDataException($"Invalid Idol conditioning header in '{Path.GetFileName(path)}'.", ex);
            }
        }
    }

    internal static IdolConditioningProfile? FromHeaders(SafeTensorHeader dino, SafeTensorHeader vae)
    {
        // The encoder also reports unknown tensor shapes as InvalidDataException. Keep corrupt extents
        // distinct from a valid file whose layout this profile cannot price.
        foreach (SafeTensorDescriptor source in dino.Tensors.Values.Concat(vae.Tensors.Values))
            if (source.ByteLength != Tensor.ComputeByteSize(source.Shape, source.DType))
                throw new InvalidDataException($"Idol conditioning tensor '{source.Name}' has an invalid byte length.");

        Dinov2Preset preset = Dinov2Preset.V3HugePlus16 with { ImageSize = IdolImageProcessor.Size };
        if (!HasShape(dino, "embeddings.cls_token", new(1, 1, preset.HiddenSize))
            || !HasShape(dino, "embeddings.patch_embeddings.weight", new(preset.HiddenSize, 3, preset.PatchSize, preset.PatchSize)))
            return null;
        long owned;
        try
        {
            owned = Dinov3MemoryProfile.ReadWeights(dino.Tensors, preset, "idol", "ViT-H+/16").Owned;
        }
        catch (Exception ex) when (ex is NotSupportedException or UnsupportedModelException or KeyNotFoundException or InvalidDataException)
        {
            return null;
        }

        int channels = VaeConfig.Flux2.BlockOutChannels[0];
        if (!HasF32EncoderEntry(vae, channels)) return null;

        long feature = (long)preset.SequenceLength * preset.HiddenSize * sizeof(float);
        long pixels = (long)preset.ImageSize * preset.ImageSize;
        long rgb = 3 * pixels * sizeof(float);
        // Dinov3Layer.Mlp holds x, r1 and n2 alongside up, gate and product.
        // The RGB input and RoPE pair survive the whole transformer.
        long intermediate = (long)preset.SequenceLength * preset.IntermediateSize * sizeof(float);
        long rope = 2 * feature / preset.NumHeads;
        long forward = rgb + rope + 3 * feature + 3 * intermediate;
        // Condition closes DINO before loading the VAE. Only its output features survive.
        // ResNet conv1 holds input, SiLU output and result alongside one im2col window.
        long scratch = Conv2DKernels.ScratchBytes(9L * channels, pixels);
        long work = feature + rgb + 3 * channels * pixels * sizeof(float) + scratch;
        return new(owned, dino.FileLength, feature, vae.FileLength, work, forward);
    }

    private static bool HasF32EncoderEntry(SafeTensorHeader vae, int channels)
    {
        foreach ((string key, SafeTensorDescriptor tensor) in vae.Tensors)
        {
            if (key == "bn.num_batches_tracked" && tensor.DType == DType.I64 && tensor.Shape.Rank == 0) continue;
            if (tensor.DType != DType.F32) return false;
        }

        // Match Flux2VaeComponents.ToDiffusersLayout's layout switch without reshaping mapped tensors.
        string block = vae.Tensors.ContainsKey("decoder.mid.attn_1.q.weight")
            ? "encoder.down.0.block.0." : "encoder.down_blocks.0.resnets.0.";
        return HasShape(vae, "bn.running_mean", new(128)) && HasShape(vae, "bn.running_var", new(128))
            && HasShape(vae, "encoder.conv_in.weight", new(channels, 3, 3, 3))
            && HasShape(vae, "encoder.conv_in.bias", new(channels))
            && HasShape(vae, block + "norm1.weight", new(channels)) && HasShape(vae, block + "norm1.bias", new(channels))
            && HasShape(vae, block + "conv1.weight", new(channels, channels, 3, 3))
            && HasShape(vae, block + "conv1.bias", new(channels));
    }

    private static bool HasShape(SafeTensorHeader file, string key, TensorShape shape) =>
        file.Tensors.TryGetValue(key, out SafeTensorDescriptor? tensor) && tensor.Shape == shape;
}
