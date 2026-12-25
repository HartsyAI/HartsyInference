using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Features;

/// <summary>Loads the shared Qwen base once and keeps at most one VAE and one map adapter live.</summary>
internal static class TatamiMaterial
{
    internal static TatamiMap[] Validate(MaterialRequest request)
    {
        ArgumentNullException.ThrowIfNull(request.Texture);
        ImageData image = request.Texture;
        if (image.Width <= 0 || image.Height <= 0 || image.Width % 16 != 0 || image.Height % 16 != 0
            || image.Rgb is null || (long)image.Width * image.Height != image.Rgb.Length / 3 || image.Rgb.Length % 3 != 0)
            throw new ArgumentException("A material requires an RGB24 texture with both dimensions divisible by 16.");
        if (request.Maps is not { Count: > 0 and <= 5 })
            throw new ArgumentException("Select between one and five material maps.");
        TatamiMap[] maps = request.Maps.Select(TatamiMap.Resolve).ToArray();
        if (maps.Distinct().Count() != maps.Length) throw new ArgumentException("Duplicate material map.");
        return maps;
    }

    internal static IReadOnlyList<MaterialMap> Generate(IBackend backend, ImageData image, TatamiMap[] maps, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        string checkpoint = ModelFileLocator.Require(Path.GetFileName(TatamiMap.BaseModel), "Tatami base", "Stable-Diffusion", "diffusion_models");
        var passes = maps.Select(map => new
        {
            Map = map,
            Adapter = ModelFileLocator.Require(Path.GetFileName(map.Adapter), "Tatami adapter", "Lora", "loras"),
            Vae = ModelFileLocator.Require(Path.GetFileName(map.Autoencoder), "Marigold VAE", "VAE", "vae"),
            Embedding = ModelFileLocator.Require(Path.GetFileName(map.Embedding), "Marigold conditioning", "Embedding", "Embeddings", "embeddings")
        }).ToArray();
        using IDisposable gate = DeviceGate.Acquire(backend, cancel);
        using CheckpointSource source = CheckpointSource.Open(checkpoint, CheckpointOpenOptions.ForResidentNvfp4([backend]));
        Dictionary<string, Tensor> weights = QwenImageCheckpointConverter.Convert(source.Weights).Transformer;
        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackends(weights, [backend]);
        using QwenMaterialPipeline pipeline = new(backend);
        using Tensor pixels = FeatureImaging.RgbToTensorMinusOneOne(image.Rgb, image.Width, image.Height);
        Dictionary<string, MaterialMap> results = [];
        foreach (var group in passes.GroupBy(pass => (pass.Vae, pass.Embedding)))
        {
            cancel.ThrowIfCancellationRequested();
            using SafeTensorsLoader embeddings = new();
            embeddings.Load(group.Key.Embedding);
            using Tensor raw = embeddings.GetTensor("conditioning");
            if (raw.Shape.Rank != 3 || raw.Shape[0] != 1 || raw.Shape[1] < 1 || raw.Shape[2] != 3584)
                throw new InvalidDataException("Expected a Marigold conditioning tensor of shape [1, tokens, 3584].");
            using Tensor hidden = raw.CastTo(DType.F32);
            using SafeTensorsLoader vae = new();
            vae.Load(group.Key.Vae);
            Dictionary<string, Tensor> vaeWeights = VaePrecisionHelper.CastWeights(vae.GetAllTensors(), [DType.F16, DType.BF16], DType.F32);
            try
            {
                using QwenImageVaeEncoder encoder = new(VaeConfig.QwenImage);
                using QwenImageVaeDecoder decoder = new(VaeConfig.QwenImage);
                encoder.LoadWeights(vaeWeights);
                decoder.LoadWeights(vaeWeights);
                using Tensor packed = pipeline.Encode(encoder, pixels);
                foreach (var pass in group)
                {
                    cancel.ThrowIfCancellationRequested();
                    // The stack writes replacements into this private dictionary. The next pass always starts on the clean base.
                    Dictionary<string, Tensor> adapted = new(weights);
                    using ModelAssets.Lora.LoraStack stack = new() { Int8Policy = LoraInt8Policy.RuntimeAdjunct, PartialPolicy = LoraPartialPolicy.Refuse };
                    stack.AddFromPath(pass.Adapter);
                    stack.ApplyTo(adapted, LoraTarget.Transformer, backend);
                    if (stack.Report.Applied != 723)
                        throw new InvalidDataException($"Expected 723 Tatami adapter units, applied {stack.Report.Applied}.");
                    using QwenImageTransformer transformer = new(QwenImageConfig.V1);
                    transformer.LoadWeights(adapted);
                    using Tensor decoded = pipeline.Predict(transformer, decoder, packed, hidden, image.Width, image.Height, cancel);
                    results.Add(pass.Map.Name, Export(pass.Map, decoded, image.Width, image.Height, cancel));
                }
            }
            finally
            {
                foreach (Tensor tensor in vaeWeights.Values) tensor.Dispose();
            }
        }
        return maps.Select(map => results[map.Name]).ToArray();
    }

    private static MaterialMap Export(TatamiMap map, Tensor decoded, int width, int height, CancellationToken cancel)
    {
        ReadOnlySpan<float> planes = decoded.AsSpan<float>();
        int pixels = checked(width * height);
        if (planes.Length != pixels * 3) throw new InvalidDataException("Unexpected Marigold decoder output size.");
        float[] rgb = new float[planes.Length];
        for (int i = 0; i < pixels; i++)
        {
            for (int c = 0; c < 3; c++) rgb[3 * i + c] = Math.Clamp(planes[c * pixels + i] * 0.5f + 0.5f, 0, 1);
        }
        return new MaterialMap(map.Name, map.EncodePng(rgb, width, height, cancel), map.Channels, map.Bits,
            map.Name == "basecolor" ? "sRGB" : "linear", map.Name == "normal" ? "Marigold XYZ" : null);
    }
}
