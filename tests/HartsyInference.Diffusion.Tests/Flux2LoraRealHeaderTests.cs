using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Header-level mapping check of a real FLUX.2 Klein LoRA against a real FLUX.2 DiT. It checks names and shapes only: no
/// merge, no forward, and not the converter itself. Every parsed layer must name a converted weight, with the delta's [out, in] equal to
/// that weight's shape. The converted shapes are derived from the DiT's safetensors headers by restating, for shapes alone, the
/// converter's two diffusers splits (<c>ff.linear_in</c> into gate and up halves, a single block's <c>attn.to_qkv_mlp_proj</c> into
/// q, k, v, gate and up), so that a 4B DiT is never read or copied. The splits' row order is held to the real converter by
/// <see cref="Flux2LoraMapperTests"/> on the tiny checkpoint. Skipped until HARTSY_FLUX2_LORA names the adapter and
/// HARTSY_FLUX2_DIT_INDEX the diffusers-layout DiT's <c>diffusion_pytorch_model.safetensors.index.json</c>.</summary>
[Trait("Category", "Integration")]
public sealed class Flux2LoraRealHeaderTests(ITestOutputHelper output)
{
    [RealWeightsFact("HARTSY_FLUX2_LORA", "HARTSY_FLUX2_DIT_INDEX")]
    public void EveryLayerOfTheRealAdapterLandsOnAConvertedWeightOfTheSameShape()
    {
        string loraPath = Environment.GetEnvironmentVariable("HARTSY_FLUX2_LORA")!;
        Dictionary<string, (long Out, long In)> converted = ConvertedShapes(Environment.GetEnvironmentVariable("HARTSY_FLUX2_DIT_INDEX")!);

        using LoraFile file = LoraFile.Load(loraPath);
        int applied = 0;
        List<string> missing = [], wrongShape = [];
        foreach (LoraLayer layer in file.Layers)
        {
            if (!converted.TryGetValue(layer.TargetKey, out (long Out, long In) shape))
                missing.Add(layer.TargetKey);
            else if (shape.Out != layer.Delta.OutFeatures || shape.In != layer.Delta.InFeatures)
                wrongShape.Add($"{layer.TargetKey} [{layer.Delta.OutFeatures}, {layer.Delta.InFeatures}] vs [{shape.Out}, {shape.In}]");
            else
                applied++;
        }

        output.WriteLine($"{Path.GetFileName(loraPath)}: format {file.Format}, {file.Layers.Count} layers, applied {applied}, "
            + $"skipped missing {missing.Count}, skipped shape {wrongShape.Count}");
        foreach (string key in missing.Take(10)) output.WriteLine($"  missing: {key}");
        foreach (string key in wrongShape.Take(10)) output.WriteLine($"  shape: {key}");
        Assert.Empty(missing);
        Assert.Empty(wrongShape);
        Assert.True(applied > 0);
    }

    /// <summary>The converted DiT's linear weight shapes, from the shard headers alone.</summary>
    private static Dictionary<string, (long Out, long In)> ConvertedShapes(string indexPath)
    {
        string directory = Path.GetDirectoryName(indexPath)!;
        HashSet<string> shards = [];
        using (System.Text.Json.JsonDocument index = System.Text.Json.JsonDocument.Parse(File.ReadAllText(indexPath)))
        {
            foreach (System.Text.Json.JsonProperty entry in index.RootElement.GetProperty("weight_map").EnumerateObject())
                shards.Add(entry.Value.GetString()!);
        }
        Dictionary<string, (long Out, long In)> shapes = [];
        foreach (string shard in shards)
        {
            using SafeTensorsLoader loader = new();
            loader.Load(Path.Combine(directory, shard));
            foreach ((string key, SafeTensorDescriptor descriptor) in loader.Descriptors)
            {
                TensorShape shape = descriptor.Shape;
                if (shape.Rank != 2 || !key.EndsWith(".weight", StringComparison.Ordinal))
                    continue;
                string module = key[..^".weight".Length];
                if (module.EndsWith(".attn.to_qkv_mlp_proj", StringComparison.Ordinal))
                {
                    string prefix = module[..^".to_qkv_mlp_proj".Length];
                    long hidden = shape[1], mlp = (shape[0] - 3 * hidden) / 2;
                    foreach (string leaf in new[] { "to_q", "to_k", "to_v" })
                        shapes[$"{prefix}.{leaf}.weight"] = (hidden, hidden);
                    shapes[$"{prefix}.linear_in_gate.weight"] = (mlp, hidden);
                    shapes[$"{prefix}.linear_in_up.weight"] = (mlp, hidden);
                }
                else if (module.EndsWith(".linear_in", StringComparison.Ordinal))
                {
                    shapes[$"{module}_gate.weight"] = (shape[0] / 2, shape[1]);
                    shapes[$"{module}_up.weight"] = (shape[0] / 2, shape[1]);
                }
                else
                {
                    shapes[key] = (shape[0], shape[1]);
                }
            }
        }
        return shapes;
    }
}
