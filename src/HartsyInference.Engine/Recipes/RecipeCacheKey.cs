using System.Globalization;
using System.Text;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes;

/// <summary>Builds the part of a constructed-pipeline cache key that depends on the request rather than the checkpoint:
/// LoRA stacks and swappable-component overrides are merged into the loaded weights, so two requests that differ in
/// either must not share a cached pipeline.</summary>
public static class RecipeCacheKey
{
    /// <summary>A stable, order-sensitive description of the construction-affecting parts of <paramref name="request"/>;
    /// the empty string for a null request or one that changes nothing about construction.</summary>
    public static string Describe(ImageRequest? request)
    {
        if (request is null)
        {
            return "";
        }
        string key = Describe(request.Loras, request.Components);
        return key.Contains("lora:", StringComparison.Ordinal)
            ? key + PartialPolicyKey()
            : key;
    }

    /// <summary>The video counterpart — video recipes bake LoRAs into the loaded weights exactly as image ones do, so
    /// their cached pipelines must be keyed by the stack too. The Wan 2.2 expert pair is construction-affecting the
    /// same way: without the swap suffix a swap request would silently reuse a cached single-expert pipeline. Control
    /// branches key by their canonical model set because per-stream strengths and windows do not change construction.</summary>
    public static string Describe(VideoRequest? request)
    {
        if (request is null)
        {
            return "";
        }
        string key = Describe(request.Loras, request.Components);
        if (key.Contains("lora:", StringComparison.Ordinal))
        {
            key += PartialPolicyKey();
        }
        if (!string.IsNullOrWhiteSpace(request.VideoModel))
        {
            key += $"video-model:{request.VideoModel};";
        }
        if (!string.IsNullOrWhiteSpace(request.VideoSwapModel))
        {
            key += $"swap:{request.VideoSwapModel}@{(request.VideoSwapPercent?.ToString("R", CultureInfo.InvariantCulture) ?? "auto")};";
        }
        if (request.Controls is { Count: > 0 })
        {
            HashSet<string> models = new(StringComparer.Ordinal);
            foreach (VideoControl control in request.Controls)
            {
                if (!string.IsNullOrWhiteSpace(control.Model))
                {
                    models.Add(VideoArtifactPath.Identity(control.Model));
                }
            }
            foreach (string model in models.Order(StringComparer.Ordinal))
            {
                key += $"control:{model};";
            }
        }
        return key;
    }

    /// <summary>The LoRA part of a key alone, for a family whose request carries no component overrides: empty when the stack names nothing that
    /// changes the weights, otherwise the entries and the partial-application policy, as the image key spells them.</summary>
    public static string DescribeLoras(LoraStack? loras)
    {
        string key = Describe(loras, null);
        return key.Length == 0 ? "" : key + PartialPolicyKey();
    }

    private static string Describe(LoraStack? loras, ComponentOverrides? components)
    {
        StringBuilder builder = new StringBuilder();
        if (loras is { Entries.Count: > 0 })
        {
            foreach (LoraEntry entry in loras.Entries)
            {
                // A no-op entry changes nothing, so it must not split the cache: it keys like a request with no LoRA at all.
                if (LoraResolver.IsNoOp(entry))
                {
                    continue;
                }
                builder.Append("lora:").Append(entry.Model).Append('@')
                    .Append(entry.Weight.ToString("R", CultureInfo.InvariantCulture)).Append('/')
                    .Append((entry.TextEncoderWeight ?? entry.Weight).ToString("R", CultureInfo.InvariantCulture)).Append('/')
                    .Append(entry.SectionConfinement ?? "-").Append(';');
            }
        }
        if (components is not null)
        {
            builder.Append("cmp:")
                .Append(components.Vae).Append('|').Append(components.VideoVae).Append('|')
                .Append(components.AudioVae).Append('|').Append(components.T5Xxl).Append('|')
                .Append(components.ClipL).Append('|').Append(components.ClipG).Append('|')
                .Append(components.ClipVision).Append('|').Append(components.Qwen).Append('|')
                .Append(components.Llama).Append('|').Append(components.Gemma).Append('|')
                .Append(components.Ling).Append('|')
                .Append(components.TextEncoderVision).Append(';');
        }
        return builder.ToString();
    }

    private static string PartialPolicyKey() =>
        $"lora-partial:{EngineKnobs.LoraPartialApplication.Value ?? "allow"};";
}
