using HartsyInference.Core.Logging;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features;

/// <summary>Rewrites an image request's prompt with the family's prompt upsampler, when the request asks for one
/// (<see cref="RequestExtras.PromptUpsampler"/>). It runs before the image model is loaded, with the card to itself.</summary>
public static class PromptUpsamplingStage
{
    /// <summary>The value that names the family's own upsampler folder.</summary>
    public const string DefaultName = "default";

    /// <summary>Whether <paramref name="request"/> asks for an upsampler.</summary>
    public static bool IsRequested(ImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return !string.IsNullOrWhiteSpace(RequestExtras.String(request.Extra, RequestExtras.PromptUpsampler, null));
    }

    /// <summary>The folder <paramref name="name"/> resolves to for <paramref name="recipe"/>: its own under the models root for
    /// <see cref="DefaultName"/>, else a folder path.</summary>
    /// <exception cref="NotSupportedException">The family has no upsampler.</exception>
    /// <exception cref="DirectoryNotFoundException">The folder is missing; the message says where to get it.</exception>
    public static string ResolveFolder(IArchitectureRecipe recipe, string name)
    {
        ArgumentNullException.ThrowIfNull(recipe);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        if (recipe.PromptUpsamplerRepo is not { } repo)
            throw new NotSupportedException($"'{recipe.Name}' has no prompt upsampler.");
        bool own = string.Equals(name.Trim(), DefaultName, StringComparison.OrdinalIgnoreCase);
        string folder = own
            ? Path.Combine(RepoPaths.ModelsRoot(), "LLM", repo[(repo.LastIndexOf('/') + 1)..]) : Path.GetFullPath(name.Trim());
        if (Directory.Exists(folder))
            return folder;
        string pull = own && ModelCatalog.All.FirstOrDefault(entry => entry.HuggingFaceRepo == repo) is { } listed
            ? $"Run 'hartsy pull {listed.Id}', or download" : "Download";
        throw new DirectoryNotFoundException($"The prompt upsampler folder '{folder}' does not exist. {pull} the Hugging Face repository '{repo}' into it.");
    }

    /// <summary>Throws for a request whose upsampler cannot run: another family's, a missing folder, or a prompt it would damage.</summary>
    internal static void Validate(IArchitectureRecipe recipe, ImageRequest request)
    {
        if (!IsRequested(request))
            return;
        if (SegmentRefinement.HasSegmentParts(request.Prompt))
            throw new ArgumentException("A prompt with <segment:> or <clear:> parts cannot be upsampled: the rewrite would drop them.", nameof(request));
        ResolveFolder(recipe, RequestExtras.String(request.Extra, RequestExtras.PromptUpsampler, null)!);
    }

    /// <summary><paramref name="request"/> with its prompt rewritten, or unchanged when it asks for no upsampler. The caller has run
    /// <see cref="Validate"/>.</summary>
    internal static ImageRequest Apply(InferenceEngine engine, ModelSpec spec, ImageRequest request, CancellationToken cancel)
    {
        if (!IsRequested(request))
            return request;
        IArchitectureRecipe recipe = engine.RecipeFor(spec);
        string folder = ResolveFolder(recipe, RequestExtras.String(request.Extra, RequestExtras.PromptUpsampler, null)!);
        // A kept image model and the upsampler need not fit together; a pipeline uploads its weights again when it next runs. It goes before
        // the upsampler opens, because the automatic precision is the widest that fits what is free.
        engine.GenerateWithVramCleanup(() =>
        {
            engine.Backend.FreeAllDeviceMemory();
            return true;
        });
        // Reading and converting the files takes minutes the first time and touches no device, so it does not hold the device gate.
        using IPromptUpsampler upsampler = recipe.OpenPromptUpsampler(folder, engine.Backend,
            RequestExtras.String(request.Extra, RequestExtras.PromptUpsamplerPrecision, null));
        string caption = engine.GenerateWithVramCleanup(() =>
        {
            // Another request may have used the gate while the files were read.
            engine.Backend.FreeAllDeviceMemory();
            return upsampler.Upsample(engine.Backend, request.Prompt, recipe.ReferencesOf(request), cancel);
        });
        Logs.Debug($"[Features][PromptUpsampler] {caption}");
        return request with { Prompt = caption };
    }
}
