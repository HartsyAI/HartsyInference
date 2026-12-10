using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>A whole tiny Duo release for the conversation service: the synthetic DiT at the tiny Intent's text width, the tiny Intent and adapter in
/// <c>intent/</c> and <c>intent_adapter/</c>, and a Duo recipe registered under a test family that builds the fixture's fake decoders with a seeded
/// portrait encoder, so the engine's planning, pipeline cache and the service's real Intent load all run.</summary>
internal sealed class DuoConversationRelease : IDisposable
{
    public const string Family = "duo-conversation-test";

    /// <summary>The tiny Intent's hidden size, which the DiT's text width must equal.</summary>
    public const int IntentHidden = 64;

    public DuoConversationRelease()
    {
        Fixture = new DuoReleaseFixture(textDim: IntentHidden);
        (_, _, int hidden, _) = DuoIntentReleaseFixture.Write(Fixture.Release);
        if (hidden != IntentHidden)
        {
            throw new InvalidOperationException($"The tiny Intent's hidden size is {hidden}, not {IntentHidden}.");
        }
        if (VideoRecipeRegistry.Resolve(Family) is null)
        {
            VideoRecipeRegistry.Register(new Recipe());
        }
    }

    public DuoReleaseFixture Fixture { get; }

    public string Release => Fixture.Release;

    /// <summary>A portrait as the encoder fixture takes it.</summary>
    public static ImageData Portrait() => new() { Rgb = DuoReleaseFixture.Portrait(48, 80, 5), Width = 48, Height = 80 };

    public void Dispose() => Fixture.Dispose();

    private sealed class Recipe : IVideoRecipe
    {
        private readonly DuoRecipe _duo = new();

        public string Name => Family;

        public PromptProfile? Prompt => _duo.Prompt;

        public VideoDefaults Defaults => _duo.Defaults;

        public VideoConstraints Constraints => _duo.Constraints;

        public VideoFeatures Supports => _duo.Supports;

        public bool RefusesUnhonouredPlacements => _duo.RefusesUnhonouredPlacements;

        public string? RequestRefusal(VideoRequest request, VideoEffectiveSettings settings) => _duo.RequestRefusal(request, settings);

        public bool Matches(string familyId) => string.Equals(familyId, Family, StringComparison.OrdinalIgnoreCase);

        public SamplingCapabilities.SamplingSupport SamplingSupportFor(string familyId, ResolvedModelVariant? variant) =>
            _duo.SamplingSupportFor(familyId, variant);

        public IVideoRecipePipeline Construct(RecipeContext context) =>
            _duo.Build(context, (_, _) => DuoReleaseFixture.Codecs(DuoReleaseFixture.ReferenceEncoder()));
    }
}
