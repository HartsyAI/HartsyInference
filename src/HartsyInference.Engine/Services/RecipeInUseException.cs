namespace HartsyInference.Engine.Services;

/// <summary>The requested device change would dispose an image or video pipeline still in use.</summary>
public sealed class RecipeInUseException() : InvalidOperationException(
    "An image or video model is still in use. Finish the request or close its session, then retry the device change.");
