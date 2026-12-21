using HartsyInference.Core.Exceptions;

namespace HartsyInference.Engine.Audio;

/// <summary>A stage bundle that cannot be used: damaged, made by another family or another format, or refused for what it holds. The message says what is wrong; the caller sent it, so it is a client error.</summary>
public sealed class StageBundleException(string message) : HartsyInferenceException(message);
