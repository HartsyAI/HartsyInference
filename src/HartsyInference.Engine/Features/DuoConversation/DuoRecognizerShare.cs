using HartsyInference.Core.Backends;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>What the speech recogniser placed on one device at open, in bytes: <paramref name="Kind"/> tells two cards of one model apart, and
/// <paramref name="Device"/> is the name a plan reports.</summary>
public readonly record struct DuoRecognizerShare(DeviceKind Kind, string Device, long Bytes);
