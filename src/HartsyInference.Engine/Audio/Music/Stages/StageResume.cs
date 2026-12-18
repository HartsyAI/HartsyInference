namespace HartsyInference.Engine.Audio;

/// <summary>A bundle read, checked and matched to a request: the stage the run starts at and what the request changed against it.</summary>
/// <param name="Bundle">The bundle.</param>
/// <param name="Stage">The stage the run starts at; every stage before it is kept from the bundle.</param>
/// <param name="Changed">Request fields that differ from the bundle and are read from that stage on.</param>
/// <param name="Ignored">Request fields that differ from the bundle and are not read from that stage on.</param>
/// <param name="Warnings">What the caller should read besides that: adapters that differ.</param>
internal sealed record StageResume(StageBundle Bundle, string Stage, IReadOnlyList<string> Changed, IReadOnlyList<string> Ignored, IReadOnlyList<string> Warnings);
