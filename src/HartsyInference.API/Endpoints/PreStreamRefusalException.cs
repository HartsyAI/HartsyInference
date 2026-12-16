namespace HartsyInference.API.Endpoints;

/// <summary>Thrown by a stream producer that failed before it wrote its first frame. <see cref="SseHelpers.RunAsync"/> answers it with
/// the status and error body the
/// non-streamed route gives for the same <see cref="Exception.InnerException"/>, instead of a <c>200</c> stream that only carries the
/// failure.</summary>
internal sealed class PreStreamRefusalException(Exception cause, string? publicMessage = null) : Exception(cause.Message, cause)
{
    /// <summary>The message the client gets in place of the cause's own, for a cause whose text can name host paths; null keeps the cause's.</summary>
    public string? PublicMessage { get; } = publicMessage;

    /// <summary>The failure the client is answered with.</summary>
    public Exception Cause { get; } = cause;
}
