using System.Globalization;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;

namespace HartsyInference.API.Endpoints;

/// <summary>Maps the exceptions <see cref="HartsyInference.Engine.Services.IInferenceEngine"/>'s typed services can throw to HTTP status codes, shared by every generation route's non-streaming path.</summary>
internal static class GenerationErrors
{
    public static IResult Map(Exception ex) => Map(ex, ex.Message);

    /// <summary>Maps <paramref name="ex"/> to its status, with <paramref name="message"/> as the body's text.</summary>
    public static IResult Map(Exception ex, string message)
    {
        (int status, string type) = Classify(ex);
        IResult problem = HartsyInferenceServiceExtensions.Problem(status, message, type);
        return ex is QueueFullException or SchedulerQueueFullException ? WithRetryAfter(problem) : problem;
    }

    /// <summary>The HTTP status and OpenAI error type for <paramref name="ex"/>; a streamed reply that fails after its headers went out
    /// reports the same type in an error event.</summary>
    internal static (int Status, string Type) Classify(Exception ex) => ex switch
    {
        QueueFullException => (StatusCodes.Status429TooManyRequests, "rate_limit_error"),
        RecipeInUseException => (StatusCodes.Status409Conflict, "conflict_error"),
        // The scheduler's waiting queue is full (continuous batching): the same answer the server's own queue gives.
        SchedulerQueueFullException => (StatusCodes.Status429TooManyRequests, "rate_limit_error"),
        // The scheduler stopped (the model was unloaded or reloaded) while this request was queued or running: retryable, not a server fault.
        SchedulerStoppedException => (StatusCodes.Status503ServiceUnavailable, "server_error"),
        // A request queued behind a model unload: retryable, the model was dropped under it.
        ModelUnloadedException => (StatusCodes.Status503ServiceUnavailable, "server_error"),
        // The card is full right now (another process, or a model the engine could not free): a passing state, retryable, not a fault in the request.
        OutOfVramException => (StatusCodes.Status503ServiceUnavailable, "server_error"),
        // Only a competing promise of RAM or commit prevented admission on the latest reading.
        OutOfHostMemoryException { BlockedByReservation: true } => (StatusCodes.Status503ServiceUnavailable, "server_error"),
        // No checkpoint resolved for the requested model — a client input problem, not a server fault. The image
        // path throws FileNotFoundException for this; the text path throws HartsyInferenceException for the same
        // condition (see TextService.LoadInto) — both are "you asked for a model with no resolvable checkpoint".
        // The model answered, but its reply is not usable (no well-formed SVG): the server side of the exchange, not the caller's request.
        UnusableReplyException => (StatusCodes.Status502BadGateway, "server_error"),
        FileNotFoundException => (StatusCodes.Status400BadRequest, "invalid_request_error"),
        HartsyInferenceException => (StatusCodes.Status400BadRequest, "invalid_request_error"),
        // Checkpoint resolved but no recipe is lifted into the Engine for that family yet.
        NotSupportedException => (StatusCodes.Status501NotImplemented, "invalid_request_error"),
        // A malformed request.settings block: unknown id, unparsable value, or a setting that binds at model load
        // and so cannot be changed per request. All three are the caller's to fix.
        ArgumentException => (StatusCodes.Status400BadRequest, "invalid_request_error"),
        _ => (StatusCodes.Status500InternalServerError, "server_error"),
    };

    /// <summary>How long a client should wait before retrying a full queue, in seconds.</summary>
    private const int RetryAfterSeconds = 1;

    /// <summary>Adds a <c>Retry-After</c> header to an error result, so a client knows roughly when a full queue may have room.</summary>
    private static IResult WithRetryAfter(IResult inner) => new RetryAfterResult(inner);

    private sealed class RetryAfterResult(IResult inner) : IResult
    {
        public Task ExecuteAsync(HttpContext httpContext)
        {
            httpContext.Response.Headers["Retry-After"] = RetryAfterSeconds.ToString(CultureInfo.InvariantCulture);
            return inner.ExecuteAsync(httpContext);
        }
    }
}
