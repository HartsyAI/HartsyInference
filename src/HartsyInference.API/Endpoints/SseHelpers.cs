using System.Text.Json;
using System.Threading.Channels;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine;
using Microsoft.AspNetCore.Http.Json;
using Microsoft.Extensions.Options;

namespace HartsyInference.API.Endpoints;

/// <summary>Shared SSE plumbing for every streaming generation route.</summary>
internal static class SseHelpers
{
    /// <summary>Runs <paramref name="produce"/> under <paramref name="queue"/>'s concurrency gate, draining whatever it writes to its <see cref="ChannelWriter{T}"/> straight to the response as <c>text/event-stream</c>. <paramref name="produce"/> receives the app's configured <see cref="JsonSerializerOptions"/> (camelCase, string enums) so <see cref="Event"/> calls match every non-streaming response's wire shape. Checked synchronously for an immediate <see cref="QueueFullException"/> before committing to the SSE response — enqueuing fire-and-forget without this check leaves a full-queue client hanging on events that never arrive instead of getting a proper 429.</summary>
    public static async Task RunAsync(
        HttpContext ctx, InferenceQueue queue, Func<ChannelWriter<string>, JsonSerializerOptions, Task> produce, CancellationToken ct, bool gated = true)
    {
        JsonSerializerOptions jsonOptions = ResolveJsonOptions(ctx);
        Channel<string> events = Channel.CreateUnbounded<string>();
        // Set before the channel completes, so a reader that sees it empty and closed also sees the refusal.
        Exception? refusal = null;
        string? refusalMessage = null;

        async Task<bool> Produce()
        {
            try
            {
                await produce(events.Writer, jsonOptions);
            }
            catch (PreStreamRefusalException ex)
            {
                refusalMessage = ex.PublicMessage;
                refusal = ex.Cause;
            }
            catch (Exception ex)
            {
                events.Writer.TryWrite(ErrorEvent(ex.Message, jsonOptions));
            }
            finally
            {
                events.Writer.Complete();
            }
            return true;
        }

        // A gated run waits its turn in the queue. An ungated one starts at once: its device work is gated per round by the engine instead.
        Task queued = gated ? queue.EnqueueAsync(Produce, ct) : Produce();

        // An async method that throws before its first await completes the returned task SYNCHRONOUSLY as
        // Faulted — EnqueueAsync does exactly that for QueueFullException (thrown before the first `await
        // _slots.WaitAsync`), so this check reliably catches "queue was already full" without ever touching the
        // response stream.
        if (queued.IsFaulted)
        {
            try
            {
                await queued;
            }
            catch (QueueFullException ex)
            {
                ctx.Response.Headers["Retry-After"] = "1";
                await HartsyInferenceServiceExtensions.WriteErrorAsync(ctx, StatusCodes.Status429TooManyRequests, ex.Message, "rate_limit_error");
                return;
            }
        }

        // Headers go out with the first frame, so a producer that refused before writing one is still free to answer with a status.
        if (!await events.Reader.WaitToReadAsync(ct))
        {
            if (refusal is not null)
                await GenerationErrors.Map(refusal, refusalMessage ?? refusal.Message).ExecuteAsync(ctx);
            return;
        }
        ctx.Response.Headers.ContentType = "text/event-stream";
        await foreach (string evt in events.Reader.ReadAllAsync(ct))
        {
            await ctx.Response.WriteAsync(evt, ct);
            await ctx.Response.Body.FlushAsync(ct);
        }
    }

    /// <summary>Runs a text stream. Under the queue's gate only when continuous batching is off: with it on, the scheduler admits the request and gates its own GPU rounds, and
    /// holding the gate for the whole stream would starve those rounds.</summary>
    public static Task RunTextAsync(HttpContext ctx, InferenceQueue queue, Func<ChannelWriter<string>, JsonSerializerOptions, Task> produce, CancellationToken ct) =>
        RunAsync(ctx, queue, produce, ct, gated: !EngineKnobs.ContinuousBatching.Value);

    /// <summary>Formats one SSE frame: <c>event: &lt;name&gt;\ndata: &lt;json&gt;\n\n</c>, serialized with the app's configured JSON options so streamed payloads match non-streaming response shapes.</summary>
    public static string Event(string name, object data, JsonSerializerOptions options) =>
        $"event: {name}\ndata: {JsonSerializer.Serialize(data, options)}\n\n";

    /// <summary>The app's configured JSON options (camelCase, string enums) — shared with callers that stream SSE frames outside <see cref="RunAsync"/>'s queue-gated shape (e.g. an already-open world session).</summary>
    public static JsonSerializerOptions ResolveJsonOptions(HttpContext ctx) =>
        ctx.RequestServices.GetRequiredService<IOptions<JsonOptions>>().Value.SerializerOptions;

    /// <summary>Creates an inline progress sink. Unlike <see cref="Progress{T}"/>, this invokes the callback before
    /// <see cref="IProgress{T}.Report"/> returns, so a producer cannot enqueue its terminal SSE event and complete
    /// the channel while earlier progress callbacks are still waiting on the thread pool.</summary>
    internal static IProgress<T> InlineProgress<T>(Action<T> report) => new InlineProgressSink<T>(report);

    /// <summary>The OpenAI-style error frame (<c>data: {"error":{...}}</c>, no event name) a chat stream ends with when generation fails
    /// after its first frame.</summary>
    internal static string DataErrorFrame(Exception ex, JsonSerializerOptions options) =>
        $"data: {JsonSerializer.Serialize(OpenAiError.Make(ex.Message, GenerationErrors.Classify(ex).Type), options)}\n\n";

    internal static string ErrorEvent(string message, JsonSerializerOptions options) =>
        Event("error", new NativeSseErrorEvent { Message = message }, options);

    private sealed class InlineProgressSink<T>(Action<T> report) : IProgress<T>
    {
        private readonly Action<T> _report = report ?? throw new ArgumentNullException(nameof(report));

        public void Report(T value) => _report(value);
    }
}
