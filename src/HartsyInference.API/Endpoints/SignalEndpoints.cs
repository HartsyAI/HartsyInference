using System.Runtime.InteropServices;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.API.Endpoints;

/// <summary>Native brain-signal route: an EEG recording in, Universal Brain tokens out. One-shot, so no <c>/stream</c> variant.</summary>
public static class SignalEndpoints
{
    /// <summary>Maps <c>/v1/native/signal/embed</c>.</summary>
    public static void MapSignalEndpoints(this WebApplication app)
    {
        app.MapPost("/v1/native/signal/embed", async (NativeSignalRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Signal);
            try
            {
                SignalEmbedResult result = await queue.EnqueueAsync(() => engine.Signals.EmbedAsync(spec, Limited(req.Request), null, ct), ct);
                return Results.Ok(ToResponse(result));
            }
            catch (ArgumentException ex)
            {
                return Results.BadRequest(new { error = ex.Message });
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });
    }

    /// <summary>The most values (float32) one response carries: base64 of that many floats is 128 million characters, under the 167 million a JSON string may
    /// hold. Checked before the run.</summary>
    internal const long MaxResponseValues = 24_000_000;

    private static SignalEmbedRequest Limited(SignalEmbedRequest request) =>
        request with { MaxOutputValues = Math.Min(request.MaxOutputValues ?? MaxResponseValues, MaxResponseValues) };

    /// <summary>The wire form of <paramref name="result"/>; tokens are little-endian float32 as written by this process's own memory layout.</summary>
    internal static NativeSignalResponse ToResponse(SignalEmbedResult result) => new()
    {
        Device = result.Device,
        Notice = result.Notice,
        SampleRateHz = result.SampleRateHz,
        WindowStartSeconds = result.WindowStartSeconds,
        TokensShape = [result.Windows, result.Channels, result.Patches, result.Width],
        Tokens = Convert.ToBase64String(MemoryMarshal.AsBytes<float>(result.Tokens)),
        RegistersShape = [result.Windows, result.Registers, result.Width],
        Registers = Convert.ToBase64String(MemoryMarshal.AsBytes<float>(result.RegisterTokens)),
    };
}
