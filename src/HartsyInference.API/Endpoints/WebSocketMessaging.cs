using System.Net.WebSockets;
using System.Text.Json;

namespace HartsyInference.API.Endpoints;

/// <summary>What the live WebSocket routes share: bounded message reads, JSON events, the HTTP error shapes sent as an event after the upgrade,
/// and closes that tolerate a client that is already gone.</summary>
internal static class WebSocketMessaging
{
    /// <summary>Reads one whole message of at most <paramref name="maxBytes"/>; null when the client closed instead.</summary>
    /// <exception cref="ArgumentException">The message is larger than <paramref name="maxBytes"/>.</exception>
    public static async Task<(WebSocketMessageType Type, byte[] Data)?> ReadMessageAsync(WebSocket socket, long maxBytes, string what,
        CancellationToken ct)
    {
        using MemoryStream message = new();
        byte[] buffer = new byte[16 * 1024];
        WebSocketReceiveResult result;
        do
        {
            result = await socket.ReceiveAsync(buffer, ct);
            if (result.MessageType == WebSocketMessageType.Close)
            {
                return null;
            }
            message.Write(buffer, 0, result.Count);
            if (message.Length > maxBytes)
            {
                throw new ArgumentException($"{what} is too large ({maxBytes >> 20} MB at most).");
            }
        }
        while (!result.EndOfMessage);
        return (result.MessageType, message.ToArray());
    }

    /// <summary>The <c>type</c> of a JSON text message, or null when it is not JSON with a string <c>type</c>.</summary>
    public static string? MessageType(ReadOnlySpan<byte> text, out JsonDocument? document)
    {
        document = null;
        try
        {
            document = JsonDocument.Parse(text.ToArray());
            if (document.RootElement.ValueKind == JsonValueKind.Object && document.RootElement.TryGetProperty("type", out JsonElement type)
                && type.ValueKind == JsonValueKind.String)
            {
                return type.GetString();
            }
        }
        catch (JsonException)
        {
        }
        document?.Dispose();
        document = null;
        return null;
    }

    public static async Task SendJsonAsync(WebSocket socket, JsonSerializerOptions json, object message, CancellationToken ct)
    {
        if (socket.State != WebSocketState.Open)
        {
            return;
        }
        try
        {
            byte[] payload = JsonSerializer.SerializeToUtf8Bytes(message, json);
            await socket.SendAsync(payload, WebSocketMessageType.Text, true, ct);
        }
        catch (Exception ex) when (ex is WebSocketException or OperationCanceledException or ObjectDisposedException)
        {
            // The client is gone; there is nobody to tell.
        }
    }

    /// <summary>Sends an HTTP answer (a refusal or an error mapped as the HTTP routes map it) as <c>{"type":"error","status":N,"error":{...}}</c>,
    /// the body being exactly what the HTTP route would have answered; returns the status.</summary>
    public static async Task<int> SendResultAsync(WebSocket socket, JsonSerializerOptions json, IResult result, IServiceProvider services)
    {
        DefaultHttpContext context = new() { RequestServices = services };
        context.Response.Body = new MemoryStream();
        await result.ExecuteAsync(context);
        context.Response.Body.Position = 0;
        JsonElement body;
        try
        {
            using JsonDocument document = await JsonDocument.ParseAsync(context.Response.Body);
            body = document.RootElement.Clone();
        }
        catch (JsonException)
        {
            body = JsonSerializer.SerializeToElement(new { message = $"HTTP {context.Response.StatusCode}" });
        }
        await SendJsonAsync(socket, json, new { type = "error", status = context.Response.StatusCode, error = body }, CancellationToken.None);
        return context.Response.StatusCode;
    }

    public static async Task CloseOutputAsync(WebSocket socket, WebSocketCloseStatus status, string reason)
    {
        try
        {
            if (socket.State is WebSocketState.Open or WebSocketState.CloseReceived)
            {
                using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(5));
                await socket.CloseOutputAsync(status, reason, timeout.Token);
            }
        }
        catch (Exception ex) when (ex is WebSocketException or OperationCanceledException or ObjectDisposedException)
        {
            // Already closed from the other side.
        }
    }

    public static async Task CloseAsync(WebSocket socket, WebSocketCloseStatus status, string reason)
    {
        try
        {
            if (socket.State is WebSocketState.Open or WebSocketState.CloseReceived or WebSocketState.CloseSent)
            {
                using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(5));
                await socket.CloseAsync(status, reason, timeout.Token);
            }
        }
        catch (Exception ex) when (ex is WebSocketException or OperationCanceledException or ObjectDisposedException)
        {
            // Already closed from the other side.
        }
    }

    /// <summary>Awaits <paramref name="task"/>, ignoring the ways a socket task ends when the other side goes away.</summary>
    public static async Task Swallow(Task task)
    {
        try
        {
            await task;
        }
        catch (Exception ex) when (ex is OperationCanceledException or WebSocketException or ObjectDisposedException)
        {
        }
    }

    /// <summary>Decodes little-endian PCM (16-bit or float) into <paramref name="samples"/>: the whole samples of <paramref name="bytes"/> bytes at the
    /// front of <paramref name="buffer"/>, with a partial sample moved to its front for the next message. Returns the sample count and the
    /// carried byte count.</summary>
    public static (int Samples, int Carry) DecodePcm(byte[] buffer, int bytes, bool pcm16, float[] samples)
    {
        int width = pcm16 ? 2 : 4;
        int whole = bytes / width;
        for (int i = 0; i < whole; i++)
        {
            samples[i] = pcm16
                ? System.Buffers.Binary.BinaryPrimitives.ReadInt16LittleEndian(buffer.AsSpan(i * 2, 2)) / 32768f
                : System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(buffer.AsSpan(i * 4, 4));
        }
        int carry = bytes - (whole * width);
        if (carry > 0)
        {
            buffer.AsSpan(whole * width, carry).CopyTo(buffer);
        }
        return (whole, carry);
    }
}
