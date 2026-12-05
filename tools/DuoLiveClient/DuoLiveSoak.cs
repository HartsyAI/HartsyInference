using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace HartsyInference.Tools.DuoLive;

/// <summary>What one soak run streams and when it stops.</summary>
public sealed record SoakOptions
{
    /// <summary>The route, <c>ws://host:port/v1/native/duo/ws</c>.</summary>
    public required Uri Url { get; init; }

    /// <summary>The open message, sent as is.</summary>
    public required JsonObject Open { get; init; }

    /// <summary>The whole microphone stream, 16 kHz mono in [-1, 1].</summary>
    public required float[] Microphone { get; init; }

    /// <summary>Samples after which a <c>turn_end</c> is sent (for <c>turns: client</c>), or <see cref="TypedTurn"/>.</summary>
    public IReadOnlyList<long> TurnEnds { get; init; } = [];

    /// <summary>When set, the text sent as a typed turn at each of <see cref="TurnEnds"/> instead of a <c>turn_end</c>: for a server with no
    /// recogniser, the clip's transcript stands in for its speech.</summary>
    public string? TypedTurn { get; init; }

    /// <summary>Where the record goes; null writes nothing.</summary>
    public string? OutDir { get; init; }

    /// <summary>Chunks after which the client sends <c>end</c>.</summary>
    public int MaxChunks { get; init; } = 200;

    /// <summary>Once the microphone is done, the client sends <c>end</c> when no chunk arrived for this long.</summary>
    public double IdleSeconds { get; init; } = 120;

    /// <summary>Hard limit on the whole run; past it the client closes.</summary>
    public double TimeoutSeconds { get; init; } = 3600;

    /// <summary>Microphone message length.</summary>
    public int MessageMs { get; init; } = 20;

    /// <summary>Stream the microphone at real time (false sends it as fast as the socket takes it).</summary>
    public bool Paced { get; init; } = true;

    /// <summary>Write every frame and the soundtrack under <see cref="OutDir"/>.</summary>
    public bool WriteMedia { get; init; } = true;
}

/// <summary>One chunk as the client saw it.</summary>
/// <param name="ArrivedMs">When its event arrived, ms after the microphone started.</param>
public sealed record SoakChunk(long Seq, bool Final, double ArrivedMs, JsonElement Header, int PayloadBytes);

/// <summary>What a soak run recorded.</summary>
public sealed record SoakResult(JsonElement? Ready, IReadOnlyList<SoakChunk> Chunks, JsonElement? FinalStats, string? EndReason, string? Error,
    IReadOnlyList<string> AvProblems, string Summary);

/// <summary>A scripted client of the live Duo route: streams a recorded clip as a microphone, records each chunk's arrival, pacing and clock,
/// checks that video frames and audio samples stay on one clock with no gap, and keeps the server's last statistics (cadence, real-time factor,
/// per-stage latency histograms).</summary>
public static class DuoLiveSoak
{
    private const int Rate = 16_000;

    public static async Task<SoakResult> RunAsync(SoakOptions options, TextWriter log, CancellationToken cancel = default)
    {
        using CancellationTokenSource timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        timeout.CancelAfter(TimeSpan.FromSeconds(options.TimeoutSeconds));
        CancellationToken ct = timeout.Token;
        using ClientWebSocket socket = new();
        await socket.ConnectAsync(options.Url, ct);
        await socket.SendAsync(Encoding.UTF8.GetBytes(options.Open.ToJsonString()), WebSocketMessageType.Text, true, ct);
        (WebSocketMessageType type, byte[] data) = await ReceiveAsync(socket, ct);
        JsonElement first = Parse(data);
        if (type != WebSocketMessageType.Text || Kind(first) != "ready")
        {
            return new SoakResult(null, [], null, null, first.GetRawText(), [], $"refused: {first.GetRawText()}");
        }
        log.WriteLine($"ready: {first.GetRawText()}");
        if (options.OutDir is { } dir)
        {
            Directory.CreateDirectory(Path.Combine(dir, "frames"));
            await File.WriteAllTextAsync(Path.Combine(dir, "ready.json"), first.GetRawText(), ct);
        }

        Stopwatch clock = Stopwatch.StartNew();
        using SemaphoreSlim sending = new(1, 1);
        double micDoneMs = double.NaN;
        Task microphone = Task.Run(async () =>
        {
            await StreamMicrophoneAsync(socket, sending, options, clock, ct);
            micDoneMs = clock.Elapsed.TotalMilliseconds;
            log.WriteLine($"{micDoneMs:F0} ms: microphone done ({options.Microphone.Length / (double)Rate:F1} s)");
        }, ct);

        List<SoakChunk> chunks = [];
        List<string> av = [];
        JsonElement? stats = null, finalStats = null;
        string? endReason = null, error = null;
        long nextFrame = -1, nextSample = -1;
        double lastChunkMs = 0;
        bool endSent = false;
        using FileStream? audio = options.OutDir is { } d && options.WriteMedia ? File.Create(Path.Combine(d, "audio.pcm")) : null;
        try
        {
            while (true)
            {
                Task<(WebSocketMessageType, byte[])> receiving = ReceiveAsync(socket, ct);
                while (!receiving.IsCompleted)
                {
                    // Stop rules run while waiting: enough chunks, or a quiet conversation after the microphone ended. The idle timer starts
                    // only once a chunk has arrived, so a slow first chunk (a cold load) is bounded by the run's timeout, not by it.
                    bool idle = !double.IsNaN(micDoneMs) && chunks.Count > 0
                        && clock.Elapsed.TotalMilliseconds - Math.Max(lastChunkMs, micDoneMs) > options.IdleSeconds * 1000;
                    if (!endSent && (chunks.Count >= options.MaxChunks || idle))
                    {
                        log.WriteLine($"{clock.Elapsed.TotalMilliseconds:F0} ms: sending end ({(idle ? "idle" : "chunk limit")})");
                        await SendJsonAsync(socket, sending, new { type = "end" }, ct);
                        endSent = true;
                    }
                    await Task.WhenAny(receiving, Task.Delay(250, ct));
                }
                (type, data) = await receiving;
                if (type == WebSocketMessageType.Close)
                {
                    // Answer the server's close so it does not wait for one.
                    try
                    {
                        using CancellationTokenSource closing = new(TimeSpan.FromSeconds(5));
                        await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "done", closing.Token);
                    }
                    catch (Exception ex) when (ex is WebSocketException or OperationCanceledException)
                    {
                    }
                    break;
                }
                if (type == WebSocketMessageType.Binary)
                {
                    continue;
                }
                JsonElement message = Parse(data);
                switch (Kind(message))
                {
                    case "chunk":
                        double arrived = clock.Elapsed.TotalMilliseconds;
                        (WebSocketMessageType payloadType, byte[] payload) = await ReceiveAsync(socket, ct);
                        if (payloadType != WebSocketMessageType.Binary)
                        {
                            throw new InvalidDataException("A chunk event was not followed by its binary payload.");
                        }
                        SoakChunk chunk = new(message.GetProperty("seq").GetInt64(), message.GetProperty("final").GetBoolean(), arrived, message,
                            payload.Length);
                        chunks.Add(chunk);
                        lastChunkMs = arrived;
                        (nextFrame, nextSample) = CheckClock(chunk, nextFrame, nextSample, av);
                        if (options.OutDir is { } outDir && options.WriteMedia)
                        {
                            await WriteMediaAsync(outDir, message, payload, audio!, ct);
                        }
                        log.WriteLine($"{arrived:F0} ms: chunk seq {chunk.Seq} index {Optional(message, "index")} speak {Optional(message, "speak")} "
                            + $"e2e {Optional(message.GetProperty("timings"), "endToEndMs")} ms late {message.GetProperty("pacing").GetProperty("late")}");
                        break;
                    case "stats":
                        stats = message.GetProperty("stats").Clone();
                        if (message.GetProperty("final").GetBoolean())
                        {
                            finalStats = stats;
                        }
                        break;
                    case "ended":
                        endReason = Optional(message, "reason");
                        log.WriteLine($"{clock.Elapsed.TotalMilliseconds:F0} ms: ended ({endReason})");
                        break;
                    case "error":
                        error = message.GetRawText();
                        log.WriteLine($"error: {error}");
                        break;
                    default:
                        log.WriteLine($"event: {message.GetRawText()}");
                        break;
                }
            }
        }
        catch (OperationCanceledException) when (timeout.IsCancellationRequested && !cancel.IsCancellationRequested)
        {
            error = $"timed out after {options.TimeoutSeconds} s";
            log.WriteLine(error);
            socket.Abort();
        }
        catch (WebSocketException ex)
        {
            error = $"connection lost: {ex.Message}";
            log.WriteLine(error);
        }
        await Task.WhenAny(microphone, Task.Delay(1000, CancellationToken.None));
        finalStats ??= stats;
        string summary = Summarize(chunks, finalStats, endReason, error, av, micDoneMs);
        if (options.OutDir is { } output)
        {
            await WriteRecordAsync(output, chunks, finalStats, summary, audio);
        }
        return new SoakResult(first, chunks, finalStats, endReason, error, av, summary);
    }

    /// <summary>A 16-bit PCM WAV as mono floats (channels averaged); the rate must be 16 kHz.</summary>
    public static float[] ReadWav16k(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length < 12 || Encoding.ASCII.GetString(bytes, 0, 4) != "RIFF" || Encoding.ASCII.GetString(bytes, 8, 4) != "WAVE")
        {
            throw new InvalidDataException($"{path} is not a WAV file.");
        }
        int channels = 0, rate = 0, bits = 0, at = 12;
        while (at + 8 <= bytes.Length)
        {
            string id = Encoding.ASCII.GetString(bytes, at, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(at + 4));
            if (id == "fmt ")
            {
                channels = BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(at + 10));
                rate = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(at + 12));
                bits = BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(at + 22));
            }
            else if (id == "data")
            {
                if (rate != Rate || bits != 16 || channels < 1)
                {
                    throw new InvalidDataException($"{path} is {rate} Hz, {bits}-bit, {channels} channel(s); the soak needs 16 kHz 16-bit PCM.");
                }
                int frames = Math.Min(size, bytes.Length - at - 8) / (2 * channels);
                float[] mono = new float[frames];
                for (int i = 0; i < frames; i++)
                {
                    float sum = 0;
                    for (int c = 0; c < channels; c++)
                    {
                        sum += BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(at + 8 + (((i * channels) + c) * 2))) / 32768f;
                    }
                    mono[i] = sum / channels;
                }
                return mono;
            }
            at += 8 + size + (size & 1);
        }
        throw new InvalidDataException($"{path} has no data chunk.");
    }

    /// <summary>The clip repeated with <paramref name="gapSeconds"/> of silence after each, cut or padded to <paramref name="seconds"/>; also
    /// the sample after each repetition's speech (where a client-marked turn ends).</summary>
    public static (float[] Stream, long[] TurnEnds) Loop(float[] clip, double gapSeconds, double seconds)
    {
        int total = (int)(seconds * Rate), gap = (int)(gapSeconds * Rate);
        float[] stream = new float[total];
        List<long> ends = [];
        for (int at = 0; at < total; at += clip.Length + gap)
        {
            int take = Math.Min(clip.Length, total - at);
            clip.AsSpan(0, take).CopyTo(stream.AsSpan(at));
            if (take == clip.Length)
            {
                ends.Add(at + clip.Length);
            }
        }
        return (stream, [.. ends]);
    }

    private static async Task StreamMicrophoneAsync(ClientWebSocket socket, SemaphoreSlim sending, SoakOptions options, Stopwatch clock, CancellationToken ct)
    {
        int step = Rate * options.MessageMs / 1000;
        // The open's format applies both ways: the microphone goes up in it too.
        bool f32 = options.Open["format"]?.GetValue<string>() == "f32";
        int width = f32 ? 4 : 2;
        byte[] message = new byte[step * width];
        int turn = 0;
        for (int at = 0; at < options.Microphone.Length; at += step)
        {
            int n = Math.Min(step, options.Microphone.Length - at);
            for (int i = 0; i < n; i++)
            {
                if (f32)
                {
                    BinaryPrimitives.WriteSingleLittleEndian(message.AsSpan(i * 4), options.Microphone[at + i]);
                }
                else
                {
                    BinaryPrimitives.WriteInt16LittleEndian(message.AsSpan(i * 2), (short)Math.Clamp((int)MathF.Round(options.Microphone[at + i] * 32767f), -32768, 32767));
                }
            }
            if (options.Paced)
            {
                // Each message goes when its audio has been "spoken".
                double due = (at + n) * 1000.0 / Rate;
                double wait = due - clock.Elapsed.TotalMilliseconds;
                if (wait > 1)
                {
                    await Task.Delay(TimeSpan.FromMilliseconds(wait), ct);
                }
            }
            await SendLockedAsync(socket, sending, message.AsMemory(0, n * width), WebSocketMessageType.Binary, ct);
            while (turn < options.TurnEnds.Count && options.TurnEnds[turn] <= at + n)
            {
                object mark = options.TypedTurn is { } text ? new { type = "text", text } : new { type = "turn_end" };
                await SendJsonAsync(socket, sending, mark, ct);
                turn++;
            }
        }
    }

    /// <summary>Checks a chunk's A/V clock: frames and samples start at the same instant (within a sample) and follow the previous chunk with no
    /// gap or overlap. Returns the next expected frame and sample.</summary>
    private static (long Frame, long Sample) CheckClock(SoakChunk chunk, long nextFrame, long nextSample, List<string> problems)
    {
        if (chunk.Header.GetProperty("clock") is not { ValueKind: JsonValueKind.Object } clock)
        {
            return (nextFrame, nextSample);
        }
        long frameStart = clock.GetProperty("frameStart").GetInt64(), audioStart = clock.GetProperty("audioStartSample").GetInt64();
        int fps = clock.GetProperty("fps").GetInt32(), rate = clock.GetProperty("sampleRate").GetInt32();
        double skew = Math.Abs((frameStart / (double)fps) - (audioStart / (double)rate)) * rate;
        if (skew >= 1)
        {
            problems.Add($"seq {chunk.Seq}: frames start at {frameStart}/{fps} s and audio at {audioStart}/{rate} s ({skew:F1} samples apart)");
        }
        if (nextFrame >= 0 && (frameStart != nextFrame || audioStart != nextSample))
        {
            problems.Add($"seq {chunk.Seq}: expected frame {nextFrame} and sample {nextSample}, got {frameStart} and {audioStart}");
        }
        return (frameStart + clock.GetProperty("frames").GetInt32(), audioStart + clock.GetProperty("audioSamples").GetInt32());
    }

    private static async Task WriteMediaAsync(string dir, JsonElement header, byte[] payload, FileStream audio, CancellationToken ct)
    {
        if (header.GetProperty("clock") is not { ValueKind: JsonValueKind.Object } clock)
        {
            return;
        }
        long frame = clock.GetProperty("frameStart").GetInt64();
        string ext = header.GetProperty("imageFormat").GetString() == "png" ? "png" : "rgb";
        int at = 0;
        foreach (JsonElement length in header.GetProperty("frameBytes").EnumerateArray())
        {
            int n = length.GetInt32();
            await File.WriteAllBytesAsync(Path.Combine(dir, "frames", $"frame_{frame++:D6}.{ext}"), payload.AsMemory(at, n).ToArray(), ct);
            at += n;
        }
        int bytesPerSample = header.GetProperty("audioFormat").GetString() == "pcm16" ? 2 : 4;
        audio.Position = clock.GetProperty("audioStartSample").GetInt64() * clock.GetProperty("channels").GetInt32() * bytesPerSample;
        await audio.WriteAsync(payload.AsMemory(at), ct);
    }

    private static async Task WriteRecordAsync(string dir, List<SoakChunk> chunks, JsonElement? stats, string summary, FileStream? audio)
    {
        StringBuilder tsv = new("seq\tfinal\tindex\tarrived_ms\tready_ms\tslot_ms\tdue_ms\tlate\trebased\tafter_idle\tspeak\tinterrupted\ttext\tuser_text"
            + "\trecognition_ms\tintent_ms\tdenoise_ms\tdecode_ms\tpull_ms\tend_to_end_ms\treal_time_factor\tblock\tframe_start\tframes\taudio_start\taudio_samples\tpayload_bytes\n");
        foreach (SoakChunk c in chunks)
        {
            JsonElement h = c.Header, p = h.GetProperty("pacing"), t = h.GetProperty("timings"), k = h.GetProperty("clock");
            string[] cells =
            [
                c.Seq.ToString(CultureInfo.InvariantCulture), c.Final.ToString(), Optional(h, "index"), c.ArrivedMs.ToString("F1", CultureInfo.InvariantCulture),
                Optional(p, "readyMs"), Optional(p, "slotMs"), Optional(p, "dueMs"), Optional(p, "late"), Optional(p, "rebased"), Optional(p, "afterIdle"),
                Optional(h, "speak"), Optional(h, "interrupted"), Clean(Optional(h, "text")), Clean(Optional(h, "userText")),
                Optional(t, "recognitionMs"), Optional(t, "intentMs"), Optional(t, "denoiseMs"), Optional(t, "decodeMs"), Optional(t, "pullMs"),
                Optional(t, "endToEndMs"), Optional(t, "realTimeFactor"), Optional(k, "block"), Optional(k, "frameStart"), Optional(k, "frames"),
                Optional(k, "audioStartSample"), Optional(k, "audioSamples"), c.PayloadBytes.ToString(CultureInfo.InvariantCulture),
            ];
            tsv.AppendLine(string.Join('\t', cells));
        }
        await File.WriteAllTextAsync(Path.Combine(dir, "chunks.tsv"), tsv.ToString());
        if (stats is { } s)
        {
            await File.WriteAllTextAsync(Path.Combine(dir, "stats.json"), JsonSerializer.Serialize(s, new JsonSerializerOptions { WriteIndented = true }));
        }
        await File.WriteAllTextAsync(Path.Combine(dir, "summary.txt"), summary);
        if (audio is not null)
        {
            // 32 kHz stereo in the format the chunks declared: a WAV header around what was written, for an ffmpeg mux with the frames.
            bool f32 = chunks.FirstOrDefault(c => c.Header.TryGetProperty("audioFormat", out _)) is { } first && first.Header.GetProperty("audioFormat").GetString() == "f32";
            long length = audio.Length;
            await audio.FlushAsync();
            byte[] pcm = new byte[length];
            audio.Position = 0;
            await audio.ReadExactlyAsync(pcm);
            await File.WriteAllBytesAsync(Path.Combine(dir, "audio.wav"), [.. WavHeader((int)length, 32_000, 2, f32), .. pcm]);
        }
    }

    private static string Summarize(List<SoakChunk> chunks, JsonElement? stats, string? endReason, string? error, List<string> av, double micDoneMs)
    {
        StringBuilder s = new();
        List<SoakChunk> pulled = [.. chunks.Where(c => !c.Final)];
        s.AppendLine(CultureInfo.InvariantCulture, $"chunks received: {pulled.Count} (+{chunks.Count - pulled.Count} end); ended: {endReason ?? "-"}; error: {error ?? "none"}");
        s.AppendLine(CultureInfo.InvariantCulture, $"microphone streamed for {micDoneMs / 1000:F1} s");
        if (pulled.Count > 0)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"first chunk {pulled[0].ArrivedMs / 1000:F1} s after the microphone started");
        }
        if (pulled.Count > 1)
        {
            double[] gaps = [.. pulled.Zip(pulled.Skip(1), (a, b) => b.ArrivedMs - a.ArrivedMs).Order()];
            s.AppendLine(CultureInfo.InvariantCulture,
                $"inter-arrival ms: mean {gaps.Average():F0}, p50 {gaps[gaps.Length / 2]:F0}, max {gaps[^1]:F0} (real time is {17_000.0 / 24:F1})");
        }
        s.AppendLine(CultureInfo.InvariantCulture, $"A/V clock problems: {av.Count}");
        foreach (string problem in av.Take(20))
        {
            s.AppendLine("  " + problem);
        }
        if (stats is { } st)
        {
            s.AppendLine(CultureInfo.InvariantCulture,
                $"server: {Optional(st, "chunks")} chunks, cadence {Number(st, "chunksPerSecond"):F3} chunks/s against {Number(st, "realTimeChunksPerSecond"):F3} for real time, "
                + $"real-time factor {Number(st, "realTimeFactor"):F2}, busy {Number(st, "busySeconds"):F1} s, idle {Number(st, "idleSeconds"):F1} s, late {Optional(st, "late")}, "
                + $"rebases {Optional(st, "rebases")}, turns {Optional(st, "turns")} (skipped {Optional(st, "skippedTurns")}, refused {Optional(st, "rejectedTurns")})");
            JsonElement rt = st.GetProperty("realTime");
            s.AppendLine($"real-time flag: {Optional(rt, "capable")} ({Optional(rt, "basis")})");
            s.AppendLine("stage          count    mean_ms     p50_ms     p90_ms     p99_ms     max_ms");
            foreach (JsonProperty stage in st.GetProperty("stages").EnumerateObject())
            {
                JsonElement v = stage.Value;
                s.AppendLine(string.Create(CultureInfo.InvariantCulture,
                    $"{stage.Name,-12} {Optional(v, "count"),7} {Number(v, "meanMs"),10:F1} {Number(v, "p50Ms"),10:F1} {Number(v, "p90Ms"),10:F1} {Number(v, "p99Ms"),10:F1} {Number(v, "maxMs"),10:F1}"));
            }
        }
        return s.ToString();
    }

    /// <summary>A 44-byte WAV header: 16-bit PCM, or 32-bit IEEE float (format 3) for the route's f32.</summary>
    private static byte[] WavHeader(int dataBytes, int rate, int channels, bool f32)
    {
        byte[] h = new byte[44];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(h, 0);
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(4), 36 + dataBytes);
        Encoding.ASCII.GetBytes("WAVEfmt ").CopyTo(h, 8);
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(16), 16);
        int width = f32 ? 4 : 2;
        BinaryPrimitives.WriteInt16LittleEndian(h.AsSpan(20), (short)(f32 ? 3 : 1));
        BinaryPrimitives.WriteInt16LittleEndian(h.AsSpan(22), (short)channels);
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(24), rate);
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(28), rate * channels * width);
        BinaryPrimitives.WriteInt16LittleEndian(h.AsSpan(32), (short)(channels * width));
        BinaryPrimitives.WriteInt16LittleEndian(h.AsSpan(34), (short)(width * 8));
        Encoding.ASCII.GetBytes("data").CopyTo(h, 36);
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(40), dataBytes);
        return h;
    }

    private static async Task<(WebSocketMessageType, byte[])> ReceiveAsync(ClientWebSocket socket, CancellationToken ct)
    {
        using MemoryStream message = new();
        byte[] buffer = new byte[256 * 1024];
        WebSocketReceiveResult result;
        do
        {
            result = await socket.ReceiveAsync(buffer, ct);
            message.Write(buffer, 0, result.Count);
        }
        while (!result.EndOfMessage);
        return (result.MessageType, message.ToArray());
    }

    private static async Task SendJsonAsync(ClientWebSocket socket, SemaphoreSlim sending, object message, CancellationToken ct)
    {
        if (socket.State == WebSocketState.Open)
        {
            await SendLockedAsync(socket, sending, JsonSerializer.SerializeToUtf8Bytes(message), WebSocketMessageType.Text, ct);
        }
    }

    /// <summary>One send at a time: the microphone and the stop rules share the socket.</summary>
    private static async Task SendLockedAsync(ClientWebSocket socket, SemaphoreSlim sending, ReadOnlyMemory<byte> bytes, WebSocketMessageType type,
        CancellationToken ct)
    {
        await sending.WaitAsync(ct);
        try
        {
            await socket.SendAsync(bytes, type, true, ct);
        }
        finally
        {
            sending.Release();
        }
    }

    private static JsonElement Parse(byte[] data)
    {
        if (data.Length == 0)
        {
            return JsonSerializer.SerializeToElement(new { type = "close" });
        }
        return JsonDocument.Parse(data).RootElement.Clone();
    }

    private static string? Kind(JsonElement message) =>
        message.ValueKind == JsonValueKind.Object && message.TryGetProperty("type", out JsonElement t) ? t.GetString() : null;

    private static string Optional(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out JsonElement v) && v.ValueKind != JsonValueKind.Null
            ? (v.ValueKind == JsonValueKind.String ? v.GetString()! : v.GetRawText())
            : "";

    private static double Number(JsonElement e, string name) =>
        e.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : double.NaN;

    private static string Clean(string text) => text.Replace('\t', ' ').Replace('\n', ' ');
}
