using System.Globalization;
using System.Text.Json.Nodes;
using HartsyInference.Tools.DuoLive;

// A soak client for GET /v1/native/duo/ws: streams a 16 kHz WAV (looped with gaps to --seconds) as a microphone at real time and records each
// chunk's arrival, pacing, A/V clock and timings, the server's statistics and (unless --no-media) every frame and the soundtrack.
//
//   DuoLiveClient --url ws://127.0.0.1:5056/v1/native/duo/ws --open open.json --portrait portrait.png --wav user.wav
//                 [--seconds 60] [--gap 6] [--turns vad|client] [--out dir] [--max-chunks 200] [--idle-seconds 120] [--timeout-seconds 3600]
//                 [--typed "the clip's words"] [--no-media]
//
// open.json is the open message (see DuoLiveEndpoints); --portrait replaces session.portrait and --turns sets turns. --typed sends that text as
// a typed turn after each repetition of the clip, for a server with no recogniser. Exit 0 when the run ended
// without an error, 1 otherwise, 2 for a usage error.
Dictionary<string, string> args1 = [];
HashSet<string> flags = [];
for (int i = 0; i < args.Length; i++)
{
    if (!args[i].StartsWith("--", StringComparison.Ordinal))
    {
        return Usage($"unexpected '{args[i]}'");
    }
    if (args[i] == "--no-media")
    {
        flags.Add(args[i]);
    }
    else if (i + 1 < args.Length)
    {
        args1[args[i]] = args[++i];
    }
    else
    {
        return Usage($"{args[i]} needs a value");
    }
}
foreach (string required in new[] { "--url", "--open", "--portrait", "--wav" })
{
    if (!args1.ContainsKey(required))
    {
        return Usage($"{required} is required");
    }
}

double Number(string name, double fallback) =>
    args1.TryGetValue(name, out string? v) ? double.Parse(v, CultureInfo.InvariantCulture) : fallback;

JsonObject open = JsonNode.Parse(File.ReadAllText(args1["--open"]))?.AsObject() ?? throw new InvalidDataException("open.json is empty.");
JsonObject session = open["session"]?.AsObject() ?? throw new InvalidDataException("open.json has no session.");
session["portrait"] = Convert.ToBase64String(File.ReadAllBytes(args1["--portrait"]));
string turns = args1.GetValueOrDefault("--turns", "vad");
open["turns"] = turns;
float[] clip = DuoLiveSoak.ReadWav16k(args1["--wav"]);
(float[] stream, long[] ends) = DuoLiveSoak.Loop(clip, Number("--gap", 6), Number("--seconds", 60));
string? outDir = args1.GetValueOrDefault("--out");
if (outDir is not null)
{
    Directory.CreateDirectory(outDir);
}

using CancellationTokenSource stop = new();
Console.CancelKeyPress += (_, e) =>
{
    e.Cancel = true;
    stop.Cancel();
};
SoakResult result = await DuoLiveSoak.RunAsync(new SoakOptions
{
    Url = new Uri(args1["--url"]),
    Open = open,
    Microphone = stream,
    TurnEnds = turns == "client" || args1.ContainsKey("--typed") ? ends : [],
    TypedTurn = args1.GetValueOrDefault("--typed"),
    OutDir = outDir,
    MaxChunks = (int)Number("--max-chunks", 200),
    IdleSeconds = Number("--idle-seconds", 120),
    TimeoutSeconds = Number("--timeout-seconds", 3600),
    WriteMedia = !flags.Contains("--no-media"),
}, Console.Out, stop.Token);
Console.WriteLine(result.Summary);
return result.Error is null ? 0 : 1;

static int Usage(string problem)
{
    Console.Error.WriteLine($"{problem}. Usage: DuoLiveClient --url ws://host:port/v1/native/duo/ws --open open.json --portrait portrait.png --wav clip.wav "
        + "[--seconds 60] [--gap 6] [--turns vad|client] [--out dir] [--max-chunks 200] [--idle-seconds 120] [--timeout-seconds 3600] [--typed text] [--no-media]");
    return 2;
}
