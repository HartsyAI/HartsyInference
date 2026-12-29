using System.Text.Json;
using HartsyInference.Core.Exceptions;

namespace HartsyInference.GenCapture;

/// <summary>Records generation captures and compares them against a baseline.</summary>
internal static class Program
{
    /// <summary>Returns zero for a successful capture or comparison, one for invalid evidence and two for usage errors.</summary>
    internal static int Main(string[] args)
    {
        if (args.Length == 0) return Usage();
        try
        {
            Dictionary<string, string> opts = ParseArgs(args);
            return args[0] switch
            {
                "attention-freeze-qwen" => AttentionWorkloadFreeze.Run(opts),
                "attention-request" => AttentionRequestEvidence.RunAsync(opts).GetAwaiter().GetResult(),
                "manifest" => CaptureManifest.Write(opts),
                "compare" => CaptureComparison.Run(opts),
                _ => Usage(),
            };
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or JsonException or UnauthorizedAccessException
            or ArgumentException or InvalidOperationException or HartsyInferenceException or OverflowException or FormatException)
        {
            Console.Error.WriteLine($"FAIL: {ex.Message}");
            return 1;
        }
        catch (KeyNotFoundException ex)
        {
            Console.Error.WriteLine(ex.Message);
            return Usage();
        }
    }

    private static int Usage()
    {
        Console.Error.WriteLine("hartsy-gencapture manifest --dir DIR [--commit SHA --backend SEL --model FILE --inputs FILE --settings-file FILE]");
        Console.Error.WriteLine("hartsy-gencapture compare --baseline DIR --candidate DIR "
            + "[--require OUTPUT --baseline-commit SHA --candidate-commit SHA]");
        return 2;
    }

    private static Dictionary<string, string> ParseArgs(string[] args)
    {
        Dictionary<string, string> opts = new(StringComparer.Ordinal);
        for (int i = 1; i < args.Length; i++)
        {
            if (!args[i].StartsWith("--", StringComparison.Ordinal))
                throw new ArgumentException($"Unexpected argument '{args[i]}'.");
            string key = args[i][2..];
            bool known = args[0] switch
            {
                "manifest" => key is "dir" or "backend" or "commit" or "note" or "model" or "inputs" or "settings-file",
                "compare" => key is "baseline" or "candidate" or "max-abs" or "max-rel" or "png-levels" or "pcm-lsb"
                    or "logprob-tol" or "require" or "baseline-commit" or "candidate-commit",
                _ => true,
            };
            if (!known) throw new ArgumentException($"Unknown option --{key}.");
            bool hasValue = i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal);
            if (!hasValue && args[0] is "manifest" or "compare") throw new ArgumentException($"Missing value for --{key}.");
            if (!opts.TryAdd(key, hasValue ? args[++i] : "true")) throw new ArgumentException($"Repeated option --{key}.");
        }
        return opts;
    }
}
