using System.ComponentModel;
using System.Diagnostics;
using System.Text;
using HartsyInference.Core.Logging;

namespace HartsyInference.Video.Encoding;

/// <summary>Owns one media process and drains diagnostics even while the caller is reading or writing frames.</summary>
internal sealed class FfmpegProcess : IDisposable
{
    private readonly Process _process;
    private readonly Task<string> _error;
    private readonly CancellationTokenRegistration _stop;
    private readonly CancellationToken _cancel;

    internal FfmpegProcess(string binary, IEnumerable<string> arguments, CancellationToken cancel, bool input = false)
    {
        cancel.ThrowIfCancellationRequested();
        ProcessStartInfo start = new()
        {
            FileName = FfmpegLocator.Absolute(binary),
            RedirectStandardInput = input,
            RedirectStandardOutput = !input,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        foreach (string argument in arguments) start.ArgumentList.Add(argument);
        try
        {
            _process = Process.Start(start) ?? throw new InvalidOperationException("Media process failed to start.");
        }
        catch (Win32Exception error)
        {
            throw new InvalidOperationException($"Cannot launch {Path.GetFileName(binary)}. {FfmpegLocator.InstallHint}", error);
        }
        _cancel = cancel;
        _error = CaptureAsync(_process.StandardError, 16384, CancellationToken.None);
        _stop = cancel.Register(Stop);
    }

    /// <summary>Raw video input pipe.</summary>
    internal Stream Input => _process.StandardInput.BaseStream;

    /// <summary>Raw video output pipe.</summary>
    internal Stream Output => _process.StandardOutput.BaseStream;

    /// <summary>Runs a command with bounded text output.</summary>
    internal static async Task<string> RunAsync(string binary, IEnumerable<string> arguments, CancellationToken cancel)
    {
        using FfmpegProcess child = new(binary, arguments, cancel);
        string output = await CaptureAsync(child._process.StandardOutput, 262144, cancel).ConfigureAwait(false);
        await child.CompleteAsync().ConfigureAwait(false);
        return output;
    }

    /// <summary>Waits for exit and reports the captured diagnostic on failure.</summary>
    internal async Task CompleteAsync()
    {
        await _process.WaitForExitAsync(_cancel).ConfigureAwait(false);
        string error = await _error.WaitAsync(_cancel).ConfigureAwait(false);
        _cancel.ThrowIfCancellationRequested();
        if (_process.ExitCode != 0)
        {
            string summary = $"{Path.GetFileName(_process.StartInfo.FileName)} exited {_process.ExitCode}.";
            Logs.Debug($"{summary} {error.Trim()}");
            throw new InvalidDataException($"{summary} Check the input format and installed codecs.");
        }
    }

    private static async Task<string> CaptureAsync(StreamReader reader, int limit, CancellationToken cancel)
    {
        StringBuilder text = new();
        char[] buffer = new char[4096];
        int count;
        while ((count = await reader.ReadAsync(buffer.AsMemory(), cancel).ConfigureAwait(false)) > 0)
            text.Append(buffer, 0, Math.Min(limit - text.Length, count));
        return text.ToString();
    }

    private void Stop()
    {
        try
        {
            if (!_process.HasExited) _process.Kill(entireProcessTree: true);
        }
        catch (Exception error) when (error is InvalidOperationException or Win32Exception or NotSupportedException)
        {
            Logs.Warning($"Media process cleanup: {error.Message}");
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _stop.Dispose();
        Stop();
        if (!_process.WaitForExit(1500)) Logs.Warning("The media process did not stop within the cleanup timeout.");
        if (_process.StartInfo.RedirectStandardOutput) _process.StandardOutput.Dispose();
        if (_process.StartInfo.RedirectStandardInput) _process.StandardInput.BaseStream.Dispose();
        _process.StandardError.Dispose();
        _process.Dispose();
        if (!_error.IsCompletedSuccessfully)
            _ = _error.ContinueWith(static task => _ = task.Exception, TaskScheduler.Default);
    }
}
