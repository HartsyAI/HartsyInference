using System.Diagnostics;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>Knob flags alone start the REPL (before, they reached the command parser with no command and printed help); a command after them runs as before.</summary>
public sealed class ReplEntryTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(true, "--set", "diagnostics.logLevel=info")]
    [InlineData(true, "--set", "a=1", "--profile", "p", "--settings-file", "s.json")]
    [InlineData(false, "list")]
    [InlineData(false, "--set", "diagnostics.logLevel=info", "video", "a prompt")]
    public void OnlyKnobFlagsStartTheRepl(bool repl, params string[] args) => Assert.Equal(repl, Program.StartsRepl(args));

    [Fact]
    public void KnobFlagsAloneRunTheReplToTheEndOfAnEmptyInput()
    {
        (int exit, string output) = RunCli("--set", "diagnostics.logLevel=warning");

        Assert.Equal(0, exit);
        Assert.Contains("Type a prompt", output);
        Assert.Contains("bye.", output);
    }

    [Fact]
    public void ACommandAfterKnobFlagsRunsTheCommand()
    {
        (int exit, string output) = RunCli("--set", "diagnostics.logLevel=warning", "list", "video");

        Assert.Equal(0, exit);
        Assert.DoesNotContain("Type a prompt", output);
        Assert.Contains("movieroll", output, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Runs the built CLI in its own process with an empty standard input, its own settings file and no GPU.</summary>
    private static (int Exit, string Output) RunCli(params string[] args)
    {
        string settings = Path.Combine(Path.GetTempPath(), $"repl-entry-{Guid.NewGuid():N}.json");
        File.WriteAllText(settings, "{}");
        ProcessStartInfo start = new("dotnet")
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "HartsyInference.Cli.dll"));
        start.ArgumentList.Add("--settings-file");
        start.ArgumentList.Add(settings);
        foreach (string arg in args) start.ArgumentList.Add(arg);
        start.Environment["CUDA_VISIBLE_DEVICES"] = "-1";
        start.Environment["NO_COLOR"] = "1";
        try
        {
            using Process process = Process.Start(start)!;
            process.StandardInput.Close();
            Task<string> stdout = process.StandardOutput.ReadToEndAsync();
            Task<string> stderr = process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(120_000))
            {
                process.Kill(entireProcessTree: true);
                throw new TimeoutException("The CLI did not exit within 120 s.");
            }
            return (process.ExitCode, stdout.Result + stderr.Result);
        }
        finally
        {
            if (File.Exists(settings)) File.Delete(settings);
        }
    }
}
