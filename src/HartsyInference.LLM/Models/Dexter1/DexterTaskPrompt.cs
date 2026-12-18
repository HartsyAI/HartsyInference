using System.Text.RegularExpressions;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The task text the checkpoint was trained on:
/// <c>Device: &lt;name&gt;. Screen: &lt;width&gt;x&lt;height&gt;. Task: &lt;instruction&gt;</c>.</summary>
public static partial class DexterTaskPrompt
{
    /// <summary>The device name a task text starts with (<c>Device: Windows 11. </c>), and the text after it; no device and the whole text when
    /// it does not start that way.</summary>
    public static (string? Device, string Instruction) SplitBakedDevice(string task)
    {
        ArgumentNullException.ThrowIfNull(task);
        Match match = BakedDevice().Match(task);
        return match.Success ? (match.Groups[1].Value, task[match.Length..]) : (null, task);
    }

    /// <summary>The text the model reads for <paramref name="task"/> on a screen of <paramref name="width"/> x <paramref name="height"/> pixels. A
    /// device named in the task text wins over <paramref name="device"/> only when <paramref name="device"/> is null; an empty device leaves
    /// the device part out.</summary>
    public static string Format(string task, string? device, int width, int height)
    {
        (string? baked, string instruction) = SplitBakedDevice(task);
        string? chosen = device ?? baked;
        string prefix = string.IsNullOrEmpty(chosen) ? string.Empty : $"Device: {chosen}. ";
        return $"{prefix}Screen: {width}x{height}. Task: {instruction}";
    }

    [GeneratedRegex(@"^Device: (\S+)\. ")]
    private static partial Regex BakedDevice();
}
