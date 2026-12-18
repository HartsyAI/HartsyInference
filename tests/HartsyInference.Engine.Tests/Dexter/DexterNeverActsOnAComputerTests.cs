using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using Xunit;

namespace HartsyInference.Engine.Tests.Dexter;

/// <summary>Dexter-1 proposes actions and the engine only returns them: nothing in the engine may move a mouse, press a key or drive a screen.
/// This reads the compiled metadata of every HartsyInference assembly next to the tests and fails on the way a program does that: an import of an
/// input-injection function, a reference to an input-injection library, or the name of an input tool among its strings. It is a guard against a
/// slip, not a proof; the rule itself is in the model's docs.</summary>
public sealed class DexterNeverActsOnAComputerTests
{
    private static readonly string[] ForbiddenImports =
    [
        "SendInput", "mouse_event", "keybd_event", "SetCursorPos", "SendKeys", "XTestFakeButtonEvent", "XTestFakeKeyEvent",
        "XTestFakeMotionEvent", "CGEventPost", "CGEventCreateMouseEvent", "CGEventCreateKeyboardEvent", "SendWait", "SendInputAsync",
    ];

    private static readonly string[] ForbiddenLibraries =
        ["System.Windows.Forms", "InputSimulator", "WindowsInput", "RobotJS", "Interop.UIAutomationClient"];

    private static readonly string[] ForbiddenTools = ["xdotool", "ydotool", "cliclick", "pyautogui", "/dev/uinput", "osascript"];

    [Fact]
    public void NoHartsyInferenceAssemblyInjectsInput()
    {
        string[] assemblies = Directory.GetFiles(AppContext.BaseDirectory, "HartsyInference.*.dll").Where(p => !p.EndsWith(".Tests.dll")).ToArray();
        Assert.Contains(assemblies, p => Path.GetFileName(p) == "HartsyInference.LLM.dll");
        List<string> found = assemblies.SelectMany(Scan).ToList();
        Assert.True(found.Count == 0, "The engine must not drive a computer: " + string.Join("; ", found.Distinct()));
    }

    [WindowsDesktopRuntimeFact]
    public void TheScannerSeesTheInputFunctionsOfAWindowsFormsAssembly()
    {
        string[] forms = Directory.GetFiles(WindowsDesktopRoot, "System.Windows.Forms*.dll", SearchOption.AllDirectories);
        Assert.Contains(forms, path => Scan(path).Count > 0);
    }

    private static string WindowsDesktopRoot =>
        Path.Combine(Environment.GetEnvironmentVariable("ProgramFiles") ?? string.Empty, "dotnet", "shared", "Microsoft.WindowsDesktop.App");

    private sealed class WindowsDesktopRuntimeFactAttribute : FactAttribute
    {
        public WindowsDesktopRuntimeFactAttribute()
        {
            if (!Directory.Exists(WindowsDesktopRoot))
            {
                Skip = "SKIPPED: no Windows Desktop runtime is installed here, so there is no known input injector to scan.";
            }
        }
    }

    private static List<string> Scan(string path)
    {
        List<string> found = [];
        using FileStream stream = File.OpenRead(path);
        using PEReader pe = new(stream);
        if (!pe.HasMetadata)
        {
            return found;
        }
        MetadataReader reader = pe.GetMetadataReader();
        string assembly = Path.GetFileName(path);
        foreach (MemberReferenceHandle handle in reader.MemberReferences)
        {
            string name = reader.GetString(reader.GetMemberReference(handle).Name);
            if (ForbiddenImports.Contains(name, StringComparer.Ordinal))
            {
                found.Add($"{assembly}: calls {name}");
            }
        }
        foreach (MethodDefinitionHandle handle in reader.MethodDefinitions)
        {
            MethodDefinition method = reader.GetMethodDefinition(handle);
            MethodImport import = method.GetImport();
            if (!import.Name.IsNil && ForbiddenImports.Contains(reader.GetString(import.Name), StringComparer.Ordinal))
            {
                found.Add($"{assembly}: imports {reader.GetString(import.Name)}");
            }
        }
        foreach (AssemblyReferenceHandle handle in reader.AssemblyReferences)
        {
            string name = reader.GetString(reader.GetAssemblyReference(handle).Name);
            if (ForbiddenLibraries.Contains(name, StringComparer.OrdinalIgnoreCase))
            {
                found.Add($"{assembly}: references {name}");
            }
        }
        UserStringHandle text = default;
        while ((text = reader.GetNextHandle(text)).IsNil is false)
        {
            string value = reader.GetUserString(text);
            string? tool = ForbiddenTools.FirstOrDefault(t => value.Contains(t, StringComparison.OrdinalIgnoreCase));
            if (tool is not null)
            {
                found.Add($"{assembly}: a string names {tool}");
            }
        }
        return found;
    }
}
