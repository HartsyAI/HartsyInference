using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using Xunit;

namespace HartsyInference.Engine.Tests.Dexter;

/// <summary>Dexter-1 proposes actions and the engine only returns them: nothing that ships may move a mouse, press a key or drive a screen.
/// This reads the compiled metadata of every HartsyInference assembly the shipping programs (API, Cli, Voice, Meta, WorldViewer) load, and fails on
/// the ways a program does that: an import or call of an input-injection function (by member name, also as a string argument such as
/// <c>NativeLibrary.GetExport(handle, "SendInput")</c>), a reference to an input-injection library, or the name of an input tool among its strings.
/// It is a guard against a slip, not a proof: a name built at run time, or a library not on these lists, is not seen. The rule itself is in the
/// model's docs.</summary>
public sealed class DexterNeverActsOnAComputerTests
{
    private static readonly string[] ShippingAssemblies =
    [
        "HartsyInference.API.dll", "HartsyInference.Cli.dll", "HartsyInference.Voice.dll", "HartsyInference.Meta.dll",
        "HartsyInference.WorldViewer.dll",
    ];

    private static readonly string[] ForbiddenImports =
    [
        "SendInput", "mouse_event", "keybd_event", "SetCursorPos", "SendKeys", "XTestFakeButtonEvent", "XTestFakeKeyEvent",
        "XTestFakeMotionEvent", "CGEventPost", "CGEventCreateMouseEvent", "CGEventCreateKeyboardEvent", "SendWait", "SendInputAsync",
    ];

    private static readonly string[] ForbiddenLibraries =
        ["System.Windows.Forms", "InputSimulator", "WindowsInput", "RobotJS", "Interop.UIAutomationClient"];

    private static readonly string[] ForbiddenTools = ["xdotool", "ydotool", "cliclick", "pyautogui", "/dev/uinput", "osascript"];

    [Fact]
    public void NoShippingAssemblyInjectsInput()
    {
        string[] assemblies = Directory.GetFiles(AppContext.BaseDirectory, "HartsyInference.*.dll")
            .Where(p => !p.EndsWith(".Tests.dll", StringComparison.OrdinalIgnoreCase))
            .ToArray();
        string[] names = assemblies.Select(Path.GetFileName).ToArray()!;
        foreach (string shipping in ShippingAssemblies)
        {
            Assert.Contains(shipping, names);
        }
        List<string> found = assemblies.SelectMany(Scan).ToList();
        Assert.True(found.Count == 0, "Nothing that ships may drive a computer: " + string.Join("; ", found.Distinct()));
    }

    [Fact]
    public void TheStringScanFindsAnInputFunctionNamedAsAnArgument()
    {
        Assert.NotEmpty(ForbiddenStringHits(["SendInput"], "test"));
        Assert.NotEmpty(ForbiddenStringHits(["xdotool move 10 10"], "test"));
        Assert.Empty(ForbiddenStringHits(["Send a message to the user"], "test"));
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
        List<string> strings = [];
        UserStringHandle text = default;
        while ((text = reader.GetNextHandle(text)).IsNil is false)
        {
            strings.Add(reader.GetUserString(text));
        }
        found.AddRange(ForbiddenStringHits(strings, assembly));
        return found;
    }

    /// <summary>A string literal (the user-string heap, where a <c>ldstr</c> operand lives) that names an input function or tool. Input names are
    /// matched case-sensitively, as the Win32 and Quartz names are; tool names without case.</summary>
    private static List<string> ForbiddenStringHits(IEnumerable<string> strings, string assembly)
    {
        List<string> found = [];
        foreach (string value in strings)
        {
            foreach (string name in ForbiddenImports.Where(n => value.Contains(n, StringComparison.Ordinal)))
            {
                found.Add($"{assembly}: a string names {name}");
            }
            foreach (string tool in ForbiddenTools.Where(t => value.Contains(t, StringComparison.OrdinalIgnoreCase)))
            {
                found.Add($"{assembly}: a string names {tool}");
            }
        }
        return found;
    }
}
