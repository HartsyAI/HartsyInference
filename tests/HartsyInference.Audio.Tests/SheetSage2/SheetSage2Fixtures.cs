using System.Text.Json;

namespace HartsyInference.Audio.Tests.SheetSage2;

/// <summary>Locates the committed SheetSage2 reference fixtures in the source tree; a missing file fails the test that reads it.</summary>
internal static class SheetSage2Fixtures
{
    private const string Folder = "sheetsage2_reference";

    public static string FilePath(params string[] parts)
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "tests", "python-reference", Folder)))
        {
            dir = dir.Parent;
        }
        if (dir is null) throw new DirectoryNotFoundException($"tests/python-reference/{Folder} was not found above {AppContext.BaseDirectory}.");
        string path = Path.Combine([dir.FullName, "tests", "python-reference", Folder, .. parts]);
        if (!File.Exists(path)) throw new FileNotFoundException("A committed reference fixture is missing.", path);
        return path;
    }

    public static string ReadText(params string[] parts) => File.ReadAllText(FilePath(parts));

    public static JsonElement ReadJson(params string[] parts) => JsonDocument.Parse(ReadText(parts)).RootElement.Clone();
}
