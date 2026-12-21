using HartsyInference.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>hartsy score</c> through the registration in <c>Program.Main</c>, with StrictParsing on: every option each subcommand declares is accepted,
/// and one that no subcommand declares is refused.</summary>
public sealed class ScoreRegistrationTests : IDisposable
{
    private const string Good = "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=88\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n"
        + "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:C\n% verse\nV: Vocal\n\"C\"C32|\nV: Ins\nZ|\n";

    private readonly string _dir = Directory.CreateTempSubdirectory("score-registration").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Score(string name = "in.abc")
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllText(path, Good);
        return path;
    }

    [Fact]
    public void Validate_AcceptsItsOptions()
    {
        string file = Score();
        Assert.Equal(0, Program.Main(["score", "validate", file]));
        Assert.Equal(0, Program.Main(["score", "validate", file, "--json"]));
    }

    [Fact]
    public void StripChords_AcceptsItsOptions()
    {
        string file = Score();
        string output = Path.Combine(_dir, "out.abc");
        Assert.Equal(0, Program.Main(["score", "strip-chords", file, "-o", output, "--keep-voice", "vocal"]));
        Assert.Equal(0, Program.Main(["score", "strip-chords", file, "--out", output, "--keep-voice", "ins", "--overwrite"]));
        Assert.Equal(1, Program.Main(["score", "strip-chords", file, "-o", output]));
    }

    [Fact]
    public void Instrumental_AcceptsItsOptions()
    {
        string file = Score();
        string output = Path.Combine(_dir, "ins.abc");
        Assert.Equal(0, Program.Main(["score", "instrumental", file, "-o", output, "--overlap", "error", "--drop-chords", "--json"]));
        Assert.Equal(0, Program.Main(["score", "instrumental", file, "--out", output, "--overlap", "vocal", "--overwrite"]));
    }

    [Fact]
    public void Compare_AcceptsItsOptions()
    {
        string file = Score();
        string other = Score("other.abc");
        Assert.Equal(0, Program.Main(["score", "compare", file, other, "--voice", "ins", "--allow-tempo-change", "--json"]));
        Assert.Equal(0, Program.Main(["score", "compare", file, other, "--voice", "both"]));
    }

    [Fact]
    public void Budget_AcceptsItsOptions_AndRefusesTheMissingFileItself()
    {
        // Exit code 1 is the command's own refusal; a parser refusal of an option would be -1.
        Assert.Equal(1, Program.Main(["score", "budget", Path.Combine(_dir, "none.abc"), "-m", "yue2", "--model-path", _dir, "-b", "cpu",
            "--lyrics", "la", "-g", "pop", "-d", "30", "--cot", "melody", "--json"]));
    }

    [Fact]
    public void AnOptionNoSubcommandDeclares_IsRefusedByTheParser()
    {
        string file = Score();
        Assert.Equal(-1, Program.Main(["score", "validate", file, "--bogus"]));
        Assert.Equal(-1, Program.Main(["score", "compare", file, file, "--keep-voice", "ins"]));
        Assert.Equal(-1, Program.Main(["score", "nothing", file]));
    }
}
