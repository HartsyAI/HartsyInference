using HartsyInference.Cli.Commands;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>hartsy score</c>: exit codes, the refusal to overwrite, and the output bytes. <c>budget</c> needs a loaded model; only its argument handling is covered.</summary>
public sealed class ScoreCommandTests : IDisposable
{
    private const string Good = "X:1\r\nT:\r\nM:4/4\r\nL:1/32\r\nQ:1/4=88\r\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\r\n"
        + "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\r\nK:C\r\n% verse\r\nV: Vocal\r\n\"C\"C32|\r\nV: Ins\r\nZ|\r\n";

    private readonly string _dir = Directory.CreateTempSubdirectory("score-cli").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Write(string name, string text)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, new System.Text.UTF8Encoding(false).GetBytes(text));
        return path;
    }

    private static CommandContext Context() => null!;

    [Fact]
    public void Validate_ExitsZeroForAValidScore_AndOneForAnInvalidOne()
    {
        ScoreValidateCommand command = new();
        Assert.Equal(0, command.Execute(Context(), new ScoreValidateCommand.Settings { File = Write("good.abc", Good) }));
        Assert.Equal(1, command.Execute(Context(), new ScoreValidateCommand.Settings { File = Write("bad.abc", Good.Replace("C32", "C16")) }));
        Assert.Equal(1, command.Execute(Context(), new ScoreValidateCommand.Settings { File = Path.Combine(_dir, "missing.abc") }));
    }

    [Fact]
    public void Validate_RefusesAFileWithAByteOrderMark()
        => Assert.Equal(1, new ScoreValidateCommand().Execute(Context(), new ScoreValidateCommand.Settings { File = Write("bom.abc", "\ufeff" + Good) }));

    [Fact]
    public void StripChords_WritesTheBytesOfTheSourceMinusTheChords_AndNeverOverwrites()
    {
        string source = Write("in.abc", Good);
        string output = Path.Combine(_dir, "out.abc");
        ScoreStripChordsCommand command = new();
        Assert.Equal(0, command.Execute(Context(), new ScoreStripChordsCommand.Settings { File = source, Out = output }));
        Assert.Equal(new System.Text.UTF8Encoding(false).GetBytes(Good.Replace("\"C\"", "")), File.ReadAllBytes(output));
        Assert.Equal(1, command.Execute(Context(), new ScoreStripChordsCommand.Settings { File = source, Out = output }));
        Assert.Equal(0, command.Execute(Context(), new ScoreStripChordsCommand.Settings { File = source, Out = output, Overwrite = true }));
        Assert.Equal(1, command.Execute(Context(), new ScoreStripChordsCommand.Settings { File = source, Out = source, Overwrite = true }));
        Assert.Equal(Good, File.ReadAllText(source));
    }

    [Fact]
    public void Instrumental_WritesTheScore_AndRefusesAnOverlapUnderThatPolicy()
    {
        string source = Write("in.abc", Good.Replace("Z|", "E32|"));
        string output = Path.Combine(_dir, "ins.abc");
        ScoreInstrumentalCommand command = new();
        Assert.Equal(1, command.Execute(Context(), new ScoreInstrumentalCommand.Settings { File = source, Out = output, Overlap = "error" }));
        Assert.False(File.Exists(output));
        Assert.Equal(0, command.Execute(Context(), new ScoreInstrumentalCommand.Settings { File = source, Out = output, DropChords = true }));
        Assert.DoesNotContain("\"C\"", File.ReadAllText(output));
        Assert.Equal(1, command.Execute(Context(), new ScoreInstrumentalCommand.Settings { File = source, Out = output, Overlap = "sideways" }));
    }

    [Fact]
    public void Compare_ExitsOneForADifference_AndZeroWhenOnlyTheTempoChangesAndThatIsAllowed()
    {
        string a = Write("a.abc", Good);
        string b = Write("b.abc", Good.Replace("C32", "D32"));
        string c = Write("c.abc", Good.Replace("=88", "=80"));
        ScoreCompareCommand command = new();
        Assert.Equal(0, command.Execute(Context(), new ScoreCompareCommand.Settings { Before = a, After = a }));
        Assert.Equal(1, command.Execute(Context(), new ScoreCompareCommand.Settings { Before = a, After = b }));
        Assert.Equal(1, command.Execute(Context(), new ScoreCompareCommand.Settings { Before = a, After = c }));
        Assert.Equal(0, command.Execute(Context(), new ScoreCompareCommand.Settings { Before = a, After = c, AllowTempoChange = true }));
        Assert.Equal(1, command.Execute(Context(), new ScoreCompareCommand.Settings { Before = a, After = c, Voice = "bass" }));
    }

    [Theory]
    [InlineData("1")]
    [InlineData("vocal,ins")]
    public void OptionNames_AreReadStrictly(string name)
    {
        string source = Write("in.abc", Good);
        string output = Path.Combine(_dir, "o.abc");
        Assert.Equal(1, new ScoreStripChordsCommand().Execute(Context(), new ScoreStripChordsCommand.Settings { File = source, Out = output, KeepVoice = name }));
        Assert.Equal(1, new ScoreInstrumentalCommand().Execute(Context(), new ScoreInstrumentalCommand.Settings { File = source, Out = output, Overlap = name }));
        Assert.Equal(1, new ScoreCompareCommand().Execute(Context(), new ScoreCompareCommand.Settings { Before = source, After = source, Voice = name }));
        Assert.False(File.Exists(output));
    }

    [Fact]
    public void TheSourceIsNotOverwrittenUnderAnotherSpellingOfItsPath()
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsMacOS()) return;
        string source = Write("Song.abc", Good);
        string other = Path.Combine(_dir, "song.abc");
        Assert.Equal(1, new ScoreStripChordsCommand().Execute(Context(), new ScoreStripChordsCommand.Settings { File = source, Out = other, Overwrite = true }));
        Assert.Equal(Good, File.ReadAllText(source));
    }

    [Fact]
    public void Budget_RefusesAMissingScoreFileBeforeLoadingAnything()
        => Assert.Equal(1, new ScoreBudgetCommand().Execute(Context(), new ScoreBudgetCommand.Settings { File = Path.Combine(_dir, "none.abc") }));
}
