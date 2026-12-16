using System.ComponentModel;
using System.Reflection;
using Spectre.Console;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>Spectre renders every option and command description as markup, so a literal <c>[word]</c> in one crashes <c>--help</c> with
/// "Could not find color or style". Every description in the CLI must parse; a literal bracket is written <c>[[</c> / <c>]]</c>.</summary>
public sealed class HelpMarkupTests
{
    [Fact]
    public void EveryDescription_ParsesAsMarkup()
    {
        List<string> broken = [];
        foreach (Type type in typeof(Program).Assembly.GetTypes())
        {
            Check(type, type.GetCustomAttribute<DescriptionAttribute>(), broken);
            foreach (MemberInfo member in type.GetMembers(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly))
                Check(member, member.GetCustomAttribute<DescriptionAttribute>(), broken);
        }
        Assert.True(broken.Count == 0, "Descriptions that are not valid Spectre markup:\n" + string.Join("\n", broken));
    }

    private static void Check(MemberInfo owner, DescriptionAttribute? description, List<string> broken)
    {
        if (description is null) return;
        try
        {
            _ = new Markup(description.Description);
        }
        catch (InvalidOperationException ex)
        {
            broken.Add($"{owner.DeclaringType?.Name ?? owner.Name}.{owner.Name}: {ex.Message} ({description.Description})");
        }
    }
}
