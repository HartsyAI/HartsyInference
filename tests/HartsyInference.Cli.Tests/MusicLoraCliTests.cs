using System.Reflection;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Requests;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>music --lora</c> and <c>--lora-weight</c>: the same options as <c>image</c> and <c>video</c>, filled through the one helper, and
/// reaching the request the engine gets.</summary>
public sealed class MusicLoraCliTests
{
    private static readonly Type[] _commands = [typeof(MusicCommand.Settings), typeof(ImageCommand.Settings), typeof(VideoCommand.Settings)];

    [Fact]
    public void EveryGenerationCommandHasTheSameTwoLoraOptionsInItsHelp()
    {
        foreach (Type settings in _commands)
        {
            string[] options = [.. settings.GetProperties().SelectMany(p => p.GetCustomAttributes<CommandOptionAttribute>()).SelectMany(a => a.LongNames)];
            Assert.Contains("lora", options);
            Assert.Contains("lora-weight", options);
            Assert.NotNull(settings.GetProperty("Loras")!.GetCustomAttribute<System.ComponentModel.DescriptionAttribute>());
            Assert.NotNull(settings.GetProperty("LoraWeights")!.GetCustomAttribute<System.ComponentModel.DescriptionAttribute>());
        }
        // Only those two LoRA options: no text-encoder strength option, as image has none.
        Assert.Equal(["lora", "lora-weight"], typeof(MusicCommand.Settings).GetProperties()
            .SelectMany(p => p.GetCustomAttributes<CommandOptionAttribute>()).SelectMany(a => a.LongNames)
            .Where(n => n.Contains("lora", StringComparison.Ordinal)).Order(StringComparer.Ordinal));
    }

    [Fact]
    public void TheMusicRequestGetsOneEntryPerLoraWithItsPositionalWeightAndOneByDefault()
    {
        ParamState parameters = new(Modality.Music);
        parameters.PutLoras(["folk", "C:/loras/rock.safetensors", "jazz"], [0.5, 1.25]);

        MusicRequest request = GenerationDispatch.BuildMusicRequest("la", parameters);

        Assert.NotNull(request.Loras);
        Assert.Equal(["folk", "C:/loras/rock.safetensors", "jazz"], request.Loras!.Entries.Select(e => e.Model));
        Assert.Equal([0.5, 1.25, 1.0], request.Loras.Entries.Select(e => e.Weight));
        Assert.All(request.Loras.Entries, e => Assert.Null(e.TextEncoderWeight));
    }

    [Fact]
    public void ARequestWithoutLorasHasNone()
    {
        ParamState parameters = new(Modality.Music);
        parameters.PutLoras(null, null);
        parameters.PutLoras([], [1.0]);

        Assert.Null(GenerationDispatch.BuildMusicRequest("la", parameters).Loras);
    }
}
