using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Engine;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>text --messages-file</c>: a multi-turn conversation in OpenAI's message shape, read into the engine's request.</summary>
public sealed class MessagesFileTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("hartsy-messages-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Write(string json, string name = "chat.json")
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllText(path, json);
        return path;
    }

    private string WritePng(string name)
    {
        File.WriteAllBytes(Path.Combine(_dir, name), PngEncoder.Encode(new byte[2 * 3 * 3], 2, 3));
        return name;
    }

    [Fact]
    public void AnArrayOfTurnsKeepsItsRolesAndTextAndTheLastPromptJoinsAsAUserTurn()
    {
        string file = Write("""
            [{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."}]
            """);
        (IReadOnlyList<TextMessage> messages, IReadOnlyList<ToolDefinition>? tools) = MessagesFile.Load(file, "And now?");

        Assert.Null(tools);
        Assert.Equal([TextRole.System, TextRole.User, TextRole.Assistant, TextRole.User], messages.Select(m => m.Role));
        Assert.Equal(["Be brief.", "Hi", "Hello.", "And now?"], messages.Select(m => m.Content));
    }

    [Fact]
    public void ToolCallsToolResultsAndToolDefinitionsComeThrough()
    {
        string file = Write("""
            {"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],
             "messages":[{"role":"user","content":"Weather in Rome?"},
               {"role":"assistant","content":null,"reasoning_content":"call it","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},
               {"role":"tool","tool_call_id":"call_1","name":"get_weather","content":"sunny"}]}
            """);
        (IReadOnlyList<TextMessage> messages, IReadOnlyList<ToolDefinition>? tools) = MessagesFile.Load(file, null);

        ToolDefinition tool = Assert.Single(tools!);
        Assert.Equal(("get_weather", "Weather"), (tool.Name, tool.Description));
        Assert.Contains("\"city\"", tool.JsonSchema, StringComparison.Ordinal);
        NativeToolCall call = Assert.Single(messages[1].ToolCalls!);
        Assert.Equal(("call_1", "get_weather", "{\"city\":\"Rome\"}"), (call.Id, call.Name, call.Arguments));
        Assert.Equal(("call it", ""), (messages[1].ReasoningContent, messages[1].Content));
        Assert.Equal((TextRole.Tool, "call_1", "get_weather", "sunny"), (messages[2].Role, messages[2].ToolCallId, messages[2].Name,
            messages[2].Content));
    }

    [Fact]
    public void AnImagePartReadsAPathBesideTheFileOrADataUri()
    {
        string png = WritePng("pic.png");
        string dataUri = "data:image/png;base64," + Convert.ToBase64String(PngEncoder.Encode(new byte[4 * 4 * 3], 4, 4));
        string file = Write($$$"""
            [{"role":"user","content":[{"type":"text","text":"What is "},{"type":"text","text":"this?"},{"type":"image_url","image_url":{"url":"{{{png}}}"}},{"type":"image_url","image_url":{"url":"{{{dataUri}}}"}}]}]
            """);
        TextMessage message = Assert.Single(MessagesFile.Load(file, null).Messages);

        Assert.Equal("What is this?", message.Content);
        Assert.Equal([13, 13], message.ImageTextOffsets);
        Assert.Equal([(2, 3), (4, 4)], message.Images!.Select(i => (i.Width, i.Height)));
    }

    [Fact]
    public void ADataUriImageIsReadUprightWithItsAlpha()
    {
        string dataUri = "data:image/png;base64," + Convert.ToBase64String(TestPngBuilder.RotatedTransparentPage());
        string file = Write($$$"""
            [{"role":"user","content":[{"type":"text","text":"Trace"},{"type":"image_url","image_url":{"url":"{{{dataUri}}}"}}]}]
            """);

        ImageData image = Assert.Single(Assert.Single(MessagesFile.Load(file, null).Messages).Images!);

        Assert.Equal((1, 2), (image.Width, image.Height));
        Assert.Equal(new byte[] { 255, 128 }, image.Alpha);
    }

    [Theory]
    [InlineData("""[{"role":"robot","content":"x"}]""", "role 'robot'")]
    [InlineData("""[{"content":"x"}]""", "no 'role'")]
    [InlineData("""[{"role":"user","content":[{"type":"video_url","video_url":{"url":"x"}}]}]""", "type 'video_url'")]
    [InlineData("""[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]""", "is remote")]
    [InlineData("""[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png,AAAA"}}]}]""", "must be base64")]
    [InlineData("""[{"role":"user","content":5}]""", "neither a string nor an array")]
    [InlineData("""[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]""", "ends with the assistant role's turn")]
    [InlineData("""[]""", "holds no messages")]
    [InlineData("""{"tools":[]}""", "without a 'messages' array")]
    [InlineData("""{not json""", "not valid JSON")]
    public void AnythingTheCliCannotSendIsRefusedByName(string json, string expected)
    {
        ArgumentException refused = Assert.Throws<ArgumentException>(() => MessagesFile.Load(Write(json), null));
        Assert.Contains(expected, refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AMissingFileOrImageIsNamed()
    {
        Assert.Throws<FileNotFoundException>(() => MessagesFile.Load(Path.Combine(_dir, "nope.json"), null));
        string file = Write("""[{"role":"user","content":[{"type":"image_url","image_url":{"url":"gone.png"}}]}]""");
        Assert.Contains("gone.png", Assert.Throws<FileNotFoundException>(() => MessagesFile.Load(file, null)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ACallingOptionThatAttachesToOnePromptIsRefusedWithAConversation()
    {
        string file = Write("""[{"role":"user","content":"hi"}]""");
        Assert.Null(TextCommand.MessagesFileConflict(new TextCommand.Settings { MessagesFile = file }));
        Assert.Null(TextCommand.MessagesFileConflict(new TextCommand.Settings()));
        foreach (TextCommand.Settings settings in new TextCommand.Settings[]
        {
            new() { MessagesFile = file, Image = ["a.png"] },
            new() { MessagesFile = file, Video = "a.mp4" },
            new() { MessagesFile = file, FramesDir = "frames" },
            new() { MessagesFile = file, Realtime = true },
            new() { MessagesFile = file, TeacherForce = "scores.tsv" },
        })
        {
            Assert.Contains("--messages-file cannot be combined with", TextCommand.MessagesFileConflict(settings), StringComparison.Ordinal);
        }
        Assert.Contains("not found", TextCommand.MessagesFileConflict(new TextCommand.Settings { MessagesFile = Path.Combine(_dir,
            "none.json") }), StringComparison.Ordinal);
    }

    [Fact]
    public void AQuotedPathWithSpacesAroundItIsTheFileItNames()
    {
        string file = Write("""[{"role":"user","content":"hi"}]""");
        string quoted = $"  \"{file}\" ";
        Assert.Null(TextCommand.MessagesFileConflict(new TextCommand.Settings { MessagesFile = quoted }));
        Assert.Equal("hi", MessagesFile.Load(quoted, null).Messages[0].Content);
    }

    [Fact]
    public void ADeveloperTurnIsASystemTurn_AsOnTheApi()
    {
        string file = Write("""[{"role":"developer","content":"Be brief."},{"role":"user","content":"Hi"}]""");
        Assert.Equal([TextRole.System, TextRole.User], MessagesFile.Load(file, null).Messages.Select(m => m.Role));
    }
}
