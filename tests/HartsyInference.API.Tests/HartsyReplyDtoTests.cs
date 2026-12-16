using System.Text.Json;
using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Tests;

/// <summary>A reply that was cleaned before it was returned carries the reply as written and the lines naming what was removed; a reply returned as written
/// carries neither, so an ordinary chat response is unchanged.</summary>
public sealed class HartsyReplyDtoTests
{
    [Fact]
    public void AReplyReturnedAsWrittenHasNoDto() => Assert.Null(HartsyReplyDto.From(null, null));

    [Fact]
    public void AnEmptyRemovedListWithNoRawTextHasNoDto() => Assert.Null(HartsyReplyDto.From(null, []));

    [Fact]
    public void ACleanedReplyCarriesTheRawTextAndWhatWasRemoved()
    {
        HartsyReplyDto dto = HartsyReplyDto.From("<svg><script/></svg>", ["<script> element"])!;

        string json = JsonSerializer.Serialize(dto);

        Assert.Contains("\"raw_text\":\"\\u003Csvg\\u003E", json, StringComparison.Ordinal);
        Assert.Contains("\"removed\":[\"\\u003Cscript\\u003E element\"]", json, StringComparison.Ordinal);
    }

    [Fact]
    public void TheResponseOmitsTheFieldWhenThereIsNoDto()
    {
        ChatCompletionResponse response = new()
        {
            Id = "x", Created = 1, Model = "m", Choices = [], Usage = ChatUsage.From(new TextUsage(1, 1, 0)),
        };

        Assert.DoesNotContain("hartsy_reply", JsonSerializer.Serialize(response), StringComparison.Ordinal);
        Assert.Contains("hartsy_reply", JsonSerializer.Serialize(new ChatCompletionResponse
        {
            Id = "x", Created = 1, Model = "m", Choices = [], Usage = ChatUsage.From(new TextUsage(1, 1, 0)),
            HartsyReply = HartsyReplyDto.From("r", []),
        }), StringComparison.Ordinal);
    }
}
