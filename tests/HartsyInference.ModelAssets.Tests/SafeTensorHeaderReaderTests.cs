using System.Text;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

public sealed class SafeTensorHeaderReaderTests
{
    private static SafeTensorHeader Parse(string metadata, int dataBytes = 5)
    {
        byte[] json = Encoding.UTF8.GetBytes($$"""
            {
                "__metadata__": {{metadata}},
                "state": {"dtype":"F32","shape":[1],"data_offsets":[0,4]},
                "ready": {"dtype":"BOOL","shape":[1],"data_offsets":[4,5]}
            }
            """);
        return SafeTensorHeaderReader.Parse(json, json.Length, 8 + json.Length + dataBytes, "state.safetensors");
    }

    [Fact]
    public void NullMetadataLeavesTheStateTensorsIntact()
    {
        SafeTensorHeader header = Parse("null");
        Assert.Null(header.Metadata);
        Assert.Equal(2, header.Tensors.Count);
        Assert.Equal(DType.F32, header.Tensors["state"].DType);
        Assert.Equal(DType.Bool, header.Tensors["ready"].DType);
        Assert.Equal(header.DataStart + 4, header.Tensors["ready"].DataOffset);
    }

    [Fact]
    public void NullMetadataStillRejectsATruncatedTensor()
    {
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => Parse("null", dataBytes: 4));
        Assert.Contains("Tensor 'ready'", error.Message);
    }

    [Theory]
    [InlineData("[]")]
    [InlineData("\"null\"")]
    [InlineData("false")]
    [InlineData("0")]
    public void NonNullMetadataMustBeAnObject(string metadata)
    {
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => Parse(metadata));
        Assert.Contains("__metadata__ is not an object", error.Message);
    }
}
