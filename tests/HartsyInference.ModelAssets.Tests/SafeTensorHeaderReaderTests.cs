using System.Text;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

public sealed class SafeTensorHeaderReaderTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MalformedReplacementReleasesBothFilesAndAllowsAnotherLoad(bool owned)
    {
        DirectoryInfo directory = Directory.CreateTempSubdirectory("safetensors-replace-");
        try
        {
            string valid = Path.Combine(directory.FullName, ".", "good.safetensors");
            string invalid = Path.Combine(directory.FullName, "bad.safetensors");
            WriteWeight(valid);
            File.WriteAllBytes(invalid, [2, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'!']);

            using SafeTensorsLoader loader = new();
            loader.Load(valid);
            Assert.Equal(valid, loader.FilePath);
            Assert.Equal("before", loader.Metadata!["stage"]);
            Assert.Single(loader.Descriptors);
            if (owned)
            {
                using FileStream source = File.OpenRead(invalid);
                Assert.Throws<HartsyInferenceException>(() => loader.LoadOwned(source));
                Assert.False(source.CanRead);
            }
            else
            {
                Assert.Throws<HartsyInferenceException>(() => loader.Load(invalid));
            }
            AssertEmpty(loader);

            string moved = Path.Combine(directory.FullName, "moved.safetensors");
            File.Move(invalid, moved);
            using (FileStream reopened = File.Open(moved, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
            {
                Assert.Equal(10L, reopened.Length);
            }
            File.Delete(moved);
            File.Move(valid, moved);
            loader.Load(moved);
            Assert.Equal(moved, loader.FilePath);
            using Tensor restored = loader.GetTensor("weight");
            Assert.Equal(7f, restored.AsReadOnlySpan<float>()[0]);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void FailedOpenOrMappingLeavesNoOldViewsAndDisposedLoaderClosesIncomingStream()
    {
        string path = Path.GetTempFileName();
        try
        {
            WriteWeight(path);
            using SafeTensorsLoader loader = new();
            using FileStream previous = File.OpenRead(path);
            loader.LoadOwned(previous);
            Assert.Throws<FileNotFoundException>(() => loader.Load(path + ".missing"));
            Assert.False(previous.CanRead);
            AssertEmpty(loader);

            loader.Load(path);
            Assert.Throws<ObjectDisposedException>(() => loader.LoadOwned(previous));
            AssertEmpty(loader);
            using FileStream incoming = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.None);
            loader.Dispose();
            Assert.Throws<ObjectDisposedException>(() => loader.LoadOwned(incoming));
            Assert.False(incoming.CanRead);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void WriteWeight(string path)
    {
        using Tensor weight = new(new TensorShape(1), DType.F32);
        weight.AsSpan<float>()[0] = 7f;
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["weight"] = weight },
            new Dictionary<string, string> { ["stage"] = "before" });
    }

    private static void AssertEmpty(SafeTensorsLoader loader)
    {
        Assert.Empty(loader.Descriptors);
        Assert.Null(loader.Metadata);
        Assert.Empty(loader.FilePath);
        Assert.Empty(loader.GetAllTensors());
        Assert.Throws<InvalidOperationException>(() => loader.GetTensor("weight"));
    }

    [Fact]
    public void InspectionBorrowsTheOriginalFileAndMappingTakesOwnershipAfterReplacement()
    {
        DirectoryInfo directory = Directory.CreateTempSubdirectory("verified-safetensors-");
        try
        {
            string path = Path.Combine(directory.FullName, "source.safetensors");
            using Tensor weight = new(new TensorShape(1), DType.F32);
            weight.AsSpan<float>()[0] = 3.5f;
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["weight"] = weight });
            using FileStream source = new(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            source.Position = source.Length;
            File.Move(path, path + ".verified");
            File.WriteAllBytes(path, [1, 2, 3]);

            SafeTensorHeader header = SafeTensorHeaderReader.Read(source);
            Assert.Equal("weight", Assert.Single(header.Tensors).Key);
            Assert.Equal(source.Length, source.Position);
            using (SafeTensorsLoader loader = new())
            {
                loader.LoadOwned(source);
                Assert.True(source.CanRead);
                using Tensor restored = loader.GetTensor("weight");
                Assert.Equal(3.5f, restored.AsReadOnlySpan<float>()[0]);
            }
            Assert.False(source.CanRead);
            Assert.Throws<ObjectDisposedException>(() => SafeTensorHeaderReader.Read(source));
            using SafeTensorsLoader retry = new();
            Assert.Throws<ObjectDisposedException>(() => retry.LoadOwned(source));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void InvalidHeaderClosesOnlyAnOwnedStream()
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, [1, 2, 3]);
            using FileStream source = File.OpenRead(path);
            Assert.Throws<HartsyInferenceException>(() => SafeTensorHeaderReader.Read(source));
            Assert.True(source.CanRead);
            using SafeTensorsLoader loader = new();
            Assert.Throws<HartsyInferenceException>(() => loader.LoadOwned(source));
            Assert.False(source.CanRead);
            using FileStream reopened = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        }
        finally
        {
            File.Delete(path);
        }
    }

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
