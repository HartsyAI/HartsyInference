using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class KyutaiTtsHostProfileTests
{
    [Fact]
    public void DsmInventoryIncludesOnlyRetainedConversionsAndCodecReconstructions()
    {
        Header moshi = Moshi(DType.BF16), mimi = Mimi();
        KyutaiTtsHostProfile profile = Assert.IsType<KyutaiTtsHostProfile>(KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
        const long codebooks = 32L * 2048 * 256 * 4, splits = 8L * 3 * 512 * 512 * 4;
        Assert.Equal(7_324_532_736L + codebooks + splits, profile.OwnedBytes);
        Assert.Equal(profile.OwnedBytes, profile.LoadPeakBytes);
        Assert.Equal(moshi.Length + mimi.Length, profile.MappedBytes);
        Assert.Equal((0L, 0L), (profile.VoiceBytes, profile.DecodeCacheBytes));

        // DSM does not bind the encoder, and Moshi's demux uses the two output projections instead.
        mimi.Add("encoder.model.0.conv.conv.weight", DType.BF16, 64, 1, 7);
        moshi.Add("depformer_text_emb.low_rank.weight", DType.BF16, 1024, 128);
        KyutaiTtsHostProfile extended = Assert.IsType<KyutaiTtsHostProfile>(KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
        Assert.Equal(profile.OwnedBytes, extended.OwnedBytes);
        Assert.Equal(moshi.Length + mimi.Length, extended.MappedBytes);
    }

    [Fact]
    public void F32CopiesOnlySplitsFlattenedNormsAndCodebooks()
    {
        Header moshi = Moshi(DType.F32), mimi = Mimi();
        const long cross = 16L * 3 * 2048 * 2048;
        const long alphas = 33L * 2048 + 8L * 1024;
        const long depth = 4L * 11 * (4 * 1024 * 1024 + 4096 * 1024);
        const long codec = 32L * 2048 * 256 + 8L * 3 * 512 * 512;
        KyutaiTtsHostProfile profile = Assert.IsType<KyutaiTtsHostProfile>(KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
        Assert.Equal((cross + alphas + depth + codec) * 4, profile.OwnedBytes);

        // Half input projections persist. A half codebook sum widens only until its table is reconstructed.
        mimi.Add("quantizer.rvq_first.input_proj.weight", DType.F16, 256, 512, 1);
        mimi.Replace("quantizer.rvq_rest.vq.layers.30._codebook.embedding_sum", DType.F16, 2048, 256);
        KyutaiTtsHostProfile mixed = Assert.IsType<KyutaiTtsHostProfile>(KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
        Assert.Equal(profile.OwnedBytes + 256 * 512 * 4, mixed.OwnedBytes);
        Assert.Equal(mixed.OwnedBytes, mixed.LoadPeakBytes);
    }

    [Fact]
    public void UnsupportedLayoutsAndMalformedPayloadsCannotGetABudget()
    {
        Header moshi = Moshi(DType.BF16), mimi = Mimi();
        Dictionary<string, SafeTensorDescriptor> missing = new(moshi.Table);
        missing.Remove("linears.31.weight");
        Assert.Null(KyutaiTtsHostProfile.Read(missing, mimi.Table));
        mimi.Add("decoder.layers.0.conv.weight", DType.F32, 1024, 512, 7);
        Assert.Null(KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
        mimi = Mimi();
        moshi.Replace("depformer.layers.0.self_attn.in_proj_weight", DType.BF16, 3072, 1024);
        Assert.Null(KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
        moshi.Table["text_emb.weight"] = new SafeTensorDescriptor
        {
            Name = "text_emb.weight", DType = DType.BF16, Shape = new(8001, 2048), DataOffset = 1024, ByteLength = 0,
        };
        Assert.Throws<InvalidDataException>(() => KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
        // Alternative codecs may skip profiling, but the loader still reads the backbone.
        mimi.Add("encoder.layers.0.conv.weight", DType.F32, 64, 1, 7);
        mimi.Add("downsample.conv.weight", DType.F32, 512, 512, 4);
        Assert.Throws<InvalidDataException>(() => KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
        mimi.Table.Remove("quantizer.rvq_first.output_proj.weight");
        Assert.Throws<InvalidDataException>(() => KyutaiTtsHostProfile.Read(moshi.Table, mimi.Table));
    }

    [Fact]
    public void CrossProjectionAndDepthDecodingAreDisjointPeaks()
    {
        const long cross = 5L * 125 * 2048 * sizeof(float);
        const long shared = (1 + 2 * 16) * cross + 2048 * sizeof(float);
        const long self = 2L * 16 * 2048 * sizeof(float);
        const long depth = 2L * 4 * 1024 * 32 * sizeof(float);
        Assert.Equal(shared + 2 * cross, KyutaiTtsHostProfile.CacheBytes(125, 32));
        Assert.Equal(shared + 500 * self + depth, KyutaiTtsHostProfile.CacheBytes(125, 499));
        Assert.Equal((3L * 64 * 1920 + 2 * 512) * 62 * sizeof(float), KyutaiTtsHostProfile.CodecBytes(62));
        Assert.Throws<OverflowException>(() => KyutaiTtsHostProfile.CacheBytes(int.MaxValue, 32));
        Assert.Throws<ArgumentOutOfRangeException>(() => KyutaiTtsHostProfile.CacheBytes(1, 0));
    }

    [Fact]
    public void StreamingChargesNewRowsAndTheLargerOfHistoryCopyAndDecoder()
    {
        const long growth = 2L * 512 * 2 * 8 * sizeof(float);
        const long residual = (3L * 64 * 11520 + 2 * 64 + 32 * 11520 + 12 * 512) * sizeof(float);
        const long tails = (8L * 512 + 512 * 10 + 256 * 8 + 128 * 7 + 64 * 6) * sizeof(float);
        Assert.Equal(6 * growth + residual + tails, KyutaiTtsHostProfile.StreamChunkBytes(0, 6));
        Assert.Equal(6 * growth + residual, KyutaiTtsHostProfile.StreamChunkBytes(12, 6));
        // A one-frame tail after 480 frames re-copies 960 rows of one layer before freeing its old pair.
        const int previous = 960;
        const long append = (2L * 512 * previous + 5 * 2 * 512 + 2 * (previous + 2)) * sizeof(float);
        Assert.True(append > KyutaiTtsHostProfile.CodecBytes(1));
        Assert.Equal(growth + append, KyutaiTtsHostProfile.StreamChunkBytes(previous, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => KyutaiTtsHostProfile.StreamChunkBytes(-1, 1));
    }

    [Fact]
    public void VoiceRequiresF32ChannelsFirst()
    {
        Dictionary<string, SafeTensorDescriptor> empty = new()
        {
            ["speaker_wavs"] = new() { Name = "speaker_wavs", DType = DType.F32, Shape = new(1, 512, 125), DataOffset = 128, ByteLength = 0 },
        };
        Assert.Throws<InvalidDataException>(() => KyutaiTtsHostProfile.VoiceFrames(empty));
        string path = Path.GetTempFileName();
        try
        {
            Save(DType.F32, 512, 125);
            Assert.Equal(125, KyutaiTtsHostProfile.VoiceFrames(path));
            Save(DType.F16, 512, 125);
            Assert.Throws<InvalidDataException>(() => KyutaiTtsHostProfile.VoiceFrames(path));
            Save(DType.F32, 125, 512);
            Assert.Throws<InvalidDataException>(() => KyutaiTtsHostProfile.VoiceFrames(path));
        }
        finally { File.Delete(path); }

        void Save(DType type, int channels, int frames)
        {
            using Tensor tensor = new(new TensorShape(1, channels, frames), type);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["speaker_wavs"] = tensor });
        }
    }

    // Reproduce the DSM header geometry without creating multi-gigabyte weights.
    private static Header Moshi(DType type)
    {
        Header h = new();
        for (int i = 0; i < 16; i++)
        {
            string p = $"transformer.layers.{i}.";
            foreach (string key in new[] { "self_attn", "cross_attention" })
            {
                h.Add(p + key + ".in_proj_weight", type, 6144, 2048);
                h.Add(p + key + ".out_proj.weight", type, 2048, 2048);
            }
            h.Add(p + "norm1.alpha", type, 1, 1, 2048);
            h.Add(p + "norm2.alpha", type, 1, 1, 2048);
            h.Add(p + "norm_cross.weight", type, 2048);
            h.Add(p + "norm_cross.bias", type, 2048);
            h.Add(p + "gating.linear_in.weight", type, 11264, 2048);
            h.Add(p + "gating.linear_out.weight", type, 2048, 5632);
        }
        h.Add("out_norm.alpha", type, 1, 1, 2048);
        for (int i = 0; i < 4; i++)
        {
            string p = $"depformer.layers.{i}.";
            h.Add(p + "self_attn.in_proj_weight", type, 33792, 1024);
            h.Add(p + "self_attn.out_proj.weight", type, 11264, 1024);
            h.Add(p + "norm1.alpha", type, 1, 1, 1024);
            h.Add(p + "norm2.alpha", type, 1, 1, 1024);
            for (int j = 0; j < 11; j++)
            {
                h.Add(p + $"gating.{j}.linear_in.weight", type, 4096, 1024);
                h.Add(p + $"gating.{j}.linear_out.weight", type, 1024, 2048);
            }
        }
        for (int i = 0; i < 11; i++) h.Add($"depformer_in.{i}.weight", type, 1024, 2048);
        for (int i = 0; i < 32; i++)
        {
            h.Add($"emb.{i}.weight", type, 2049, 2048);
            h.Add($"linears.{i}.weight", type, 2048, 1024);
            if (i == 31) break;
            h.Add($"depformer_emb.{i}.weight", type, 2049, 128);
            h.Add($"depformer_emb.{i}.low_rank.weight", type, 1024, 128);
        }
        h.Add("text_emb.weight", type, 8001, 2048);
        h.Add("text_linear.weight", type, 8000, 2048);
        h.Add("depformer_text_emb.weight", type, 8001, 128);
        for (int i = 1; i <= 2; i++)
        {
            h.Add($"text_emb.out{i}.weight", type, 2048, 2048);
            h.Add($"depformer_text_emb.out{i}.weight", type, 1024, 128);
        }
        const string Prefix = "condition_provider.conditioners.";
        h.Add(Prefix + "cfg.embed.weight", DType.F32, 8, 16);
        h.Add(Prefix + "cfg.output_proj.weight", DType.F32, 2048, 16);
        h.Add(Prefix + "control.embed.weight", DType.F32, 2, 2048);
        h.Add(Prefix + "control.output_proj.weight", DType.F32, 2048, 2048);
        h.Add(Prefix + "speaker_wavs.output_proj.weight", DType.F32, 2048, 512);
        h.Add(Prefix + "speaker_wavs.learnt_padding", DType.F32, 1, 1, 2048);
        return h;
    }

    private static Header Mimi()
    {
        Header h = new();
        for (int i = 0; i < 32; i++)
        {
            string p = i == 0 ? "quantizer.rvq_first.vq.layers.0." : $"quantizer.rvq_rest.vq.layers.{i - 1}.";
            h.Add(p + "_codebook.embedding_sum", DType.F32, 2048, 256);
            h.Add(p + "_codebook.cluster_usage", DType.F32, 2048);
        }
        h.Add("quantizer.rvq_first.output_proj.weight", DType.F32, 512, 256, 1);
        h.Add("quantizer.rvq_rest.output_proj.weight", DType.F32, 512, 256, 1);
        for (int i = 0; i < 8; i++)
        {
            string p = $"decoder_transformer.transformer.layers.{i}.";
            foreach (string v in new[] { "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "layer_scale_1.scale", "layer_scale_2.scale" })
                h.Add(p + v, DType.F32, 512);
            h.Add(p + "self_attn.in_proj_weight", DType.F32, 1536, 512);
            h.Add(p + "self_attn.out_proj.weight", DType.F32, 512, 512);
            h.Add(p + "linear1.weight", DType.F32, 2048, 512);
            h.Add(p + "linear2.weight", DType.F32, 512, 2048);
        }
        Conv("0", 1024, 512, 7);
        foreach ((int slot, int width, int kernel) in new[] { (2, 512, 16), (5, 256, 12), (8, 128, 10), (11, 64, 8) })
        {
            Conv($"{slot}", width * 2, width, kernel, transpose: true);
            Conv($"{slot + 1}.block.1", width / 2, width, 3);
            Conv($"{slot + 1}.block.3", width, width / 2, 1);
        }
        Conv("14", 1, 64, 3);
        h.Add("upsample.convtr.convtr.convtr.weight", DType.F32, 512, 1, 4);
        return h;

        void Conv(string name, int rows, int cols, int kernel, bool transpose = false)
        {
            string p = $"decoder.model.{name}." + (transpose ? "convtr.convtr." : "conv.conv.");
            h.Add(p + "weight", DType.F32, rows, cols, kernel);
            h.Add(p + "bias", DType.F32, transpose ? cols : rows);
        }
    }

    private sealed class Header
    {
        internal Dictionary<string, SafeTensorDescriptor> Table { get; } = new();
        internal long Length { get; private set; } = 65536;

        internal void Add(string name, DType type, params long[] dims)
        {
            TensorShape shape = new(dims);
            long bytes = type.ComputeByteCount(shape.ElementCount);
            Table.Add(name, new SafeTensorDescriptor
            {
                Name = name, DType = type, Shape = shape, DataOffset = Length, ByteLength = bytes,
            });
            Length += bytes;
        }

        internal void Replace(string name, DType type, params long[] dims)
        {
            Table.Remove(name);
            Add(name, type, dims);
        }
    }
}
