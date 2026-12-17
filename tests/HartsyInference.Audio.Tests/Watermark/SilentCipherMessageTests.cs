using HartsyInference.Audio.Watermark.SilentCipher;
using Xunit;

namespace HartsyInference.Audio.Tests.Watermark;

/// <summary>The payload-to-symbols mapping and the settings file, with no model.</summary>
public sealed class SilentCipherMessageTests
{
    private static readonly byte[] IrodoriPayload = [73, 82, 68, 84, 83];   // "IRDTS"

    [Fact]
    public void Encode_CutsBytesIntoTwoBitSymbolsMostSignificantFirst_ShiftedByOne_AndEndsWithZero()
    {
        // 73 = 0b01001001 -> 01 00 10 01 -> 1 0 2 1, shifted: 2 1 3 2.
        int[] row = SilentCipherMessage.Encode(IrodoriPayload);
        Assert.Equal(21, row.Length);
        Assert.Equal([2, 1, 3, 2], row[..4]);
        Assert.Equal(0, row[^1]);
        Assert.DoesNotContain(0, row[..^1]);
    }

    [Fact]
    public void Decode_ReadsBackThePayload_FromTheRowAsIs()
    {
        Assert.Equal(IrodoriPayload, SilentCipherMessage.Decode(SilentCipherMessage.Encode(IrodoriPayload)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(13)]
    [InlineData(20)]
    public void Decode_ReadsBackThePayload_WhenTheRowStartsAtAnyFrame(int offset)
    {
        // A clip cut mid-way starts the repeating row at another symbol; the terminator tells where the payload begins.
        int[] row = SilentCipherMessage.Encode(IrodoriPayload);
        int[] rotated = [.. row.Skip(offset), .. row.Take(offset)];
        Assert.Equal(IrodoriPayload, SilentCipherMessage.Decode(rotated));
    }

    [Fact]
    public void Decode_ReturnsNull_WithoutATerminator_OrWithAnotherZero()
    {
        Assert.Null(SilentCipherMessage.Decode(Enumerable.Repeat(2, 21).ToArray()));
        int[] row = SilentCipherMessage.Encode(IrodoriPayload);
        row[3] = 0;   // a second zero before the end: not a payload
        Assert.Null(SilentCipherMessage.Decode(row.Skip(5).Concat(row.Take(5)).ToArray()));
    }

    [Fact]
    public void SymbolAt_RepeatsTheRowAlongTime()
    {
        int[] row = SilentCipherMessage.Encode(IrodoriPayload);
        for (int t = 0; t < 70; t++) Assert.Equal(row[t % 21], SilentCipherMessage.SymbolAt(row, t));
    }

    private const string RealHparams = """
        AUDIO_LEN: 12
        HOP_LENGTH: 2048
        N_FFT: 4096
        SR: 44100
        dec_c_n_layers: 4
        enc_n_layers: 3
        ensure_constrained_message: false
        ensure_negative_message: true
        frame_level_normalization: false
        message_band_size: 1024
        message_dim: 5
        message_len: 21
        message_sdr: 47
        n_messages: 1
        no_normalization: false
        utterance_level_normalization: true
        """;

    [Fact]
    public void FromHparams_ReadsTheSonyCheckpoint_AsTheDefaultConfig()
    {
        SilentCipherConfig c = SilentCipherConfig.FromHparams(RealHparams);
        Assert.Equal(SilentCipherConfig.Sony44k, c);
        Assert.Equal(5, c.PayloadBytes);
        Assert.Equal(2049, c.Bins);
    }

    [Theory]
    [InlineData("ensure_constrained_message: false", "ensure_constrained_message: true")]
    [InlineData("frame_level_normalization: false", "frame_level_normalization: true")]
    [InlineData("no_normalization: false", "no_normalization: true")]
    [InlineData("n_messages: 1", "n_messages: 2")]
    [InlineData("ensure_negative_message: true", "ensure_negative_message: false")]
    public void FromHparams_RefusesVariantsItDoesNotImplement(string was, string now)
    {
        Assert.Throws<NotSupportedException>(() => SilentCipherConfig.FromHparams(RealHparams.Replace(was, now)));
    }

    [Fact]
    public void FromHparams_NamesAMissingKey()
    {
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => SilentCipherConfig.FromHparams(RealHparams.Replace("message_sdr: 47", "")));
        Assert.Contains("message_sdr", ex.Message);
    }

    [Fact]
    public void MissingFile_NamesTheFileAndWhereItIsFetchedFrom()
    {
        string empty = Directory.CreateTempSubdirectory("silentcipher-empty").FullName;
        try
        {
            SilentCipherAssetMissingException ex = Assert.Throws<SilentCipherAssetMissingException>(() => SilentCipherModel.Load(empty));
            Assert.Contains("hparams.yaml", ex.Message);
            Assert.Contains("huggingface.co/sony/silentcipher", ex.Message);
            Assert.Contains(SilentCipherAssets.Revision, ex.Message);
        }
        finally
        {
            Directory.Delete(empty, true);
        }
    }
}
