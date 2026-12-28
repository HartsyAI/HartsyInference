using System.Text;
using HartsyInference.Audio.Models.FishThinker;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Parity;

// The local checkpoint check observes process-wide native and mapping counters.
[CollectionDefinition(nameof(FishThinkerHostCounters), DisableParallelization = true)]
public sealed class FishThinkerHostCounters;

[Collection(nameof(FishThinkerHostCounters))]
public sealed class FishThinkerReplyTests(ITestOutputHelper output)
{
    internal const string Template = "AB{{ messages[-1].content }}CD";
    private const string Call = "\n<function=lookup>\n<parameter=key>\nblue\n</parameter>\n<parameter=count>\n2\n</parameter>\n</function>\n";
    private static readonly ToolSpec Lookup = ToolSpec.FromJson("""
        {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{
        "key":{"type":"string"},"count":{"type":"integer"}}}}}
        """);

    [Fact]
    public void LocalLoadChecksBoundsCancellationAndConfigurationBeforeMapping()
    {
        using CpuBackend cpu = new();
        DirectoryInfo directory = Directory.CreateTempSubdirectory();
        try
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => FishThinkerReplyService.OpenLocal(cpu, directory.FullName, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => FishThinkerReplyService.OpenLocal(cpu, directory.FullName, 262145));
            Assert.Throws<OperationCanceledException>(() => FishThinkerReplyService.OpenLocal(cpu, directory.FullName, 128, new CancellationToken(true)));
            string config = Path.Combine(directory.FullName, "config.json");
            File.WriteAllText(config, "{}");
            Assert.Throws<InvalidDataException>(() => FishThinkerReplyService.OpenLocal(cpu, directory.FullName, 128));
            File.WriteAllBytes(config, new byte[5041]);
            Assert.Throws<InvalidDataException>(() => FishThinkerReplyService.OpenLocal(cpu, directory.FullName, 128));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [LocalThinkerFact]
    [Trait("Category", "Integration")]
    public void LocalCheckpointOpensAndClosesTwiceWithoutRunningTheFullDecoder()
    {
        using CpuBackend cpu = new();
        string directory = Environment.GetEnvironmentVariable(LocalThinkerFactAttribute.Variable)!;
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long native = NativeBuffer.LiveBytes, mapped = MmapHandle.LiveMappedBytes;
        for (int i = 0; i < 2; i++)
        {
            using FishThinkerReplyService service = FishThinkerReplyService.OpenLocal(cpu, directory, 1);
            long mappedBytes = MmapHandle.LiveMappedBytes - mapped;
            output.WriteLine($"Open {i + 1} mapped={mappedBytes} native={NativeBuffer.LiveBytes - native}");
            Assert.True(mappedBytes > 0);
            // The user prefix alone exceeds this context. Fail before the first full-model projection.
            InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => service.Generate([new float[320]], new()));
            Assert.Contains("context is full", error.Message);
            service.Dispose();
            Assert.Equal(native, NativeBuffer.LiveBytes);
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
            Assert.Throws<ObjectDisposedException>(() => service.Generate([new float[320]], new()));
        }
    }

    private sealed class LocalThinkerFactAttribute : FactAttribute
    {
        internal const string Variable = "HARTSY_FISH_THINKER_DIR";

        public LocalThinkerFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(Variable)))
            {
                Skip = $"Set {Variable} to the pinned Realtime1-Mini Thinker directory.";
            }
        }
    }

    [Fact]
    public void OnlySpokenTextStreamsAndOnlyDistinctOfferedCallsSurvive()
    {
        StringBuilder speech = new();
        FishReplyDecoder decoder = new(new Tokens(), true, [Lookup], s => speech.Append(s));
        PushText(decoder, "private");
        Assert.False(decoder.Push(248069));
        PushText(decoder, "Ready.");
        Assert.Equal("Ready.", speech.ToString());
        PushCall(decoder, Call);
        PushCall(decoder, Call);
        PushCall(decoder, Call.Replace("blue", "red"));
        Assert.True(decoder.Push(248046));
        FishThinkerReply reply = decoder.Finish();
        Assert.Equal(speech.ToString(), reply.Text);
        Assert.Equal("Ready.", reply.Text);
        Assert.Equal(1, reply.DuplicateCalls);
        Assert.Equal(2, reply.Proposals.Count);
        Assert.Equal("lookup", reply.Proposals[0].Name);
        Assert.Equal("""{"key":"blue","count":2}""", reply.Proposals[0].ArgumentsJson);
        Assert.Contains("red", reply.Proposals[1].ArgumentsJson);
        Assert.False(reply.Malformed || reply.ReachedTokenLimit || reply.TruncatedCall);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void InterruptedCallNeverReachesSpeechOrReleasesPriorCalls(bool eos)
    {
        StringBuilder speech = new();
        FishReplyDecoder decoder = new(new Tokens(), false, [Lookup], s => speech.Append(s));
        PushText(decoder, "Okay.");
        PushCall(decoder, Call);
        Assert.False(decoder.Push(248058));
        PushText(decoder, Call[..36]);
        if (eos) Assert.True(decoder.Push(248044));
        FishThinkerReply reply = decoder.Finish();
        Assert.Equal("Okay.", speech.ToString());
        Assert.Equal("Okay.", reply.Text);
        Assert.True(reply.TruncatedCall);
        Assert.Equal(!eos, reply.ReachedTokenLimit);
        Assert.Empty(reply.Proposals);
    }

    [Fact]
    public void RefusesUnknownMalformedAndNestedCallsAndUnframedMarkup()
    {
        FishReplyDecoder unknown = new(new Tokens(), false, [Lookup], null);
        PushCall(unknown, Call);
        PushCall(unknown, Call.Replace("lookup", "other"));
        Assert.True(unknown.Push(248046));
        AssertRejected(unknown);

        FishReplyDecoder broken = new(new Tokens(), false, [Lookup], null);
        Assert.False(broken.Push(248058));
        PushText(broken, "broken");
        Assert.True(broken.Push(248059));
        AssertRejected(broken);

        FishReplyDecoder hidden = new(new Tokens(), true, [Lookup], null);
        PushText(hidden, "private");
        Assert.True(hidden.Push(248058));
        AssertRejected(hidden);

        FishReplyDecoder literal = new(new Tokens(), false, [], null);
        PushText(literal, "<tool");
        Assert.True(literal.Push('_'));
        AssertRejected(literal);

        FishReplyDecoder partial = new(new Tokens(), false, [Lookup], null);
        PushCall(partial, Call);
        PushText(partial, "<too");
        Assert.True(partial.Push(248046));
        AssertRejected(partial);

        static void AssertRejected(FishReplyDecoder decoder)
        {
            FishThinkerReply reply = decoder.Finish();
            Assert.True(reply.Malformed);
            Assert.Empty(reply.Proposals);
            Assert.Empty(reply.Text);
        }
    }

    [Fact]
    public void TokenBudgetCannotAuthorizeACompletedCall()
    {
        FishReplyDecoder decoder = new(new Tokens(), false, [Lookup], null);
        PushCall(decoder, Call);
        FishThinkerReply reply = decoder.Finish();
        Assert.True(reply.ReachedTokenLimit);
        Assert.Empty(reply.Proposals);
    }

    [Theory]
    [Trait("Category", "SyntheticSmoke")]
    [InlineData(16240)]
    [InlineData(16241)]
    [InlineData(48001)]
    public void ChunkedTurnMatchesManualGreedySession(int length)
    {
        using CpuBackend cpu = new();
        using FishThinkerSessionTests.Fixture fixture = new(cpu);
        FishThinkerSession session = fixture.Session;
        float[] samples = FishAudioFixture.TestSignal()[..length];
        session.PrefillText([1, 2]);
        int offset = 0;
        while (length - offset > 16240)
        {
            session.AppendPcm(samples.AsSpan(offset, 16240), false);
            offset += 16000;
        }
        session.AppendPcm(samples.AsSpan(offset), true);
        float[] logits = session.ForwardText([3, 4]);
        int first = Array.IndexOf(logits, logits.Max());
        logits = session.ForwardText([first]);
        int second = Array.IndexOf(logits, logits.Max());
        session.Reset();

        FishThinkerReplyService service = new(session, new Tokens(), Template);
        StringBuilder speech = new();
        FishThinkerReply reply = service.Generate(Chunks(samples), new() { MaxTokens = 2 }, s => speech.Append(s));
        Assert.Equal(new string([(char)first, (char)second]), reply.Text);
        Assert.Equal(reply.Text, speech.ToString());
        Assert.True(reply.ReachedTokenLimit);
        Assert.Equal(2, reply.TokenCount);
        Assert.Equal(0, session.Position);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void ResetsOnCancellationOrFaultAndRejectsReentry()
    {
        using CpuBackend cpu = new();
        using FishThinkerSessionTests.Fixture fixture = new(cpu);
        FishThinkerSession session = fixture.Session;
        FishThinkerReplyService service = new(session, new Tokens(), Template);
        ReadOnlyMemory<float>[] audio = [FishAudioFixture.TestSignal()];
        using CancellationTokenSource stop = new();
        FishThinkerReplyOptions options = new() { MaxTokens = 2 };
        Assert.Throws<OperationCanceledException>(() => service.Generate(audio, options, _ =>
        {
            Assert.Throws<InvalidOperationException>(() => service.Generate(audio, options));
            Assert.Throws<InvalidOperationException>(() => service.Dispose());
            stop.Cancel();
        }, stop.Token));
        Assert.Equal(0, session.Position);
        Assert.Throws<IOException>(() => service.Generate(audio, options, _ => throw new IOException()));
        Assert.Equal(0, session.Position);
        Assert.Throws<ArgumentException>(() => service.Generate([], options));
        Assert.Equal(0, session.Position);
        Assert.Throws<ArgumentException>(() => service.Generate([new float[] { float.NaN }], options));
        Assert.Equal(0, session.Position);
        Assert.Equal(2, service.Generate(audio, options).TokenCount);
        service.Dispose();
        service.Dispose();
        Assert.Throws<ObjectDisposedException>(() => service.Generate(audio, options));
        session.Reset();
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void LastAvailablePositionStillSuppliesOneReplyToken()
    {
        using CpuBackend cpu = new();
        using FishThinkerSessionTests.Fixture fixture = new(cpu, 46);
        FishThinkerReplyService service = new(fixture.Session, new Tokens(), Template);
        FishThinkerReply reply = service.Generate(Chunks(FishAudioFixture.TestSignal()), new());
        Assert.True(reply.ReachedTokenLimit);
        Assert.Equal(1, reply.TokenCount);
        Assert.Equal("s", reply.Text);
        Assert.Equal(0, fixture.Session.Position);
    }

    internal static IEnumerable<ReadOnlyMemory<float>> Chunks(float[] samples)
    {
        for (int i = 0; i < samples.Length; i += 320)
        {
            yield return samples.AsMemory(i, Math.Min(320, samples.Length - i));
        }
    }

    private static void PushCall(FishReplyDecoder decoder, string body)
    {
        Assert.False(decoder.Push(248058));
        PushText(decoder, body);
        Assert.False(decoder.Push(248059));
    }

    private static void PushText(FishReplyDecoder decoder, string text)
    {
        foreach (char c in text) Assert.False(decoder.Push(c));
    }

    internal sealed class Tokens(int endOfTurn = 248046) : ILlmTokenizer
    {
        public int? BosId => null;
        public int? EosId => endOfTurn;
        public IReadOnlyList<int> StopIds => [248044, endOfTurn];
        public string? BosToken => null;
        public string? EosToken => "<|im_end|>";

        public int? SpecialId(string token) => token switch
        {
            "<|endoftext|>" => 248044,
            "<|im_end|>" => endOfTurn,
            "<tool_call>" => 248058,
            "</tool_call>" => 248059,
            "<think>" => 248068,
            "</think>" => 248069,
            "<|audio_start|>" => 248070,
            "<|audio_end|>" => 248071,
            "<|audio_pad|>" => 248076,
            _ => null
        };

        public int[] Encode(string text, bool addSpecial) => EncodeOrdinary(text);

        public int[] EncodeOrdinary(string text) => [.. text.Select(c => c is >= 'A' and <= 'D' ? c - 'A' + 1 : (int)c)];

        public string Decode(IReadOnlyList<int> ids) => new([.. ids.Select(i => (char)i)]);

        public byte[] TokenBytes(int id, bool includeSpecial) => [(byte)id];
    }
}
