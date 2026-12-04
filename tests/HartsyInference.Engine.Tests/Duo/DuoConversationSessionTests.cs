using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Duo;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>Scripted conversations end to end on the tiny synthetic release: a stand-in Intent whose decisions follow a script, the real tiny DiT
/// with its history, fake stream decoders, and a scripted recogniser. Every Intent chunk becomes one block, and the block and the chunk always
/// commit together.</summary>
public sealed class DuoConversationSessionTests(ITestOutputHelper output) : IDisposable
{
    private const int Width = DuoReleaseFixture.TextDim;

    private readonly DuoReleaseFixture _release = new();
    private readonly DuoReleaseFixture _distilled = new(distilled: true);
    private readonly CpuBackend _cpu = new();

    public void Dispose()
    {
        _cpu.Dispose();
        _release.Dispose();
        _distilled.Dispose();
    }

    /// <summary>A typed turn: two gated listening chunks while the user speaks, two spoken chunks, then four waits end the reply. Each chunk is one
    /// block; video comes one block late and the end publishes the last; every chunk carries audio and its timings.</summary>
    [Fact]
    public void TypedTurn_DecisionsBecomeBlocksAndOutputs()
    {
        using Harness h = Open(chunk => chunk switch
        {
            2 => DuoConversationFakes.Say("ok"),
            3 => DuoConversationFakes.Say("go"),
            _ => DuoConversationFakes.Listen(),
        });
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        List<DuoConversationChunk> chunks = Drain(h.Session);

        Assert.Equal(Enumerable.Range(0, 8), chunks.Select(c => c.Index));
        Assert.Equal([false, false, true, true, false, false, false, false], chunks.Select(c => c.Speak));
        Assert.Equal("forced_wait_forward", chunks[0].DecisionSource);
        Assert.Equal("<speak>ok", chunks[2].Text);
        Assert.True(chunks[^1].ReplyComplete);
        Assert.Empty(chunks[0].Video);
        for (int k = 1; k < chunks.Count; k++)
        {
            Assert.Equal(k - 1, Assert.Single(chunks[k].Video).Block);
        }
        Assert.Empty(chunks[0].Audio);
        Assert.All(chunks.Skip(1), c => Assert.NotEmpty(c.Audio));
        Assert.All(chunks, c => Assert.True(c.Timings.DenoiseMilliseconds > 0 && c.Timings.WallMilliseconds >= c.Timings.DenoiseMilliseconds));
        DuoStreamOutput end = h.Session.End();
        Assert.Equal(chunks.Count - 1, Assert.Single(end.Video).Block);
        Assert.ThrowsAny<InvalidOperationException>(() => h.Session.Next());
        AudioBuffer track = DuoConversationSession.Soundtrack([.. chunks.Skip(1).Select(c => c.Audio), end.Audio]);
        Assert.Equal(DuoRecipePipeline.FirstSample(chunks.Count), track.Channels[0].Length);
    }

    /// <summary>A spoken turn goes through the recogniser chunk by chunk; its words drive the gate and the user text, and each chunk reports the
    /// recogniser's step time.</summary>
    [Fact]
    public void SpokenTurn_IsTranscribedPerChunk()
    {
        DuoScriptedTranscriber asr = new([("hello", 0.10, 0.40), ("there", 0.80, 1.10)]);
        using Harness h = Open(chunk => chunk == 2 ? DuoConversationFakes.Say("hi") : DuoConversationFakes.Listen(), asr);
        h.Session.Push(DuoUserTurn.FromSpeech(0, new float[22_666]));
        List<DuoConversationChunk> chunks = Drain(h.Session);

        Assert.Equal(2, asr.Steps);
        Assert.Equal("hello ", chunks[0].UserText);
        Assert.Equal("there", chunks[1].UserText);
        Assert.Equal(5, chunks[0].Timings.RecognitionMilliseconds);
        Assert.Equal(0, chunks[2].Timings.RecognitionMilliseconds);
        Assert.True(chunks[2].Speak);
        Assert.Equal(7, chunks.Count);
        h.Dispose();
        Assert.True(asr.Disposed);
    }

    /// <summary>Cancelled mid-block (after the first denoise step of block 3), the next pull runs the same chunk's block again from the same noise,
    /// and the conversation's outputs equal those of a run that was never cancelled.</summary>
    [Fact]
    public void CancelMidBlock_RunsTheSameBlockAgain()
    {
        static int[] Script(int chunk) => chunk is 2 or 3 ? DuoConversationFakes.Say("yes") : DuoConversationFakes.Listen();
        List<DuoConversationChunk> reference;
        using (Harness plain = Open(Script))
        {
            plain.Session.Push(DuoUserTurn.FromText(0, "hi there"));
            reference = Drain(plain.Session);
        }

        using Harness h = Open(Script);
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        List<DuoConversationChunk> chunks = [h.Session.Next()!, h.Session.Next()!, h.Session.Next()!];
        using CancellationTokenSource cancel = new();
        Assert.ThrowsAny<OperationCanceledException>(() => h.Session.Next(_ => cancel.Cancel(), cancel.Token));
        Assert.Equal(4, h.Session.NextChunk);
        chunks.AddRange(Drain(h.Session));

        Assert.Equal(reference.Select(c => c.Index), chunks.Select(c => c.Index));
        Assert.Equal(reference.Select(c => c.Text), chunks.Select(c => c.Text));
        for (int k = 0; k < chunks.Count; k++)
        {
            Assert.Equal(reference[k].Audio, chunks[k].Audio);
            Assert.Equal(reference[k].Video.Select(v => v.Rgb), chunks[k].Video.Select(v => v.Rgb));
        }
        output.WriteLine($"{chunks.Count} chunks equal to the uncancelled run after a cancel in block 3");
    }

    /// <summary>A turn pushed while the assistant is still speaking cuts the reply at the next block boundary: its first chunk is marked, carries
    /// the new turn's words, and the clock and the history run on.</summary>
    [Fact]
    public void TurnDuringReply_InterruptsAtTheNextBlock()
    {
        using Harness h = Open(chunk => chunk is >= 2 and < 9 ? DuoConversationFakes.Say("and so on") : DuoConversationFakes.Listen());
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        List<DuoConversationChunk> chunks = [];
        for (int k = 0; k < 4; k++)
        {
            chunks.Add(h.Session.Next()!);
        }
        Assert.True(chunks[3].Speak);
        h.Session.Push(DuoUserTurn.FromText(2.0, "wait stop"));
        chunks.AddRange(Drain(h.Session));

        DuoConversationChunk cut = Assert.Single(chunks, c => c.Interrupted);
        Assert.Equal(4, cut.Index);
        Assert.Equal("wait ", cut.UserText);
        Assert.Equal(Enumerable.Range(0, chunks.Count), chunks.Select(c => c.Index));
        Assert.True(chunks[^1].ReplyComplete);
        Assert.Equal(1, h.Forward.Resets);
    }

    /// <summary>Two turns in one session: the second turn starts on the clock where the first reply ended (after its leading silence), the Intent's
    /// context is never reset, and the carried history shapes the blocks: the same conversation with a shorter window (one clean block of history
    /// instead of two; same rows, same per-block noise) gives the same first two blocks, where the windows hold the same history, and different
    /// blocks after them, the second turn's included.</summary>
    [Fact]
    public void SecondTurn_ReusesTheSessionAndItsHistory()
    {
        static int[] Script(int chunk) => chunk is 2 or 12 ? DuoConversationFakes.Say("hey") : DuoConversationFakes.Listen();
        (List<DuoConversationChunk> first, List<DuoConversationChunk> second, int resets) = TwoTurns(Script);
        Assert.Equal(7, first.Count);
        // 7.0 s is chunk 9: chunks 7 and 8 are the leading silence of the second turn.
        Assert.Equal(7, second[0].Index);
        Assert.Equal(DuoIntentText.Blank, second[0].UserText);
        Assert.Equal("and ", second[2].UserText);
        Assert.True(second.Single(c => c.Index == 12).Speak);
        Assert.Equal(1, resets);
        Assert.DoesNotContain(second, c => c.Interrupted);

        (List<DuoConversationChunk> shortFirst, List<DuoConversationChunk> shortSecond, _) = TwoTurns(Script, windowFrames: 34);
        Assert.Equal(second.Select(c => c.Text), shortSecond.Select(c => c.Text));
        // Chunk k carries block k - 1: blocks 0 and 1 see the same history in both windows, block 2 onwards does not.
        Assert.Equal(first[1].Audio, shortFirst[1].Audio);
        Assert.Equal(first[2].Audio, shortFirst[2].Audio);
        Assert.NotEqual(first[4].Audio, shortFirst[4].Audio);
        Assert.NotEqual(second[^1].Audio, shortSecond[^1].Audio);
    }

    /// <summary>A silent spoken turn (the recogniser hears nothing) pushed during a reply is skipped at push: the reply goes on, nothing is marked
    /// interrupted, and the next real turn interrupts the reply once, with its own words.</summary>
    [Fact]
    public void SilentTurn_DoesNotCutTheReply()
    {
        DuoScriptedTranscriber silence = new([]);
        using Harness h = Open(chunk => chunk >= 2 && chunk < 9 ? DuoConversationFakes.Say("and so on") : DuoConversationFakes.Listen(), silence);
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        List<DuoConversationChunk> chunks = [];
        for (int k = 0; k < 4; k++)
        {
            chunks.Add(h.Session.Next()!);
        }
        h.Session.Push(DuoUserTurn.FromSpeech(2.5, new float[11_333]));
        Assert.Equal(1, h.Session.SkippedTurns);
        for (int k = 0; k < 2; k++)
        {
            chunks.Add(h.Session.Next()!);
        }
        Assert.All(chunks, c => Assert.False(c.Interrupted));
        Assert.True(chunks[^1].Speak);
        h.Session.Push(DuoUserTurn.FromText(4.5, "wait stop"));
        chunks.AddRange(Drain(h.Session));
        DuoConversationChunk cut = Assert.Single(chunks, c => c.Interrupted);
        Assert.Equal(6, cut.Index);
        Assert.Equal("wait ", cut.UserText);
    }

    /// <summary>A turn whose words the alignment cannot place (here text the tokenizer refuses: not Unicode NFC) is skipped with its reason and the
    /// session goes on, instead of failing.</summary>
    [Fact]
    public void UnalignableTurn_IsSkippedNotFatal()
    {
        DuoScriptedTranscriber asr = new([("cafe\u0301", 0.1, 0.4)]);
        using Harness h = Open(_ => DuoConversationFakes.Listen(), asr);
        h.Session.Push(DuoUserTurn.FromSpeech(0, new float[11_333]));
        Assert.Null(h.Session.Next());
        Assert.Equal(1, h.Session.SkippedTurns);
        // The skipped turn rendered nothing, so the next turn starts the clock, after one chunk of leading silence.
        h.Session.Push(DuoUserTurn.FromText(1.0, "hi there"));
        DuoConversationChunk first = h.Session.Next()!;
        Assert.Equal(0, first.Index);
        Assert.Equal(DuoIntentText.Blank, first.UserText);
    }

    /// <summary>One call at a time: a push from another thread while a pull runs is refused with a clear error, and the pull completes.</summary>
    [Fact]
    public void ConcurrentCall_IsRefused()
    {
        using Harness h = Open(_ => DuoConversationFakes.Listen());
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        Exception? refused = null;
        DuoConversationChunk? chunk = h.Session.Next(_ =>
        {
            // A thread of its own: a waited task can run inline on the waiting thread, which already holds the call.
            Thread other = new(() =>
            {
                try
                {
                    h.Session.Push(DuoUserTurn.FromText(5, "more"));
                }
                catch (InvalidOperationException ex)
                {
                    refused = ex;
                }
            });
            other.Start();
            other.Join();
        });
        Assert.NotNull(chunk);
        Assert.Contains("one call at a time", Assert.IsAssignableFrom<InvalidOperationException>(refused).Message, StringComparison.Ordinal);
    }

    /// <summary>The distilled release in a conversation: its re-noise solver at the release's own 4 steps and shift 5 (the plan leaves the shift
    /// unset), cancelled mid-block and run again with outputs equal to an uncancelled run.</summary>
    [Fact]
    public void Distilled_RenoisesAndRerunsACancelledBlock()
    {
        static int[] Script(int chunk) => chunk == 2 ? DuoConversationFakes.Say("yes") : DuoConversationFakes.Listen();
        List<DuoConversationChunk> reference;
        using (Harness plain = Open(Script, distilled: true))
        {
            plain.Session.Push(DuoUserTurn.FromText(0, "hi there"));
            reference = Drain(plain.Session);
        }
        using Harness h = Open(Script, distilled: true);
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        List<DuoConversationChunk> chunks = [h.Session.Next()!, h.Session.Next()!];
        using CancellationTokenSource cancel = new();
        Assert.ThrowsAny<OperationCanceledException>(() => h.Session.Next(step => { if (step == 2) cancel.Cancel(); }, cancel.Token));
        chunks.AddRange(Drain(h.Session));
        Assert.Equal(reference.Count, chunks.Count);
        for (int k = 0; k < chunks.Count; k++)
        {
            Assert.Equal(reference[k].Audio, chunks[k].Audio);
            Assert.All(chunks[k].Audio, v => Assert.True(float.IsFinite(v)));
        }
    }

    private (List<DuoConversationChunk> First, List<DuoConversationChunk> Second, int Resets) TwoTurns(Func<int, int[]> script, int windowFrames = 51)
    {
        using Harness h = Open(script, windowFrames: windowFrames);
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        List<DuoConversationChunk> first = Drain(h.Session);
        h.Session.Push(DuoUserTurn.FromText(7.0, "and you"));
        return (first, Drain(h.Session), h.Forward.Resets);
    }

    /// <summary>A memory plan that does not fit is refused at open with the numbers and what to change, before the portrait is encoded or anything is
    /// placed, and everything the session would own is disposed.</summary>
    [Fact]
    public void MemoryPlan_RefusesEarlyWithAClearMessage()
    {
        DuoTrackingDevice device = new(_cpu) { Capacity = 4L << 20 };
        DuoScriptedTranscriber asr = new([]);
        DuoMemoryPlanException error = Assert.Throws<DuoMemoryPlanException>(() => Open(_ => [], asr, device));
        output.WriteLine(error.Message);
        Assert.Contains("does not fit", error.Message, StringComparison.Ordinal);
        Assert.Contains("history", error.Message, StringComparison.Ordinal);
        Assert.Contains("Lower the history window or the resolution", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, device.Placements);
        Assert.True(asr.Disposed);
    }

    /// <summary>A block that fails on the device leaves no weight placed by the conversation (the books count placed weights; the history cache and
    /// the decoders' tensors are freed by their owners on dispose, not booked here), faults the session (the Intent and the history may disagree),
    /// and disposing leaves the device as it was. An Intent failure faults it the same way without touching the device.</summary>
    [Fact]
    public void FailureInAPhase_LeavesNoDeviceMemory()
    {
        DuoTrackingDevice device = new(_cpu);
        DuoRecipePipeline? kept = null;
        using (Harness h = Open(_ => DuoConversationFakes.Listen(), device: device, keep: p => kept = p))
        {
            h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
            Assert.NotNull(h.Session.Next());
            // The DiT fit beside the history and the VRAM profile may keep it between blocks; that is the steady state.
            long steady = device.ResidentBytes;
            int placed = device.Placements;
            h.FailDecode = true;
            Assert.Contains("injected decode", Assert.ThrowsAny<InvalidOperationException>(() => h.Session.Next()).Message, StringComparison.Ordinal);
            Assert.True(device.Placements > placed);
            Assert.Equal(steady, device.ResidentBytes);
            Assert.Contains("failed", Assert.ThrowsAny<InvalidOperationException>(() => h.Session.Next()).Message, StringComparison.Ordinal);
        }
        // The session is gone and the cached pipeline is not: nothing the conversation placed is left on the device.
        Assert.Equal(0, device.ResidentBytes);
        kept!.Dispose();

        using Harness intent = Open(_ => DuoConversationFakes.Listen(), device: device);
        intent.Forward.FailAtChunk = 1;
        intent.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        Assert.NotNull(intent.Session.Next());
        long before = device.ResidentBytes;
        int placements = device.Placements;
        Assert.Contains("injected Intent", Assert.ThrowsAny<InvalidOperationException>(() => intent.Session.Next()).Message, StringComparison.Ordinal);
        Assert.Equal(placements, device.Placements);
        Assert.Equal(before, device.ResidentBytes);
    }

    /// <summary>The recorder runs a scripted conversation to the end: every chunk's frames on disk (17 per block, the last block from the end call),
    /// one table line per chunk, and the soundtrack on the video clock.</summary>
    [Fact]
    public void Recorder_WritesFramesTableAndSoundtrack()
    {
        string dir = Path.Combine(_release.Root, "conversation");
        using Harness h = Open(chunk => chunk == 2 ? DuoConversationFakes.Say("ok") : DuoConversationFakes.Listen());
        DuoConversationRecord record = DuoConversationRecorder.Run(h.Session, [DuoUserTurn.FromText(0, "hi there")], dir, maxChunks: 64);

        Assert.Equal(7, record.Chunks);
        Assert.False(record.Capped);
        Assert.Equal(7 * 17, record.Frames);
        Assert.Equal(record.Frames, Directory.GetFiles(dir, "frame_*.png").Length);
        string[] table = File.ReadAllLines(Path.Combine(dir, "chunks.tsv"));
        Assert.Equal(DuoConversationRecorder.TableHeader, table[0]);
        Assert.Equal(8, table.Length);
        Assert.StartsWith("2\tspeak\tintent_greedy\tFalse\t", table[3], StringComparison.Ordinal);
        Assert.True(File.Exists(Path.Combine(dir, "audio.wav")));
        Assert.True(record.MeanRealTimeFactor > 0);
        output.WriteLine($"mp4: {record.Mp4Path ?? "not muxed (ffmpeg absent here)"}");
    }

    /// <summary>A conversation that ends exactly at the cap was not stopped by it; a folder that already holds files is refused, since leftover
    /// frames
    /// would join the video.</summary>
    [Fact]
    public void Recorder_EndingAtTheCapIsNotCappedAndAUsedFolderIsRefused()
    {
        string dir = Path.Combine(_release.Root, "exact");
        using (Harness h = Open(chunk => chunk == 2 ? DuoConversationFakes.Say("ok") : DuoConversationFakes.Listen()))
        {
            DuoConversationRecord record = DuoConversationRecorder.Run(h.Session, [DuoUserTurn.FromText(0, "hi there")], dir, maxChunks: 7);
            Assert.Equal(7, record.Chunks);
            Assert.False(record.Capped);
        }
        using Harness again = Open(_ => DuoConversationFakes.Listen());
        Assert.Contains("not empty", Assert.Throws<ArgumentException>(() =>
            DuoConversationRecorder.Run(again.Session, [DuoUserTurn.FromText(0, "hi there")], dir, maxChunks: 7)).Message, StringComparison.Ordinal);
    }

    /// <summary>A cancelled run keeps what ran before it: the frames published so far, the table and the soundtrack, and says it was
    /// cancelled.</summary>
    [Fact]
    public void Recorder_CancelledWritesWhatRan()
    {
        string dir = Path.Combine(_release.Root, "cancelled");
        using CancellationTokenSource cancel = new();
        using Harness h = Open(_ => DuoConversationFakes.Listen());
        int seen = 0;
        DuoConversationRecord record = DuoConversationRecorder.Run(h.Session, [DuoUserTurn.FromText(0, "hi there")], dir, maxChunks: 64,
            _ => { if (++seen == 2) cancel.Cancel(); }, cancel: cancel.Token);
        Assert.True(record.Cancelled);
        Assert.False(record.Capped);
        Assert.Equal(2, record.Chunks);
        Assert.Equal(17, Directory.GetFiles(dir, "frame_*.png").Length);
        Assert.True(File.Exists(Path.Combine(dir, "audio.wav")));
        Assert.Equal(3, File.ReadAllLines(Path.Combine(dir, "chunks.tsv")).Length);
    }

    /// <summary>The chunk cap stops a conversation that would run on, and the record says so.</summary>
    [Fact]
    public void Recorder_StopsAtTheChunkCap()
    {
        using Harness h = Open(_ => DuoConversationFakes.Say("go"));
        DuoConversationRecord record = DuoConversationRecorder.Run(h.Session, [DuoUserTurn.FromText(0, "hi there")],
            Path.Combine(_release.Root, "capped"), maxChunks: 4);
        Assert.True(record.Capped);
        Assert.Equal(4, record.Chunks);
        Assert.Equal(4 * 17, record.Frames);
    }

    /// <summary>The decoders' weights are on the device only while they decode (#1620's placement through the conversation's decode scope): block 0's
    /// round decodes nothing and places nothing, block 1's places each decoder for its call, and neither is held after the pull.</summary>
    [Fact]
    public void CodecWeights_ArePlacedOnlyAroundDecodes()
    {
        DuoTrackingDevice device = new(_cpu);
        using Tensor videoWeight = new(new TensorShape(1024L), DType.F32);
        using Tensor audioWeight = new(new TensorShape(256L), DType.F32);
        using Harness h = Open(_ => DuoConversationFakes.Listen(), device: device, codecWeights: (videoWeight, audioWeight));
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        Assert.NotNull(h.Session.Next());
        Assert.DoesNotContain(videoWeight, device.EverPlaced);
        Assert.DoesNotContain(audioWeight, device.EverPlaced);
        Assert.NotNull(h.Session.Next());
        Assert.Contains(videoWeight, device.EverPlaced);
        Assert.Contains(audioWeight, device.EverPlaced);
        Assert.False(device.Holds(videoWeight) || device.Holds(audioWeight));
    }

    /// <summary>A call from inside a running call on the same thread (a progress callback) is refused, the dispose too, and the outer pull
    /// finishes. An end cancelled while it waits for the devices does not close the conversation.</summary>
    [Fact]
    public void ReentrantCalls_AreRefusedAndACancelledEndCanBeRetried()
    {
        int waits = 0;
        using Harness h = Open(_ => DuoConversationFakes.Listen(), acquire: token =>
        {
            waits++;
            token.ThrowIfCancellationRequested();
            return new Nothing();
        });
        h.Session.Push(DuoUserTurn.FromText(0, "hi there"));
        Exception? inner = null, dispose = null;
        DuoConversationChunk? chunk = h.Session.Next(_ =>
        {
            inner ??= Record.Exception(() => h.Session.Next());
            dispose ??= Record.Exception(h.Session.Dispose);
        });
        Assert.NotNull(chunk);
        Assert.Contains("inside a running one", Assert.IsAssignableFrom<InvalidOperationException>(inner).Message, StringComparison.Ordinal);
        Assert.Contains("inside one of its own calls", Assert.IsAssignableFrom<InvalidOperationException>(dispose).Message, StringComparison.Ordinal);
        using CancellationTokenSource cancelled = new();
        cancelled.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => h.Session.End(cancelled.Token));
        Assert.Single(h.Session.End().Video);
        Assert.True(waits >= 3);
    }

    private sealed class Nothing : IDisposable
    {
        public void Dispose()
        {
        }
    }

    private static List<DuoConversationChunk> Drain(DuoConversationSession session)
    {
        List<DuoConversationChunk> chunks = [];
        while (session.Next() is { } chunk)
        {
            chunks.Add(chunk);
        }
        return chunks;
    }

    /// <param name="keep">Takes the pipeline instead of the session owning it, as the engine's cache keeps it past a conversation.</param>
    private Harness Open(Func<int, int[]> script, IDuoUserSpeechTranscriber? asr = null, DuoTrackingDevice? device = null,
        Action<DuoRecipePipeline>? keep = null, bool distilled = false, int windowFrames = 51, (Tensor Video, Tensor Audio)? codecWeights = null,
        Func<CancellationToken, IDisposable>? acquire = null)
    {
        IBackend backend = device?.Backend ?? _cpu;
        Failure failure = new();
        DuoCodecs codecs = DuoReleaseFixture.Codecs(DuoReleaseFixture.ReferenceEncoder());
        if (codecWeights is { } weights)
        {
            codecs = codecs with { VideoWeights = () => [weights.Video], AudioWeights = () => [weights.Audio] };
        }
        DuoRecipePipeline pipeline = new DuoRecipe(distilled).Build(
            new RecipeContext { CheckpointPath = (distilled ? _distilled : _release).Release, Backend = backend },
            (_, _) => codecs with
            {
                Video = b => new DuoVideoStreamDecoder(b,
                    window => failure.Fail ? throw new InvalidOperationException("injected decode failure") : Decoded(window)),
            });
        try
        {
            DuoConversationForward forward = new(Width) { Script = script };
            DuoIntentTokens tokens = DuoConversationFakes.Tokens();
            DuoIntentStream stream = new(forward, tokens, "<chunk_708>", "A tiny test assistant.", new DuoIntentStreamOptions(MaxNewTokens: 16));
            IDuoRealization realization = pipeline.OpenConversation(new DuoRealizationOptions
            {
                Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size,
                Steps = distilled ? DuoReleaseFixture.DistilledSteps : DuoReleaseFixture.Steps,
                WindowFrames = windowFrames,
                Seed = 11, MaxBodyRows = 16,
                Portrait = new ImageData { Rgb = DuoReleaseFixture.Portrait(48, 80, 5), Width = 48, Height = 80 },
            });
            DuoConversationSession session = DuoConversationSession.Open(stream, tokens, new DuoIntentVisual(9, 4, 4, 2), realization, asr,
                owned: keep is null ? [pipeline] : [], acquireDevices: acquire);
            keep?.Invoke(pipeline);
            return new Harness(session, forward, failure);
        }
        catch
        {
            pipeline.Dispose();
            throw;
        }
    }

    /// <summary>A fake decode at the window's frame count and size whose pixels follow the window's mean, so frames show which latents they came
    /// from.</summary>
    private static Tensor Decoded(Tensor window)
    {
        int frames = DuoVideoDecodePlan.RawFramesFor((int)window.Shape[2]);
        double sum = 0;
        foreach (float v in window.AsSpan<float>())
        {
            sum += v;
        }
        float mean = (float)(sum / window.ElementCount);
        Tensor decoded = new(new TensorShape(new long[] { 1, 3, frames, window.Shape[3] * 16, window.Shape[4] * 16 }), DType.F32);
        Span<float> o = decoded.AsSpan<float>();
        for (int i = 0; i < o.Length; i++)
        {
            o[i] = MathF.Tanh((mean * 8f) + (i % 997 * 0.001f));
        }
        return decoded;
    }

    private sealed class Failure
    {
        public bool Fail { get; set; }
    }

    private sealed record Harness(DuoConversationSession Session, DuoConversationForward Forward, Failure Failure) : IDisposable
    {
        public bool FailDecode
        {
            set => Failure.Fail = value;
        }

        public void Dispose() => Session.Dispose();
    }
}
