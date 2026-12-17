using System.Diagnostics;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Qwen4;

// The decode step (one text token) as captured device work. Every attention layer reads its position from a device buffer and appends at it,
// and rotates by a resident table, so a step's device work is the same whatever the position; the stream between the host parts (the
// embedding, the n-gram layer, a stage boundary, the final rows) is split into segments, each captured once into a graph and replayed.
// TODO(qwen4): decode is 1-11% behind llama.cpp on means and 0.6-2.4% on medians (2 x RTX 4090, 7.5-9.0 ms per token at 512-32k, after #1821). Find the next
// per-token cost in the captured segments (the profile in docs/Research/PROFILING_METHODOLOGY.md) and close it without changing the bits.
// TODO(qwen4): the first capture of a cold model logs CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (benign: the step runs eagerly, the next captures). Find what first-touches
// inside the capture despite the eager warm-up step and move it into a pre-warm so the log line goes away.
public sealed partial class Qwen4Model
{
    // Rows of the first resident rotary table; it doubles when a step passes it.
    private const int InitialRopeRows = 4096;

    private readonly Dictionary<IBackend, ulong> _devicePos = new(ReferenceEqualityComparer.Instance);
    // The rotary position of a text step after an image ({position + 1, position}), which runs ahead of the row index by the image's offset.
    private readonly Dictionary<IBackend, ulong> _ropePos = new(ReferenceEqualityComparer.Instance);
    // The backends whose rotary position buffer PrepareDecodeStep wrote for the running step.
    private readonly HashSet<IBackend> _ropePosWritten = new(ReferenceEqualityComparer.Instance);
    // The row whose position the device position buffers hold (PrepareDecodeStep wrote it last), or -1: a one-row call PrepareDecodeStep did
    // not prepare must not read another row's position from them.
    private int _devicePosRow = -1;

    /// <summary>The running one-token step's rotary offset from its row index (<c>PositionDelta</c>): nonzero only for a text step after an
    /// image, whose rotation reads <see cref="RopePosFor"/>.</summary>
    private int _ropeDelta;
    private readonly Dictionary<IBackend, (Tensor Cos, Tensor Sin)> _ropeFull = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<int, StepSegment> _segments = [];
    private readonly HashSet<int> _warmSegments = [];
    private Qwen4DecodeState? _segmentState;
    private bool _segmentNgramDevice;
    private int _segmentRopeDelta;
    private int _ropeGeneration;
    private readonly StepGraphFailureBudget _captureFailures = new();
    // Per segment (keyed by its first layer): one segment's successful capture must not cut short another's out-of-memory back-off.
    private readonly Dictionary<int, StepGraphFailureBudget> _segmentBackoff = [];
    private bool _stepGraphFailed;

    /// <summary>Replays the decode step from captured graphs where the backend captures (CUDA); null follows
    /// <see cref="EngineKnobs.Qwen4StepGraph"/>. The eager step is the same device work, so the two give the same bits.</summary>
    public bool? UseStepGraph { get; set; }

    /// <summary>Segment launches from a graph (a capture's first launch included) since the model was built; tests read it.</summary>
    internal long StepGraphReplays { get; private set; }

    /// <summary>Segments holding a captured graph now; tests read it.</summary>
    internal int CapturedStepSegments => _segments.Count;

    /// <summary>What the step graphs did since the model was built: steps run wholly from graphs, steps with at least one eager segment,
    /// eager segment runs (warm-up, not capturable, failed capture), captures and re-captures. Probes and tests read it.</summary>
    public StepGraphCounters StepGraphStats { get; } = new();

    // The last reason each segment ran eagerly, so a reason is logged when it changes rather than every step.
    private readonly Dictionary<int, string> _eagerReasons = [];
    private bool _outsideLaunchesLogged, _noDevicePosLogged;

    // The first stage's device token-id buffer and backend when the token embedding is resident there (PlaceResidentStages).
    private ulong _embedToken;
    private IBackend? _embedBackend;

    /// <summary>Why the token embedding stays on the host instead of joining the first stage on <paramref name="backend"/>, or null when it
    /// joins: the stage keeps no expert offload, the backend gathers a <paramref name="width"/>-wide row of <paramref name="tableType"/>
    /// (<see cref="IBackend.CanGatherEmbedRow"/>), and <paramref name="stageBytes"/> plus <paramref name="tableBytes"/> fit
    /// <paramref name="budget"/>.</summary>
    internal static string? HostEmbedReason(IBackend backend, DType tableType, int width, bool expertsOffloaded, long stageBytes,
        long tableBytes, long budget) =>
        expertsOffloaded ? "the stage keeps an expert offload"
        : !backend.CanGatherEmbedRow(tableType, width) ? $"{backend.Device} has no row gather for a {width}-wide {tableType} table"
        : stageBytes + tableBytes > budget
            ? $"the stage budget has {Math.Max(0, budget - stageBytes) >> 20} MB left, the table needs {tableBytes >> 20} MB"
        : null;

    /// <summary>True when <paramref name="be"/> holds the token embedding and gathers the step's row itself.</summary>
    private bool DeviceEmbedFor(IBackend be) => _embedToken != 0 && ReferenceEquals(be, _embedBackend);

    /// <summary>The stream row <c>[1, n, d]</c> of <paramref name="id"/> from the resident table: the id is uploaded, the row gathered on the device.</summary>
    private Tensor EmbedOnDevice(int id)
    {
        _embedBackend!.WriteDeviceTokenId(_embedToken, id);
        return EmbedGatheredOnDevice();
    }

    /// <summary>The stream row of the id already in the token buffer, replicated into each group; the device work a captured segment records.</summary>
    private Tensor EmbedGatheredOnDevice()
    {
        IBackend be = _embedBackend!;
        using Tensor row = new(new TensorShape(1, 1, _d), DType.F32);
        be.EmbedGatherDecodeStep(row, _m[Prefix + "embed_tokens.weight"], _embedToken);
        Tensor x = new(new TensorShape(1, _n, _d), DType.F32);
        // Every group reads the one row: a stride-0 group axis.
        be.CopyStrided(x, row, new StridedCopySpec(StridedView.Of(x.Shape), new StridedView([1, _n, _d], [0, 0, 1])));
        return x;
    }

    /// <summary>The device position buffer of <paramref name="be"/>, or 0 when the backend keeps positions on the host.</summary>
    private ulong DevicePosFor(IBackend be)
    {
        if (!_devicePos.TryGetValue(be, out ulong handle)) _devicePos[be] = handle = be.AllocDevicePos();
        return handle;
    }

    /// <summary>The device buffer holding the rotary position of a text step after an image on <paramref name="be"/>, or 0 when the backend
    /// keeps positions on the host.</summary>
    private ulong RopePosFor(IBackend be)
    {
        if (!_ropePos.TryGetValue(be, out ulong handle)) _ropePos[be] = handle = be.AllocDevicePos();
        return handle;
    }

    /// <summary>The rotary position buffer of a text step after an image on <paramref name="be"/>, which <see cref="PrepareDecodeStep"/> wrote
    /// for this step. A layer that reads it while every key is visible must find it written: one that does not was skipped by the preparation
    /// (its cache was not all visible then), and the buffer would hold an earlier step's position or none.</summary>
    private ulong WrittenRopePos(IBackend be) => _ropePosWritten.Contains(be)
        ? _ropePos[be]
        : throw new InvalidOperationException("A text step after an image reached a layer whose rotary position the step did not write.");

    /// <summary>The text positions of the one-token step at row <c>st.Length - 1</c> after an image (all three axes), or null for a plain step.</summary>
    private int[]? StepPositions(Qwen4DecodeState st) => _ropeDelta == 0 ? null : TextPositions(st.Length - 1 + _ropeDelta, 1);

    /// <summary>Before a one-token text step at position <c>st.Length</c>: the position buffers say it (and, after an image, the rotary
    /// position buffers say it plus the image's offset), the rotary tables cover it and every attention cache that still sees every key has
    /// room for the row, so nothing moves while the step runs.</summary>
    private void PrepareDecodeStep(Qwen4DecodeState st)
    {
        int p = st.Length;
        _ropeDelta = st.PositionDelta;
        _ropePosWritten.Clear();
        _selectionStepWritten.Clear();
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (_cfg.IsLinear(i)) continue;
            IBackend be = _layerBackends[i];
            ulong handle = DevicePosFor(be);
            if (handle == 0) continue;
            Qwen4AttentionCache cache = st.Layers[i].Attention!;
            if (!cache.AllVisible(p))
            {
                // Past the budget the step selects on the device where it can (Qwen4Model.SelectionStep.cs); else it runs the multi-row route.
                if (SelectionStepEligible(be, cache)) PrepareSelectionStep(be, cache, p);
                continue;
            }
            cache.EnsureRoomForOne(be);
            EnsureRopeTable(be, p + _ropeDelta + 1);
            if (_ropeDelta != 0) RopePosFor(be);
        }
        // The n-gram layer's stage reads the position too, though it may hold no attention layer.
        foreach (int layer in _ple.Keys) DevicePosFor(_layerBackends[layer]);
        _devicePosRow = -1;
        foreach ((IBackend be, ulong handle) in _devicePos)
            if (handle != 0) be.WriteDevicePos(handle, p + 1, p);
        _devicePosRow = p;
        foreach ((IBackend be, ulong handle) in _ropePos)
        {
            if (handle == 0 || _ropeDelta == 0) continue;
            be.WriteDevicePos(handle, p + _ropeDelta + 1, p + _ropeDelta);
            _ropePosWritten.Add(be);
        }
    }

    /// <summary>The resident <c>[rows, rotary dim]</c> cos and sin tables of text positions on <paramref name="be"/>, at least
    /// <paramref name="rows"/> long.</summary>
    private (Tensor Cos, Tensor Sin) EnsureRopeTable(IBackend be, int rows)
    {
        if (_ropeFull.TryGetValue(be, out (Tensor Cos, Tensor Sin) have) && have.Cos.Shape[0] >= rows) return have;
        int capacity = InitialRopeRows;
        while (capacity < rows) capacity *= 2;
        // One entry per rotated element: the decode rotation reads the table's width as its row stride.
        int R = _cfg.RotaryDim, half = R / 2;
        float[] cos = new float[(long)capacity * R], sin = new float[(long)capacity * R];
        Parallel.For(0, half, j =>
        {
            float invFreq = (float)(1.0 / Math.Pow(_cfg.RopeTheta, 2.0 * j / R));
            for (int t = 0; t < capacity; t++)
            {
                float ang = t * invFreq;
                cos[(long)t * R + j] = cos[(long)t * R + j + half] = MathF.Cos(ang);
                sin[(long)t * R + j] = sin[(long)t * R + j + half] = MathF.Sin(ang);
            }
        });
        if (have.Cos is not null)
        {
            be.FreeWeights([have.Cos, have.Sin]);
            have.Cos.Dispose();
            have.Sin.Dispose();
        }
        (Tensor Cos, Tensor Sin) table = (HostMath.Tensor(cos, capacity, R), HostMath.Tensor(sin, capacity, R));
        be.PreloadWeights([table.Cos, table.Sin]);
        _ropeFull[be] = table;
        _ropeGeneration++;
        return table;
    }

    /// <summary>True when this one-token step may try captured graphs: opted in, no capture has failed, and every backend keeps a device
    /// position buffer. Whether each segment captures (fused MoE, no expert offload, and past the budget a step that selects on the device)
    /// is decided per segment.</summary>
    private bool StepGraphEligible(Qwen4DecodeState st)
    {
        if (!(UseStepGraph ?? EngineKnobs.Qwen4StepGraph.Value) || _stepGraphFailed) return false;
        foreach (IBackend be in _layerBackends.Append(_outBackend))
        {
            if (DevicePosFor(be) != 0) continue;
            if (!_noDevicePosLogged)
            {
                _noDevicePosLogged = true;
                Logs.Info($"Qwen4 step graph: off, {be.Device} keeps decode positions on the host; every step runs eagerly.");
            }
            return false;
        }
        return true;
    }

    /// <summary>True when layers <paramref name="from"/>..<paramref name="to"/>-1 can run as captured work this step: every MoE layer takes the
    /// fused device-routed stage with no expert offload (the other routes read ids or rows back), and every attention cache still sees every
    /// key and has room for the row.</summary>
    private string? SegmentNotCapturable(Qwen4DecodeState st, int from, int to)
    {
        int p = st.Length - 1;
        for (int i = from; i < to; i++)
        {
            IBackend be = _layerBackends[i];
            if (_moe[i] is { } moe && moe.Offload is not null) return $"layer {i} has an expert offload attached";
            if (_moe[i] is { } fused && !fused.CanRunFused(be, 1)) return $"layer {i}'s MoE is not on the fused device-routed stage";
            if (!_cfg.IsLinear(i) && st.Layers[i].Attention is { } cache)
            {
                if (!cache.AllVisible(p) && !SelectionStepReady(be, cache))
                    return $"layer {i}'s attention is past the selection budget and its selection cannot read this step's counts on the device";
                if (!cache.FitsOneMore) return $"layer {i}'s attention cache has no room for the row";
            }
        }
        return null;
    }

    /// <summary>One text token through the trunk from captured segments: each segment's input row is written in place, its graph replayed (or
    /// captured and launched the first time), and the host parts between segments run as in the eager step.</summary>
    private float[] AdvanceGraphed(Qwen4DecodeState st, int id, long started, long prepareTicks)
    {
        long handOffBefore = _handOffTicks, finalBefore = _finalReadTicks;
        int segments;
        long eagerBefore = StepGraphStats.EagerSegments, launchesBefore = _outBackend.KernelLaunches;
        long capturesBefore = StepGraphStats.Captures + StepGraphStats.Recaptures;
        float[] rows;
        try
        {
            rows = AdvanceGraphedCore(st, id, out int segmentCount);
            segments = segmentCount;
            if (_ngramDeviceStep) CommitNgramStep(st);
        }
        finally
        {
            _ngramDeviceStep = false;
        }
        if (StepGraphStats.EagerSegments != eagerBefore)
        {
            StepGraphStats.PartialSteps++;
            return rows;
        }
        StepGraphStats.GraphSteps++;
        StepGraphStats.StepTicks += Stopwatch.GetTimestamp() - started;
        StepGraphStats.PrepareTicks += prepareTicks;
        StepGraphStats.HandOffTicks += _handOffTicks - handOffBefore;
        StepGraphStats.FinalReadTicks += _finalReadTicks - finalBefore;
        // Counted on a pure replay: a step that captured also counted the launches it recorded.
        if (launchesBefore >= 0 && StepGraphStats.Captures + StepGraphStats.Recaptures == capturesBefore)
        {
            StepGraphStats.OutsideLaunchesPerGraphStep = _outBackend.KernelLaunches - launchesBefore;
            if (!_outsideLaunchesLogged)
            {
                _outsideLaunchesLogged = true;
                Logs.Info($"Qwen4 step graph: a step replays {segments} segment graph(s) over {_cfg.NumLayers} layers and issues "
                    + $"{StepGraphStats.OutsideLaunchesPerGraphStep} kernel launches outside them.");
            }
        }
        return rows;
    }

    // Host time of the hand-off reads and the final read, summed over the steps (StepGraphCounters takes a graph step's share).
    private long _handOffTicks, _finalReadTicks;

    private float[] AdvanceGraphedCore(Qwen4DecodeState st, int id, out int segments)
    {
        int start = st.Length;
        segments = 0;
        try
        {
            st.Ids.Add(id);
            ReadOnlySpan<int> all = CollectionsMarshal.AsSpan(st.Ids);
            _ngramDeviceStep = PrepareNgramOnDevice(st);
            // A segment captured with the n-gram layer on the other side of the host is not this step's work.
            // So is one captured with another rotary offset (an image moved the text positions): it rotates from another buffer.
            if (!ReferenceEquals(_segmentState, st) || _segmentNgramDevice != _ngramDeviceStep || _segmentRopeDelta != _ropeDelta) ReleaseStepGraphs();
            _segmentState = st;
            _segmentNgramDevice = _ngramDeviceStep;
            _segmentRopeDelta = _ropeDelta;
            // The first stage gathers the row on the device when it holds the table and no host n-gram layer needs the stream first.
            bool deviceEmbed = DeviceEmbedFor(_layerBackends[0]) && (_ngramDeviceStep || !_ple.ContainsKey(0));
            if (deviceEmbed) _embedBackend!.WriteDeviceTokenId(_embedToken, id);
            float[]? host = deviceEmbed ? null : Embed([id], 1);
            Tensor? output = null;
            int from = 0;
            while (from < _cfg.NumLayers)
            {
                IBackend be = _layerBackends[from];
                if (!_ngramDeviceStep && _ple.TryGetValue(from, out Qwen4PleLayer? ple))
                {
                    CatchUpNgramHost(st, from);
                    using StageProfiler.Scope pleStage = StageProfiler.Begin(be, StageName, "ple");
                    float[] delta = ple.Forward(host!, all, start, st.Layers[from].PleGated!, be, PleDeviceFor(from, be));
                    for (int e = 0; e < host!.Length; e++) host[e] += delta[e];
                }
                int to = from + 1;
                while (to < _cfg.NumLayers && ReferenceEquals(_layerBackends[to], be) && (_ngramDeviceStep || !_ple.ContainsKey(to))) to++;
                bool last = to == _cfg.NumLayers && ReferenceEquals(be, _outBackend);
                output = RunSegment(st, be, from, to, last, host, out bool owned);
                segments++;
                if (!last || owned)
                {
                    long read = Stopwatch.GetTimestamp();
                    float[] rows = last ? FinalOutput(output) : ReadSegmentOutput(be, output);
                    if (last) _finalReadTicks += Stopwatch.GetTimestamp() - read;
                    else _handOffTicks += Stopwatch.GetTimestamp() - read;
                    if (owned) output.Dispose();
                    output = null;
                    if (last) return rows;
                    host = rows;
                }
                from = to;
            }
            if (output is null)
            {
                // The last layer's stage is not the output stage: the final read runs eagerly there.
                using Tensor x = HostMath.Tensor(host!, 1, _n, _d);
                (Tensor finalRows, _) = ReadGatedResidual(_outBackend, x, 1, Prefix + "hyper_connection_mixer.");
                using (finalRows) return FinalOutput(finalRows);
            }
            // The output belongs to the captured segment: read it, never dispose it.
            long finalRead = Stopwatch.GetTimestamp();
            float[] result = _logitsOut ? FinalOutput(output) : ReadSegmentOutput(_outBackend, output);
            _finalReadTicks += Stopwatch.GetTimestamp() - finalRead;
            return result;
        }
        catch
        {
            st.Faulted = true;
            throw;
        }
        finally
        {
            // An eager segment past the budget builds the step's rotary tables; they belong to this step only.
            ReleaseRopeTables();
        }
    }

    /// <summary>Runs layers <paramref name="from"/>..<paramref name="to"/>-1 (and the final read when <paramref name="last"/>) from the host row
    /// <paramref name="input"/>: replays the segment's graph, or captures it and launches it. Returns the segment's output tensor, owned by
    /// the segment.</summary>
    private Tensor RunSegment(Qwen4DecodeState st, IBackend be, int from, int to, bool last, float[]? input, out bool owned)
    {
        owned = false;
        // A capture bakes in the kernels the settings chose then (numerics.ssmScanStaged picks the fused step's scan, for one). After a
        // settings change, host-wide or a request's own knob profile (compared by its values: a recipe builds an equal one per call), the
        // segment is dropped and warms up on the kernels chosen now before it captures again, as a new sequence's does. Any host-wide change
        // counts, even to a knob these kernels never read: one warm-up step and one capture per segment, once per change.
        long settings = KnobStore.Generation;
        KnobProfile? profile = KnobProfileScope.Current;
        if (_segments.TryGetValue(from, out StepSegment? stale) && (stale.Settings != settings || !KnobProfile.SameSettings(stale.Profile, profile)))
        {
            Logs.Info($"Qwen4 step graph: layers {from}-{to - 1} on {be.Device} capture again after a settings change.");
            stale.Dispose();
            _segments.Remove(from);
            _warmSegments.Remove(from);
        }
        string? notCapturable = SegmentNotCapturable(st, from, to);
        // Counted once per step whether or not the segment could capture, so a back-off is a number of steps.
        if (BackoffFor(from).TakeBackoffStep()) notCapturable ??= "backing off after a capture ran out of device memory";
        if (notCapturable is not null || _warmSegments.Add(from))
        {
            // A segment that cannot be captured this step runs eagerly, and so does a segment's first step of a sequence: every weight and
            // scratch buffer it touches is then resident, so the capture on the next step records no upload or allocation outside its arena.
            owned = true;
            StepGraphStats.EagerSegments++;
            string reason = notCapturable ?? "warm-up before the capture";
            if (!_eagerReasons.TryGetValue(from, out string? before) || before != reason)
            {
                _eagerReasons[from] = reason;
                if (notCapturable is not null) Logs.Info($"Qwen4 step graph: layers {from}-{to - 1} on {be.Device} run eagerly: {reason}.");
            }
            return SegmentEagerly(st, from, to, last, input);
        }
        _eagerReasons.Remove(from);
        (int key, int rope) = Generations(st, from, to);
        string? recapture = null;
        if (_segments.TryGetValue(from, out StepSegment? segment) && segment.Key != key)
        {
            recapture = segment.Rope != rope ? "the rotary table grew" : "an attention cache grew (its buffers moved) or its selection went live";
            segment.Dispose();
            _segments.Remove(from);
            segment = null;
        }
        bool captured = segment is null;
        if (segment is null)
        {
            segment = new StepSegment(be, new Tensor(new TensorShape(2, _n, _d), DType.F32), key, rope, settings, profile);
            be.ResidentAllocateKv(segment.Input);
        }
        // The row is written in place (row 0 of two), so the captured read of it sees each step's row at the same address; without a host row
        // the segment gathers its row from the device embedding.
        if (input is not null)
        {
            using Tensor row = HostMath.Tensor(input, 1, _n, _d);
            be.CopyStrided(segment.Input, row, StridedCopySpec.Scatter(StridedView.Of(segment.Input.Shape).Slice(0, 0, 1)));
        }
        if (captured)
        {
            Tensor? output = null;
            object? graph = null;
            int[] counts = new int[to - from];
            for (int i = from; i < to; i++) counts[i - from] = st.Layers[i].Attention?.Count ?? 0;
            long launchesBefore = be.KernelLaunches;
            bool outOfMemory = false;
            try
            {
                graph = be.CaptureGraph(() => output = SegmentWork(st, be, input is null ? null : segment.Input, from, to, last));
            }
            catch (Exception ex) when (StepGraphCapture.IsDeviceOutOfMemory(ex))
            {
                outOfMemory = true;
                Logs.Warning($"Qwen4 step graph: layers {from}-{to - 1} on {be.Device} ran out of device memory capturing "
                    + $"({ex.Message}); this step runs eagerly.");
            }
            catch (Exception ex) when (!StepGraphCapture.IsOutOfMemory(ex))
            {
                Logs.Warning($"Qwen4 step graph: layers {from}-{to - 1} on {be.Device} did not capture ({ex.Message}); this step runs eagerly.");
            }
            if (graph is null || output is null)
            {
                // Nothing of the step ran on the device: take back the rows the capture counted and run the segment eagerly.
                segment.Dispose();
                if (outOfMemory) BackOffAfterOutOfMemory(from, be);
                else RecordCaptureFailure();
                RollBackRows(st, from, to, counts);
                owned = true;
                StepGraphStats.EagerSegments++;
                return SegmentEagerly(st, from, to, last, input);
            }
            long inside = launchesBefore < 0 ? -1 : be.KernelLaunches - launchesBefore;
            BackoffFor(from).RecordCaptured();
            if (recapture is null) StepGraphStats.Captures++;
            else StepGraphStats.Recaptures++;
            Logs.Info($"Qwen4 step graph: {(recapture is null ? "captured" : "re-captured")} layers {from}-{to - 1}{(last ? " and the final read" : "")} "
                + $"on {be.Device}, {(inside < 0 ? "?" : inside.ToString(System.Globalization.CultureInfo.InvariantCulture))} launches in the graph"
                + (recapture is null ? "." : $" ({recapture})."));
            segment.Graph = graph;
            segment.Output = output;
            _segments[from] = segment;
            // The capture ran the host bookkeeping (the attention rows); the launch runs the device work of this step. A launch that runs out
            // of memory (the graph's own allocations map then) ran nothing: the rows go back and the step runs eagerly.
            if (!TryLaunch(be, graph, from, to))
            {
                RollBackRows(st, from, to, counts);
                owned = true;
                StepGraphStats.EagerSegments++;
                return SegmentEagerly(st, from, to, last, input);
            }
            StepGraphReplays++;
            return output;
        }
        if (!TryLaunch(be, segment.Graph!, from, to))
        {
            owned = true;
            StepGraphStats.EagerSegments++;
            return SegmentEagerly(st, from, to, last, input);
        }
        StepGraphReplays++;
        for (int i = from; i < to; i++)
            if (!_cfg.IsLinear(i) && st.Layers[i].Attention is { } cache)
            {
                cache.CommitReplayedRow(StepPositions(st));
                if (cache.DeviceIndexerLive) cache.CommitReplayedIndexerRow();
            }
        return segment.Output!;
    }

    /// <summary>Launches a segment's graph; false when the launch ran out of device memory, after the segment's back-off began
    /// (<see cref="BackOffAfterOutOfMemory"/>, which also releases this graph).</summary>
    private bool TryLaunch(IBackend be, object graph, int from, int to)
    {
        try
        {
            be.LaunchGraph(graph);
            return true;
        }
        catch (Exception ex) when (StepGraphCapture.IsDeviceOutOfMemory(ex))
        {
            Logs.Warning($"Qwen4 step graph: layers {from}-{to - 1} on {be.Device} ran out of device memory launching ({ex.Message}); "
                + "this step runs eagerly.");
            BackOffAfterOutOfMemory(from, be);
            return false;
        }
    }

    /// <summary>Takes back the attention rows a capture counted for layers <paramref name="from"/>..<paramref name="to"/>-1.</summary>
    private static void RollBackRows(Qwen4DecodeState st, int from, int to, int[] counts)
    {
        for (int i = from; i < to; i++) st.Layers[i].Attention?.RollBackTo(counts[i - from]);
    }

    /// <summary>A segment run eagerly from its host input row; the caller owns the result.</summary>
    private Tensor SegmentEagerly(Qwen4DecodeState st, int from, int to, bool last, float[]? input)
    {
        Tensor x = input is null ? EmbedGatheredOnDevice() : HostMath.Tensor(input, 1, _n, _d);
        x = RunLayers(st, x, 1, [], st.Length - 1, null, StepPositions(st), from, to, pleDone: !_ngramDeviceStep && _ple.ContainsKey(from));
        if (!last) return x;
        using (x)
        {
            (Tensor finalRows, _) = ReadGatedResidual(_outBackend, x, 1, Prefix + "hyper_connection_mixer.");
            return finalRows;
        }
    }

    /// <summary>The device work of one segment: the row read from <paramref name="input"/>, the layers and, for the last, the final mixer read.</summary>
    private Tensor SegmentWork(Qwen4DecodeState st, IBackend be, Tensor? input, int from, int to, bool last)
    {
        Tensor x;
        if (input is null)
        {
            x = EmbedGatheredOnDevice();
        }
        else
        {
            x = new(new TensorShape(1, _n, _d), DType.F32);
            be.CopyStrided(x, input, StridedCopySpec.Gather(StridedView.Of(input.Shape).Slice(0, 0, 1)));
        }
        x = RunLayers(st, x, 1, [], st.Length - 1, null, StepPositions(st), from, to, pleDone: !_ngramDeviceStep && _ple.ContainsKey(from));
        if (!last) return x;
        using (x)
        {
            (Tensor finalRows, _) = ReadGatedResidual(_outBackend, x, 1, Prefix + "hyper_connection_mixer.");
            return finalRows;
        }
    }

    /// <summary>The captured output's contents after the last launch, without giving up its device buffer.</summary>
    private static float[] ReadSegmentOutput(IBackend be, Tensor output)
    {
        // A host read of the captured tensor would move its buffer to the host; a copy is read instead.
        using Tensor copy = new(output.Shape, DType.F32);
        be.Scale(copy, output, 1f);
        return copy.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>What a captured segment depends on that can move: the attention caches of its layers and the rotary tables, and whether each
    /// layer's selection is live (a live one attends through the selected route). The key is the sum of these, each of which only grows, so
    /// any change gives a larger key and never one an older capture holds.</summary>
    internal (int Key, int Rope) Generations(Qwen4DecodeState st, int from, int to)
    {
        int g = _ropeGeneration;
        for (int i = from; i < to; i++)
            if (st.Layers[i].Attention is { } cache) g += cache.Generation + (cache.IndexerLive ? 1 : 0);
        return (g, _ropeGeneration);
    }

    /// <summary>Counts one failed capture (<see cref="StepGraphFailureBudget"/>): a transient failure is retried on a later step, and only
    /// repeated ones turn the step graphs off for the model's life. True once they are off.</summary>
    internal bool RecordCaptureFailure()
    {
        if (_captureFailures.RecordFailure() && !_stepGraphFailed)
        {
            _stepGraphFailed = true;
            Logs.Warning($"Qwen4 step graph: {StepGraphFailureBudget.MaxFailures} captures failed; every step runs eagerly from here on.");
        }
        return _stepGraphFailed;
    }

    /// <summary>After segment <paramref name="from"/>'s capture or launch ran out of device memory on <paramref name="be"/>: no failure is
    /// counted, every captured segment on that device is released so its arena goes back, and that segment runs eagerly for its own back-off
    /// (<see cref="StepGraphFailureBudget.RecordOutOfMemory"/>), which grows while it keeps running out, whatever the other segments do.</summary>
    internal void BackOffAfterOutOfMemory(int from, IBackend be)
    {
        int steps = BackoffFor(from).RecordOutOfMemory();
        StepGraphStats.OutOfMemoryBackoffs++;
        // The segments of this step that already ran were read; the released ones warm up again, eagerly.
        foreach (int key in _segments.Where(entry => ReferenceEquals(entry.Value.Backend, be)).Select(static entry => entry.Key).ToArray())
        {
            StepSegment segment = _segments[key];
            _segments.Remove(key);
            _warmSegments.Remove(key);
            segment.Dispose();
        }
        Logs.Warning($"Qwen4 step graph: the captured segments on {be.Device} were released after running out of device memory; layers "
            + $"from {from} run eagerly for the next {steps} steps.");
    }

    /// <summary>The out-of-memory back-off of the segment starting at layer <paramref name="from"/>.</summary>
    private StepGraphFailureBudget BackoffFor(int from)
    {
        if (!_segmentBackoff.TryGetValue(from, out StepGraphFailureBudget? backoff)) _segmentBackoff[from] = backoff = new();
        return backoff;
    }

    /// <summary>Drops every captured segment (a new sequence state, or the model's disposal).</summary>
    private void ReleaseStepGraphs()
    {
        // Taken out of the map first, so a dispose that throws leaves no segment behind to be disposed again.
        StepSegment[] segments = [.. _segments.Values];
        _segments.Clear();
        _warmSegments.Clear();
        _segmentState = null;
        foreach (StepSegment segment in segments) segment.Dispose();
    }

    /// <summary>Drops the captured segments when they were captured against <paramref name="st"/>, which its owner is giving up: their graphs
    /// and graph-owned buffers are freed now rather than at the next step, so the next state is sized against that memory. Segments captured
    /// against another state are kept. Call between steps, on the thread that runs them.</summary>
    internal void ReleaseStepGraphs(Qwen4DecodeState st)
    {
        if (ReferenceEquals(_segmentState, st)) ReleaseStepGraphs();
    }

    /// <summary>The rotary tables and position buffers the step uses on <paramref name="be"/>.</summary>
    private void ReleaseDecodeResources()
    {
        foreach ((IBackend be, (Tensor Cos, Tensor Sin) table) in _ropeFull)
        {
            be.FreeWeights([table.Cos, table.Sin]);
            table.Cos.Dispose();
            table.Sin.Dispose();
        }
        _ropeFull.Clear();
        foreach ((IBackend be, ulong handle) in _devicePos)
            if (handle != 0) be.FreeDevicePos(handle);
        _devicePos.Clear();
        _devicePosRow = -1;
        foreach ((IBackend be, ulong handle) in _ropePos)
            if (handle != 0) be.FreeDevicePos(handle);
        _ropePos.Clear();
        _ropePosWritten.Clear();
        ReleaseSelectionStepInputs();
        if (_embedToken != 0) _embedBackend!.FreeDeviceTokenId(_embedToken);
        _embedToken = 0;
        _embedBackend = null;
    }

    /// <summary>One captured stretch of layers on one backend: its input rows, its graph and the output tensor the graph writes, with what
    /// it was captured under: the generations (<see cref="Generations"/>), <see cref="KnobStore.Generation"/> and the request's profile.</summary>
    private sealed class StepSegment(IBackend backend, Tensor input, int key, int rope, long settings, KnobProfile? profile) : IDisposable
    {
        internal Tensor Input { get; } = input;

        internal IBackend Backend { get; } = backend;

        internal int Key { get; } = key;

        internal int Rope { get; } = rope;

        internal long Settings { get; } = settings;

        internal KnobProfile? Profile { get; } = profile;

        internal object? Graph { get; set; }

        internal Tensor? Output { get; set; }

        public void Dispose()
        {
            // The output lives in the graph's arena: given up first, the arena's release has nothing of it to read back.
            Tensor? output = Output;
            object? graph = Graph;
            Output = null;
            Graph = null;
            output?.Dispose();
            try
            {
                if (graph is not null) Backend.DisposeGraph(graph);
            }
            finally
            {
                Input.Dispose();
            }
        }
    }
}
