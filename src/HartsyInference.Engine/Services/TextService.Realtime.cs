using System.Runtime.CompilerServices;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Multimodal.Streaming;
using HartsyInference.LLM.Sampling;

namespace HartsyInference.Engine.Services;

/// <summary>Live vision-language sessions in the text service.</summary>
public sealed partial class TextService
{
    /// <inheritdoc/>
    /// <remarks>The session holds the slot's lock until it is disposed, so the slot's model cannot be replaced or unloaded under it; an
    /// unload waits for it as for any request and reports a timeout if the session outlives the wait. Each forward takes the device gate
    /// on its own, so the device's other services run between tokens.</remarks>
    public async Task<IRealtimeVlmSession> OpenRealtimeAsync(ModelSpec spec, RealtimeVlmRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        cancel.ThrowIfCancellationRequested();
        TextRequest load = ResolveAuto(spec.LocalPath, new TextRequest
        {
            Messages = [], Device = request.Device, LowVramQuant = request.LowVramQuant, WeightPrecision = request.WeightPrecision,
        }, preview: false);
        string deviceKey = NormalizeDeviceKey(load.Device);
        TextDeviceSlot slot = _slots.GetOrAdd(deviceKey, static _ => new TextDeviceSlot());
        await slot.Lock.WaitAsync(cancel).ConfigureAwait(false);
        RealtimeVlmSession? session = null;
        int[]? ordinals = null;
        try
        {
            await Task.Run(() =>
            {
                if (slot.HasLeases && ReplacesLoadedModel(slot, spec.LocalPath) && !slot.WaitForLeases(TimeSpan.FromSeconds(UnloadWaitSeconds)))
                    throw new HartsyInferenceException($"Scheduled requests on '{slot.LoadedPath}' did not finish within {UnloadWaitSeconds}s; retry.");
                using IDisposable gate = DeviceGate.AcquireAllOrdinals(LoadGateOrdinalsFor(slot, deviceKey, spec.LocalPath, load.Memory), cancel);
                LoadInto(slot, deviceKey, spec, load, cancel);
            }, cancel).ConfigureAwait(false);
            if (slot.MossVl is not { } runtime)
            {
                cancel.ThrowIfCancellationRequested();
                throw new NotSupportedException(
                    $"Live vision sessions are served for MOSS-VL-Realtime; '{spec.Requested}' is not a streaming vision-language model.");
            }

            // Only the runtime this session acquired can be released, including a cancelled start.
            ordinals = [.. GateOrdinalsFor(slot, deviceKey)];
            cancel.ThrowIfCancellationRequested();
            RealtimeVlmOptions options = new()
            {
                FrameQueueSize = request.FrameQueueSize,
                MaxTokensPerSecond = request.MaxTokensPerSecond ?? new RealtimeVlmOptions().MaxTokensPerSecond,
                MaxFramesPerCycle = request.MaxFramesPerCycle ?? 0,
                Sampling = request.Temperature is null && request.TopP is null && request.Seed is null
                    ? null
                    : new SamplingOptions
                    {
                        Temperature = request.Temperature ?? 1.0f,
                        TopP = request.TopP ?? 1.0f,
                        Seed = request.Seed ?? 0,
                    },
            };
            session = runtime.OpenRealtime(options, request.MaxVisionTokens,
                c => DeviceGate.AcquireAllOrdinals(ordinals, c));
            cancel.ThrowIfCancellationRequested();
            session.Start(request.SystemPrompt, request.InitialPrompt);
            cancel.ThrowIfCancellationRequested();
            slot.RecordRetention(load);
            Logs.Info($"[TextService] Opened a live MOSS-VL session on {deviceKey}.");
            return new LiveVlmSession(session, this, slot, load, ordinals);
        }
        catch
        {
            try { await CloseRealtimeAsync(slot, session, load, ordinals).ConfigureAwait(false); }
            catch (Exception error) { Logs.Debug($"[TextService] Live session cleanup failed: {error.Message}"); }
            throw;
        }
    }

    /// <summary>Stop the loop before taking its device gates. Null ordinals mean no live runtime was acquired. The slot
    /// stays locked until the last model access and any requested unload have finished.</summary>
    internal async ValueTask CloseRealtimeAsync(TextDeviceSlot slot, IAsyncDisposable? session, TextRequest load, int[]? ordinals)
    {
        try
        {
            if (session is not null) await session.DisposeAsync().ConfigureAwait(false);
            if (load.AlwaysFreeMemory != true || ordinals is null) return;
            bool freed;
            using (DeviceGate.AcquireAllOrdinals(ordinals))
                freed = ReleaseSlotModel(slot);
            if (freed) CollectReleased(reclaim: true);
        }
        finally
        {
            slot.Lock.Release();
        }
    }

    /// <summary>The Engine face of a <see cref="RealtimeVlmSession"/>; disposing it stops the loop and releases the slot.</summary>
    private sealed class LiveVlmSession(RealtimeVlmSession inner, TextService owner, TextDeviceSlot slot, TextRequest load, int[] ordinals) : IRealtimeVlmSession
    {
        private int _disposed;

        public RealtimeVlmSessionStats Stats
        {
            get
            {
                RealtimeVlmStats s = inner.Stats;
                return new RealtimeVlmSessionStats(s.TextTokens, s.VisionTokens, s.GeneratedTokens, s.FramesProcessed, s.FramesDropped);
            }
        }

        public bool PushFrame(ImageData frame, double timestampSeconds)
        {
            ArgumentNullException.ThrowIfNull(frame);
            return inner.PushFrame(new RawRgbFrame(frame.Rgb, frame.Width, frame.Height), timestampSeconds);
        }

        public void PushPrompt(string prompt) => inner.PushPrompt(prompt);

        public async IAsyncEnumerable<RealtimeVlmChunk> StreamAsync([EnumeratorCancellation] CancellationToken cancel = default)
        {
            await foreach (RealtimeVlmEvent e in inner.ReadAsync(cancel).ConfigureAwait(false))
            {
                yield return e.Kind switch
                {
                    RealtimeVlmEventKind.RoundStart => new RealtimeVlmChunk(RealtimeVlmChunkKind.RoundStart, e.Text),
                    RealtimeVlmEventKind.Text => new RealtimeVlmChunk(RealtimeVlmChunkKind.Text, e.Text),
                    RealtimeVlmEventKind.Silence => new RealtimeVlmChunk(RealtimeVlmChunkKind.Silence, e.Text),
                    RealtimeVlmEventKind.Control => new RealtimeVlmChunk(RealtimeVlmChunkKind.Control, e.Text),
                    RealtimeVlmEventKind.FramesDropped => new RealtimeVlmChunk(RealtimeVlmChunkKind.FramesDropped, Count: e.Count),
                    _ => new RealtimeVlmChunk(RealtimeVlmChunkKind.Error, e.Text),
                };
            }
        }

        public ValueTask DisposeAsync() => Interlocked.Exchange(ref _disposed, 1) == 0
            ? owner.CloseRealtimeAsync(slot, inner, load, ordinals)
            : ValueTask.CompletedTask;
    }
}
