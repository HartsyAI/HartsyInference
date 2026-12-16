using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Models.DeepseekOcr;

namespace HartsyInference.Engine.Services;

/// <summary>Unlimited-SVG (a DeepSeek-OCR-family model) in the text service: an image goes in and SVG text comes out. The model has its own loader and one
/// fixed prompt, so it takes neither the GGUF language-model path nor a scheduler: a request runs on the pipeline route through <see cref="DeepseekOcrRuntime"/>.</summary>
public sealed partial class TextService
{
    /// <summary>The reply limit the model card uses for a page of SVG; a request that does not set one gets it.</summary>
    internal const int DeepseekOcrDefaultMaxTokens = 30_000;

    /// <summary>The reply limit a model takes when a request does not set one, or null when the model has no special default. Reads the folder's
    /// <c>config.json</c> only.</summary>
    public static int? DefaultMaxTokens(string? localPath) =>
        !string.IsNullOrWhiteSpace(localPath) && Directory.Exists(localPath) && DeepseekOcrRuntime.Recognizes(localPath) ? DeepseekOcrDefaultMaxTokens : null;

    /// <summary>Loads a DeepSeek-OCR-family checkpoint folder onto <paramref name="slot"/>. Caller has already unloaded what the slot held.</summary>
    private void LoadDeepseekOcr(TextDeviceSlot slot, string deviceKey, string path, TextRequest request)
    {
        if (slot.ExtraStageBackends is not null)
            DisposeStageBackends(slot);
        string buildSelector = string.IsNullOrWhiteSpace(request.Device) ? PrimaryDeviceKey() : request.Device.Trim().ToLowerInvariant();
        string[] shardDevices = ResolveShardDevices(deviceKey);
        if (shardDevices.Length >= 2)
        {
            Logs.Warning($"[TextService] '{deviceKey}' requests a {shardDevices.Length}-way split, but Unlimited-SVG loads on one device. "
                + $"Loading on '{shardDevices[0]}' only; the rest of the device list is ignored.");
            deviceKey = shardDevices[0];
            buildSelector = shardDevices[0];
        }

        IBackend backend = slot.Backend ??= CreateBackendFor(buildSelector);
        ApplyCacheWeightCastsOverride(slot, request, [backend]);
        try
        {
            slot.DeepseekOcr = DeepseekOcrRuntime.Load(path, backend);
        }
        catch
        {
            // A preload that ran out of memory part-way leaves weights resident in the backend's cache; with slot.DeepseekOcr unset the next
            // UnloadSlot would skip the device cleanup.
            try { backend.FreeAllDeviceMemory(); }
            catch (Exception freeError) { Logs.Warning($"[TextService] Freeing device memory after a failed Unlimited-SVG load failed: {freeError.Message}"); }
            throw;
        }

        slot.Scheduler = null;
        slot.PlannedPlacement = null;
        slot.PlacementRequested = null;
        slot.PreloadRedundantWeightSplitsApplied = null;
        slot.LoadedPath = path;
        Logs.Info($"[TextService] Loaded Unlimited-SVG '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' (vision tower and decoder) on {deviceKey}.");
    }

    /// <summary>Reads the last user message's image and writes its SVG. The reply's text is the first well-formed SVG document in what the model wrote;
    /// when there is none (the reply stopped at its token limit, or is not XML) the raw text is returned with the reason logged, so nothing is lost.</summary>
    private static GenOutcome RunDeepseekOcr(TextDeviceSlot slot, TextRequest request, Action<TextChunk>? sink, CancellationToken cancel)
    {
        RequireNoStopStrings(request, "Unlimited-SVG");
        if (request.ForcedTokenIds is not null || request.ReturnTokenScores)
            throw new HartsyInferenceException("Teacher forcing and token scores are not served for Unlimited-SVG.");
        IReadOnlyList<ImageData> images = LastUserMedia(request)?.Images ?? [];
        if (images.Count == 0)
            throw new HartsyInferenceException("Unlimited-SVG turns an image into SVG: attach an image (CLI: --image) to the user message.");
        if (images.Count > 1 && slot.LoggedSettingMismatches.Add("DeepseekOcrImages"))
            Logs.Info("[TextService] Unlimited-SVG reads one image per request; the last one is used.");
        if (!string.IsNullOrWhiteSpace(LastUserText(request)) && slot.LoggedSettingMismatches.Add("DeepseekOcrPrompt"))
            Logs.Info($"[TextService] Unlimited-SVG answers one fixed prompt ('{DeepseekOcrRuntime.Prompt}'); the message text is not used.");
        // Greedy, as the model card decodes it, unless the caller asks for a temperature.
        SamplingOptions sampling = request.Temperature is > 0
            ? SamplingOptions.Default with { Temperature = (float)request.Temperature.Value, TopP = (float)(request.TopP ?? 1.0), TopK = Math.Max(0, request.TopK ?? 0), Seed = request.Seed >= 0 ? (ulong)request.Seed : 0UL }
            : SamplingOptions.GreedyPreset;
        DeepseekOcrGeneration run = slot.DeepseekOcr!.Generate(images[^1], request.MaxTokens, sampling,
            sink is null ? null : delta => sink(new TextChunk { Kind = TextChunkKind.Chunk, Text = delta }),
            tokens => Logs.Info($"[TextService] Unlimited-SVG: {tokens} reply tokens so far."), cancel);
        SvgExtraction svg = SvgOutput.Extract(run.Reply.Text);
        string text = run.Reply.Text;
        if (svg.IsValid)
        {
            text = svg.Svg!;
            foreach (string finding in svg.Findings)
                Logs.Warning($"[TextService] The SVG holds a {finding}; it is returned as written and nothing in it was run or fetched.");
        }
        else
        {
            Logs.Warning($"[TextService] Unlimited-SVG's reply is not a usable SVG document: {svg.Failure}");
        }

        Logs.Info($"[TextService] Unlimited-SVG: {run.Reply.PromptTokens} prompt tokens, {run.Reply.Tokens} reply tokens in {run.TotalSeconds:F1} s "
            + $"(tower {run.TowerSeconds:F1} s).");
        return new GenOutcome(text, run.Reply.StoppedOnToken && svg.IsValid ? StopReason.Stop : StopReason.Length, run.Reply.PromptTokens, run.Reply.Tokens,
            PrefillMilliseconds: run.Reply.PrefillMilliseconds + run.TowerSeconds * 1000, DecodeMilliseconds: run.Reply.DecodeMilliseconds);
    }
}
