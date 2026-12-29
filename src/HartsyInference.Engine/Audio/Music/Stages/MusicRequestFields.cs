using System.Globalization;
using HartsyInference.Audio.Io;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>The scalar settings of a <see cref="MusicRequest"/> by name, as text: what a stage bundle stores of the request, and what a resume reads back. A table, not
/// reflection, so a bundle holds exactly the listed names and never a path, a clip or a setting of the machine.</summary>
internal static class MusicRequestFields
{
    private sealed record Field(string Name, Func<MusicRequest, string?> Get, Func<MusicRequest, string, MusicRequest>? Set);

    private static readonly Field[] Table =
    [
        Text(nameof(MusicRequest.Prompt), r => r.Prompt, (r, v) => r with { Prompt = v }),
        Text(nameof(MusicRequest.Genre), r => r.Genre, (r, v) => r with { Genre = v }),
        Number(nameof(MusicRequest.Duration), r => r.Duration, (r, v) => r with { Duration = v }),
        new(nameof(MusicRequest.Seed), r => r.Seed is { } seed ? Int(seed) : null, (r, v) => r with { Seed = ParseInt(v) }),
        Number(nameof(MusicRequest.Shift), r => r.Shift, (r, v) => r with { Shift = v }),
        Whole(nameof(MusicRequest.InferSteps), r => r.InferSteps, (r, v) => r with { InferSteps = v }),
        Number(nameof(MusicRequest.CfgScale), r => r.CfgScale, (r, v) => r with { CfgScale = v }),
        Number(nameof(MusicRequest.Temperature), r => r.Temperature, (r, v) => r with { Temperature = v }),
        Whole(nameof(MusicRequest.TopK), r => r.TopK, (r, v) => r with { TopK = v }),
        Number(nameof(MusicRequest.TopP), r => r.TopP, (r, v) => r with { TopP = v }),
        Number(nameof(MusicRequest.RepetitionPenalty), r => r.RepetitionPenalty, (r, v) => r with { RepetitionPenalty = v }),
        Flag(nameof(MusicRequest.WholeSong), r => r.WholeSong, r => r with { WholeSong = true }),
        Text(nameof(MusicRequest.Cleanup), r => r.Cleanup, (r, v) => r with { Cleanup = v }),
        Whole(nameof(MusicRequest.Bpm), r => r.Bpm, (r, v) => r with { Bpm = v }),
        Text(nameof(MusicRequest.KeyScale), r => r.KeyScale, (r, v) => r with { KeyScale = v }),
        Text(nameof(MusicRequest.TimeSignature), r => r.TimeSignature, (r, v) => r with { TimeSignature = v }),
        Text(nameof(MusicRequest.VocalLanguage), r => r.VocalLanguage, (r, v) => r with { VocalLanguage = v }),
        Text(nameof(MusicRequest.InferMethod), r => r.InferMethod, (r, v) => r with { InferMethod = v }),
        Text(nameof(MusicRequest.GuidanceType), r => r.GuidanceType, (r, v) => r with { GuidanceType = v }),
        Truth(nameof(MusicRequest.UseErgTag), r => r.UseErgTag, (r, v) => r with { UseErgTag = v }),
        Truth(nameof(MusicRequest.UseErgLyric), r => r.UseErgLyric, (r, v) => r with { UseErgLyric = v }),
        Truth(nameof(MusicRequest.UseErgDiffusion), r => r.UseErgDiffusion, (r, v) => r with { UseErgDiffusion = v }),
        Number(nameof(MusicRequest.CfgIntervalStart), r => r.CfgIntervalStart, (r, v) => r with { CfgIntervalStart = v }),
        Number(nameof(MusicRequest.CfgIntervalEnd), r => r.CfgIntervalEnd, (r, v) => r with { CfgIntervalEnd = v }),
        Text(nameof(MusicRequest.LmModel), r => r.LmModel, (r, v) => r with { LmModel = v }),
        Truth(nameof(MusicRequest.Thinking), r => r.Thinking, (r, v) => r with { Thinking = v }),
        Number(nameof(MusicRequest.LmTemperature), r => r.LmTemperature, (r, v) => r with { LmTemperature = v }),
        Number(nameof(MusicRequest.LmCfgScale), r => r.LmCfgScale, (r, v) => r with { LmCfgScale = v }),
        Whole(nameof(MusicRequest.LmTopK), r => r.LmTopK, (r, v) => r with { LmTopK = v }),
        Number(nameof(MusicRequest.LmTopP), r => r.LmTopP, (r, v) => r with { LmTopP = v }),
        Text(nameof(MusicRequest.LmNegativePrompt), r => r.LmNegativePrompt, (r, v) => r with { LmNegativePrompt = v }),
        Text(nameof(MusicRequest.NegativePrompt), r => r.NegativePrompt, (r, v) => r with { NegativePrompt = v }),
        Text(nameof(MusicRequest.Yue2Cot), r => r.Yue2Cot, (r, v) => r with { Yue2Cot = v }),
        Text(nameof(MusicRequest.Yue2Abc), r => r.Yue2Abc, (r, v) => r with { Yue2Abc = v }),
        Number(nameof(MusicRequest.Yue2AbcTemperature), r => r.Yue2AbcTemperature, (r, v) => r with { Yue2AbcTemperature = v }),
        Number(nameof(MusicRequest.Yue2AbcTopP), r => r.Yue2AbcTopP, (r, v) => r with { Yue2AbcTopP = v }),
        Whole(nameof(MusicRequest.Yue2AbcTopK), r => r.Yue2AbcTopK, (r, v) => r with { Yue2AbcTopK = v }),
        Number(nameof(MusicRequest.Yue2AbcRepetitionPenalty), r => r.Yue2AbcRepetitionPenalty, (r, v) => r with { Yue2AbcRepetitionPenalty = v }),
        Whole(nameof(MusicRequest.Yue2AbcMaxTokens), r => r.Yue2AbcMaxTokens, (r, v) => r with { Yue2AbcMaxTokens = v }),
        Whole(nameof(MusicRequest.Yue2AbcPenaltyWindow), r => r.Yue2AbcPenaltyWindow, (r, v) => r with { Yue2AbcPenaltyWindow = v }),
        Whole(nameof(MusicRequest.Yue2PenaltyWindow), r => r.Yue2PenaltyWindow, (r, v) => r with { Yue2PenaltyWindow = v }),
        Whole(nameof(MusicRequest.Yue2MinTokens), r => r.Yue2MinTokens, (r, v) => r with { Yue2MinTokens = v }),
        // The adapters are recorded by file name and strength so a resume can say they differ; they are never restored, because the name alone does not find the file.
        new(nameof(MusicRequest.Loras), r => LoraNames(r.Loras), null),
        Number(nameof(MusicRequest.CoverStrength), r => r.CoverStrength, (r, v) => r with { CoverStrength = v }),
        Flag(nameof(MusicRequest.KeepHarmony), r => r.KeepHarmony, r => r with { KeepHarmony = true }),
        Flag(nameof(MusicRequest.Instrumental), r => r.Instrumental, r => r with { Instrumental = true }),
        Number(nameof(MusicRequest.ReferenceStartSeconds), r => r.ReferenceStartSeconds, (r, v) => r with { ReferenceStartSeconds = v }),
        Number(nameof(MusicRequest.ReferenceEndSeconds), r => r.ReferenceEndSeconds, (r, v) => r with { ReferenceEndSeconds = v }),
        Flag(nameof(MusicRequest.MaskAwayClip), r => r.MaskAwayClip, r => r with { MaskAwayClip = true }),
        new(nameof(MusicRequest.WavFormat), r => r.WavFormat?.ToString(), (r, v) => r with { WavFormat = Enum.Parse<WavSampleFormat>(v) }),
        // A decoder is named, never restored: the name of a local file does not find it.
        new(nameof(MusicRequest.Decoder), r => DecoderName(r.Decoder), null),
    ];

    private static readonly Dictionary<string, Field> ByName = Table.ToDictionary(field => field.Name, StringComparer.Ordinal);

    /// <summary>Properties that are not stored on purpose: the clips and video (binary), the settings of the machine, the numbers that only describe a clip, and the save and resume
    /// inputs themselves. A test checks every <see cref="MusicRequest"/> property is either in the table or here.</summary>
    internal static readonly IReadOnlySet<string> Exempt = new HashSet<string>(StringComparer.Ordinal)
    {
        nameof(MusicRequest.Continuation), nameof(MusicRequest.Repaint), nameof(MusicRequest.RepaintStart), nameof(MusicRequest.RepaintEnd),
        nameof(MusicRequest.Cover), nameof(MusicRequest.ReferenceAudio), nameof(MusicRequest.ReferenceVocal), nameof(MusicRequest.ReferenceInstrumental),
        nameof(MusicRequest.Video), nameof(MusicRequest.Memory), nameof(MusicRequest.Vram), nameof(MusicRequest.Settings), nameof(MusicRequest.SaveStages),
        nameof(MusicRequest.ResumeFrom), nameof(MusicRequest.ResumeStage),
    };

    /// <summary>The stored names.</summary>
    internal static IEnumerable<string> Names => ByName.Keys;

    /// <summary>True when <paramref name="name"/> is a stored name.</summary>
    internal static bool IsKnown(string name) => ByName.ContainsKey(name);

    /// <summary>The value of <paramref name="name"/> as text, or null when the request leaves it unset.</summary>
    internal static string? Get(MusicRequest request, string name) => ByName[name].Get(request);

    /// <summary>The set fields of <paramref name="request"/>, by name.</summary>
    internal static SortedDictionary<string, string> Describe(MusicRequest request)
    {
        SortedDictionary<string, string> values = new(StringComparer.Ordinal);
        foreach (Field field in Table)
        {
            if (field.Get(request) is { } value) values[field.Name] = value;
        }
        return values;
    }

    /// <summary>The request with <paramref name="name"/> set to <paramref name="value"/>; the request itself for a field that is never restored.</summary>
    internal static MusicRequest Set(MusicRequest request, string name, string value)
    {
        Field field = ByName[name];
        try
        {
            return field.Set is null ? request : field.Set(request, value);
        }
        catch (Exception ex) when (ex is FormatException or OverflowException or ArgumentException)
        {
            throw new StageBundleException($"The bundle's {name} '{Shorten(value)}' is not a value this engine can read.");
        }
    }

    private static string Shorten(string value) => value.Length <= 40 ? value : value[..40] + "...";

    private static string Int(int value) => value.ToString(CultureInfo.InvariantCulture);

    private static int ParseInt(string value) => int.Parse(value, NumberStyles.Integer, CultureInfo.InvariantCulture);

    private static double ParseDouble(string value) => double.Parse(value, NumberStyles.Float, CultureInfo.InvariantCulture);

    private static Field Text(string name, Func<MusicRequest, string?> get, Func<MusicRequest, string, MusicRequest> set)
        => new(name, request => get(request) is { } value && !string.IsNullOrWhiteSpace(value) ? value : null, set);

    private static Field Number(string name, Func<MusicRequest, double?> get, Func<MusicRequest, double, MusicRequest> set)
        => new(name, request => get(request) is { } value ? value.ToString("R", CultureInfo.InvariantCulture) : null, (request, text) => set(request, ParseDouble(text)));

    private static Field Whole(string name, Func<MusicRequest, int?> get, Func<MusicRequest, int, MusicRequest> set)
        => new(name, request => get(request) is { } value ? Int(value) : null, (request, text) => set(request, ParseInt(text)));

    private static Field Truth(string name, Func<MusicRequest, bool?> get, Func<MusicRequest, bool, MusicRequest> set)
        => new(name, request => get(request) is { } value ? (value ? "true" : "false") : null, (request, text) => set(request, bool.Parse(text)));

    private static Field Flag(string name, Func<MusicRequest, bool> get, Func<MusicRequest, MusicRequest> set)
        => new(name, request => get(request) ? "true" : null, (request, text) => bool.Parse(text) ? set(request) : request);

    /// <summary>The LoRAs as <c>file@strength</c> joined by <c>+</c>, in order; null when there are none. Only the file name is kept.</summary>
    internal static string? LoraNames(LoraStack? loras)
        => loras is { Entries.Count: > 0 }
            ? string.Join("+", loras.Entries.Select(entry => $"{Path.GetFileName(entry.Model.Replace('\\', '/'))}@{entry.Weight.ToString("R", CultureInfo.InvariantCulture)}"))
            : null;

    /// <summary>The decoder as a name: <c>standard</c> and <c>legacy</c> as written, a path as its file name.</summary>
    internal static string? DecoderName(string? decoder)
        => string.IsNullOrWhiteSpace(decoder) ? null : Path.GetFileName(decoder.Trim().Replace('\\', '/'));
}
