using HartsyInference.Audio.Io;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Requests;

/// <summary>Native text-to-music request. Flat fields cover the common and ACE-Step/HeartMuLa knobs; the LM-planner block drives ACE-Step's 5 Hz planner; and the continuation/repaint/cover inputs select the editing mode over a supplied source clip (null on all three = plain text-to-music).</summary>
public sealed record MusicRequest
{
    /// <summary>The music description prompt.</summary>
    public required string Prompt { get; init; }

    /// <summary>Genre/style tag (ACE-Step style prompt, YuE genre); null for MusicGen/AudioGen.</summary>
    public string? Genre { get; init; }

    /// <summary>Target duration in seconds; null takes the family's recipe default.</summary>
    public double? Duration { get; init; }

    /// <summary>Sampling seed. Null when the caller gave none: a new song samples with 0, and a resume takes the seed of its bundle.</summary>
    public int? Seed { get; init; }

    /// <summary>Noise-schedule shift (ACE-Step); null uses the variant default.</summary>
    public double? Shift { get; init; }

    /// <summary>Diffusion step count (ACE-Step); null uses the variant default.</summary>
    public int? InferSteps { get; init; }

    /// <summary>Classifier-free guidance scale; null uses the pipeline default (1.0 disables the 2× CFG pass).</summary>
    public double? CfgScale { get; init; }

    /// <summary>Sampling temperature (HeartMuLa); null uses the pipeline default.</summary>
    public double? Temperature { get; init; }

    /// <summary>Top-K sampling cutoff (HeartMuLa); null uses the pipeline default. YuE2: 0 keeps the model default; a negative value is refused.</summary>
    public int? TopK { get; init; }

    /// <summary>Nucleus sampling threshold (YuE); null uses the pipeline default.</summary>
    public double? TopP { get; init; }

    /// <summary>Repetition penalty (YuE); null uses the pipeline default. Below 1 it would reward repetition — YuE loops into instrumental phrases without it, so the loader floors it at 1.</summary>
    public double? RepetitionPenalty { get; init; }

    /// <summary>Renders the audio latents in one piece instead of in overlapping windows (ACE Music V1 Flash). Memory then grows with the
    /// song.</summary>
    public bool WholeSong { get; init; }

    /// <summary>Cleanup of the finished audio before its loudness is set: "off" (as is null), "buzz" (only the pattern that the decoder repeats with
    /// every frame), "light" or "strong" (that, and hiss in quiet moments by up to 6 or 10 dB). The hiss part is unproven and can darken soft
    /// treble. An unknown word is refused before a model loads, and so is a level on a family that cannot do it. Only ACE Music V1 Flash can
    /// today.</summary>
    public string? Cleanup { get; init; }

    /// <summary>BPM meta (ACE-Step prompt template); null = "N/A".</summary>
    public int? Bpm { get; init; }

    /// <summary>Key/scale meta (ACE-Step prompt template); null = "N/A".</summary>
    public string? KeyScale { get; init; }

    /// <summary>Time-signature meta (ACE-Step prompt template); null = "N/A".</summary>
    public string? TimeSignature { get; init; }

    /// <summary>Lyric vocal language (ACE-Step lyric template); null = "en".</summary>
    public string? VocalLanguage { get; init; }

    /// <summary>ODE or SDE diffusion solver (ACE-Step); null takes the family's recipe default.</summary>
    public string? InferMethod { get; init; }

    /// <summary>ACE-Step guidance blend: "apg", "cfg" or "adg" (ADG is the former <c>UseAdg</c> switch); null takes the family's recipe default.</summary>
    public string? GuidanceType { get; init; }

    /// <summary>ACE-Step v1 ERG: weaken (rather than zero) the null TEXT embedding for the uncond branch. Null = the model default (upstream defaults true). ACE-Step 1.5 has no ERG and refuses explicit values.</summary>
    public bool? UseErgTag { get; init; }

    /// <summary>ACE-Step v1 ERG: the uncond context keeps the lyrics with a weakened lyric encoder. Null = default (true).</summary>
    public bool? UseErgLyric { get; init; }

    /// <summary>ACE-Step v1 ERG: run the uncond DiT forwards with weakened attention queries. Null = default (true).</summary>
    public bool? UseErgDiffusion { get; init; }

    /// <summary>CFG active-interval start over t (ACE-Step base/sft); null takes the family's recipe default.</summary>
    public double? CfgIntervalStart { get; init; }

    /// <summary>CFG active-interval end over t (ACE-Step base/sft); null takes the family's recipe default.</summary>
    public double? CfgIntervalEnd { get; init; }

    /// <summary>ACE-Step 5 Hz LM planner selection: null or "none" for no planner, or "0.6b" / "4b".</summary>
    public string? LmModel { get; init; }

    /// <summary>LM planner CoT thinking phase on/off; null takes the family's recipe default.</summary>
    public bool? Thinking { get; init; }

    /// <summary>LM planner sampling temperature; null takes the family's recipe default.</summary>
    public double? LmTemperature { get; init; }

    /// <summary>LM planner CFG scale; null takes the family's recipe default.</summary>
    public double? LmCfgScale { get; init; }

    /// <summary>LM planner top-K cutoff; null takes the family's recipe default.</summary>
    public int? LmTopK { get; init; }

    /// <summary>LM planner top-P cutoff; null takes the family's recipe default.</summary>
    public double? LmTopP { get; init; }

    /// <summary>LM planner negative prompt; null for none.</summary>
    public string? LmNegativePrompt { get; init; }

    /// <summary>YuE2's symbolic-planning mode: <c>full</c> (melody and chords), <c>melody</c> (melody only,
    /// recommended for covers), or <c>off</c> (straight to audio). Null takes <c>full</c>. ACE Music V1 Flash takes <c>off</c> (its
    /// default) and <c>full</c> for its own score, and the score's sampling fields below.</summary>
    public string? Yue2Cot { get; init; }

    /// <summary>YuE2: an externally supplied or edited ABC score. When set, the planning pass is skipped and this
    /// score is used verbatim. Ignored when <see cref="Yue2Cot"/> is <c>off</c>.</summary>
    public string? Yue2Abc { get; init; }

    /// <summary>YuE2: sampling temperature for the score planner, which runs far cooler than the semantic pass
    /// (0.7 against 1.0). The shared <see cref="Temperature"/> applies to the semantic pass only.</summary>
    public double? Yue2AbcTemperature { get; init; }

    /// <summary>YuE2: nucleus threshold for the score planner (release default 0.9).</summary>
    public double? Yue2AbcTopP { get; init; }

    /// <summary>YuE2: top-k for the score planner (release default 30); 0 keeps the default, a negative value is refused.</summary>
    public int? Yue2AbcTopK { get; init; }

    /// <summary>YuE2: repetition penalty for the score planner (release default 1.005 — far gentler than the
    /// semantic pass's 1.2, because a score repeats by design).</summary>
    public double? Yue2AbcRepetitionPenalty { get; init; }

    /// <summary>YuE2: token budget for the score planner (release default 4096); 0 keeps the default, a negative value is refused.</summary>
    public int? Yue2AbcMaxTokens { get; init; }

    /// <summary>YuE2: how many recently emitted ids the score planner's repetition penalty counts over (release
    /// default 100, against the semantic pass's 50).</summary>
    public int? Yue2AbcPenaltyWindow { get; init; }

    /// <summary>YuE2: how many recently emitted ids the semantic pass's repetition penalty counts over (release
    /// default 50; the planner uses 100).</summary>
    public int? Yue2PenaltyWindow { get; init; }

    /// <summary>YuE2: tokens the semantic pass must emit before it may stop (release default 200), which is what
    /// stops a song ending a fraction of a second in.</summary>
    public int? Yue2MinTokens { get; init; }

    /// <summary>LoRAs to merge into the model's weights before loading, the same stack the image and video requests take. Changing the set reloads the model, so it is part of the runner cache key. YuE2 and MiniMax Music 3 consume these; the other families refuse them.</summary>
    public LoraStack? Loras { get; init; }

    /// <summary>Continuation seed audio: extend this clip forward. Null for none.</summary>
    public AudioClip? Continuation { get; init; }

    /// <summary>Repaint (inpaint) source audio: regenerate the [<see cref="RepaintStart"/>, <see cref="RepaintEnd"/>] span while preserving the rest. Null for none.</summary>
    public AudioClip? Repaint { get; init; }

    /// <summary>Repaint span start in seconds (used when <see cref="Repaint"/> is set).</summary>
    public double RepaintStart { get; init; }

    /// <summary>Repaint span end in seconds (used when <see cref="Repaint"/> is set).</summary>
    public double RepaintEnd { get; init; }

    /// <summary>Cover source audio: re-render this clip under the new prompt/style. Null for none.</summary>
    public AudioClip? Cover { get; init; }

    /// <summary>Cover conditioning strength (0 keeps the source, 1 fully re-renders); null takes the family's recipe default.</summary>
    public double? CoverStrength { get; init; }

    /// <summary>A cover that goes through a score (a family that declares <see cref="Recipes.MusicInputs.ScoreCover"/>) keeps the recording's chords: the full
    /// transcription is rendered with chord-annotated planning. Unset, the melody alone is rendered and the family arranges the accompaniment itself.
    /// A family that covers another way, or a request with no <see cref="Cover"/>, reports it as ignored.</summary>
    public bool KeepHarmony { get; init; }

    /// <summary>Renders the song with no singing. A family that declares <see cref="Recipes.MusicInputs.ScoreInstrumental"/> moves the vocal melody of its score to the
    /// instrumental voice and sends only the section tags as lyrics; a family that declares <see cref="Recipes.MusicInputs.Instrumental"/> reads it in its own mapping;
    /// every other family refuses it by name, because a song with vocals would be the wrong answer.</summary>
    public bool Instrumental { get; init; }

    /// <summary>Reference audio for in-context learning: the generation continues this clip's style/voice rather than starting cold (YuE's <c>--use_audio_prompt</c>). Encoded to codec tokens and spliced into the first segment's prompt. Ignored when <see cref="ReferenceVocal"/> and <see cref="ReferenceInstrumental"/> are both set — a dual-track reference wins, matching upstream's branch order. Null for none.</summary>
    public AudioClip? ReferenceAudio { get; init; }

    /// <summary>Isolated vocal stem of a dual-track reference (YuE's <c>--vocal_track_prompt_path</c>). Must be paired with <see cref="ReferenceInstrumental"/> and cover the same span; the two are interleaved into the prompt so the model reads them as its own two output tracks. Null for none.</summary>
    public AudioClip? ReferenceVocal { get; init; }

    /// <summary>Isolated instrumental stem of a dual-track reference (YuE's <c>--instrumental_track_prompt_path</c>). Pairs with <see cref="ReferenceVocal"/>. Null for none.</summary>
    public AudioClip? ReferenceInstrumental { get; init; }

    /// <summary>Start second of the span taken from the reference audio (YuE's <c>--prompt_start_time</c>); null takes the family's recipe default.</summary>
    public double? ReferenceStartSeconds { get; init; }

    /// <summary>End second of the span taken from the reference audio (YuE's <c>--prompt_end_time</c>); null takes the family's recipe default. The upstream default of 30 s is a real cap, not just a default: the excerpt occupies the model's context ahead of every generated segment.</summary>
    public double? ReferenceEndSeconds { get; init; }

    /// <summary>Negative prompt for classifier-free guidance (ControlFoley); null for none.</summary>
    public string? NegativePrompt { get; init; }

    /// <summary>ControlFoley: source video to score; the output is cut to the clip if shorter than <see cref="Duration"/>. Needs ffmpeg.</summary>
    public VideoClip? Video { get; init; }

    /// <summary>ControlFoley: ignore the video's CLIP stream (the official <c>--mask_away_clip</c>).</summary>
    public bool MaskAwayClip { get; init; }

    /// <summary>Asks for the stage bundle of the run in <see cref="AudioResult.StageBundle"/> (or <see cref="ScorePlanResult.StageBundle"/> for a score pass): one file holding the score, the tokens and the latents the run made,
    /// for a family that declares stages (<see cref="Recipes.MusicConstraints.Stages"/>). The others refuse it by name.</summary>
    public bool SaveStages { get; init; }

    /// <summary>A stage bundle from an earlier run to continue from, which skips the stages it holds. A family that declares no stages refuses it. The request's own fields are read as for any run, and an unset one takes the bundle's value.
    /// Not with a cover, a source clip or <see cref="Instrumental"/>: the bundle holds the song as it was rendered.</summary>
    public byte[]? ResumeFrom { get; init; }

    /// <summary>The stage a resume runs first (<c>semantic</c>, <c>acoustic</c> or <c>decode</c> for YuE2); null or empty takes the one after the last stage the bundle holds. Needs <see cref="ResumeFrom"/>.</summary>
    public string? ResumeStage { get; init; }

    /// <summary>The decoder that turns the latents into audio: empty or <c>standard</c> for the one in the checkpoint, a name the family lists (<see cref="Recipes.MusicConstraints.Decoders"/>), or the path of a local file. A family that lists none refuses it.</summary>
    public string? Decoder { get; init; }

    /// <summary>The bundle read and checked, and the stage it resumes at; set by the service from <see cref="ResumeFrom"/>, never by a caller.</summary>
    internal HartsyInference.Engine.Audio.StageResume? Resume { get; init; }

    /// <summary>The decoder file the service resolved from <see cref="Decoder"/>; null for the checkpoint's own. Set by the service, never by a caller.</summary>
    internal string? DecoderFile { get; init; }

    /// <summary>How the WAV in the result stores its samples; null is 16-bit PCM. Every family honours it, so it is never reported as an ignored input.</summary>
    public WavSampleFormat? WavFormat { get; init; }

    /// <summary>Memory and retention restrictions for this music or score request, including any
    /// cover transcription. The request may narrow the engine policy. The primary device stays fixed.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Per-request VRAM lever overrides; null follows the backend's policy.</summary>
    public VramOverrides? Vram { get; init; }

    /// <summary>Per-request engine settings (profile + individual overrides); null keeps the machine's configuration.</summary>
    public RequestSettings? Settings { get; init; }
}
