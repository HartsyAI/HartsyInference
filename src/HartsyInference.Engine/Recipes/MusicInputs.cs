namespace HartsyInference.Engine.Recipes;

/// <summary>The groups of <see cref="Requests.MusicRequest"/> inputs a music family reads. Prompt, duration and seed are read by
/// every family and have no flag.</summary>
[Flags]
public enum MusicInputs
{
    /// <summary>The family reads none of the optional groups.</summary>
    None = 0,

    /// <summary>Genre: the style, caption or tags.</summary>
    Genre = 1 << 0,

    /// <summary>NegativePrompt.</summary>
    NegativePrompt = 1 << 1,

    /// <summary>InferSteps.</summary>
    Steps = 1 << 2,

    /// <summary>CfgScale.</summary>
    Guidance = 1 << 3,

    /// <summary>Shift.</summary>
    Shift = 1 << 4,

    /// <summary>InferMethod.</summary>
    Solver = 1 << 5,

    /// <summary>GuidanceType.</summary>
    GuidanceType = 1 << 6,

    /// <summary>The ERG switches (UseErgTag, UseErgLyric, UseErgDiffusion).</summary>
    Erg = 1 << 7,

    /// <summary>CfgIntervalStart and CfgIntervalEnd.</summary>
    CfgInterval = 1 << 8,

    /// <summary>Temperature.</summary>
    Temperature = 1 << 9,

    /// <summary>TopK.</summary>
    TopK = 1 << 10,

    /// <summary>TopP.</summary>
    TopP = 1 << 11,

    /// <summary>RepetitionPenalty.</summary>
    RepetitionPenalty = 1 << 12,

    /// <summary>Bpm, KeyScale and TimeSignature.</summary>
    Metas = 1 << 13,

    /// <summary>VocalLanguage.</summary>
    VocalLanguage = 1 << 14,

    /// <summary>The LM planner block: LmModel and the settings that follow it.</summary>
    LmPlanner = 1 << 15,

    /// <summary>The settings of a symbolic score the family plans before audio: the Yue2Cot, Yue2Abc and Yue2Abc* inputs. Says nothing about a
    /// score without audio, which is <see cref="ScoreAlone"/>.</summary>
    ScorePlanning = 1 << 16,

    /// <summary>The sampler window settings Yue2PenaltyWindow and Yue2MinTokens.</summary>
    SamplerWindows = 1 << 17,

    /// <summary>Continuation source audio.</summary>
    Continuation = 1 << 18,

    /// <summary>Repaint source audio, with its span.</summary>
    Repaint = 1 << 19,

    /// <summary>Cover source audio, with its strength.</summary>
    Cover = 1 << 20,

    /// <summary>ReferenceAudio, with the reference span.</summary>
    ReferenceAudio = 1 << 21,

    /// <summary>ReferenceVocal.</summary>
    ReferenceVocal = 1 << 22,

    /// <summary>ReferenceInstrumental.</summary>
    ReferenceInstrumental = 1 << 23,

    /// <summary>Video and MaskAwayClip.</summary>
    Video = 1 << 24,

    /// <summary>Loras applied at load.</summary>
    Loras = 1 << 25,

    /// <summary>WholeSong.</summary>
    WholeSong = 1 << 26,

    /// <summary>The score pass and the budget pass: the family can return its score, or its context budget, without audio.</summary>
    ScoreAlone = 1 << 27,

    /// <summary>Cover source audio the service transcribes into a score and the family renders from it, with KeepHarmony. It says nothing about the
    /// family's own audio cover, which is <see cref="Cover"/>.</summary>
    ScoreCover = 1 << 28,

    /// <summary>Instrumental, read by the family's own mapping.</summary>
    Instrumental = 1 << 29,

    /// <summary>Instrumental, through the family's score: the service moves the vocal melody to the instrumental voice and sends only section tags as lyrics.
    /// Needs <see cref="ScorePlanning"/> and <see cref="ScoreAlone"/>, because the service plans a missing score through the same runner.</summary>
    ScoreInstrumental = 1 << 30,
    /// <summary>Cleanup of the finished audio.</summary>
    Cleanup = 1 << 31,
}
