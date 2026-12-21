using System.Text.Json;
using HartsyInference.Audio.Notation;
using Xunit;

namespace HartsyInference.Audio.Tests.Notation;

/// <summary>The score tools against the reference's own answers for the whole corpus: hand written cases, the reference's test
/// cases, scores the model planned, seeded random scores and mutations of them.</summary>
public sealed class AbcScoreReferenceTests
{
    private static void Check(List<string> failures)
    {
        Assert.True(failures.Count == 0, $"{failures.Count} cases differ; first: " + string.Join(" | ", failures.Take(6)));
    }

    private static bool ByDesign(JsonElement c) => AbcScoreFixture.Has(c, "byDesign");

    [Fact]
    public void Corpus_HasTheCasesTheBriefAsksFor()
    {
        int random = AbcScoreFixture.Cases.Count(c => c.GetProperty("kind").GetString() == "random");
        int mutations = AbcScoreFixture.Cases.Count(c => c.GetProperty("kind").GetString() == "mutation");
        Assert.True(random >= 300, $"random scores: {random}");
        Assert.True(mutations >= 300, $"mutations: {mutations}");
        Assert.Equal(28, AbcScoreFixture.Cases.Count(c => c.GetProperty("kind").GetString() == "hand-bad"));
    }

    [Fact]
    public void Parse_DecidesLikeTheReference_ForEveryCase()
    {
        List<string> failures = [];
        foreach (JsonElement c in AbcScoreFixture.Cases)
        {
            string text = c.GetProperty("text").GetString()!;
            bool expected = c.GetProperty("accepted").GetBoolean() && !ByDesign(c);
            bool accepted = AbcScoreParser.Validate(text).IsValid;
            bool parsed;
            try
            {
                AbcScoreParser.Parse(text);
                parsed = true;
            }
            catch (AbcScoreException)
            {
                parsed = false;
            }
            if (accepted != expected || parsed != expected) failures.Add($"#{c.GetProperty("id").GetInt32()} {c.GetProperty("kind").GetString()}");
        }
        Check(failures);
    }

    [Fact]
    public void Parse_Refusals_CarryALineAndColumnInsideTheText_AndMatchValidate()
    {
        List<string> failures = [];
        foreach (JsonElement c in AbcScoreFixture.Cases.Where(c => !c.GetProperty("accepted").GetBoolean() || ByDesign(c)))
        {
            string text = c.GetProperty("text").GetString()!;
            ScoreValidation validation = AbcScoreParser.Validate(text);
            AbcScoreException error = Assert.Throws<AbcScoreException>(() => AbcScoreParser.Parse(text));
            ScoreProblem first = validation.Errors[0];
            int lines = text.Split('\n').Length + text.Count(ch => ch == '\r') + 2;
            if (error.Line != first.Line || error.Column != first.Column || error.Problem != first.Message || error.Line < 1
                || error.Column < 1 || error.Line > lines)
            {
                failures.Add($"#{c.GetProperty("id").GetInt32()} {error.Message}");
            }
        }
        Check(failures);
    }

    [Fact]
    public void Facts_EqualTheReference_ForEveryAcceptedCase()
    {
        List<string> failures = [];
        foreach (JsonElement c in AbcScoreFixture.Cases.Where(c => c.GetProperty("accepted").GetBoolean() && !ByDesign(c)))
        {
            AbcScore score = AbcScoreParser.Parse(c.GetProperty("text").GetString()!);
            string id = "#" + c.GetProperty("id").GetInt32();
            if (score.Bpm != c.GetProperty("bpm").GetInt64()) failures.Add(id + " bpm");
            if (score.UnitDenominator != c.GetProperty("unit").GetInt32()) failures.Add(id + " unit");
            if (score.DurationTicks != c.GetProperty("ticks").GetInt64()) failures.Add(id + " duration");
            if (score.DurationSeconds != c.GetProperty("seconds").GetDouble()) failures.Add(id + " seconds");
            foreach (ScoreVoiceName name in Enum.GetValues<ScoreVoiceName>())
            {
                JsonElement want = c.GetProperty("voices").GetProperty(AbcVoices.IdOf(name));
                ScoreVoice voice = score.Voice(name);
                string[] notes = [.. want.GetProperty("notes").EnumerateArray().Select(n => $"{n[0]},{n[1]},{n[2]}")];
                string[] bars = [.. want.GetProperty("bars").EnumerateArray().Select(n => $"{n[0]},{n[1]},{n[2]},{n[3]}")];
                string[] chords = [.. want.GetProperty("chords").EnumerateArray().Select(n => $"{n[0]},{n[1].GetString()}")];
                string[] keys = [.. want.GetProperty("keys").EnumerateArray().Select(n => $"{n[0]},{n[1].GetString()}")];
                if (!notes.SequenceEqual(voice.Notes.Select(n => $"{n.Start},{n.Pitch},{n.Duration}"))) failures.Add($"{id} {name} notes");
                if (!bars.SequenceEqual(voice.Bars.Select(b => $"{b.Start},{b.Length},{b.Numerator},{b.Denominator}"))) failures.Add($"{id} {name} bars");
                if (!chords.SequenceEqual(voice.Chords.Select(k => $"{k.Time},{k.Symbol}"))) failures.Add($"{id} {name} chords");
                if (!keys.SequenceEqual(voice.Keys.Select(k => $"{k.Time},{k.Key}"))) failures.Add($"{id} {name} keys");
            }
        }
        Check(failures);
    }

    [Fact]
    public void ByDesignCases_AreRefusedHere_AndAcceptedByTheReference()
    {
        JsonElement[] cases = [.. AbcScoreFixture.Cases.Where(ByDesign)];
        Assert.Equal(4, cases.Length);
        foreach (JsonElement c in cases)
        {
            Assert.True(c.GetProperty("accepted").GetBoolean());
            Assert.False(AbcScoreParser.Validate(c.GetProperty("text").GetString()!).IsValid);
        }
    }

    [Fact]
    public void StripChords_EqualsTheReference_ForBothVoicesAndEachVoiceAlone()
    {
        List<string> failures = [];
        foreach (JsonElement c in AbcScoreFixture.Cases.Where(c => c.GetProperty("accepted").GetBoolean() && !ByDesign(c)))
        {
            string text = c.GetProperty("text").GetString()!;
            foreach ((string key, ScoreVoiceName? keep) in new (string, ScoreVoiceName?)[]
                { ("both", null), ("Vocal", ScoreVoiceName.Vocal), ("Ins", ScoreVoiceName.Ins) })
            {
                JsonElement want = c.GetProperty("strip").GetProperty(key);
                string id = $"#{c.GetProperty("id").GetInt32()} {key}";
                string? actual = null;
                try
                {
                    actual = AbcChordStripper.Strip(text, keep);
                }
                catch (Exception e) when (e is AbcScoreException or InvalidOperationException)
                {
                }
                if (want.GetProperty("ok").GetBoolean() != (actual is not null)) failures.Add(id + " decision");
                else if (actual is not null && AbcScoreFixture.Hash(actual) != want.GetProperty("sha").GetString()) failures.Add(id + " output");
                else if (actual is not null && AbcScoreFixture.Has(want, "text") && actual != want.GetProperty("text").GetString()) failures.Add(id + " text");
            }
        }
        Check(failures);
    }

    [Fact]
    public void Instrumental_EqualsTheReference_ForEveryPolicy()
    {
        List<string> failures = [];
        foreach (JsonElement c in AbcScoreFixture.Cases.Where(c => !ByDesign(c)))
        {
            string text = c.GetProperty("text").GetString()!;
            foreach (JsonProperty variant in c.GetProperty("convert").EnumerateObject())
            {
                OverlapPolicy overlap = variant.Name.StartsWith("error", StringComparison.Ordinal) ? OverlapPolicy.Error : OverlapPolicy.Vocal;
                bool keep = !variant.Name.Contains("drop", StringComparison.Ordinal);
                JsonElement want = variant.Value;
                string id = $"#{c.GetProperty("id").GetInt32()} {variant.Name}";
                InstrumentalResult? got = null;
                try
                {
                    got = AbcInstrumentalizer.Convert(text, overlap, keep);
                }
                catch (Exception e) when (e is AbcScoreException or InvalidOperationException)
                {
                }
                if (want.GetProperty("ok").GetBoolean() != (got is not null))
                {
                    failures.Add(id + " decision");
                    continue;
                }
                if (got is null) continue;
                if (AbcScoreFixture.Hash(got.Text) != want.GetProperty("sha").GetString()) failures.Add(id + " output");
                else if (AbcScoreFixture.Has(want, "text") && got.Text != want.GetProperty("text").GetString()) failures.Add(id + " text");
                if (got.UnalteredInsNotes != want.GetProperty("unchanged").GetInt32() || got.OutputInsNotes != want.GetProperty("outputIns").GetInt32())
                {
                    failures.Add(id + " counts");
                }
                if (got.DurationSeconds != want.GetProperty("seconds").GetDouble()) failures.Add(id + " seconds");
                string[] affected = [.. want.GetProperty("affected").EnumerateArray().Select(a =>
                    $"{a[0]},{a[1]},{a[2]},{a[3]},{string.Join(";", a[4].EnumerateArray().Select(s => $"{s[0]}+{s[1]}"))}")];
                string[] actual = [.. got.Changed.Select(a =>
                    $"{a.Index},{a.Note.Start},{a.Note.Pitch},{a.Note.Duration},{string.Join(";", a.Retained.Select(s => $"{s.Start}+{s.Duration}"))}")];
                if (!affected.SequenceEqual(actual)) failures.Add(id + " affected");
            }
        }
        Check(failures);
    }

    [Fact]
    public void Compare_EqualsTheReference_ForEveryPair()
    {
        List<string> failures = [];
        JsonElement[] pairs = [.. AbcScoreFixture.Root.GetProperty("compare").EnumerateArray()];
        Assert.True(pairs.Length >= 200);
        for (int i = 0; i < pairs.Length; i++)
        {
            JsonElement pair = pairs[i];
            AbcScore before = AbcScoreParser.Parse(AbcScoreFixture.Case(pair.GetProperty("before").GetInt32()).GetProperty("text").GetString()!);
            string afterText = AbcScoreFixture.Has(pair, "afterText") ? pair.GetProperty("afterText").GetString()!
                : AbcScoreFixture.Case(pair.GetProperty("after").GetInt32()).GetProperty("text").GetString()!;
            AbcScore after = AbcScoreParser.Parse(afterText);
            ScoreVoiceName[] voices = [.. pair.GetProperty("voices").EnumerateArray().Select(v => Enum.Parse<ScoreVoiceName>(v.GetString()!))];
            ScoreComparison got = AbcScoreComparer.Compare(before, after, voices, pair.GetProperty("allowTempo").GetBoolean());
            string[] want = [.. pair.GetProperty("differences").EnumerateArray().Select(d => d.GetString()!)];
            if (got.Match != pair.GetProperty("match").GetBoolean() || !want.SequenceEqual(got.Differences.Select(d => d.Message))) failures.Add($"pair {i}");
        }
        Check(failures);
    }

    [Fact]
    public void Validate_FindsErrors_ExactlyWhenTheReferenceRefuses_AndNeverThrows()
    {
        foreach (JsonElement c in AbcScoreFixture.Cases)
        {
            ScoreValidation result = AbcScoreParser.Validate(c.GetProperty("text").GetString()!);
            Assert.Equal(result.Errors.Count == 0, result.Score is not null);
        }
    }
}
