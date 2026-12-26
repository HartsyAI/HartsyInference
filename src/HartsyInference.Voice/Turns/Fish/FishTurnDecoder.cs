namespace HartsyInference.Voice.Turns.Fish;

/// <summary>Stateful decoder for the eight Realtime1-Mini ATD turn logits. Use one per stream.</summary>
public sealed class FishTurnDecoder
{
    // Ordinal token name, descending, breaks ties after combined and current probability.
    private static readonly FishTurnToken[] Events =
    [
        FishTurnToken.Taken, FishTurnToken.Resumed, FishTurnToken.End, FishTurnToken.EagerEnd, FishTurnToken.Backchannel
    ];

    private readonly int _preroll;
    private readonly int _softLimit;
    private readonly int _hardLimit;
    private readonly double[] _last = new double[8];
    private readonly int[] _cooldown = new int[8];
    private FishTurnToken _background;
    private int _context;
    private int _quiet;
    private bool _heardVoice;
    private bool _active;
    private int _confirmation;
    private int _silence;

    /// <summary>Set the number of initial silence windows and the quiet and mandatory context limits.</summary>
    public FishTurnDecoder(int prerollChunks = 4, int softLimit = 906, int hardLimit = 2000)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(prerollChunks);
        ArgumentOutOfRangeException.ThrowIfNegative(softLimit);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(hardLimit, Math.Max(softLimit, prerollChunks));
        _preroll = prerollChunks;
        _softLimit = softLimit;
        _hardLimit = hardLimit;
        Reset();
    }

    /// <summary>Discard all history on a fresh session or discontinuity.</summary>
    public void Reset()
    {
        ClearHistory();
        _context = _preroll;
        _quiet = 0;
        _background = FishTurnToken.Silent;
    }

    /// <summary>Consume one set of finite logits ordered by <see cref="FishTurnToken"/> after preroll.</summary>
    public FishTurnDecision Decode(ReadOnlySpan<float> logits)
    {
        if (logits.Length != 8)
        {
            throw new ArgumentException("Expected eight turn logits.", nameof(logits));
        }
        int best = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            if (!float.IsFinite(logits[i]))
            {
                throw new ArgumentException("Turn logits must be finite.", nameof(logits));
            }
            if (logits[i] > logits[best])
            {
                best = i;
            }
        }
        float sum = 0;
        Span<float> weights = stackalloc float[8];
        for (int i = 0; i < weights.Length; i++)
        {
            weights[i] = MathF.Exp(logits[i] - logits[best]);
            sum += weights[i];
        }
        FishTurnToken raw = (FishTurnToken)best;
        FishTurnToken aggregated = Aggregate(raw, weights, sum);
        FishTurnToken decoded = Advance(aggregated);
        _quiet = IsVoice(decoded) || decoded == FishTurnToken.End ? 0 : _quiet + 1;
        if (raw <= FishTurnToken.ThirdParty)
        {
            _background = raw;
        }
        _context++;
        FishTurnToken? prefix = null;
        if (_context >= _hardLimit || (_context > _softLimit && !_active && _quiet >= 6))
        {
            prefix = _background;
            _context = 0;
            // A forced cache rollover mid-sentence must preserve the caller's open turn.
            if (!_active)
            {
                ClearHistory();
            }
        }
        return new FishTurnDecision(raw, aggregated, decoded, prefix);
    }

    private FishTurnToken Aggregate(FishTurnToken raw, ReadOnlySpan<float> weights, float sum)
    {
        FishTurnToken result = raw switch
        {
            FishTurnToken.End or FishTurnToken.EagerEnd => FishTurnToken.Silent,
            FishTurnToken.Taken or FishTurnToken.Backchannel or FishTurnToken.Resumed => FishTurnToken.Speaking,
            _ => raw
        };
        double highest = 0;
        double current = 0;
        foreach (FishTurnToken candidate in Events)
        {
            int i = (int)candidate;
            // The reference rounds probabilities before comparing consecutive windows.
            double probability = Math.Round((double)(weights[i] / sum), 5);
            double score = _last[i] + probability;
            _last[i] = probability;
            if (_cooldown[i] > 0)
            {
                _cooldown[i] = probability >= 0.2 ? 2 : _cooldown[i] - 1;
            }
            else if (score >= 0.6 && (score > highest || (score == highest && probability > current)))
            {
                highest = score;
                current = probability;
                result = candidate;
            }
        }
        if (highest > 0)
        {
            _cooldown[(int)result] = 2;
        }
        if (IsVoice(result))
        {
            _cooldown[(int)FishTurnToken.EagerEnd] = 0;
        }
        return result;
    }

    private FishTurnToken Advance(FishTurnToken token)
    {
        bool voice = IsVoice(token);
        _heardVoice |= voice;
        if (token == FishTurnToken.End || (_confirmation > 0 && !voice && --_confirmation == 0))
        {
            if (!_heardVoice)
            {
                return FishTurnToken.Silent;
            }
            CloseTurn();
            return FishTurnToken.End;
        }
        if (token == FishTurnToken.EagerEnd)
        {
            if (!_heardVoice || _confirmation > 0)
            {
                return FishTurnToken.Silent;
            }
            _active = true;
            _confirmation = 3;
            return token;
        }
        if (voice)
        {
            _silence = 0;
            if (_confirmation > 0)
            {
                _confirmation = 0;
                return FishTurnToken.Resumed;
            }
            if (_active)
            {
                return FishTurnToken.Speaking;
            }
            _active = token is FishTurnToken.Taken or FishTurnToken.Resumed;
            return token == FishTurnToken.Resumed ? FishTurnToken.Speaking : token;
        }
        if (_active && _confirmation == 0 && ++_silence >= 6)
        {
            CloseTurn();
            return FishTurnToken.End;
        }
        return token;
    }

    private static bool IsVoice(FishTurnToken token) => token is FishTurnToken.Speaking or FishTurnToken.Taken
        or FishTurnToken.Backchannel or FishTurnToken.Resumed;

    private void CloseTurn()
    {
        _active = false;
        _heardVoice = false;
        _silence = 0;
        _confirmation = 0;
    }

    private void ClearHistory()
    {
        CloseTurn();
        Array.Clear(_last);
        Array.Clear(_cooldown);
    }
}
