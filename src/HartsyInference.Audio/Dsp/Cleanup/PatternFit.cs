using System.Numerics;
using System.Runtime.InteropServices;
using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>Estimates, for one frequency band, the part of every frame that the frames around it and frames of like loudness share. The estimate
/// of a frame never uses that frame or its neighbours, so music is not mistaken for the pattern because it resembles itself.</summary>
/// <remarks>The pattern gets louder with the music and changes its shape slowly. So there is one shape for the song times a gain that rises with
/// the loudness of the band, and then a correction from frames that are near in time and alike in loudness. Not thread-safe.</remarks>
internal sealed class PatternFit
{
    private const int Classes = 8, Rounds = 4;
    private const float LoudnessWidth = 0.7f;
    private const double SharedPart = 0.8, SharedErrors = 4;
    // Their multiples need no test of their own: a sound that returns every 6th frame also sets the groups of 2 and 3 apart.
    private static readonly int[] Cycles = [2, 3, 4, 5, 7];

    private readonly int _frames, _values;
    private readonly float[] _re, _im, _weight;
    private readonly double[] _loudness, _centres;
    private readonly int[] _class;
    private double[] _gain = [];

    /// <param name="re">Real parts, one row of <paramref name="values"/> for each frame. Read only.</param>
    /// <param name="im">Imaginary parts, laid out the same.</param>
    /// <param name="weight">How much each value counts in the fit.</param>
    /// <param name="energy">Loudness of the band in each frame, above 0.</param>
    /// <param name="used">The frames to learn from, when not all of them; the others must have no weight. The pattern is still written for every
    /// frame.</param>
    public PatternFit(float[] re, float[] im, float[] weight, ReadOnlySpan<double> energy, int values, bool[]? used = null)
    {
        (_re, _im, _weight, _values, _frames) = (re, im, weight, values, energy.Length);
        _loudness = new double[_frames];
        for (int i = 0; i < _frames; i++) _loudness[i] = Math.Log(energy[i]);
        (_class, _centres) = Classify(_loudness, used);
    }

    /// <summary>Writes the pattern of every frame.</summary>
    /// <param name="excluded">Neighbours on each side that a frame's estimate leaves out.</param>
    /// <param name="reach">Frames over which the shape of the pattern stays alike.</param>
    /// <returns>False when the frames share nothing; the targets then hold zeros.</returns>
    public bool Estimate(float[] patternRe, float[] patternIm, int excluded, int reach)
    {
        double[] gain = new double[_frames], match = new double[_frames], size = new double[_frames];
        Array.Fill(gain, 1);
        for (int round = 0; round < Rounds; round++)
        {
            Template(gain, excluded, patternRe, patternIm);
            Project(_re, _im, patternRe, patternIm, match, size);
            double[] curve = PerClass(match, size, out double[] mass);
            IsotonicRegression.FitIncreasing(curve, mass);
            for (int i = 0; i < curve.Length; i++) curve[i] = Math.Max(0, curve[i]);
            if (!(curve[^1] > 0))
            {
                Array.Clear(patternRe);
                Array.Clear(patternIm);
                return false;
            }
            double power = 0, total = 0;
            for (int k = 0; k < _frames; k++)
            {
                gain[k] = Interpolate(curve, _loudness[k]);
                power += gain[k] * gain[k] * (size[k] + 1e-30);
                total += size[k] + 1e-30;
            }
            double norm = 1 / Math.Sqrt(power / total);
            for (int k = 0; k < _frames; k++) gain[k] *= norm;
        }

        Template(gain, excluded, patternRe, patternIm);
        Project(_re, _im, patternRe, patternIm, match, size);
        _gain = gain;
        double matched = 0, scale = 0;
        for (int k = 0; k < _frames; k++)
        {
            matched += gain[k] * match[k];
            scale += gain[k] * gain[k] * size[k];
        }
        scale = Math.Clamp(matched / (scale + 1e-30), 0, 1);
        for (int k = 0; k < _frames; k++) Scale(patternRe, patternIm, k, gain[k] * scale);
        Correct(gain, patternRe, patternIm, excluded, reach, match, size);
        return true;
    }

    /// <summary>Looks for sounds that return on the beat, such as a drum sample, which repeat as exactly as the pattern when the beat falls on
    /// whole frames. The pattern is in every frame; they are not. So the frames are dealt into groups by their place in a short cycle, and each
    /// group is compared with the others. Call it after <see cref="Estimate"/>.</summary>
    /// <returns>The frames of the group that holds least of what the others share, or null when all groups hold it alike.</returns>
    public bool[]? FramesBetweenHits()
    {
        double least = SharedPart;
        int cycle = 0, chosen = 0, width = 3 * _values;
        foreach (int groups in Cycles)
        {
            double[] sums = new double[groups * width], total = new double[width];
            for (int k = 0; k < _frames; k++) AddFrame(sums.AsSpan(k % groups * width, width), k, _gain[k], 1);
            for (int at = 0; at < sums.Length; at++) total[at % width] += sums[at];
            for (int group = 0; group < groups; group++)
            {
                double match = 0, size = 0;
                for (int at = 0; at < width; at += 3)
                {
                    int own = group * width + at;
                    double others = total[at + 2] - sums[own + 2] + 1e-30;
                    double re = (total[at] - sums[own]) / others, im = (total[at + 1] - sums[own + 1]) / others;
                    match += sums[own] * re + sums[own + 1] * im;
                    size += sums[own + 2] * (re * re + im * im);
                }
                // A weight is one over the power of its value, which makes this the standard error of the factor.
                double error = 1 / Math.Sqrt(2 * size + 1e-30), factor = match / (size + 1e-30) + SharedErrors * error;
                if (factor < least) (least, cycle, chosen) = (factor, groups, group);
            }
        }
        return cycle == 0 ? null : [.. Enumerable.Range(0, _frames).Select(k => k % cycle == chosen)];
    }

    /// <summary>For every frame the weighted mean shape of all others but its neighbours, as if its gain were 1.</summary>
    private void Template(double[] gain, int excluded, float[] shapeRe, float[] shapeIm)
    {
        int width = 3 * _values;
        double[] total = new double[width], near = new double[width];
        for (int k = 0; k < _frames; k++) AddFrame(total, k, gain[k], 1);
        for (int k = 0; k < Math.Min(excluded, _frames); k++) AddFrame(near, k, gain[k], 1);
        for (int k = 0; k < _frames; k++)
        {
            if (k + excluded < _frames) AddFrame(near, k + excluded, gain[k + excluded], 1);
            if (k - excluded - 1 >= 0) AddFrame(near, k - excluded - 1, gain[k - excluded - 1], -1);
            int row = k * _values;
            for (int v = 0; v < _values; v++)
            {
                double weight = total[3 * v + 2] - near[3 * v + 2] + 1e-30;
                shapeRe[row + v] = (float)((total[3 * v] - near[3 * v]) / weight);
                shapeIm[row + v] = (float)((total[3 * v + 1] - near[3 * v + 1]) / weight);
            }
        }
    }

    /// <summary>Adds one frame to the sums behind a weighted mean shape: real part, imaginary part and weight of every value.</summary>
    private void AddFrame(Span<double> sums, int frame, double gain, int sign)
    {
        int row = frame * _values;
        double g = sign * gain, square = g * gain;
        for (int v = 0; v < _values; v++)
        {
            double w = _weight[row + v];
            sums[3 * v] += g * w * _re[row + v];
            sums[3 * v + 1] += g * w * _im[row + v];
            sums[3 * v + 2] += square * w;
        }
    }

    /// <summary>Adds what frames near in time and alike in loudness still have in common after the song-wide shape is taken out.</summary>
    private void Correct(double[] gain, float[] patternRe, float[] patternIm, int excluded, int reach, double[] match, double[] size)
    {
        float least = (float)(gain.Where(g => g > 0).Min() / 2);
        int width = 3 * _values, range = 3 * reach;
        float[] rest = new float[_frames * width], restRe = new float[_re.Length], restIm = new float[_im.Length];
        float[] localRe = new float[_re.Length], localIm = new float[_im.Length], loudness = new float[_frames], held = new float[_frames];
        float highest = 0;
        for (int k = 0; k < _frames; k++)
        {
            (held[k], loudness[k]) = (Math.Max((float)gain[k], least), (float)_loudness[k]);
            for (int v = 0; v < _values; v++)
            {
                int at = k * _values + v, to = k * width + v;
                (restRe[at], restIm[at]) = (_re[at] - patternRe[at], _im[at] - patternIm[at]);
                float weight = held[k] * _weight[at];
                rest[to] = weight * restRe[at];
                rest[to + _values] = weight * restIm[at];
                rest[to + 2 * _values] = held[k] * weight;
                highest = Math.Max(highest, held[k] * weight);
            }
        }
        float[] nearness = new float[range + 1];
        for (int d = 0; d <= range; d++) nearness[d] = MathF.Exp(-0.5f * d * d / ((float)reach * reach));
        float[] sums = new float[width];
        for (int k = 0; k < _frames; k++)
        {
            Array.Clear(sums);
            for (int other = Math.Max(0, k - range); other <= Math.Min(_frames - 1, k + range); other++)
            {
                int distance = Math.Abs(other - k);
                if (distance <= excluded) continue;
                float apart = (loudness[k] - loudness[other]) / LoudnessWidth;
                AddScaled(sums, rest.AsSpan(other * width, width), nearness[distance] * MathF.Exp(-0.5f * apart * apart));
            }
            for (int v = 0; v < _values; v++)
            {
                float scale = held[k] / (sums[2 * _values + v] + 1e-9f * highest + float.Epsilon);
                localRe[k * _values + v] = sums[v] * scale;
                localIm[k * _values + v] = sums[_values + v] * scale;
            }
        }

        Project(restRe, restIm, localRe, localIm, match, size);
        double[] share = PerClass(match, size, out _);
        for (int i = 0; i < share.Length; i++) share[i] = Math.Clamp(share[i], 0, 1);
        for (int k = 0; k < _frames; k++)
        {
            float part = (float)Interpolate(share, _loudness[k]);
            for (int at = k * _values; at < (k + 1) * _values; at++)
            {
                patternRe[at] += part * localRe[at];
                patternIm[at] += part * localIm[at];
            }
        }
    }

    /// <summary>Weighted product of every frame with its shape, and the weighted power of the shape.</summary>
    private void Project(float[] re, float[] im, float[] shapeRe, float[] shapeIm, double[] match, double[] size)
    {
        for (int k = 0; k < _frames; k++)
        {
            double product = 0, power = 0;
            for (int at = k * _values; at < (k + 1) * _values; at++)
            {
                double w = _weight[at], a = shapeRe[at], b = shapeIm[at];
                product += w * (re[at] * a + im[at] * b);
                power += w * (a * a + b * b);
            }
            (match[k], size[k]) = (product, power);
        }
    }

    /// <summary>The least-squares factor of each loudness class, and how much each class weighs.</summary>
    private double[] PerClass(double[] match, double[] size, out double[] mass)
    {
        double[] sums = new double[_centres.Length];
        mass = new double[_centres.Length];
        for (int k = 0; k < _frames; k++)
        {
            sums[_class[k]] += match[k];
            mass[_class[k]] += size[k];
        }
        for (int i = 0; i < sums.Length; i++) sums[i] /= mass[i] + 1e-30;
        return sums;
    }

    /// <summary>The value of a curve over the class centres, flat past both ends.</summary>
    private double Interpolate(double[] curve, double loudness)
    {
        int above = 0;
        while (above < _centres.Length && _centres[above] <= loudness) above++;
        if (above == 0) return curve[0];
        if (above == _centres.Length) return curve[^1];
        double part = (loudness - _centres[above - 1]) / (_centres[above] - _centres[above - 1]);
        return curve[above - 1] + (curve[above] - curve[above - 1]) * part;
    }

    /// <summary>Sorts the frames into classes that hold equally many used frames, and leaves out classes that stay empty.</summary>
    private static (int[] Class, double[] Centres) Classify(double[] loudness, bool[]? used)
    {
        float[] sorted = [.. loudness.Where((_, k) => used is null || used[k]).Select(value => (float)value)];
        Array.Sort(sorted);
        double[] edges = [.. Enumerable.Range(0, Classes).Select(i => SampleQuantile.OfSorted(sorted, i / (double)Classes))];
        int[] chosen = new int[loudness.Length], count = new int[Classes], place = new int[Classes];
        double[] sum = new double[Classes];
        for (int k = 0; k < loudness.Length; k++)
        {
            int at = Classes - 1;
            while (at > 0 && edges[at] > (float)loudness[k]) at--;
            chosen[k] = at;
            if (used is not null && !used[k]) continue;
            count[at]++;
            sum[at] += loudness[k];
        }
        List<double> centres = [];
        for (int i = 0; i < Classes; i++)
        {
            place[i] = centres.Count;
            if (count[i] > 0) centres.Add(sum[i] / count[i]);
        }
        for (int k = 0; k < chosen.Length; k++) chosen[k] = Math.Min(place[chosen[k]], centres.Count - 1);
        return (chosen, [.. centres]);
    }

    private void Scale(float[] re, float[] im, int frame, double factor)
    {
        for (int at = frame * _values; at < (frame + 1) * _values; at++)
        {
            re[at] = (float)(re[at] * factor);
            im[at] = (float)(im[at] * factor);
        }
    }

    private static void AddScaled(Span<float> sums, ReadOnlySpan<float> values, float factor)
    {
        Span<Vector<float>> wide = MemoryMarshal.Cast<float, Vector<float>>(sums);
        ReadOnlySpan<Vector<float>> source = MemoryMarshal.Cast<float, Vector<float>>(values);
        Vector<float> scale = new(factor);
        for (int i = 0; i < wide.Length; i++) wide[i] += source[i] * scale;
        for (int i = wide.Length * Vector<float>.Count; i < sums.Length; i++) sums[i] += values[i] * factor;
    }
}
