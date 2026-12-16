namespace HartsyInference.Audio.Preprocessing;

/// <summary>Double-precision complex FFT of any length: iterative radix 2 for powers of two, Bluestein otherwise. Unscaled forward
/// (<c>e^{-2πi kn/N}</c>); <see cref="Inverse"/> divides by N. The float <see cref="Fft"/> next to it is single precision, which loses
/// about 1e-4 relative on the long FIR kernels of recording filters; this one keeps float64 end to end.</summary>
public static class DoubleFft
{
    /// <summary>In-place forward transform of <paramref name="re"/> and <paramref name="im"/> (equal lengths, at least 1).</summary>
    public static void Forward(double[] re, double[] im) => Transform(re, im, inverse: false);

    /// <summary>In-place inverse transform, scaled by 1/N.</summary>
    public static void Inverse(double[] re, double[] im) => Transform(re, im, inverse: true);

    /// <summary>The smallest power of two that is at least <paramref name="n"/>.</summary>
    public static int NextPowerOfTwo(int n)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(n, 1);
        int p = 1;
        while (p < n)
        {
            p <<= 1;
        }
        return p;
    }

    private static void Transform(double[] re, double[] im, bool inverse)
    {
        ArgumentNullException.ThrowIfNull(re);
        ArgumentNullException.ThrowIfNull(im);
        if (re.Length != im.Length || re.Length < 1)
        {
            throw new ArgumentException("re and im must have the same length, at least 1.");
        }
        int n = re.Length;
        if (n == 1)
        {
            return;
        }
        if (inverse)
        {
            for (int i = 0; i < n; i++)
            {
                im[i] = -im[i];
            }
        }
        if ((n & (n - 1)) == 0)
        {
            Radix2(re, im);
        }
        else
        {
            Bluestein(re, im);
        }
        if (inverse)
        {
            double scale = 1.0 / n;
            for (int i = 0; i < n; i++)
            {
                re[i] *= scale;
                im[i] = -im[i] * scale;
            }
        }
    }

    private static void Radix2(double[] re, double[] im)
    {
        int n = re.Length;
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1)
            {
                j ^= bit;
            }
            j ^= bit;
            if (i < j)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }
        double[] cos = new double[n / 2];
        double[] sin = new double[n / 2];
        for (int k = 0; k < n / 2; k++)
        {
            double angle = -2.0 * Math.PI * k / n;
            cos[k] = Math.Cos(angle);
            sin[k] = Math.Sin(angle);
        }
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            int step = n / len;
            for (int start = 0; start < n; start += len)
            {
                for (int k = 0; k < half; k++)
                {
                    double wr = cos[k * step];
                    double wi = sin[k * step];
                    int a = start + k;
                    int b = a + half;
                    double tr = re[b] * wr - im[b] * wi;
                    double ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
        }
    }

    private static void Bluestein(double[] re, double[] im)
    {
        int n = re.Length;
        int m = NextPowerOfTwo(2 * n - 1);
        double[] wr = new double[n];
        double[] wi = new double[n];
        for (int k = 0; k < n; k++)
        {
            long square = (long)k * k % (2L * n);
            double angle = -Math.PI * square / n;
            wr[k] = Math.Cos(angle);
            wi[k] = Math.Sin(angle);
        }
        double[] ar = new double[m];
        double[] ai = new double[m];
        for (int k = 0; k < n; k++)
        {
            ar[k] = re[k] * wr[k] - im[k] * wi[k];
            ai[k] = re[k] * wi[k] + im[k] * wr[k];
        }
        double[] br = new double[m];
        double[] bi = new double[m];
        br[0] = wr[0];
        bi[0] = -wi[0];
        for (int k = 1; k < n; k++)
        {
            br[k] = br[m - k] = wr[k];
            bi[k] = bi[m - k] = -wi[k];
        }
        Radix2(ar, ai);
        Radix2(br, bi);
        for (int k = 0; k < m; k++)
        {
            double r = ar[k] * br[k] - ai[k] * bi[k];
            double i = ar[k] * bi[k] + ai[k] * br[k];
            ar[k] = r;
            ai[k] = -i;
        }
        Radix2(ar, ai);
        double scale = 1.0 / m;
        for (int k = 0; k < n; k++)
        {
            double r = ar[k] * scale;
            double i = -ai[k] * scale;
            re[k] = r * wr[k] - i * wi[k];
            im[k] = r * wi[k] + i * wr[k];
        }
    }
}
