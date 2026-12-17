// Clips normalized OKLab pixels to the sRGB gamut (IBackend.ClipOkLabGamut): undo the per-channel mean and standard deviation, OKLab to
// linear sRGB, clip to 0..1, back to OKLab, normalize. One thread per pixel; x and out are planar, three channels of args.pixels values.
// The matrices are those of Core/Imaging/OkLab.cs (Ottosson, 2020). The geometry is a by-value struct (mirrored field for field by
// CudaKernels.OkLabGamut.cs), so a launch captures into a graph. F32.
// Build: ./build.sh (nvrtc through ../build_common.sh).

struct OkLabGamutArgs
{
    unsigned long long pixels;
    float mean[3];
    float std[3];
};

extern "C" {

__global__ void oklab_clip_gamut_f32(float* __restrict__ out, const float* __restrict__ x, OkLabGamutArgs args)
{
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < args.pixels; i += stride)
    {
        float L = x[i] * args.std[0] + args.mean[0];
        float a = x[args.pixels + i] * args.std[1] + args.mean[1];
        float b = x[2 * args.pixels + i] * args.std[2] + args.mean[2];

        float l = L + 0.3963377774f * a + 0.2158037573f * b;
        float m = L - 0.1055613458f * a - 0.0638541728f * b;
        float s = L - 0.0894841775f * a - 1.2914855480f * b;
        l = l * l * l;
        m = m * m * m;
        s = s * s * s;
        float red = fminf(fmaxf(4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s, 0.0f), 1.0f);
        float green = fminf(fmaxf(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s, 0.0f), 1.0f);
        float blue = fminf(fmaxf(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s, 0.0f), 1.0f);

        l = cbrtf(0.4122214708f * red + 0.5363325363f * green + 0.0514459929f * blue);
        m = cbrtf(0.2119034982f * red + 0.6806995451f * green + 0.1073969566f * blue);
        s = cbrtf(0.0883024619f * red + 0.2817188376f * green + 0.6299787005f * blue);
        L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
        a = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
        b = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;

        out[i] = (L - args.mean[0]) / args.std[0];
        out[args.pixels + i] = (a - args.mean[1]) / args.std[1];
        out[2 * args.pixels + i] = (b - args.mean[2]) / args.std[2];
    }
}

}
