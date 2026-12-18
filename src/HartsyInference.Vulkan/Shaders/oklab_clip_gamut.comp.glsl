// oklab_clip_gamut: clips normalized OKLab pixels to the sRGB gamut (IBackend.ClipOkLabGamut). Undoes the per-channel mean and standard
// deviation, OKLab to linear sRGB, clip to 0..1, back to OKLab, normalize. One invocation per pixel; x and o are planar, three channels of
// pc.pixels values. The matrices are those of Core/Imaging/OkLab.cs (Ottosson, 2020). F32.
//
// Bindings: 0=x, 1=o
#version 460

layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly  buffer X_ { float x[]; };
layout(set = 0, binding = 1) writeonly buffer O_ { float o[]; };

layout(push_constant) uniform Push {
    uint pixels;
    float meanL; float meanA; float meanB;
    float stdL; float stdA; float stdB;
} pc;

// The cube root of a value that is not negative. pow() may be off by many units in the last place, so one Newton step follows it.
float cube_root(float v) {
    if (v <= 0.0) return 0.0;
    float y = pow(v, 1.0 / 3.0);
    return y - (y * y * y - v) / (3.0 * y * y);
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.pixels) return;
    float L = x[i] * pc.stdL + pc.meanL;
    float a = x[pc.pixels + i] * pc.stdA + pc.meanA;
    float b = x[2u * pc.pixels + i] * pc.stdB + pc.meanB;

    float l = L + 0.3963377774 * a + 0.2158037573 * b;
    float m = L - 0.1055613458 * a - 0.0638541728 * b;
    float s = L - 0.0894841775 * a - 1.2914855480 * b;
    l = l * l * l;
    m = m * m * m;
    s = s * s * s;
    float red = clamp(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, 0.0, 1.0);
    float green = clamp(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, 0.0, 1.0);
    float blue = clamp(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s, 0.0, 1.0);

    l = cube_root(0.4122214708 * red + 0.5363325363 * green + 0.0514459929 * blue);
    m = cube_root(0.2119034982 * red + 0.6806995451 * green + 0.1073969566 * blue);
    s = cube_root(0.0883024619 * red + 0.2817188376 * green + 0.6299787005 * blue);
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    b = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;

    o[i] = (L - pc.meanL) / pc.stdL;
    o[pc.pixels + i] = (a - pc.meanA) / pc.stdA;
    o[2u * pc.pixels + i] = (b - pc.meanB) / pc.stdB;
}
