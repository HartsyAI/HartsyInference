// The elected writer for the final fold can be any lane of subgroup zero.
shared float warp_sum[gl_WorkGroupSize.x];
shared float warp_sqsum[gl_WorkGroupSize.x];
shared float gMean;
shared float gInvStd;
shared bool gCenter;
shared float gScale;

void reduceMoments(float sum, float sqsum, uint count) {
    sum = subgroupAdd(sum);
    sqsum = subgroupAdd(sqsum);
    if (subgroupElect()) {
        warp_sum[gl_SubgroupID] = sum;
        warp_sqsum[gl_SubgroupID] = sqsum;
    }
    barrier();
    if (gl_SubgroupID == 0u) {
        // A subgroup may have fewer lanes than there are partial sums.
        float w = 0.0, w2 = 0.0;
        for (uint k = gl_SubgroupInvocationID; k < gl_NumSubgroups; k += gl_SubgroupSize) {
            w += warp_sum[k];
            w2 += warp_sqsum[k];
        }
        w = subgroupAdd(w);
        w2 = subgroupAdd(w2);
        if (subgroupElect()) {
            float invN = 1.0 / float(count);
            float mean = w * invN;
            float variance = w2 * invN - mean * mean;
            // Below 1% relative standard deviation the subtraction loses at least 13 bits.
            bool overflow = isnan(variance) || isinf(variance);
            gCenter = overflow || variance < 0.0001 * mean * mean;
            // Even opposite FP32 extrema differ by less than 2^63 after this exact scale.
            gScale = overflow ? exp2(-66.0) : 1.0;
            gMean = mean;
            if (!gCenter) gInvStd = inversesqrt(variance + pc.eps);
        }
    }
    barrier();
}

// Publish one statistic before the workgroup starts the next pass.
void reduceCentered(float partial, float invN, bool squares) {
    partial = subgroupAdd(partial);
    if (subgroupElect()) warp_sum[gl_SubgroupID] = partial;
    barrier();
    if (gl_SubgroupID == 0u) {
        float total = 0.0;
        for (uint k = gl_SubgroupInvocationID; k < gl_NumSubgroups; k += gl_SubgroupSize)
            total += warp_sum[k];
        total = subgroupAdd(total);
        if (subgroupElect()) {
            if (squares) {
                float eps = pc.eps * gScale * gScale;
                // A constant row still normalizes to zero when the scaled epsilon underflows.
                gInvStd = total == 0.0 && eps == 0.0 && pc.eps > 0.0 ? 0.0 : inversesqrt(total + eps);
            } else {
                gMean = total * invN;
            }
        }
    }
    barrier();
}

// Keep precise arithmetic local to the exceptional path. Referencing shared
// statistics directly in precise expressions can also inhibit contraction
// in the ordinary variance calculation that wrote them.
float centeredValue(float value, float scale, float origin, float mean) {
    precise float d = (value * scale - origin) - mean;
    return d;
}

float scaledSquare(float d, float invN) {
    precise float term = (d * invN) * d;
    return term;
}

float normOrigin(uint baseOff, uint count) {
    float sum = 0.0, sqsum = 0.0;
    for (uint i = gl_LocalInvocationIndex; i < count; i += gl_WorkGroupSize.x) {
        float v = TO_F32(x[baseOff + i]);
        sum += v;
        sqsum += v * v;
    }
    reduceMoments(sum, sqsum, count);
    // One shared decision, visible after the barrier to the entire workgroup.
    if (!gCenter) return 0.0;

    // Adding the shifted mean back into the offset could round it away.
    float invN = 1.0 / float(count);
    float origin = TO_F32(x[baseOff]) * gScale;
    float shifted = 0.0;
    for (uint i = gl_LocalInvocationIndex; i < count; i += gl_WorkGroupSize.x)
        shifted += TO_F32(x[baseOff + i]) * gScale - origin;
    reduceCentered(shifted, invN, false);

    float squares = 0.0;
    for (uint i = gl_LocalInvocationIndex; i < count; i += gl_WorkGroupSize.x) {
        float d = centeredValue(TO_F32(x[baseOff + i]), gScale, origin, gMean);
        // Weight before reduction so even the sum of scaled squares fits in FP32.
        squares += scaledSquare(d, invN);
    }
    reduceCentered(squares, invN, true);
    return origin;
}

float normalizeValue(float value, float origin) {
    if (!gCenter) return (value - gMean) * gInvStd;
    float centered = centeredValue(value, gScale, origin, gMean);
    return centered * gInvStd;
}
