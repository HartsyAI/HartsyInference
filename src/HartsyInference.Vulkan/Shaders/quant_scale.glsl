// A subnormal scale is an integer number of 2^-149 units. Work in those units
// to keep the scale and numerator out of floating-point denormal arithmetic.
uint magnitudeBits(float x) {
    uint a = floatBitsToUint(x) & 0x7fffffffu;
    return a > 0x7f800000u ? 0u : a;
}

// The largest numerator here is 448 * 2^-126, or 448 * 2^23 units, which fits uint.
uint tinyUnits(uint magnitude) {
    uint e = magnitude >> 23;
    if (e == 0u) return magnitude;
    return ((magnitude & 0x7fffffu) | 0x800000u) << (e - 1u);
}

uint roundedRatio(uint numerator, uint denominator) {
    uint q = numerator / denominator;
    uint twice = (numerator - q * denominator) * 2u;
    return q + uint(twice > denominator || (twice == denominator && (q & 1u) != 0u));
}

// Called for positive peaks below limit * 2^-126.
uint tinyScaleBits(uint peak, uint limit) {
    return max(roundedRatio(tinyUnits(peak), limit), 1u);
}
