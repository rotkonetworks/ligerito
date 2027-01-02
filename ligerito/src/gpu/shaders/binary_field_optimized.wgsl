// Optimized GF(2^128) multiplication using 3-way Karatsuba over carryless_mul_64
// followed by vectorized reduction modulo x^128 + x^7 + x^2 + x + 1.

// GF(2^128) multiplication - Karatsuba (3 x 64x64 carryless muls instead of 4)
fn gf128_mul_optimized(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    // a = [a_lo_lo, a_lo_hi, a_hi_lo, a_hi_hi] (little-endian bits 0..127)
    let z0 = carryless_mul_64(a.xy, b.xy);
    let z2 = carryless_mul_64(a.zw, b.zw);
    let z1 = carryless_mul_64(a.xy ^ a.zw, b.xy ^ b.zw) ^ z0 ^ z2;

    // 256-bit unreduced product: lo = z0 ^ (z1 << 64), hi = z2 ^ (z1 >> 64)
    let lo = vec4<u32>(z0.xy, z0.zw ^ z1.xy);
    let hi = vec4<u32>(z2.xy ^ z1.zw, z2.zw);

    // Vectorized reduction modulo x^128 + x^7 + x^2 + x + 1.
    // s.w is at most 7 bits, so XORing it into hi.x cannot affect bits >= 25;
    // upper carry terms s.xyz come directly from hi.
    let s = (hi >> vec4<u32>(31u)) ^ (hi >> vec4<u32>(30u)) ^ (hi >> vec4<u32>(25u));
    let t = vec4<u32>(hi.x ^ s.w, hi.y, hi.z, hi.w);
    let folded = t ^ (t << vec4<u32>(1u)) ^ (t << vec4<u32>(2u)) ^ (t << vec4<u32>(7u));
    return lo ^ folded ^ vec4<u32>(0u, s.x, s.y, s.z);
}
