// Binary Extension Field Operations for WebGPU
// GF(2^128) operations optimized for GPU execution

// GF(2^128) represented as 4 x 32-bit components (little-endian)
// This maps directly to vec4<u32> in WGSL
struct BinaryField128 {
    data: vec4<u32>
}

// Unreduced 256-bit polynomial product in GF(2)[x]
struct U256 {
    lo: vec4<u32>,
    hi: vec4<u32>,
}

// Constants
const ZERO: vec4<u32> = vec4<u32>(0u, 0u, 0u, 0u);
const ONE: vec4<u32> = vec4<u32>(1u, 0u, 0u, 0u);

//
// Addition (XOR - native operation!)
//

fn gf128_add(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    return a ^ b;
}

fn gf128_sub(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    // In GF(2^n), subtraction is the same as addition
    return a ^ b;
}

//
// Multiplication (Carryless)
//

// Branchless 16x16 -> 32-bit carryless multiplication using 9 hardware u32 multiplies.
// Assumes a, b <= 0xFFFFu. Grouping bits by residue mod 3 gives max bit-column sum 6 (< 8 = 2^3),
// so arithmetic carries stay strictly inside the 2-bit gaps.
// Max product is 0x9249 * 0x9249 = 0x539758D1 < 2^32 (zero overflow).
fn carryless_mul_16(a: u32, b: u32) -> u32 {
    let a0 = a & 0x9249u;
    let a1 = a & 0x2492u;
    let a2 = a & 0x4924u;
    let b0 = b & 0x9249u;
    let b1 = b & 0x2492u;
    let b2 = b & 0x4924u;
    let s0 = ((a0 * b0) ^ (a1 * b2) ^ (a2 * b1)) & 0x49249249u;
    let s1 = ((a0 * b1) ^ (a1 * b0) ^ (a2 * b2)) & 0x92492492u;
    let s2 = ((a0 * b2) ^ (a1 * b1) ^ (a2 * b0)) & 0x24924924u;
    return s0 | s1 | s2;
}

// Carryless 32x32 -> 64-bit multiplication using branchless 3-way Karatsuba over carryless_mul_16.
// Returns [low, high] as vec2<u32>.
fn carryless_mul_32(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let z0 = carryless_mul_16(a_lo, b_lo);
    let z2 = carryless_mul_16(a_hi, b_hi);
    let z1 = carryless_mul_16(a_lo ^ a_hi, b_lo ^ b_hi) ^ z0 ^ z2;
    return vec2<u32>(z0 ^ (z1 << 16u), z2 ^ (z1 >> 16u));
}

// Carryless 64x64 -> 128-bit multiplication using Karatsuba
// Input: a, b as vec2<u32> [low, high]
// Output: vec4<u32> [lo0, lo1, hi0, hi1]
fn carryless_mul_64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    let z0 = carryless_mul_32(a.x, b.x);
    let z2 = carryless_mul_32(a.y, b.y);
    let m = carryless_mul_32(a.x ^ a.y, b.x ^ b.y) ^ z0 ^ z2;
    return vec4<u32>(z0.x, z0.y ^ m.x, m.y ^ z2.x, z2.y);
}

// Unreduced 128x128 -> 256-bit carryless multiplication in GF(2)[x].
// Branchless 3-way Karatsuba over carryless_mul_64 (27 branchless carryless_mul_16 total).
fn gf128_mul_raw(a: vec4<u32>, b: vec4<u32>) -> U256 {
    let z0 = carryless_mul_64(a.xy, b.xy);
    let z2 = carryless_mul_64(a.zw, b.zw);
    let z1 = carryless_mul_64(a.xy ^ a.zw, b.xy ^ b.zw) ^ z0 ^ z2;
    return U256(
        vec4<u32>(z0.xy, z0.zw ^ z1.xy),
        vec4<u32>(z2.xy ^ z1.zw, z2.zw),
    );
}

// Reduce a 256-bit polynomial product modulo x^128 + x^7 + x^2 + x + 1 (0b10000111).
// Strictly linear over GF(2) XOR, so multiple unreduced products can be XOR-accumulated
// and reduced once.
// Since `s.w` is at most 7 bits (< 128), XORing it into `hi.x` cannot affect bits >= 25,
// so the upper carry terms `s.xyz` can be computed directly from `hi` without waiting
// on `fold_hi` (eliminates a redundant scalar shift/xor chain and the `c` temporary).
fn gf128_reduce_256(p: U256) -> vec4<u32> {
    let hi = p.hi;
    let s = (hi >> vec4<u32>(31u)) ^ (hi >> vec4<u32>(30u)) ^ (hi >> vec4<u32>(25u));
    let t = vec4<u32>(hi.x ^ s.w, hi.y, hi.z, hi.w);
    let lo_part = t ^ (t << vec4<u32>(1u)) ^ (t << vec4<u32>(2u)) ^ (t << vec4<u32>(7u));
    return p.lo ^ lo_part ^ vec4<u32>(0u, s.x, s.y, s.z);
}

// GF(2^128) multiplication with FULL reduction (consensus-critical!)
// Branchless 3-way Karatsuba over carryless_mul_64 (27 branchless carryless_mul_16 total).
// Irreducible: x^128 + x^7 + x^2 + x + 1 (0b10000111)
fn gf128_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    return gf128_reduce_256(gf128_mul_raw(a, b));
}

//
// Utility functions
//

fn gf128_is_zero(a: vec4<u32>) -> bool {
    return (a.x | a.y | a.z | a.w) == 0u;
}

fn gf128_equal(a: vec4<u32>, b: vec4<u32>) -> bool {
    return all(a == b);
}

// Scalar multiplication by small constant (for sumcheck)
fn gf128_mul_by_2(a: vec4<u32>) -> vec4<u32> {
    return (a << vec4<u32>(1u)) | (vec4<u32>(0u, a.x, a.y, a.z) >> vec4<u32>(31u));
}

// Reduction by irreducible polynomial (if needed)
// GF(2^128): x^128 + x^7 + x^2 + x + 1
// For most operations, reduction happens naturally due to truncation
fn gf128_reduce(a: vec4<u32>) -> vec4<u32> {
    // For truncated multiplication, this is a no-op
    // Full reduction would be needed for full 256-bit products
    return a;
}
