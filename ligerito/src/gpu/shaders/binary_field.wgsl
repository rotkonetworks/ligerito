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

// Branchless 16x16 -> 32-bit carryless multiplication using hardware u32 multiplies.
// Assumes a, b <= 0xFFFFu. Grouping bits by residue mod 4 guarantees each bit-column
// sum is at most 4 (< 16), so arithmetic carries stay strictly inside the 3-bit gaps.
// Max product is 0x8888 * 0x8888 = 0x48D0C840 < 2^32 (zero overflow).
fn carryless_mul_16(a: u32, b: u32) -> u32 {
    let a0 = a & 0x1111u;
    let a1 = a & 0x2222u;
    let a2 = a & 0x4444u;
    let a3 = a & 0x8888u;
    let b0 = b & 0x1111u;
    let b1 = b & 0x2222u;
    let b2 = b & 0x4444u;
    let b3 = b & 0x8888u;
    let s0 = ((a0 * b0) ^ (a1 * b3) ^ (a2 * b2) ^ (a3 * b1)) & 0x11111111u;
    let s1 = ((a0 * b1) ^ (a1 * b0) ^ (a2 * b3) ^ (a3 * b2)) & 0x22222222u;
    let s2 = ((a0 * b2) ^ (a1 * b1) ^ (a2 * b0) ^ (a3 * b3)) & 0x44444444u;
    let s3 = ((a0 * b3) ^ (a1 * b2) ^ (a2 * b1) ^ (a3 * b0)) & 0x88888888u;
    return s0 | s1 | s2 | s3;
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
    // Karatsuba decomposition
    let a_lo = a.x;
    let a_hi = a.y;
    let b_lo = b.x;
    let b_hi = b.y;

    // Three multiplications
    let z0 = carryless_mul_32(a_lo, b_lo);
    let z2 = carryless_mul_32(a_hi, b_hi);
    let z1 = carryless_mul_32(a_lo ^ a_hi, b_lo ^ b_hi);

    // Combine: middle = z1 ^ z0 ^ z2
    let middle_lo = z1.x ^ z0.x ^ z2.x;
    let middle_hi = z1.y ^ z0.y ^ z2.y;

    // result = z0 + (middle << 32) + (z2 << 64)
    // CRITICAL FIX: middle is shifted by 32, so bits 0-31 come ONLY from z0
    let result_lo = z0.x;  // Bits 0-31: only z0, no middle contribution
    let result_mi = z0.y ^ middle_lo;  // Bits 32-63: z0.y ^ middle_lo
    let result_hi = middle_hi ^ z2.x;  // Bits 64-95: middle_hi ^ z2.x
    let result_top = z2.y;  // Bits 96-127: only z2.y

    return vec4<u32>(result_lo, result_mi, result_hi, result_top);
}

// Unreduced 128x128 -> 256-bit carryless multiplication in GF(2)[x].
// Branchless 3-way Karatsuba over carryless_mul_64 (27 branchless carryless_mul_16 total).
fn gf128_mul_raw(a: vec4<u32>, b: vec4<u32>) -> U256 {
    let a_lo = vec2<u32>(a.x, a.y);  // bits 0-63
    let a_hi = vec2<u32>(a.z, a.w);  // bits 64-127
    let b_lo = vec2<u32>(b.x, b.y);
    let b_hi = vec2<u32>(b.z, b.w);

    let z0 = carryless_mul_64(a_lo, b_lo);
    let z2 = carryless_mul_64(a_hi, b_hi);
    let z1 = carryless_mul_64(a_lo ^ a_hi, b_lo ^ b_hi) ^ z0 ^ z2;

    // Combine into 256-bit result: z0 + (z1 << 64) + (z2 << 128)
    let low = vec4<u32>(z0.x, z0.y, z0.z ^ z1.x, z0.w ^ z1.y);
    let high = vec4<u32>(z2.x ^ z1.z, z2.y ^ z1.w, z2.z, z2.w);

    return U256(low, high);
}

// Reduce a 256-bit polynomial product modulo x^128 + x^7 + x^2 + x + 1 (0b10000111).
// Strictly linear over GF(2) XOR, so multiple unreduced products can be XOR-accumulated
// and reduced once.
fn gf128_reduce_256(p: U256) -> vec4<u32> {
    let low = p.lo;
    let high = p.hi;

    let tmp_0 = high;
    let tmp_127 = vec4<u32>(high.w >> 31u, 0u, 0u, 0u);
    let tmp_126 = vec4<u32>(high.w >> 30u, 0u, 0u, 0u);
    let tmp_121 = vec4<u32>(high.w >> 25u, 0u, 0u, 0u);

    let tmp = vec4<u32>(
        tmp_0.x ^ tmp_127.x ^ tmp_126.x ^ tmp_121.x,
        tmp_0.y ^ tmp_127.y ^ tmp_126.y ^ tmp_121.y,
        tmp_0.z ^ tmp_127.z ^ tmp_126.z ^ tmp_121.z,
        tmp_0.w ^ tmp_127.w ^ tmp_126.w ^ tmp_121.w
    );

    // res = low ^ tmp ^ (tmp << 1) ^ (tmp << 2) ^ (tmp << 7)
    let tmp_shl_1 = vec4<u32>(
        (tmp.x << 1u),
        (tmp.y << 1u) | (tmp.x >> 31u),
        (tmp.z << 1u) | (tmp.y >> 31u),
        (tmp.w << 1u) | (tmp.z >> 31u)
    );

    let tmp_shl_2 = vec4<u32>(
        (tmp.x << 2u),
        (tmp.y << 2u) | (tmp.x >> 30u),
        (tmp.z << 2u) | (tmp.y >> 30u),
        (tmp.w << 2u) | (tmp.z >> 30u)
    );

    let tmp_shl_7 = vec4<u32>(
        (tmp.x << 7u),
        (tmp.y << 7u) | (tmp.x >> 25u),
        (tmp.z << 7u) | (tmp.y >> 25u),
        (tmp.w << 7u) | (tmp.z >> 25u)
    );

    let result = vec4<u32>(
        low.x ^ tmp.x ^ tmp_shl_1.x ^ tmp_shl_2.x ^ tmp_shl_7.x,
        low.y ^ tmp.y ^ tmp_shl_1.y ^ tmp_shl_2.y ^ tmp_shl_7.y,
        low.z ^ tmp.z ^ tmp_shl_1.z ^ tmp_shl_2.z ^ tmp_shl_7.z,
        low.w ^ tmp.w ^ tmp_shl_1.w ^ tmp_shl_2.w ^ tmp_shl_7.w
    );

    return result;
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
    return all(a == ZERO);
}

fn gf128_equal(a: vec4<u32>, b: vec4<u32>) -> bool {
    return all(a == b);
}

// Scalar multiplication by small constant (for sumcheck)
fn gf128_mul_by_2(a: vec4<u32>) -> vec4<u32> {
    // Left shift by 1 bit
    let carry0 = a.x >> 31u;
    let carry1 = a.y >> 31u;
    let carry2 = a.z >> 31u;

    return vec4<u32>(
        a.x << 1u,
        (a.y << 1u) | carry0,
        (a.z << 1u) | carry1,
        (a.w << 1u) | carry2
    );
}

// Reduction by irreducible polynomial (if needed)
// GF(2^128): x^128 + x^7 + x^2 + x + 1
// For most operations, reduction happens naturally due to truncation
fn gf128_reduce(a: vec4<u32>) -> vec4<u32> {
    // For truncated multiplication, this is a no-op
    // Full reduction would be needed for full 256-bit products
    return a;
}
