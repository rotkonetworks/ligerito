//! Ultra-sparse carry-free binary R1CS for a single standard BLAKE3 compression.
//!
//! Proves knowledge of a 64-byte preimage `sk` (`16` little-endian `u32` words) such that
//! `BLAKE3(sk) = pk` (the standard 32-byte BLAKE3 digest with `cv = IV`, `t = 0`, `blen = 64`,
//! `flags = CHUNK_START | CHUNK_END | ROOT = 0x0b`).
//!
//! ## Carry-Free 32-Bit Addition Encoding (32 bits & 32 constraints per ADD)
//! For any 32-bit binary words `x, y, s ∈ {0,1}^32`, define the implicit carry bits
//! `c_0 = 0` and `c_i = s_i ⊕ x_i ⊕ y_i` for `i = 1..31`. Over `GF(2)` (hence over `GF(2^128)`
//! when `x, y, s ∈ {0,1}^32`):
//! - Row `0`:   `(x_0 ⊕ y_0) · 1 = s_0`
//! - Row `1`:   `x_0 · y_0 = s_1 ⊕ x_1 ⊕ y_1`  (`= c_1`)
//! - Row `i+1` (`i = 1..30`):
//!              `(s_i ⊕ y_i) · (s_i ⊕ x_i) = (s_{i+1} ⊕ x_{i+1} ⊕ y_{i+1}) ⊕ (s_i ⊕ x_i ⊕ y_i)`
//!   Since `s_i ⊕ y_i = x_i ⊕ c_i` and `s_i ⊕ x_i = y_i ⊕ c_i`, the LHS equals
//!   `maj(x_i, y_i, c_i) ⊕ c_i` and the RHS equals `c_{i+1} ⊕ c_i`, so this holds
//!   if and only if `c_{i+1} = maj(x_i, y_i, c_i)`, hence `s = (x + y) mod 2^32`.
//!
//! By also inlining the 2-wire XOR-rotates `d1 = (d ^ a1).rotr(16)` and
//! `b1 = (b ^ c1).rotr(12)` inside each `G` function, every `G` requires only `8 × 32 = 256`
//! witness bits and `256` constraints:
//! - Total witness bits: `1 (const_1) + 256 (pk) + 512 (sk) + 56 × 256 = 15,105 ≤ 2^14 = 16,384`
//! - Total constraints:  `56 × 256 + 256 (finalization) = 14,592 ≤ 2^14 = 16,384`
//! - Zero heap allocations: rows are streamed deterministically on the fly (~85K nonzeros total).

use super::blake3::{
    BLAKE3_IV, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_ROOT, Hash, compress,
    le_bytes_from_words_8, words_from_le_bytes_64,
};
use super::field::F128;

/// Log2 of the padded R1CS witness & constraint dimension (`2^14 = 16,384`).
pub const LOG_VARS: usize = 14;
/// Padded R1CS witness & constraint length (`16,384`).
pub const N_VARS: usize = 1 << LOG_VARS;
/// Number of active R1CS constraints (`56 × 256 + 256 = 14,592`).
pub const N_CONSTRAINTS: usize = 56 * 256 + 256;

/// Witness index of the constant `1` wire (pinned to `1` by the verifier).
pub const WIRE_ONE: u16 = 0;
/// Base witness index of the 256 public-key (`pk`) bits (`z[1..257]`).
pub const PK_BASE: usize = 1;
/// Base witness index of the 512 private-key (`sk`) bits (`z[257..769]`).
pub const SK_BASE: usize = 1 + 256;
/// Base witness index of the 56 `G`-function witness blocks (`z[769..15105]`).
pub const G_WITNESS_BASE: usize = SK_BASE + 512;
/// Total active witness bits (`15,105`).
pub const N_ACTIVE_VARS: usize = G_WITNESS_BASE + 56 * 256;

/// Number of pinned public witness entries (`z[0] = 1` + `256` `pk` bits = `257`).
pub const N_PUBLIC_BITS: usize = 1 + 256;

/// BLAKE3 flags for a single 64-byte block hash (`CHUNK_START | CHUNK_END | ROOT = 0x0b`).
pub const BLAKE3_SINGLE_BLOCK_FLAGS: u32 = FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT;

const MSG_SCHEDULE: [[usize; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];

const G_LANES: [[usize; 4]; 8] = [
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    [0, 5, 10, 15],
    [1, 6, 11, 12],
    [2, 7, 8, 13],
    [3, 4, 9, 14],
];

/// Compute standard single-block 64-byte `BLAKE3(sk)` -> 32-byte public key `pk`.
#[inline]
pub fn blake3_hash_64(sk: &[u8; 64]) -> Hash {
    let m = words_from_le_bytes_64(sk);
    let st = compress(&BLAKE3_IV, &m, 0, 64, BLAKE3_SINGLE_BLOCK_FLAGS);
    le_bytes_from_words_8(&[st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]])
}

/// A sparse binary linear combination of up to 8 witness wires (XORed in `GF(2)` / `GF(2^128)`).
/// Duplicate wires cancel (`w ⊕ w = 0`) so every row has canonical distinct entries.
#[derive(Clone, Copy, Debug)]
pub struct BitExpr {
    pub wires: [u16; 8],
    pub len: u8,
}

impl BitExpr {
    #[inline(always)]
    pub const fn zero() -> Self {
        Self {
            wires: [0; 8],
            len: 0,
        }
    }

    #[inline(always)]
    pub const fn single(w: u16) -> Self {
        let mut wires = [0u16; 8];
        wires[0] = w;
        Self { wires, len: 1 }
    }

    /// XOR a single witness wire into `self`, cancelling duplicates (`w ⊕ w = 0`).
    #[inline(always)]
    pub fn xor_wire(&mut self, w: u16) {
        let n = self.len as usize;
        for i in 0..n {
            if self.wires[i] == w {
                self.wires[i] = self.wires[n - 1];
                self.len -= 1;
                return;
            }
        }
        debug_assert!(n < 8, "BitExpr capacity overflow");
        self.wires[n] = w;
        self.len += 1;
    }

    /// XOR all terms of `other` into `self`.
    #[inline(always)]
    pub fn xor_expr(&mut self, other: &BitExpr) {
        for i in 0..(other.len as usize) {
            self.xor_wire(other.wires[i]);
        }
    }

    #[inline(always)]
    pub fn slice(&self) -> &[u16] {
        &self.wires[..self.len as usize]
    }
}

/// A 32-bit word represented either as a compile-time constant or 32 contiguous witness bits.
#[derive(Clone, Copy)]
enum WordSrc {
    Const(u32),
    Wire(u16),
}

impl WordSrc {
    /// Push bit `b ∈ 0..32` of this word into `expr`.
    #[inline(always)]
    fn xor_bit(self, bit: usize, expr: &mut BitExpr) {
        match self {
            WordSrc::Const(val) => {
                if ((val >> bit) & 1) != 0 {
                    expr.xor_wire(WIRE_ONE);
                }
            }
            WordSrc::Wire(base) => {
                expr.xor_wire(base + bit as u16);
            }
        }
    }
}

/// Emit 32 carry-free addition constraints enforcing `s = (x + y) mod 2^32`, where `x` is a
/// single `WordSrc`, `y` is a pair of XORed rotated `WordSrc`s (or a single `WordSrc` when
/// `y2` is `Const(0)`), and `s_base` is the 32-bit witness output word.
#[inline(always)]
fn emit_add32<F>(
    row: &mut usize,
    x: WordSrc,
    y1: WordSrc,
    y1_rot: usize,
    y2: WordSrc,
    y2_rot: usize,
    s_base: u16,
    visit: &mut F,
) where
    F: FnMut(usize, &BitExpr, &BitExpr, &BitExpr),
{
    let y_bit = |bit: usize| -> BitExpr {
        let mut e = BitExpr::zero();
        y1.xor_bit((bit + y1_rot) & 31, &mut e);
        y2.xor_bit((bit + y2_rot) & 31, &mut e);
        e
    };
    let x_bit = |bit: usize| -> BitExpr {
        let mut e = BitExpr::zero();
        x.xor_bit(bit, &mut e);
        e
    };

    // Row 0: (x_0 ⊕ y_0) · 1 = s_0
    {
        let mut a = x_bit(0);
        let y0 = y_bit(0);
        a.xor_expr(&y0);
        let b = BitExpr::single(WIRE_ONE);
        let c = BitExpr::single(s_base);
        visit(*row, &a, &b, &c);
        *row += 1;
    }

    // Row 1: x_0 · y_0 = s_1 ⊕ x_1 ⊕ y_1   (enforces c_1 = x_0 · y_0)
    {
        let a = x_bit(0);
        let b = y_bit(0);
        let mut c = x_bit(1);
        let y1_e = y_bit(1);
        c.xor_expr(&y1_e);
        c.xor_wire(s_base + 1);
        visit(*row, &a, &b, &c);
        *row += 1;
    }

    // Rows i+1 for i = 1..30:
    //   (s_i ⊕ y_i) · (s_i ⊕ x_i) = (s_{i+1} ⊕ x_{i+1} ⊕ y_{i+1}) ⊕ (s_i ⊕ x_i ⊕ y_i)
    let mut prev_x = x_bit(1);
    let mut prev_y = y_bit(1);
    for i in 1..31usize {
        let next_x = x_bit(i + 1);
        let next_y = y_bit(i + 1);

        let mut a = prev_y;
        a.xor_wire(s_base + i as u16);

        let mut b = prev_x;
        b.xor_wire(s_base + i as u16);

        let mut c = next_x;
        c.xor_expr(&next_y);
        c.xor_wire(s_base + (i + 1) as u16);
        c.xor_expr(&prev_x);
        c.xor_expr(&prev_y);
        c.xor_wire(s_base + i as u16);

        visit(*row, &a, &b, &c);
        *row += 1;

        prev_x = next_x;
        prev_y = next_y;
    }
}

/// Emit 32 linear constraints enforcing `out = ((x ^ y).rotr(rot1) ^ z).rotr(rot2)`.
#[inline(always)]
fn emit_xor3_rotr<F>(
    row: &mut usize,
    x: WordSrc,
    y: WordSrc,
    rot1: usize,
    z: WordSrc,
    rot2: usize,
    out_base: u16,
    visit: &mut F,
) where
    F: FnMut(usize, &BitExpr, &BitExpr, &BitExpr),
{
    let b = BitExpr::single(WIRE_ONE);
    for bit in 0..32usize {
        let mut a = BitExpr::zero();
        let r_xy = (bit + rot1 + rot2) & 31;
        let r_z = (bit + rot2) & 31;
        x.xor_bit(r_xy, &mut a);
        y.xor_bit(r_xy, &mut a);
        z.xor_bit(r_z, &mut a);
        let c = BitExpr::single(out_base + bit as u16);
        visit(*row, &a, &b, &c);
        *row += 1;
    }
}

/// Stream all `14,592` active R1CS rows `(row_idx, A_row, B_row, C_row)` deterministically
/// with zero heap allocations. Both prover and verifier call this exact function.
pub fn visit_blake3_r1cs<F>(mut visit: F)
where
    F: FnMut(usize, &BitExpr, &BitExpr, &BitExpr),
{
    let mut state: [WordSrc; 16] = [
        WordSrc::Const(BLAKE3_IV[0]),
        WordSrc::Const(BLAKE3_IV[1]),
        WordSrc::Const(BLAKE3_IV[2]),
        WordSrc::Const(BLAKE3_IV[3]),
        WordSrc::Const(BLAKE3_IV[4]),
        WordSrc::Const(BLAKE3_IV[5]),
        WordSrc::Const(BLAKE3_IV[6]),
        WordSrc::Const(BLAKE3_IV[7]),
        WordSrc::Const(BLAKE3_IV[0]),
        WordSrc::Const(BLAKE3_IV[1]),
        WordSrc::Const(BLAKE3_IV[2]),
        WordSrc::Const(BLAKE3_IV[3]),
        WordSrc::Const(0),
        WordSrc::Const(0),
        WordSrc::Const(64),
        WordSrc::Const(BLAKE3_SINGLE_BLOCK_FLAGS),
    ];

    let msg_word = |idx: usize| -> WordSrc { WordSrc::Wire((SK_BASE + 32 * idx) as u16) };

    let mut row = 0usize;
    let mut next_wire = G_WITNESS_BASE as u16;
    let zero_word = WordSrc::Const(0);

    for sched in &MSG_SCHEDULE {
        for (g_idx, &[ia, ib, ic, id]) in G_LANES.iter().enumerate() {
            let a = state[ia];
            let b = state[ib];
            let c = state[ic];
            let d = state[id];
            let mx = msg_word(sched[2 * g_idx]);
            let my = msg_word(sched[2 * g_idx + 1]);

            // 1. t1 = a + b
            let t1_base = next_wire;
            next_wire += 32;
            emit_add32(&mut row, a, b, 0, zero_word, 0, t1_base, &mut visit);
            let t1 = WordSrc::Wire(t1_base);

            // 2. a1 = t1 + mx
            let a1_base = next_wire;
            next_wire += 32;
            emit_add32(&mut row, t1, mx, 0, zero_word, 0, a1_base, &mut visit);
            let a1 = WordSrc::Wire(a1_base);

            // 3. c1 = c + d1, where d1 = (d ^ a1).rotr(16)
            let c1_base = next_wire;
            next_wire += 32;
            emit_add32(&mut row, c, d, 16, a1, 16, c1_base, &mut visit);
            let c1 = WordSrc::Wire(c1_base);

            // 4. t2 = a1 + b1, where b1 = (b ^ c1).rotr(12)
            let t2_base = next_wire;
            next_wire += 32;
            emit_add32(&mut row, a1, b, 12, c1, 12, t2_base, &mut visit);
            let t2 = WordSrc::Wire(t2_base);

            // 5. a2 = t2 + my
            let a2_base = next_wire;
            next_wire += 32;
            emit_add32(&mut row, t2, my, 0, zero_word, 0, a2_base, &mut visit);
            let a2 = WordSrc::Wire(a2_base);

            // 6. d2 = (d1 ^ a2).rotr(8) = ((d ^ a1).rotr(16) ^ a2).rotr(8)
            let d2_base = next_wire;
            next_wire += 32;
            emit_xor3_rotr(&mut row, d, a1, 16, a2, 8, d2_base, &mut visit);
            let d2 = WordSrc::Wire(d2_base);

            // 7. c2 = c1 + d2
            let c2_base = next_wire;
            next_wire += 32;
            emit_add32(&mut row, c1, d2, 0, zero_word, 0, c2_base, &mut visit);
            let c2 = WordSrc::Wire(c2_base);

            // 8. b2 = (b1 ^ c2).rotr(7) = ((b ^ c1).rotr(12) ^ c2).rotr(7)
            let b2_base = next_wire;
            next_wire += 32;
            emit_xor3_rotr(&mut row, b, c1, 12, c2, 7, b2_base, &mut visit);
            let b2 = WordSrc::Wire(b2_base);

            state[ia] = a2;
            state[ib] = b2;
            state[ic] = c2;
            state[id] = d2;
        }
    }

    // Finalization: pk[w] = state[w] ^ state[w + 8] for w = 0..8 (256 linear rows).
    let one = BitExpr::single(WIRE_ONE);
    for w in 0..8usize {
        for bit in 0..32usize {
            let mut a = BitExpr::zero();
            state[w].xor_bit(bit, &mut a);
            state[w + 8].xor_bit(bit, &mut a);
            let c = BitExpr::single((PK_BASE + 32 * w + bit) as u16);
            visit(row, &a, &one, &c);
            row += 1;
        }
    }

    debug_assert_eq!(row, N_CONSTRAINTS);
    debug_assert_eq!(next_wire as usize, N_ACTIVE_VARS);
}

#[inline(always)]
fn write_u32_bits(out: &mut [u8], base: usize, val: u32) {
    for bit in 0..32usize {
        out[base + bit] = ((val >> bit) & 1) as u8;
    }
}

/// Generate the full binary witness `z_bits[0..N_VARS]` (`0` or `1`) and corresponding
/// 32-byte public key `pk = BLAKE3(sk)` for a 64-byte secret preimage `sk`.
pub fn generate_witness_bits(sk: &[u8; 64], z_bits: &mut [u8]) -> Hash {
    debug_assert_eq!(z_bits.len(), N_VARS);
    z_bits.fill(0);

    z_bits[WIRE_ONE as usize] = 1;

    let m = words_from_le_bytes_64(sk);
    for (w, &word) in m.iter().enumerate() {
        write_u32_bits(z_bits, SK_BASE + 32 * w, word);
    }

    let mut s: [u32; 16] = [
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        BLAKE3_IV[4],
        BLAKE3_IV[5],
        BLAKE3_IV[6],
        BLAKE3_IV[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        0,
        0,
        64,
        BLAKE3_SINGLE_BLOCK_FLAGS,
    ];

    let mut next_wire = G_WITNESS_BASE;
    for sched in &MSG_SCHEDULE {
        for (g_idx, &[ia, ib, ic, id]) in G_LANES.iter().enumerate() {
            let a = s[ia];
            let b = s[ib];
            let c = s[ic];
            let d = s[id];
            let mx = m[sched[2 * g_idx]];
            let my = m[sched[2 * g_idx + 1]];

            let t1 = a.wrapping_add(b);
            write_u32_bits(z_bits, next_wire, t1);
            next_wire += 32;

            let a1 = t1.wrapping_add(mx);
            write_u32_bits(z_bits, next_wire, a1);
            next_wire += 32;

            let d1 = (d ^ a1).rotate_right(16);
            let c1 = c.wrapping_add(d1);
            write_u32_bits(z_bits, next_wire, c1);
            next_wire += 32;

            let b1 = (b ^ c1).rotate_right(12);
            let t2 = a1.wrapping_add(b1);
            write_u32_bits(z_bits, next_wire, t2);
            next_wire += 32;

            let a2 = t2.wrapping_add(my);
            write_u32_bits(z_bits, next_wire, a2);
            next_wire += 32;

            let d2 = (d1 ^ a2).rotate_right(8);
            write_u32_bits(z_bits, next_wire, d2);
            next_wire += 32;

            let c2 = c1.wrapping_add(d2);
            write_u32_bits(z_bits, next_wire, c2);
            next_wire += 32;

            let b2 = (b1 ^ c2).rotate_right(7);
            write_u32_bits(z_bits, next_wire, b2);
            next_wire += 32;

            s[ia] = a2;
            s[ib] = b2;
            s[ic] = c2;
            s[id] = d2;
        }
    }

    let mut pk_words = [0u32; 8];
    for w in 0..8 {
        pk_words[w] = s[w] ^ s[w + 8];
        write_u32_bits(z_bits, PK_BASE + 32 * w, pk_words[w]);
    }
    debug_assert_eq!(next_wire, N_ACTIVE_VARS);

    le_bytes_from_words_8(&pk_words)
}

/// Evaluate `(A z, B z, C z)` over `GF(2)` for a binary witness `z_bits ∈ {0,1}^{N_VARS}`,
/// storing `F128::ZERO` or `F128::ONE` into `az, bz, cz` (each length `N_VARS`).
pub fn eval_abc_binary(z_bits: &[u8], az: &mut [F128], bz: &mut [F128], cz: &mut [F128]) {
    debug_assert_eq!(z_bits.len(), N_VARS);
    debug_assert_eq!(az.len(), N_VARS);
    debug_assert_eq!(bz.len(), N_VARS);
    debug_assert_eq!(cz.len(), N_VARS);

    az[N_CONSTRAINTS..].fill(F128::ZERO);
    bz[N_CONSTRAINTS..].fill(F128::ZERO);
    cz[N_CONSTRAINTS..].fill(F128::ZERO);

    visit_blake3_r1cs(|row, a, b, c| {
        let mut va = 0u8;
        for &w in a.slice() {
            va ^= z_bits[w as usize];
        }
        let mut vb = 0u8;
        for &w in b.slice() {
            vb ^= z_bits[w as usize];
        }
        let mut vc = 0u8;
        for &w in c.slice() {
            vc ^= z_bits[w as usize];
        }
        az[row] = if va != 0 { F128::ONE } else { F128::ZERO };
        bz[row] = if vb != 0 { F128::ONE } else { F128::ZERO };
        cz[row] = if vc != 0 { F128::ONE } else { F128::ZERO };
    });
}

/// Build the combined linear functional `q_all ∈ F128^{N_VARS}` for both prover and verifier:
///
/// `q_all = A^T eq(r) + η · B^T eq(r) + η^2 · C^T eq(r) + η^3 · eq(r) + η^4 · q_pub(β)`
///
/// where `q_pub(β)[i] = β^i` for `i ∈ 0..257` (pinning `z[0] = 1` and `z[1..257] = pk_bits`).
/// Also returns the transparent public target `T_pub = 1 + Σ_{i=0}^{255} pk_bit[i] · β^{i+1}`.
pub fn build_combined_lincheck_vector(
    pk: &Hash,
    eq_r: &[F128],
    beta: F128,
    eta: F128,
    q_all: &mut [F128],
) -> F128 {
    debug_assert_eq!(eq_r.len(), N_VARS);
    debug_assert_eq!(q_all.len(), N_VARS);

    let eta2 = eta * eta;
    let eta3 = eta2 * eta;
    let eta4 = eta2 * eta2;

    // Start with η^3 · eq(r).
    for i in 0..N_VARS {
        q_all[i] = eq_r[i] * eta3;
    }

    // Add A^T eq(r) + η · B^T eq(r) + η^2 · C^T eq(r) in one zero-alloc streaming pass.
    visit_blake3_r1cs(|row, a, b, c| {
        let er = eq_r[row];
        let eb = er * eta;
        let ec = er * eta2;
        for &w in a.slice() {
            q_all[w as usize] += er;
        }
        for &w in b.slice() {
            q_all[w as usize] += eb;
        }
        for &w in c.slice() {
            q_all[w as usize] += ec;
        }
    });

    // Add η^4 · q_pub(β) on indices `0..257` and simultaneously compute T_pub.
    // Index 0 pins z[0] = 1; indices 1..257 pin pk bits (little-endian per 32-bit word,
    // which is identical to little-endian byte/bit order of the 32-byte `pk`!).
    let mut beta_pow = F128::ONE;
    let mut t_pub = F128::ONE; // z[0] = 1 * beta^0
    q_all[0] += eta4; // eta4 * beta^0

    for byte_idx in 0..32usize {
        let byte = pk[byte_idx];
        for bit in 0..8usize {
            beta_pow *= beta;
            let idx = PK_BASE + byte_idx * 8 + bit;
            q_all[idx] += eta4 * beta_pow;
            if ((byte >> bit) & 1) != 0 {
                t_pub += beta_pow;
            }
        }
    }

    t_pub
}

/// Debug / test helper: check that a binary witness satisfies all `14,592` R1CS rows,
/// `z[0] = 1`, and `z[1..257] = pk_bits`.
pub fn check_witness_satisfies_r1cs(z_bits: &[u8], pk: &Hash) -> bool {
    if z_bits.len() != N_VARS || z_bits[WIRE_ONE as usize] != 1 {
        return false;
    }
    for &b in z_bits {
        if b > 1 {
            return false;
        }
    }
    for byte_idx in 0..32usize {
        let byte = pk[byte_idx];
        for bit in 0..8usize {
            let expected = (byte >> bit) & 1;
            if z_bits[PK_BASE + byte_idx * 8 + bit] != expected {
                return false;
            }
        }
    }
    let mut ok = true;
    visit_blake3_r1cs(|_row, a, b, c| {
        if !ok {
            return;
        }
        let mut va = 0u8;
        for &w in a.slice() {
            va ^= z_bits[w as usize];
        }
        let mut vb = 0u8;
        for &w in b.slice() {
            vb ^= z_bits[w as usize];
        }
        let mut vc = 0u8;
        for &w in c.slice() {
            vc ^= z_bits[w as usize];
        }
        if (va & vb) != vc {
            ok = false;
        }
    });
    ok
}
