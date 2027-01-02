// Resident GPU row hashing (SHA-256) and Merkle tree construction (BLAKE3).
//
// Exact match to CPU reference:
// - Row hash (`ligerito::ligero::hash_row`):
//     SHA-256( (num_cols as u32).to_le_bytes() || raw_le_bytes(row) )
// - Merkle leaf (`ligerito_merkle::hash_leaf`):
//     BLAKE3( row_hash_bytes[0..32] )
// - Merkle internal node (`ligerito_merkle::hash_siblings`):
//     BLAKE3( left_bytes[0..32] || right_bytes[0..32] )
//
// All 32-byte hashes in `merkle_nodes` are stored as 8 little-endian u32 words
// whose raw memory bytes are identical to `[u8; 32]`.

const SHA256_K: array<u32, 64> = array<u32, 64>(
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
);

const BLAKE3_IV: array<u32, 8> = array<u32, 8>(
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
);

// CHUNK_START (1) | CHUNK_END (2) | ROOT (8)
const BLAKE3_FLAGS_SINGLE_ROOT: u32 = 11u;

struct HashRowParams {
    num_rows: u32,
    num_cols: u32,   // logical element count for SHA-256 length prefix
    row_words: u32,  // u32 words per row (num_cols for GF32, 4 * num_cols for GF128)
    _pad: u32,
}

struct MerkleLevelParams {
    src_node_offset: u32, // in 32-byte nodes
    dst_node_offset: u32, // in 32-byte nodes
    num_dst_nodes: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> matrix_u32: array<u32>;
@group(0) @binding(1) var<storage, read_write> merkle_nodes: array<u32>;
@group(0) @binding(2) var<uniform> hash_params: HashRowParams;
@group(0) @binding(3) var<uniform> level_params: MerkleLevelParams;

fn rotr32(x: u32, n: u32) -> u32 {
    return (x >> n) | (x << (32u - n));
}

fn bswap32(x: u32) -> u32 {
    return (x << 24u)
        | ((x & 0x0000ff00u) << 8u)
        | ((x & 0x00ff0000u) >> 8u)
        | (x >> 24u);
}

fn sha256_schedule_word(w16: u32, w15: u32, w7: u32, w2: u32) -> u32 {
    let s0 = rotr32(w15, 7u) ^ rotr32(w15, 18u) ^ (w15 >> 3u);
    let s1 = rotr32(w2, 17u) ^ rotr32(w2, 19u) ^ (w2 >> 10u);
    return w16 + s0 + w7 + s1;
}

fn sha256_t1(e: u32, f: u32, g: u32, h: u32, k: u32, w: u32) -> u32 {
    let s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
    // ch = (e & f) ^ ((~e) & g) == g ^ (e & (f ^ g)) (3 ops vs 4, drops ~e temp)
    let ch = g ^ (e & (f ^ g));
    return h + s1 + ch + k + w;
}

fn sha256_t2(a: u32, b: u32, c: u32) -> u32 {
    let s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
    // maj = (a & b) ^ (a & c) ^ (b & c) == (a & b) ^ (c & (a ^ b)) (4 ops vs 5)
    let maj = (a & b) ^ (c & (a ^ b));
    return s0 + maj;
}

fn sha256_compress(state: ptr<function, array<u32, 8>>, block: ptr<function, array<u32, 16>>) {
    var w0 = (*block)[0];
    var w1 = (*block)[1];
    var w2 = (*block)[2];
    var w3 = (*block)[3];
    var w4 = (*block)[4];
    var w5 = (*block)[5];
    var w6 = (*block)[6];
    var w7 = (*block)[7];
    var w8 = (*block)[8];
    var w9 = (*block)[9];
    var w10 = (*block)[10];
    var w11 = (*block)[11];
    var w12 = (*block)[12];
    var w13 = (*block)[13];
    var w14 = (*block)[14];
    var w15 = (*block)[15];

    var a = (*state)[0];
    var b = (*state)[1];
    var c = (*state)[2];
    var d = (*state)[3];
    var e = (*state)[4];
    var f = (*state)[5];
    var g = (*state)[6];
    var h = (*state)[7];

    var t1: u32;
    var t2: u32;

    t1 = sha256_t1(e, f, g, h, SHA256_K[0], w0); t2 = sha256_t2(a, b, c); d = d + t1; h = t1 + t2;
    t1 = sha256_t1(d, e, f, g, SHA256_K[1], w1); t2 = sha256_t2(h, a, b); c = c + t1; g = t1 + t2;
    t1 = sha256_t1(c, d, e, f, SHA256_K[2], w2); t2 = sha256_t2(g, h, a); b = b + t1; f = t1 + t2;
    t1 = sha256_t1(b, c, d, e, SHA256_K[3], w3); t2 = sha256_t2(f, g, h); a = a + t1; e = t1 + t2;
    t1 = sha256_t1(a, b, c, d, SHA256_K[4], w4); t2 = sha256_t2(e, f, g); h = h + t1; d = t1 + t2;
    t1 = sha256_t1(h, a, b, c, SHA256_K[5], w5); t2 = sha256_t2(d, e, f); g = g + t1; c = t1 + t2;
    t1 = sha256_t1(g, h, a, b, SHA256_K[6], w6); t2 = sha256_t2(c, d, e); f = f + t1; b = t1 + t2;
    t1 = sha256_t1(f, g, h, a, SHA256_K[7], w7); t2 = sha256_t2(b, c, d); e = e + t1; a = t1 + t2;
    t1 = sha256_t1(e, f, g, h, SHA256_K[8], w8); t2 = sha256_t2(a, b, c); d = d + t1; h = t1 + t2;
    t1 = sha256_t1(d, e, f, g, SHA256_K[9], w9); t2 = sha256_t2(h, a, b); c = c + t1; g = t1 + t2;
    t1 = sha256_t1(c, d, e, f, SHA256_K[10], w10); t2 = sha256_t2(g, h, a); b = b + t1; f = t1 + t2;
    t1 = sha256_t1(b, c, d, e, SHA256_K[11], w11); t2 = sha256_t2(f, g, h); a = a + t1; e = t1 + t2;
    t1 = sha256_t1(a, b, c, d, SHA256_K[12], w12); t2 = sha256_t2(e, f, g); h = h + t1; d = t1 + t2;
    t1 = sha256_t1(h, a, b, c, SHA256_K[13], w13); t2 = sha256_t2(d, e, f); g = g + t1; c = t1 + t2;
    t1 = sha256_t1(g, h, a, b, SHA256_K[14], w14); t2 = sha256_t2(c, d, e); f = f + t1; b = t1 + t2;
    t1 = sha256_t1(f, g, h, a, SHA256_K[15], w15); t2 = sha256_t2(b, c, d); e = e + t1; a = t1 + t2;
    w0 = sha256_schedule_word(w0, w1, w9, w14);
    t1 = sha256_t1(e, f, g, h, SHA256_K[16], w0); t2 = sha256_t2(a, b, c); d = d + t1; h = t1 + t2;
    w1 = sha256_schedule_word(w1, w2, w10, w15);
    t1 = sha256_t1(d, e, f, g, SHA256_K[17], w1); t2 = sha256_t2(h, a, b); c = c + t1; g = t1 + t2;
    w2 = sha256_schedule_word(w2, w3, w11, w0);
    t1 = sha256_t1(c, d, e, f, SHA256_K[18], w2); t2 = sha256_t2(g, h, a); b = b + t1; f = t1 + t2;
    w3 = sha256_schedule_word(w3, w4, w12, w1);
    t1 = sha256_t1(b, c, d, e, SHA256_K[19], w3); t2 = sha256_t2(f, g, h); a = a + t1; e = t1 + t2;
    w4 = sha256_schedule_word(w4, w5, w13, w2);
    t1 = sha256_t1(a, b, c, d, SHA256_K[20], w4); t2 = sha256_t2(e, f, g); h = h + t1; d = t1 + t2;
    w5 = sha256_schedule_word(w5, w6, w14, w3);
    t1 = sha256_t1(h, a, b, c, SHA256_K[21], w5); t2 = sha256_t2(d, e, f); g = g + t1; c = t1 + t2;
    w6 = sha256_schedule_word(w6, w7, w15, w4);
    t1 = sha256_t1(g, h, a, b, SHA256_K[22], w6); t2 = sha256_t2(c, d, e); f = f + t1; b = t1 + t2;
    w7 = sha256_schedule_word(w7, w8, w0, w5);
    t1 = sha256_t1(f, g, h, a, SHA256_K[23], w7); t2 = sha256_t2(b, c, d); e = e + t1; a = t1 + t2;
    w8 = sha256_schedule_word(w8, w9, w1, w6);
    t1 = sha256_t1(e, f, g, h, SHA256_K[24], w8); t2 = sha256_t2(a, b, c); d = d + t1; h = t1 + t2;
    w9 = sha256_schedule_word(w9, w10, w2, w7);
    t1 = sha256_t1(d, e, f, g, SHA256_K[25], w9); t2 = sha256_t2(h, a, b); c = c + t1; g = t1 + t2;
    w10 = sha256_schedule_word(w10, w11, w3, w8);
    t1 = sha256_t1(c, d, e, f, SHA256_K[26], w10); t2 = sha256_t2(g, h, a); b = b + t1; f = t1 + t2;
    w11 = sha256_schedule_word(w11, w12, w4, w9);
    t1 = sha256_t1(b, c, d, e, SHA256_K[27], w11); t2 = sha256_t2(f, g, h); a = a + t1; e = t1 + t2;
    w12 = sha256_schedule_word(w12, w13, w5, w10);
    t1 = sha256_t1(a, b, c, d, SHA256_K[28], w12); t2 = sha256_t2(e, f, g); h = h + t1; d = t1 + t2;
    w13 = sha256_schedule_word(w13, w14, w6, w11);
    t1 = sha256_t1(h, a, b, c, SHA256_K[29], w13); t2 = sha256_t2(d, e, f); g = g + t1; c = t1 + t2;
    w14 = sha256_schedule_word(w14, w15, w7, w12);
    t1 = sha256_t1(g, h, a, b, SHA256_K[30], w14); t2 = sha256_t2(c, d, e); f = f + t1; b = t1 + t2;
    w15 = sha256_schedule_word(w15, w0, w8, w13);
    t1 = sha256_t1(f, g, h, a, SHA256_K[31], w15); t2 = sha256_t2(b, c, d); e = e + t1; a = t1 + t2;
    w0 = sha256_schedule_word(w0, w1, w9, w14);
    t1 = sha256_t1(e, f, g, h, SHA256_K[32], w0); t2 = sha256_t2(a, b, c); d = d + t1; h = t1 + t2;
    w1 = sha256_schedule_word(w1, w2, w10, w15);
    t1 = sha256_t1(d, e, f, g, SHA256_K[33], w1); t2 = sha256_t2(h, a, b); c = c + t1; g = t1 + t2;
    w2 = sha256_schedule_word(w2, w3, w11, w0);
    t1 = sha256_t1(c, d, e, f, SHA256_K[34], w2); t2 = sha256_t2(g, h, a); b = b + t1; f = t1 + t2;
    w3 = sha256_schedule_word(w3, w4, w12, w1);
    t1 = sha256_t1(b, c, d, e, SHA256_K[35], w3); t2 = sha256_t2(f, g, h); a = a + t1; e = t1 + t2;
    w4 = sha256_schedule_word(w4, w5, w13, w2);
    t1 = sha256_t1(a, b, c, d, SHA256_K[36], w4); t2 = sha256_t2(e, f, g); h = h + t1; d = t1 + t2;
    w5 = sha256_schedule_word(w5, w6, w14, w3);
    t1 = sha256_t1(h, a, b, c, SHA256_K[37], w5); t2 = sha256_t2(d, e, f); g = g + t1; c = t1 + t2;
    w6 = sha256_schedule_word(w6, w7, w15, w4);
    t1 = sha256_t1(g, h, a, b, SHA256_K[38], w6); t2 = sha256_t2(c, d, e); f = f + t1; b = t1 + t2;
    w7 = sha256_schedule_word(w7, w8, w0, w5);
    t1 = sha256_t1(f, g, h, a, SHA256_K[39], w7); t2 = sha256_t2(b, c, d); e = e + t1; a = t1 + t2;
    w8 = sha256_schedule_word(w8, w9, w1, w6);
    t1 = sha256_t1(e, f, g, h, SHA256_K[40], w8); t2 = sha256_t2(a, b, c); d = d + t1; h = t1 + t2;
    w9 = sha256_schedule_word(w9, w10, w2, w7);
    t1 = sha256_t1(d, e, f, g, SHA256_K[41], w9); t2 = sha256_t2(h, a, b); c = c + t1; g = t1 + t2;
    w10 = sha256_schedule_word(w10, w11, w3, w8);
    t1 = sha256_t1(c, d, e, f, SHA256_K[42], w10); t2 = sha256_t2(g, h, a); b = b + t1; f = t1 + t2;
    w11 = sha256_schedule_word(w11, w12, w4, w9);
    t1 = sha256_t1(b, c, d, e, SHA256_K[43], w11); t2 = sha256_t2(f, g, h); a = a + t1; e = t1 + t2;
    w12 = sha256_schedule_word(w12, w13, w5, w10);
    t1 = sha256_t1(a, b, c, d, SHA256_K[44], w12); t2 = sha256_t2(e, f, g); h = h + t1; d = t1 + t2;
    w13 = sha256_schedule_word(w13, w14, w6, w11);
    t1 = sha256_t1(h, a, b, c, SHA256_K[45], w13); t2 = sha256_t2(d, e, f); g = g + t1; c = t1 + t2;
    w14 = sha256_schedule_word(w14, w15, w7, w12);
    t1 = sha256_t1(g, h, a, b, SHA256_K[46], w14); t2 = sha256_t2(c, d, e); f = f + t1; b = t1 + t2;
    w15 = sha256_schedule_word(w15, w0, w8, w13);
    t1 = sha256_t1(f, g, h, a, SHA256_K[47], w15); t2 = sha256_t2(b, c, d); e = e + t1; a = t1 + t2;
    w0 = sha256_schedule_word(w0, w1, w9, w14);
    t1 = sha256_t1(e, f, g, h, SHA256_K[48], w0); t2 = sha256_t2(a, b, c); d = d + t1; h = t1 + t2;
    w1 = sha256_schedule_word(w1, w2, w10, w15);
    t1 = sha256_t1(d, e, f, g, SHA256_K[49], w1); t2 = sha256_t2(h, a, b); c = c + t1; g = t1 + t2;
    w2 = sha256_schedule_word(w2, w3, w11, w0);
    t1 = sha256_t1(c, d, e, f, SHA256_K[50], w2); t2 = sha256_t2(g, h, a); b = b + t1; f = t1 + t2;
    w3 = sha256_schedule_word(w3, w4, w12, w1);
    t1 = sha256_t1(b, c, d, e, SHA256_K[51], w3); t2 = sha256_t2(f, g, h); a = a + t1; e = t1 + t2;
    w4 = sha256_schedule_word(w4, w5, w13, w2);
    t1 = sha256_t1(a, b, c, d, SHA256_K[52], w4); t2 = sha256_t2(e, f, g); h = h + t1; d = t1 + t2;
    w5 = sha256_schedule_word(w5, w6, w14, w3);
    t1 = sha256_t1(h, a, b, c, SHA256_K[53], w5); t2 = sha256_t2(d, e, f); g = g + t1; c = t1 + t2;
    w6 = sha256_schedule_word(w6, w7, w15, w4);
    t1 = sha256_t1(g, h, a, b, SHA256_K[54], w6); t2 = sha256_t2(c, d, e); f = f + t1; b = t1 + t2;
    w7 = sha256_schedule_word(w7, w8, w0, w5);
    t1 = sha256_t1(f, g, h, a, SHA256_K[55], w7); t2 = sha256_t2(b, c, d); e = e + t1; a = t1 + t2;
    w8 = sha256_schedule_word(w8, w9, w1, w6);
    t1 = sha256_t1(e, f, g, h, SHA256_K[56], w8); t2 = sha256_t2(a, b, c); d = d + t1; h = t1 + t2;
    w9 = sha256_schedule_word(w9, w10, w2, w7);
    t1 = sha256_t1(d, e, f, g, SHA256_K[57], w9); t2 = sha256_t2(h, a, b); c = c + t1; g = t1 + t2;
    w10 = sha256_schedule_word(w10, w11, w3, w8);
    t1 = sha256_t1(c, d, e, f, SHA256_K[58], w10); t2 = sha256_t2(g, h, a); b = b + t1; f = t1 + t2;
    w11 = sha256_schedule_word(w11, w12, w4, w9);
    t1 = sha256_t1(b, c, d, e, SHA256_K[59], w11); t2 = sha256_t2(f, g, h); a = a + t1; e = t1 + t2;
    w12 = sha256_schedule_word(w12, w13, w5, w10);
    t1 = sha256_t1(a, b, c, d, SHA256_K[60], w12); t2 = sha256_t2(e, f, g); h = h + t1; d = t1 + t2;
    w13 = sha256_schedule_word(w13, w14, w6, w11);
    t1 = sha256_t1(h, a, b, c, SHA256_K[61], w13); t2 = sha256_t2(d, e, f); g = g + t1; c = t1 + t2;
    w14 = sha256_schedule_word(w14, w15, w7, w12);
    t1 = sha256_t1(g, h, a, b, SHA256_K[62], w14); t2 = sha256_t2(c, d, e); f = f + t1; b = t1 + t2;
    w15 = sha256_schedule_word(w15, w0, w8, w13);
    t1 = sha256_t1(f, g, h, a, SHA256_K[63], w15); t2 = sha256_t2(b, c, d); e = e + t1; a = t1 + t2;

    (*state)[0] = (*state)[0] + a;
    (*state)[1] = (*state)[1] + b;
    (*state)[2] = (*state)[2] + c;
    (*state)[3] = (*state)[3] + d;
    (*state)[4] = (*state)[4] + e;
    (*state)[5] = (*state)[5] + f;
    (*state)[6] = (*state)[6] + g;
    (*state)[7] = (*state)[7] + h;
}

fn blake3_g(a_in: u32, b_in: u32, c_in: u32, d_in: u32, mx: u32, my: u32) -> vec4<u32> {
    var a = a_in + b_in + mx;
    var d = rotr32(d_in ^ a, 16u);
    var c = c_in + d;
    var b = rotr32(b_in ^ c, 12u);
    a = a + b + my;
    d = rotr32(d ^ a, 8u);
    c = c + d;
    b = rotr32(b ^ c, 7u);
    return vec4<u32>(a, b, c, d);
}

fn blake3_g_m0(a_in: u32, b_in: u32, c_in: u32, d_in: u32, mx: u32) -> vec4<u32> {
    var a = a_in + b_in + mx;
    var d = rotr32(d_in ^ a, 16u);
    var c = c_in + d;
    var b = rotr32(b_in ^ c, 12u);
    a = a + b;
    d = rotr32(d ^ a, 8u);
    c = c + d;
    b = rotr32(b ^ c, 7u);
    return vec4<u32>(a, b, c, d);
}

fn blake3_g_0m(a_in: u32, b_in: u32, c_in: u32, d_in: u32, my: u32) -> vec4<u32> {
    var a = a_in + b_in;
    var d = rotr32(d_in ^ a, 16u);
    var c = c_in + d;
    var b = rotr32(b_in ^ c, 12u);
    a = a + b + my;
    d = rotr32(d ^ a, 8u);
    c = c + d;
    b = rotr32(b ^ c, 7u);
    return vec4<u32>(a, b, c, d);
}

fn blake3_g_00(a_in: u32, b_in: u32, c_in: u32, d_in: u32) -> vec4<u32> {
    var a = a_in + b_in;
    var d = rotr32(d_in ^ a, 16u);
    var c = c_in + d;
    var b = rotr32(b_in ^ c, 12u);
    a = a + b;
    d = rotr32(d ^ a, 8u);
    c = c + d;
    b = rotr32(b ^ c, 7u);
    return vec4<u32>(a, b, c, d);
}

fn blake3_compress_single_root(msg: array<u32, 16>, block_len: u32) -> array<u32, 8> {
    var v0 = BLAKE3_IV[0];
    var v1 = BLAKE3_IV[1];
    var v2 = BLAKE3_IV[2];
    var v3 = BLAKE3_IV[3];
    var v4 = BLAKE3_IV[4];
    var v5 = BLAKE3_IV[5];
    var v6 = BLAKE3_IV[6];
    var v7 = BLAKE3_IV[7];
    var v8 = BLAKE3_IV[0];
    var v9 = BLAKE3_IV[1];
    var v10 = BLAKE3_IV[2];
    var v11 = BLAKE3_IV[3];
    var v12 = 0u;
    var v13 = 0u;
    var v14 = block_len;
    var v15 = BLAKE3_FLAGS_SINGLE_ROOT;

    var t: vec4<u32>;

    // Round 0
    t = blake3_g(v0, v4, v8, v12, msg[0], msg[1]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[2], msg[3]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[4], msg[5]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g(v3, v7, v11, v15, msg[6], msg[7]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[8], msg[9]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g(v1, v6, v11, v12, msg[10], msg[11]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[12], msg[13]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[14], msg[15]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 1
    t = blake3_g(v0, v4, v8, v12, msg[2], msg[6]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[3], msg[10]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[7], msg[0]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g(v3, v7, v11, v15, msg[4], msg[13]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[1], msg[11]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g(v1, v6, v11, v12, msg[12], msg[5]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[9], msg[14]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[15], msg[8]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 2
    t = blake3_g(v0, v4, v8, v12, msg[3], msg[4]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[10], msg[12]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[13], msg[2]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g(v3, v7, v11, v15, msg[7], msg[14]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[6], msg[5]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g(v1, v6, v11, v12, msg[9], msg[0]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[11], msg[15]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[8], msg[1]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 3
    t = blake3_g(v0, v4, v8, v12, msg[10], msg[7]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[12], msg[9]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[14], msg[3]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g(v3, v7, v11, v15, msg[13], msg[15]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[4], msg[0]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g(v1, v6, v11, v12, msg[11], msg[2]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[5], msg[8]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[1], msg[6]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 4
    t = blake3_g(v0, v4, v8, v12, msg[12], msg[13]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[9], msg[11]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[15], msg[10]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g(v3, v7, v11, v15, msg[14], msg[8]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[7], msg[2]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g(v1, v6, v11, v12, msg[5], msg[3]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[0], msg[1]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[6], msg[4]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 5
    t = blake3_g(v0, v4, v8, v12, msg[9], msg[14]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[11], msg[5]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[8], msg[12]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g(v3, v7, v11, v15, msg[15], msg[1]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[13], msg[3]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g(v1, v6, v11, v12, msg[0], msg[10]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[2], msg[6]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[4], msg[7]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 6
    t = blake3_g(v0, v4, v8, v12, msg[11], msg[15]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[5], msg[0]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[1], msg[9]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g(v3, v7, v11, v15, msg[8], msg[6]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[14], msg[10]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g(v1, v6, v11, v12, msg[2], msg[12]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[3], msg[4]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[7], msg[13]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;

    return array<u32, 8>(
        v0 ^ v8,
        v1 ^ v9,
        v2 ^ v10,
        v3 ^ v11,
        v4 ^ v12,
        v5 ^ v13,
        v6 ^ v14,
        v7 ^ v15,
    );
}

// Specialized single-block BLAKE3 root compression for 32-byte leaves where
// msg[8..15] are statically zero. Halves live message registers (8 vs 16)
// and eliminates 56 redundant +0u additions across the 7 rounds.
fn blake3_compress_leaf(msg: array<u32, 8>) -> array<u32, 8> {
    var v0 = BLAKE3_IV[0];
    var v1 = BLAKE3_IV[1];
    var v2 = BLAKE3_IV[2];
    var v3 = BLAKE3_IV[3];
    var v4 = BLAKE3_IV[4];
    var v5 = BLAKE3_IV[5];
    var v6 = BLAKE3_IV[6];
    var v7 = BLAKE3_IV[7];
    var v8 = BLAKE3_IV[0];
    var v9 = BLAKE3_IV[1];
    var v10 = BLAKE3_IV[2];
    var v11 = BLAKE3_IV[3];
    var v12 = 0u;
    var v13 = 0u;
    var v14 = 32u;
    var v15 = BLAKE3_FLAGS_SINGLE_ROOT;

    var t: vec4<u32>;

    // Round 0
    t = blake3_g(v0, v4, v8, v12, msg[0], msg[1]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[2], msg[3]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[4], msg[5]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g(v3, v7, v11, v15, msg[6], msg[7]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g_00(v0, v5, v10, v15); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g_00(v1, v6, v11, v12); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g_00(v2, v7, v8, v13); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g_00(v3, v4, v9, v14); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 1
    t = blake3_g(v0, v4, v8, v12, msg[2], msg[6]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g_m0(v1, v5, v9, v13, msg[3]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g(v2, v6, v10, v14, msg[7], msg[0]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g_m0(v3, v7, v11, v15, msg[4]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g_m0(v0, v5, v10, v15, msg[1]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g_0m(v1, v6, v11, v12, msg[5]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g_00(v2, v7, v8, v13); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g_00(v3, v4, v9, v14); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 2
    t = blake3_g(v0, v4, v8, v12, msg[3], msg[4]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g_00(v1, v5, v9, v13); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g_0m(v2, v6, v10, v14, msg[2]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g_m0(v3, v7, v11, v15, msg[7]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[6], msg[5]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g_0m(v1, v6, v11, v12, msg[0]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g_00(v2, v7, v8, v13); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g_0m(v3, v4, v9, v14, msg[1]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 3
    t = blake3_g_0m(v0, v4, v8, v12, msg[7]); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g_00(v1, v5, v9, v13); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g_0m(v2, v6, v10, v14, msg[3]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g_00(v3, v7, v11, v15); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[4], msg[0]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g_0m(v1, v6, v11, v12, msg[2]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g_m0(v2, v7, v8, v13, msg[5]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[1], msg[6]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 4
    t = blake3_g_00(v0, v4, v8, v12); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g_00(v1, v5, v9, v13); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g_00(v2, v6, v10, v14); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g_00(v3, v7, v11, v15); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g(v0, v5, v10, v15, msg[7], msg[2]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g(v1, v6, v11, v12, msg[5], msg[3]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[0], msg[1]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[6], msg[4]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 5
    t = blake3_g_00(v0, v4, v8, v12); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g_0m(v1, v5, v9, v13, msg[5]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g_00(v2, v6, v10, v14); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g_0m(v3, v7, v11, v15, msg[1]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g_0m(v0, v5, v10, v15, msg[3]); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g_m0(v1, v6, v11, v12, msg[0]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[2], msg[6]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g(v3, v4, v9, v14, msg[4], msg[7]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;
    // Round 6
    t = blake3_g_00(v0, v4, v8, v12); v0 = t.x; v4 = t.y; v8 = t.z; v12 = t.w;
    t = blake3_g(v1, v5, v9, v13, msg[5], msg[0]); v1 = t.x; v5 = t.y; v9 = t.z; v13 = t.w;
    t = blake3_g_m0(v2, v6, v10, v14, msg[1]); v2 = t.x; v6 = t.y; v10 = t.z; v14 = t.w;
    t = blake3_g_0m(v3, v7, v11, v15, msg[6]); v3 = t.x; v7 = t.y; v11 = t.z; v15 = t.w;
    t = blake3_g_00(v0, v5, v10, v15); v0 = t.x; v5 = t.y; v10 = t.z; v15 = t.w;
    t = blake3_g_m0(v1, v6, v11, v12, msg[2]); v1 = t.x; v6 = t.y; v11 = t.z; v12 = t.w;
    t = blake3_g(v2, v7, v8, v13, msg[3], msg[4]); v2 = t.x; v7 = t.y; v8 = t.z; v13 = t.w;
    t = blake3_g_m0(v3, v4, v9, v14, msg[7]); v3 = t.x; v4 = t.y; v9 = t.z; v14 = t.w;

    return array<u32, 8>(
        v0 ^ v8,
        v1 ^ v9,
        v2 ^ v10,
        v3 ^ v11,
        v4 ^ v12,
        v5 ^ v13,
        v6 ^ v14,
        v7 ^ v15,
    );
}

// Fused row hash (SHA-256) -> Merkle leaf hash (BLAKE3), writing directly into
// layer 0 of `merkle_nodes[0 .. num_rows * 8]`.
@compute @workgroup_size(256)
fn hash_rows_to_leaves(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let row = linear_wg * 256u + local_id.x;
    if (row >= hash_params.num_rows) {
        return;
    }

    var state: array<u32, 8> = array<u32, 8>(
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    );

    let row_base = row * hash_params.row_words;
    let total_words = 1u + hash_params.row_words;
    let total_bytes = total_words * 4u;

    var block: array<u32, 16>;
    var block_idx: u32 = 0u;
    var j: u32 = 0u;

    // Word 0: (num_cols as u32).to_le_bytes() interpreted as big-endian SHA-256 word.
    block[0] = bswap32(hash_params.num_cols);
    if (hash_params.row_words >= 15u) {
        block[1] = bswap32(matrix_u32[row_base]);
        block[2] = bswap32(matrix_u32[row_base + 1u]);
        block[3] = bswap32(matrix_u32[row_base + 2u]);
        block[4] = bswap32(matrix_u32[row_base + 3u]);
        block[5] = bswap32(matrix_u32[row_base + 4u]);
        block[6] = bswap32(matrix_u32[row_base + 5u]);
        block[7] = bswap32(matrix_u32[row_base + 6u]);
        block[8] = bswap32(matrix_u32[row_base + 7u]);
        block[9] = bswap32(matrix_u32[row_base + 8u]);
        block[10] = bswap32(matrix_u32[row_base + 9u]);
        block[11] = bswap32(matrix_u32[row_base + 10u]);
        block[12] = bswap32(matrix_u32[row_base + 11u]);
        block[13] = bswap32(matrix_u32[row_base + 12u]);
        block[14] = bswap32(matrix_u32[row_base + 13u]);
        block[15] = bswap32(matrix_u32[row_base + 14u]);
        sha256_compress(&state, &block);
        j = 15u;
        block_idx = 0u;
    } else {
        block_idx = 1u;
    }

    // Unrolled 16-word full-block fast path.
    while (j + 16u <= hash_params.row_words) {
        let base = row_base + j;
        block[0] = bswap32(matrix_u32[base]);
        block[1] = bswap32(matrix_u32[base + 1u]);
        block[2] = bswap32(matrix_u32[base + 2u]);
        block[3] = bswap32(matrix_u32[base + 3u]);
        block[4] = bswap32(matrix_u32[base + 4u]);
        block[5] = bswap32(matrix_u32[base + 5u]);
        block[6] = bswap32(matrix_u32[base + 6u]);
        block[7] = bswap32(matrix_u32[base + 7u]);
        block[8] = bswap32(matrix_u32[base + 8u]);
        block[9] = bswap32(matrix_u32[base + 9u]);
        block[10] = bswap32(matrix_u32[base + 10u]);
        block[11] = bswap32(matrix_u32[base + 11u]);
        block[12] = bswap32(matrix_u32[base + 12u]);
        block[13] = bswap32(matrix_u32[base + 13u]);
        block[14] = bswap32(matrix_u32[base + 14u]);
        block[15] = bswap32(matrix_u32[base + 15u]);
        sha256_compress(&state, &block);
        j = j + 16u;
    }

    // Tail loop for remaining words (at most 15).
    while (j < hash_params.row_words) {
        block[block_idx] = bswap32(matrix_u32[row_base + j]);
        block_idx = block_idx + 1u;
        j = j + 1u;
    }

    // SHA-256 padding: 0x80 byte followed by zeros and 64-bit big-endian bit length.
    // Message length is always a multiple of 4 bytes, so 0x80 sits at MSB of next word.
    block[block_idx] = 0x80000000u;
    block_idx = block_idx + 1u;

    if (block_idx > 14u) {
        while (block_idx < 16u) {
            block[block_idx] = 0u;
            block_idx = block_idx + 1u;
        }
        sha256_compress(&state, &block);
        block_idx = 0u;
    }

    while (block_idx < 14u) {
        block[block_idx] = 0u;
        block_idx = block_idx + 1u;
    }

    block[14] = total_bytes >> 29u;
    block[15] = total_bytes << 3u;
    sha256_compress(&state, &block);

    // Convert SHA-256 big-endian words to raw digest byte order (little-endian u32 words)
    // and immediately apply BLAKE3 leaf hash (32-byte input).
    let leaf_msg = array<u32, 8>(
        bswap32(state[0]),
        bswap32(state[1]),
        bswap32(state[2]),
        bswap32(state[3]),
        bswap32(state[4]),
        bswap32(state[5]),
        bswap32(state[6]),
        bswap32(state[7]),
    );

    let leaf = blake3_compress_leaf(leaf_msg);
    let dst_base = row * 8u;
    merkle_nodes[dst_base] = leaf[0];
    merkle_nodes[dst_base + 1u] = leaf[1];
    merkle_nodes[dst_base + 2u] = leaf[2];
    merkle_nodes[dst_base + 3u] = leaf[3];
    merkle_nodes[dst_base + 4u] = leaf[4];
    merkle_nodes[dst_base + 5u] = leaf[5];
    merkle_nodes[dst_base + 6u] = leaf[6];
    merkle_nodes[dst_base + 7u] = leaf[7];
}

// Reduce one Merkle level: dst[i] = BLAKE3(src[2*i] || src[2*i + 1]).
@compute @workgroup_size(256)
fn merkle_reduce_level(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let i = linear_wg * 256u + local_id.x;
    if (i >= level_params.num_dst_nodes) {
        return;
    }

    let left_base = (level_params.src_node_offset + (i << 1u)) * 8u;
    let right_base = left_base + 8u;

    let msg = array<u32, 16>(
        merkle_nodes[left_base],
        merkle_nodes[left_base + 1u],
        merkle_nodes[left_base + 2u],
        merkle_nodes[left_base + 3u],
        merkle_nodes[left_base + 4u],
        merkle_nodes[left_base + 5u],
        merkle_nodes[left_base + 6u],
        merkle_nodes[left_base + 7u],
        merkle_nodes[right_base],
        merkle_nodes[right_base + 1u],
        merkle_nodes[right_base + 2u],
        merkle_nodes[right_base + 3u],
        merkle_nodes[right_base + 4u],
        merkle_nodes[right_base + 5u],
        merkle_nodes[right_base + 6u],
        merkle_nodes[right_base + 7u],
    );

    let parent = blake3_compress_single_root(msg, 64u);
    let dst_base = (level_params.dst_node_offset + i) * 8u;
    merkle_nodes[dst_base] = parent[0];
    merkle_nodes[dst_base + 1u] = parent[1];
    merkle_nodes[dst_base + 2u] = parent[2];
    merkle_nodes[dst_base + 3u] = parent[3];
    merkle_nodes[dst_base + 4u] = parent[4];
    merkle_nodes[dst_base + 5u] = parent[5];
    merkle_nodes[dst_base + 6u] = parent[6];
    merkle_nodes[dst_base + 7u] = parent[7];
}
