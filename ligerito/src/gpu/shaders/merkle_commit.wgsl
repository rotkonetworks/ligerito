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

var<private> SHA256_K: array<u32, 64> = array<u32, 64>(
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
    return ((x & 0x000000ffu) << 24u)
        | ((x & 0x0000ff00u) << 8u)
        | ((x & 0x00ff0000u) >> 8u)
        | ((x & 0xff000000u) >> 24u);
}

fn sha256_compress(state: ptr<function, array<u32, 8>>, block: ptr<function, array<u32, 16>>) {
    var w: array<u32, 64>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        w[i] = (*block)[i];
    }
    for (var i: u32 = 16u; i < 64u; i = i + 1u) {
        let s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        let s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    var a = (*state)[0];
    var b = (*state)[1];
    var c = (*state)[2];
    var d = (*state)[3];
    var e = (*state)[4];
    var f = (*state)[5];
    var g = (*state)[6];
    var h = (*state)[7];

    for (var i: u32 = 0u; i < 64u; i = i + 1u) {
        let s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        let ch = (e & f) ^ ((~e) & g);
        let temp1 = h + s1 + ch + SHA256_K[i] + w[i];
        let s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    (*state)[0] = (*state)[0] + a;
    (*state)[1] = (*state)[1] + b;
    (*state)[2] = (*state)[2] + c;
    (*state)[3] = (*state)[3] + d;
    (*state)[4] = (*state)[4] + e;
    (*state)[5] = (*state)[5] + f;
    (*state)[6] = (*state)[6] + g;
    (*state)[7] = (*state)[7] + h;
}

fn blake3_g(
    v: ptr<function, array<u32, 16>>,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    mx: u32,
    my: u32,
) {
    (*v)[a] = (*v)[a] + (*v)[b] + mx;
    (*v)[d] = rotr32((*v)[d] ^ (*v)[a], 16u);
    (*v)[c] = (*v)[c] + (*v)[d];
    (*v)[b] = rotr32((*v)[b] ^ (*v)[c], 12u);
    (*v)[a] = (*v)[a] + (*v)[b] + my;
    (*v)[d] = rotr32((*v)[d] ^ (*v)[a], 8u);
    (*v)[c] = (*v)[c] + (*v)[d];
    (*v)[b] = rotr32((*v)[b] ^ (*v)[c], 7u);
}

fn blake3_round(v: ptr<function, array<u32, 16>>, m: array<u32, 16>) {
    blake3_g(v, 0u, 4u, 8u, 12u, m[0], m[1]);
    blake3_g(v, 1u, 5u, 9u, 13u, m[2], m[3]);
    blake3_g(v, 2u, 6u, 10u, 14u, m[4], m[5]);
    blake3_g(v, 3u, 7u, 11u, 15u, m[6], m[7]);
    blake3_g(v, 0u, 5u, 10u, 15u, m[8], m[9]);
    blake3_g(v, 1u, 6u, 11u, 12u, m[10], m[11]);
    blake3_g(v, 2u, 7u, 8u, 13u, m[12], m[13]);
    blake3_g(v, 3u, 4u, 9u, 14u, m[14], m[15]);
}

fn blake3_permute(m: array<u32, 16>) -> array<u32, 16> {
    return array<u32, 16>(
        m[2], m[6], m[3], m[10],
        m[7], m[0], m[4], m[13],
        m[1], m[11], m[12], m[5],
        m[9], m[14], m[15], m[8],
    );
}

fn blake3_compress_single_root(msg: array<u32, 16>, block_len: u32) -> array<u32, 8> {
    var v: array<u32, 16> = array<u32, 16>(
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        BLAKE3_IV[4], BLAKE3_IV[5], BLAKE3_IV[6], BLAKE3_IV[7],
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        0u,           0u,           block_len,    BLAKE3_FLAGS_SINGLE_ROOT,
    );

    var m = msg;
    blake3_round(&v, m);
    m = blake3_permute(m);
    blake3_round(&v, m);
    m = blake3_permute(m);
    blake3_round(&v, m);
    m = blake3_permute(m);
    blake3_round(&v, m);
    m = blake3_permute(m);
    blake3_round(&v, m);
    m = blake3_permute(m);
    blake3_round(&v, m);
    m = blake3_permute(m);
    blake3_round(&v, m);

    return array<u32, 8>(
        v[0] ^ v[8],
        v[1] ^ v[9],
        v[2] ^ v[10],
        v[3] ^ v[11],
        v[4] ^ v[12],
        v[5] ^ v[13],
        v[6] ^ v[14],
        v[7] ^ v[15],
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

    // Word 0: (num_cols as u32).to_le_bytes() interpreted as big-endian SHA-256 word.
    block[0] = bswap32(hash_params.num_cols);
    block_idx = 1u;

    for (var j: u32 = 0u; j < hash_params.row_words; j = j + 1u) {
        block[block_idx] = bswap32(matrix_u32[row_base + j]);
        block_idx = block_idx + 1u;
        if (block_idx == 16u) {
            sha256_compress(&state, &block);
            block_idx = 0u;
        }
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
    var leaf_msg: array<u32, 16>;
    leaf_msg[0] = bswap32(state[0]);
    leaf_msg[1] = bswap32(state[1]);
    leaf_msg[2] = bswap32(state[2]);
    leaf_msg[3] = bswap32(state[3]);
    leaf_msg[4] = bswap32(state[4]);
    leaf_msg[5] = bswap32(state[5]);
    leaf_msg[6] = bswap32(state[6]);
    leaf_msg[7] = bswap32(state[7]);
    leaf_msg[8] = 0u;
    leaf_msg[9] = 0u;
    leaf_msg[10] = 0u;
    leaf_msg[11] = 0u;
    leaf_msg[12] = 0u;
    leaf_msg[13] = 0u;
    leaf_msg[14] = 0u;
    leaf_msg[15] = 0u;

    var leaf = blake3_compress_single_root(leaf_msg, 32u);
    let dst_base = row * 8u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        merkle_nodes[dst_base + i] = leaf[i];
    }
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

    var msg: array<u32, 16>;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        msg[k] = merkle_nodes[left_base + k];
        msg[8u + k] = merkle_nodes[right_base + k];
    }

    var parent = blake3_compress_single_root(msg, 64u);
    let dst_base = (level_params.dst_node_offset + i) * 8u;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        merkle_nodes[dst_base + k] = parent[k];
    }
}
