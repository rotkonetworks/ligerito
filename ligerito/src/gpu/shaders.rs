//! WGSL shader source code for WebGPU acceleration.

/// Binary field operations (GF(2^128)).
pub const BINARY_FIELD_SHADER: &str = include_str!("shaders/binary_field.wgsl");

/// Legacy FFT butterfly operations.
pub const FFT_SHADER: &str = include_str!("shaders/fft.wgsl");

/// Non-systematic Reed-Solomon encoder for GF(2^32) (`BinaryElem32`).
pub const RS_ENCODE_GF32_SHADER: &str = include_str!("shaders/rs_encode_gf32.wgsl");

/// Non-systematic Reed-Solomon encoder body for GF(2^128) (`BinaryElem128`).
pub const RS_ENCODE_GF128_BODY: &str = include_str!("shaders/rs_encode_gf128.wgsl");

/// Fused SHA-256 row hashing and BLAKE3 Merkle tree construction shader.
pub const MERKLE_COMMIT_SHADER: &str = include_str!("shaders/merkle_commit.wgsl");

/// Merkle sibling gather shader for query openings.
pub const GATHER_NODES_SHADER: &str = include_str!("shaders/gather_nodes.wgsl");

use std::sync::OnceLock;

/// Cached concatenated shader source (field ops + legacy FFT).
pub fn fft_shader_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{}\n\n{}", BINARY_FIELD_SHADER, FFT_SHADER))
        .as_str()
}

/// Combined shader (field ops + legacy FFT).
pub fn get_fft_shader_source() -> String {
    fft_shader_source().to_owned()
}

/// Partial evaluation + lift kernel body for GF(2^32) -> GF(2^128).
pub const PROVER_LIFT_GF32_BODY: &str = include_str!("shaders/prover_lift_gf32.wgsl");

/// Partial evaluation kernel body for GF(2^128) -> GF(2^128).
pub const PROVER_LIFT_GF128_BODY: &str = include_str!("shaders/prover_lift_gf128.wgsl");

/// Basis induction and gluing kernel body for GF(2^128).
pub const PROVER_INDUCE_BASIS_BODY: &str = include_str!("shaders/prover_induce_basis.wgsl");

/// Product sumcheck round reduction and LSB folding kernel body for GF(2^128).
pub const PROVER_SUMCHECK_BODY: &str = include_str!("shaders/prover_sumcheck.wgsl");

/// Cached concatenated shader source (GF(2^128) field ops + GF32->GF128 partial_eval_lift).
pub fn prover_lift_gf32_shader_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{}\n\n{}", BINARY_FIELD_SHADER, PROVER_LIFT_GF32_BODY))
        .as_str()
}

/// Combined shader (GF(2^128) field ops + GF32->GF128 partial_eval_lift).
pub fn get_prover_lift_gf32_shader_source() -> String {
    prover_lift_gf32_shader_source().to_owned()
}

/// Cached concatenated shader source (GF(2^128) field ops + GF128->GF128 partial_eval_lift).
pub fn prover_lift_gf128_shader_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{}\n\n{}", BINARY_FIELD_SHADER, PROVER_LIFT_GF128_BODY))
        .as_str()
}

/// Combined shader (GF(2^128) field ops + GF128->GF128 partial_eval_lift).
pub fn get_prover_lift_gf128_shader_source() -> String {
    prover_lift_gf128_shader_source().to_owned()
}

/// Cached concatenated shader source (GF(2^128) field ops + basis induction and gluing).
pub fn prover_induce_basis_shader_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{}\n\n{}", BINARY_FIELD_SHADER, PROVER_INDUCE_BASIS_BODY))
        .as_str()
}

/// Combined shader (GF(2^128) field ops + basis induction and gluing).
pub fn get_prover_induce_basis_shader_source() -> String {
    prover_induce_basis_shader_source().to_owned()
}

/// Cached concatenated shader source (GF(2^128) field ops + sumcheck reduce & fold).
pub fn prover_sumcheck_shader_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{}\n\n{}", BINARY_FIELD_SHADER, PROVER_SUMCHECK_BODY))
        .as_str()
}

/// Combined shader (GF(2^128) field ops + sumcheck reduce & fold).
pub fn get_prover_sumcheck_shader_source() -> String {
    prover_sumcheck_shader_source().to_owned()
}

/// Cached concatenated shader source (GF(2^128) field ops + non-systematic RS encoder).
pub fn rs_encode_gf128_shader_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{}\n\n{}", BINARY_FIELD_SHADER, RS_ENCODE_GF128_BODY))
        .as_str()
}

/// Combined shader (GF(2^128) field ops + non-systematic RS encoder).
pub fn get_rs_encode_gf128_shader_source() -> String {
    rs_encode_gf128_shader_source().to_owned()
}

/// Legacy FFT butterfly shader (retained for backward compatibility).
pub const FFT_BUTTERFLY_SHADER_OLD: &str = r#"
struct Params {
    size: u32,
    stride: u32,
    log_stride: u32,
}

@group(0) @binding(0) var<storage, read_write> data: array<vec4<u32>>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(256)
fn fft_butterfly(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    let half_size = params.size / 2u;

    if (idx >= half_size) {
        return;
    }

    let i = idx * 2u * params.stride;
    let j = i + params.stride;

    let lo = data[i];
    let hi = data[j];

    data[i] = lo ^ hi;
    data[j] = lo;
}
"#;

/// Parallel sumcheck contribution computation (legacy placeholder).
pub const SUMCHECK_CONTRIB_SHADER: &str = r#"
struct Params {
    n: u32,
    num_queries: u32,
}

@group(0) @binding(0) var<storage, read> opened_rows: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> v_challenges: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> alpha_pows: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> sks_vks: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> local_basis: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> params: Params;

fn gf_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    return a ^ b;
}

@compute @workgroup_size(148)
fn compute_contributions(@builtin(global_invocation_id) id: vec3<u32>) {
    let query_idx = id.x;

    if (query_idx >= params.num_queries) {
        return;
    }

    var dot = vec4<u32>(0u);
    let contribution = gf_mul(dot, alpha_pows[query_idx]);

    let basis_offset = query_idx * params.n;
    for (var i = 0u; i < params.n; i++) {
        local_basis[basis_offset + i] = gf_mul(sks_vks[i], contribution);
    }
}
"#;

/// Parallel reduction for sumcheck (legacy placeholder).
pub const SUMCHECK_REDUCE_SHADER: &str = r#"
struct Params {
    n: u32,
    num_queries: u32,
}

@group(0) @binding(0) var<storage, read> local_basis: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> basis_poly: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn reduce_basis(@builtin(global_invocation_id) id: vec3<u32>) {
    let elem_idx = id.x;

    if (elem_idx >= params.n) {
        return;
    }

    var sum = vec4<u32>(0u);
    for (var q = 0u; q < params.num_queries; q++) {
        sum = sum ^ local_basis[q * params.n + elem_idx];
    }

    basis_poly[elem_idx] = sum;
}
"#;
