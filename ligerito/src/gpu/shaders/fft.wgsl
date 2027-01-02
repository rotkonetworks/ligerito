// Additive FFT for Binary Extension Fields
// Optimized for GF(2^128) operations

// Import binary field operations
// (In Rust, we'll concatenate this with binary_field.wgsl)

struct FFTParams {
    size: u32,           // Total size of data array
    stride: u32,         // Butterfly stride for this pass
    log_stride: u32,     // log2(stride) - for bit reversal if needed
}

@group(0) @binding(0) var<storage, read_write> data: array<vec4<u32>>;
@group(0) @binding(1) var<uniform> params: FFTParams;

//
// Additive FFT Butterfly
//
// In binary extension fields, the FFT butterfly is trivial:
// out[i] = in[i] + in[i + stride]     (addition is XOR!)
// out[i + stride] = in[i]
//
// No twiddle factors needed! This is the power of additive FFT.
//

fn additive_butterfly(idx: u32) {
    let half_size = params.size >> 1u;

    // Early exit for out-of-bounds threads
    if (idx >= half_size) {
        return;
    }

    // Calculate butterfly indices without integer div/mod on power-of-two strides
    let stride = params.stride;
    var i: u32;
    if ((stride & (stride - 1u)) == 0u) {
        let mask = stride - 1u;
        i = ((idx & ~mask) << 1u) | (idx & mask);
    } else {
        let block = idx / stride;
        let offset = idx - block * stride;
        i = (block << 1u) * stride + offset;
    }
    let j = i + stride;

    // Vectorized 128-bit (vec4<u32>) load, XOR butterfly, and store
    let lo = data[i];
    let hi = data[j];

    data[i] = lo ^ hi;  // Addition in GF(2^n)
    data[j] = lo;       // Keep original
}

@compute @workgroup_size(256)
fn fft_butterfly(@builtin(global_invocation_id) id: vec3<u32>) {
    additive_butterfly(id.x);
}

//
// In-place bit-reversal permutation (if needed for FFT)
//

fn bit_reverse(x: u32, bits: u32) -> u32 {
    if (bits == 0u) {
        return 0u;
    }
    return reverseBits(x) >> (32u - bits);
}

@compute @workgroup_size(256)
fn bit_reversal_permutation(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;

    if (idx >= params.size) {
        return;
    }

    let rev_idx = bit_reverse(idx, params.log_stride);

    // Only swap if idx < rev_idx to avoid double-swapping
    if (idx < rev_idx) {
        let temp = data[idx];
        data[idx] = data[rev_idx];
        data[rev_idx] = temp;
    }
}

//
// Inverse FFT (same as forward FFT in binary fields!)
//
// In GF(2^n), IFFT = FFT because addition is self-inverse
//

@compute @workgroup_size(256)
fn ifft_butterfly(@builtin(global_invocation_id) id: vec3<u32>) {
    additive_butterfly(id.x);
}
