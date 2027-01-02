// Gather selected 32-byte Merkle sibling nodes from the resident flat Merkle buffer
// into a compact contiguous staging buffer for opening readback.

struct GatherParams {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> merkle_nodes: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> node_indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_nodes: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> params: GatherParams;

@compute @workgroup_size(256)
fn gather_merkle_nodes(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let i = linear_wg * 256u + local_id.x;
    if (i >= params.count) {
        return;
    }

    // Each 32-byte Merkle node is 2 x vec4<u32> (16-byte aligned).
    let src_base = node_indices[i] << 1u;
    let dst_base = i << 1u;
    out_nodes[dst_base] = merkle_nodes[src_base];
    out_nodes[dst_base + 1u] = merkle_nodes[src_base + 1u];
}
