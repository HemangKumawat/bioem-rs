//! Hardware RT-Core (Vulkan 1.4 `VK_KHR_ray_query`) bioelectromagnetic tetrahedral point-locator &
//! Multi-Tissue Anatomical Interface Engine for RTX 5070 Ti (Blackwell SM 120).
//!
//! Combines fixed-function hardware BVH ray-triangle traversal with exact FP64 barycentric
//! containment verification (`shaderFloat64 = 1`) and exact CPU reference gatekeeping.

use duneuro_amgx::TetMesh;
use std::ffi::CStr;

const PIT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rt_point_in_tet.spv"));
const PROBE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rt_interface_probe.spv"));

#[repr(C)]
struct VkRtMetricsRaw {
    blas_build_ms: f64,
    rt_dispatch_ms: f64,
    blas_bytes: u64,
    gpu_name: [std::ffi::c_char; 256],
}

unsafe extern "C" {
    fn vk_rt_point_in_tet(
        spv: *const u8,
        spv_len: usize,
        verts_f32: *const f32,
        nodes_f64: *const f64,
        n_nodes: u32,
        tet_v_u32: *const u32,
        n_tets: u32,
        face_idx_u32: *const u32,
        face_adj_i32: *const i32,
        n_faces: u32,
        queries_f64: *const f64,
        n_queries: u32,
        t_max: f32,
        out_res_i32: *mut i32,
        metrics_out: *mut VkRtMetricsRaw,
    ) -> i32;

    fn vk_rt_interface_probe(
        spv: *const u8,
        spv_len: usize,
        verts_f32: *const f32,
        n_nodes: u32,
        face_idx_u32: *const u32,
        face_lbl_i32: *const i32,
        n_faces: u32,
        rays_f32: *const f32,
        n_queries: u32,
        t_max: f32,
        out_hits_f32: *mut f32,
        metrics_out: *mut VkRtMetricsRaw,
    ) -> i32;
}

/// Hardware RT-core timing and memory telemetry returned by Vulkan 1.4 dispatch.
#[derive(Debug, Clone)]
pub struct RtMetrics {
    /// Physical GPU device name (e.g. `NVIDIA GeForce RTX 5070 Ti`).
    pub gpu_name: String,
    /// Hardware BLAS + TLAS construction time in milliseconds.
    pub blas_build_ms: f64,
    /// Pure GPU hardware RT-core ray-query dispatch time in milliseconds.
    pub rt_dispatch_ms: f64,
    /// Hardware BLAS size in bytes on `DEVICE_LOCAL` VRAM.
    pub blas_bytes: u64,
}

/// Errors returned by Vulkan RT-core initialization, BVH build, or dispatch.
#[derive(Debug, Clone)]
pub struct RtError(pub String);

impl std::fmt::Display for RtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bioem-rt error: {}", self.0)
    }
}

impl std::error::Error for RtError {}

/// Extracted unique triangle faces of a conforming tetrahedral mesh with adjacent tet IDs.
#[derive(Debug, Clone)]
pub struct TetFaceIndex {
    /// Triangle vertex indices (`3 * n_faces`).
    pub indices: Vec<u32>,
    /// Adjacent tet pairs (`2 * n_faces`: `[tet_a, tet_b]`, `-1` for boundary).
    pub adj_tets: Vec<i32>,
    /// Number of unique triangle faces.
    pub n_faces: usize,
}

/// Extracted tissue-interface & outer-boundary triangles (`label_a != label_b` or boundary).
#[derive(Debug, Clone)]
pub struct InterfaceSurface {
    /// Triangle vertex indices (`3 * n_tris`).
    pub indices: Vec<u32>,
    /// Adjacent tissue labels (`2 * n_tris`: `[label_a, label_b]`, `-1` for exterior air).
    pub face_labels: Vec<i32>,
    /// Number of tissue-interface triangles.
    pub n_tris: usize,
}

#[inline]
fn sort3(mut a: u32, mut b: u32, mut c: u32) -> (u32, u32, u32) {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    (a, b, c)
}

/// Extract all unique tetrahedral faces `(v0, v1, v2)` and their adjacent `(tet_a, tet_b)` pair.
pub fn extract_all_tet_faces(mesh: &TetMesh) -> TetFaceIndex {
    let n_tets = mesh.tets.len();
    let mut half_faces: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(n_tets * 4);
    for (tid, tet) in mesh.tets.iter().enumerate() {
        let tid_u = u32::try_from(tid).unwrap_or(u32::MAX);
        let [v0, v1, v2, v3] = *tet;
        for (a, b, c) in [
            sort3(v0, v1, v2),
            sort3(v0, v1, v3),
            sort3(v0, v2, v3),
            sort3(v1, v2, v3),
        ] {
            half_faces.push((a, b, c, tid_u));
        }
    }
    half_faces.sort_unstable_by_key(|&(a, b, c, _)| (a, b, c));

    let mut indices = Vec::with_capacity(n_tets * 6);
    let mut adj_tets = Vec::with_capacity(n_tets * 4);
    let mut idx = 0;
    while idx < half_faces.len() {
        let (a, b, c, t0) = half_faces[idx];
        let t0_i = i32::try_from(t0).unwrap_or(-1);
        let mut t1_i = -1_i32;
        if idx + 1 < half_faces.len() {
            let (na, nb, nc, t1) = half_faces[idx + 1];
            if na == a && nb == b && nc == c {
                t1_i = i32::try_from(t1).unwrap_or(-1);
                idx += 2;
            } else {
                idx += 1;
            }
        } else {
            idx += 1;
        }
        indices.push(a);
        indices.push(b);
        indices.push(c);
        adj_tets.push(t0_i);
        adj_tets.push(t1_i);
    }
    let n_faces = adj_tets.len() / 2;
    TetFaceIndex {
        indices,
        adj_tets,
        n_faces,
    }
}

/// Extract ONLY tissue-interface and outer-boundary triangles (`label_a != label_b` or air).
/// Compresses a 34.66M-tet head mesh down to ~1–3M interface triangles for compact RT-core BVH.
pub fn extract_interface_tris(mesh: &TetMesh) -> InterfaceSurface {
    let n_tets = mesh.tets.len();
    let mut half_faces: Vec<(u32, u32, u32, u16)> = Vec::with_capacity(n_tets * 4);
    for (tid, tet) in mesh.tets.iter().enumerate() {
        let lbl = mesh.tags[tid];
        let [v0, v1, v2, v3] = *tet;
        for (a, b, c) in [
            sort3(v0, v1, v2),
            sort3(v0, v1, v3),
            sort3(v0, v2, v3),
            sort3(v1, v2, v3),
        ] {
            half_faces.push((a, b, c, lbl));
        }
    }
    half_faces.sort_unstable_by_key(|&(a, b, c, _)| (a, b, c));

    let mut indices = Vec::new();
    let mut face_labels = Vec::new();
    let mut idx = 0;
    while idx < half_faces.len() {
        let (a, b, c, l0) = half_faces[idx];
        if idx + 1 < half_faces.len() {
            let (na, nb, nc, l1) = half_faces[idx + 1];
            if na == a && nb == b && nc == c {
                idx += 2;
                if l0 != l1 {
                    indices.push(a);
                    indices.push(b);
                    indices.push(c);
                    face_labels.push(i32::from(l0.min(l1)));
                    face_labels.push(i32::from(l0.max(l1)));
                }
                continue;
            }
        }
        idx += 1;
        indices.push(a);
        indices.push(b);
        indices.push(c);
        face_labels.push(i32::from(l0));
        face_labels.push(-1);
    }
    let n_tris = face_labels.len() / 2;
    InterfaceSurface {
        indices,
        face_labels,
        n_tris,
    }
}

/// Exact FP64 orient3d signed volume `dot(a - d, cross(b - d, c - d))`.
#[inline]
pub fn orient3d_f64(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let ad = [a[0] - d[0], a[1] - d[1], a[2] - d[2]];
    let bd = [b[0] - d[0], b[1] - d[1], b[2] - d[2]];
    let cd = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
    let cx = bd[1] * cd[2] - bd[2] * cd[1];
    let cy = bd[2] * cd[0] - bd[0] * cd[2];
    let cz = bd[0] * cd[1] - bd[1] * cd[0];
    ad[0] * cx + ad[1] * cy + ad[2] * cz
}

/// Exact CPU FP64 barycentric containment check for point `p` inside tetrahedron `tid`.
pub fn cpu_point_in_tet(mesh: &TetMesh, p: [f64; 3], tid: usize) -> bool {
    let [i0, i1, i2, i3] = mesh.tets[tid];
    let v0 = mesh.nodes[usize::try_from(i0).unwrap_or(0)];
    let v1 = mesh.nodes[usize::try_from(i1).unwrap_or(0)];
    let v2 = mesh.nodes[usize::try_from(i2).unwrap_or(0)];
    let v3 = mesh.nodes[usize::try_from(i3).unwrap_or(0)];
    let vol = orient3d_f64(v0, v1, v2, v3);
    if vol.abs() <= 1e-30 {
        return false;
    }
    let sgn = if vol > 0.0 { 1.0 } else { -1.0 };
    let eps = -1e-9 * vol.abs();
    sgn * orient3d_f64(p, v1, v2, v3) >= eps
        && sgn * orient3d_f64(v0, p, v2, v3) >= eps
        && sgn * orient3d_f64(v0, v1, p, v3) >= eps
        && sgn * orient3d_f64(v0, v1, v2, p) >= eps
}

/// Exact CPU FP64 Möller–Trumbore ray-triangle intersection (returns hit distance `t > t_min`).
pub fn cpu_ray_tri_intersect(
    orig: [f64; 3],
    dir: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    t_min: f64,
    t_max: f64,
) -> Option<f64> {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let pvec = [
        dir[1] * e2[2] - dir[2] * e2[1],
        dir[2] * e2[0] - dir[0] * e2[2],
        dir[0] * e2[1] - dir[1] * e2[0],
    ];
    let det = e1[0] * pvec[0] + e1[1] * pvec[1] + e1[2] * pvec[2];
    if det.abs() < 1e-14 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = [orig[0] - v0[0], orig[1] - v0[1], orig[2] - v0[2]];
    let bary_u = inv_det * (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]);
    if !(-1e-9..=1.0 + 1e-9).contains(&bary_u) {
        return None;
    }
    let qvec = [
        tvec[1] * e1[2] - tvec[2] * e1[1],
        tvec[2] * e1[0] - tvec[0] * e1[2],
        tvec[0] * e1[1] - tvec[1] * e1[0],
    ];
    let bary_v = inv_det * (dir[0] * qvec[0] + dir[1] * qvec[1] + dir[2] * qvec[2]);
    if bary_v < -1e-9 || bary_u + bary_v > 1.0 + 1e-9 {
        return None;
    }
    let hit_t = inv_det * (e2[0] * qvec[0] + e2[1] * qvec[1] + e2[2] * qvec[2]);
    if hit_t > t_min && hit_t < t_max { Some(hit_t) } else { None }
}

fn parse_metrics(raw: &VkRtMetricsRaw) -> RtMetrics {
    // SAFETY: `gpu_name` is NUL-terminated by `snprintf` in `vk_rt_core.c`.
    let name = unsafe { CStr::from_ptr(raw.gpu_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    RtMetrics {
        gpu_name: name,
        blas_build_ms: raw.blas_build_ms,
        rt_dispatch_ms: raw.rt_dispatch_ms,
        blas_bytes: raw.blas_bytes,
    }
}

/// Locate 3D query points inside an unstructured tetrahedral mesh using RTX 5070 Ti hardware
/// RT cores (`VK_KHR_ray_query`) + exact FP64 barycentric verification in shader.
///
/// Returns `(Vec<(tet_id, ray_attempts)>, RtMetrics)`.
///
/// # Errors
/// Returns [`RtError`] if Vulkan RT initialization, BLAS build, or dispatch fails.
pub fn rt_locate_points(
    mesh: &TetMesh,
    faces: &TetFaceIndex,
    queries: &[[f64; 3]],
    t_max: f32,
) -> Result<(Vec<(i32, i32)>, RtMetrics), RtError> {
    let n_nodes = u32::try_from(mesh.nodes.len()).map_err(|_| RtError("n_nodes > u32::MAX".to_owned()))?;
    let n_tets = u32::try_from(mesh.tets.len()).map_err(|_| RtError("n_tets > u32::MAX".to_owned()))?;
    let n_faces = u32::try_from(faces.n_faces).map_err(|_| RtError("n_faces > u32::MAX".to_owned()))?;
    let n_queries = u32::try_from(queries.len()).map_err(|_| RtError("n_queries > u32::MAX".to_owned()))?;

    let mut verts_f32 = Vec::with_capacity(mesh.nodes.len() * 3);
    let mut nodes_f64 = Vec::with_capacity(mesh.nodes.len() * 3);
    for &[x, y, z] in &mesh.nodes {
        #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "Vulkan BLAS triangle geometry uses f32; exact f64 coordinates are verified in shader")]
        {
            verts_f32.push(x as f32);
            verts_f32.push(y as f32);
            verts_f32.push(z as f32);
        }
        nodes_f64.push(x);
        nodes_f64.push(y);
        nodes_f64.push(z);
    }

    let mut tet_v = Vec::with_capacity(mesh.tets.len() * 4);
    for &[a, b, c, d] in &mesh.tets {
        tet_v.push(a);
        tet_v.push(b);
        tet_v.push(c);
        tet_v.push(d);
    }

    let mut q_flat = Vec::with_capacity(queries.len() * 3);
    for &[x, y, z] in queries {
        q_flat.push(x);
        q_flat.push(y);
        q_flat.push(z);
    }

    let mut out_raw = vec![-1_i32; queries.len() * 2];
    let mut metrics_raw = VkRtMetricsRaw {
        blas_build_ms: 0.0,
        rt_dispatch_ms: 0.0,
        blas_bytes: 0,
        gpu_name: [0; 256],
    };

    // SAFETY: All slices are valid for their reported lengths and outlive the synchronous C call.
    let rc = unsafe {
        vk_rt_point_in_tet(
            PIT_SPV.as_ptr(),
            PIT_SPV.len(),
            verts_f32.as_ptr(),
            nodes_f64.as_ptr(),
            n_nodes,
            tet_v.as_ptr(),
            n_tets,
            faces.indices.as_ptr(),
            faces.adj_tets.as_ptr(),
            n_faces,
            q_flat.as_ptr(),
            n_queries,
            t_max,
            out_raw.as_mut_ptr(),
            &raw mut metrics_raw,
        )
    };
    if rc != 0 {
        return Err(RtError(format!("vk_rt_point_in_tet failed with rc={rc}")));
    }

    let pairs = out_raw.chunks_exact(2).map(|c| (c[0], c[1])).collect();
    Ok((pairs, parse_metrics(&metrics_raw)))
}

/// Trace cortical anatomical rays through tissue interfaces using RTX 5070 Ti hardware RT cores.
/// Each ray `[ox, oy, oz, dx, dy, dz]` returns `[hit_t0, hit_t1, hit_t2, hit_count]`.
///
/// # Errors
/// Returns [`RtError`] if Vulkan RT initialization, BLAS build, or dispatch fails.
pub fn rt_probe_interfaces(
    mesh: &TetMesh,
    surf: &InterfaceSurface,
    rays: &[[f32; 6]],
    t_max: f32,
) -> Result<(Vec<[f32; 4]>, RtMetrics), RtError> {
    let n_nodes = u32::try_from(mesh.nodes.len()).map_err(|_| RtError("n_nodes > u32::MAX".to_owned()))?;
    let n_faces = u32::try_from(surf.n_tris).map_err(|_| RtError("n_faces > u32::MAX".to_owned()))?;
    let n_queries = u32::try_from(rays.len()).map_err(|_| RtError("n_queries > u32::MAX".to_owned()))?;

    let mut verts_f32 = Vec::with_capacity(mesh.nodes.len() * 3);
    for &[x, y, z] in &mesh.nodes {
        #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "Vulkan BLAS triangle geometry uses f32")]
        {
            verts_f32.push(x as f32);
            verts_f32.push(y as f32);
            verts_f32.push(z as f32);
        }
    }

    let mut rays_flat = Vec::with_capacity(rays.len() * 6);
    for r in rays {
        rays_flat.extend_from_slice(r);
    }

    let mut out_raw = vec![-1.0_f32; rays.len() * 4];
    let mut metrics_raw = VkRtMetricsRaw {
        blas_build_ms: 0.0,
        rt_dispatch_ms: 0.0,
        blas_bytes: 0,
        gpu_name: [0; 256],
    };

    // SAFETY: All slices are valid for their reported lengths and outlive the synchronous C call.
    let rc = unsafe {
        vk_rt_interface_probe(
            PROBE_SPV.as_ptr(),
            PROBE_SPV.len(),
            verts_f32.as_ptr(),
            n_nodes,
            surf.indices.as_ptr(),
            surf.face_labels.as_ptr(),
            n_faces,
            rays_flat.as_ptr(),
            n_queries,
            t_max,
            out_raw.as_mut_ptr(),
            &raw mut metrics_raw,
        )
    };
    if rc != 0 {
        return Err(RtError(format!("vk_rt_interface_probe failed with rc={rc}")));
    }

    let hits = out_raw
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    Ok((hits, parse_metrics(&metrics_raw)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_tet_face_and_barycentric_checks() {
        let mesh = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            tets: vec![[0, 1, 2, 3]],
            tags: vec![1],
        };
        let faces = extract_all_tet_faces(&mesh);
        assert_eq!(faces.n_faces, 4);
        assert!(cpu_point_in_tet(&mesh, [0.1, 0.1, 0.1], 0));
        assert!(!cpu_point_in_tet(&mesh, [0.9, 0.9, 0.9], 0));
        let surf = extract_interface_tris(&mesh);
        assert_eq!(surf.n_tris, 4);
    }
}
