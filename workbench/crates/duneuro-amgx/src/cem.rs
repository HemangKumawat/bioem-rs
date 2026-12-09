//! Zero-dependency pure-Rust Complete Electrode Model (CEM) Robin-boundary FEM assembler
//! and zero-setup surface-patch operators for GPU EEG, tDCS/D-CMI, and Capacitive tTIS.
//!
//! Discretizes the Somersalo–Cheney–Isaacson (1992) / Pursiainen–Lew–Wolters (2017) coupled
//! boundary-value problem on tetrahedral head meshes `(u, U) ∈ ℝ^N × ℝ^L`:
//! ```text
//! [ K(σ) + B_Z   -C_Z ] [ u ] = [ b_dip ]
//! [  -C_Z^T       D_Z ] [ U ]   [   I   ]
//! ```
//! where on each finite electrode patch `E_ℓ` with contact impedance `z_ℓ` (`Ω·mm²`, paired
//! with `σ` in `S/mm` so every matrix entry has SI units of Siemens `S = A/V`):
//! - `(B_Z)_{ij} = ∑_ℓ (1/z_ℓ) ∫_{E_ℓ} φ_i φ_j dS` (exact P1 consistent triangle mass matrix),
//! - `(C_Z)_{iℓ} = (1/z_ℓ) ∫_{E_ℓ} φ_i dS`,
//! - `(D_Z)_{ℓℓ} = |E_ℓ| / z_ℓ`.
//!
//! Pinning the reference electrode potential `U_0 = 0` (DOF `N + 0`) eliminates the constant
//! null mode `(1, 1)` while keeping the coupled `(N + L) × (N + L)` matrix strictly SPD for
//! direct FP64 NVIDIA AMGX PCG+AMG solution and exact Helmholtz reciprocity.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::p1_fem::{AssembledCsr, TetMesh, assemble_p1_stiffness_csr};

/// Specification for one finite-area scalp electrode patch in the Complete Electrode Model.
#[derive(Debug, Clone, Copy)]
pub struct CemElectrodeSpec {
    /// Electrode center `(x, y, z)` in mesh coordinates (mm).
    pub center: [f64; 3],
    /// Circular patch radius on the exterior scalp surface (mm).
    pub radius_mm: f64,
    /// Contact impedance `z_ℓ` in `Ω·mm²` (`z_{Ω·m²} * 1e6`).
    pub z_ohm_mm2: f64,
}

/// Extracted exterior scalp triangles belonging to one CEM electrode patch `E_ℓ`.
#[derive(Debug, Clone)]
pub struct CemPatch {
    /// Zero-based electrode index `ℓ ∈ 0..L`.
    pub elec_idx: usize,
    /// Contact impedance `z_ℓ` in `Ω·mm²`.
    pub z_ohm_mm2: f64,
    /// Total discrete surface area `|E_ℓ|` in `mm²`.
    pub total_area_mm2: f64,
    /// Exterior scalp triangles `([v0, v1, v2], area_mm2)` assigned to this electrode.
    pub triangles: Vec<([u32; 3], f64)>,
}

/// Parse a whitespace-separated CEM electrode file: each non-comment line has
/// `x_mm y_mm z_mm radius_mm z_ohm_m2` (converts `Ω·m²` to `Ω·mm²` by multiplying by `1e6`).
///
/// # Errors
/// Returns an error if the file cannot be read, a line is malformed, or radius/impedance is non-positive.
pub fn parse_cem_electrodes_file(path: &Path) -> Result<Vec<CemElectrodeSpec>, String> {
    let file =
        File::open(path).map_err(|e| format!("failed opening '{}': {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut specs = Vec::new();
    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("I/O reading '{}': {e}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 5 {
            return Err(format!(
                "CEM electrode line {} needs 5 columns (x y z radius_mm z_ohm_m2), got {}",
                line_no + 1,
                parts.len()
            ));
        }
        let x: f64 = parts[0]
            .parse()
            .map_err(|e| format!("bad x on line {}: {e}", line_no + 1))?;
        let y: f64 = parts[1]
            .parse()
            .map_err(|e| format!("bad y on line {}: {e}", line_no + 1))?;
        let z: f64 = parts[2]
            .parse()
            .map_err(|e| format!("bad z on line {}: {e}", line_no + 1))?;
        let radius_mm: f64 = parts[3]
            .parse()
            .map_err(|e| format!("bad radius_mm on line {}: {e}", line_no + 1))?;
        let z_ohm_m2: f64 = parts[4]
            .parse()
            .map_err(|e| format!("bad z_ohm_m2 on line {}: {e}", line_no + 1))?;
        if radius_mm <= 0.0 || !radius_mm.is_finite() {
            return Err(format!("non-positive radius on line {}", line_no + 1));
        }
        if z_ohm_m2 <= 0.0 || !z_ohm_m2.is_finite() {
            return Err(format!("non-positive impedance on line {}", line_no + 1));
        }
        specs.push(CemElectrodeSpec {
            center: [x, y, z],
            radius_mm,
            z_ohm_mm2: z_ohm_m2 * 1.0e6,
        });
    }
    if specs.len() < 2 {
        return Err(format!(
            "CEM requires at least 2 electrodes, found {}",
            specs.len()
        ));
    }
    Ok(specs)
}

#[inline]
fn u32_idx(v: u32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

#[inline]
fn i32_idx(v: i32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

#[inline]
fn tri_area_and_centroid(nodes: &[[f64; 3]], tri: [u32; 3]) -> (f64, [f64; 3]) {
    let a = nodes[u32_idx(tri[0])];
    let b = nodes[u32_idx(tri[1])];
    let c = nodes[u32_idx(tri[2])];
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    let area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
    let cent = [
        (a[0] + b[0] + c[0]) / 3.0,
        (a[1] + b[1] + c[1]) / 3.0,
        (a[2] + b[2] + c[2]) / 3.0,
    ];
    (area, cent)
}

#[inline]
fn sorted_face(a: u32, b: u32, c: u32) -> [u32; 3] {
    let mut f = [a, b, c];
    if f[0] > f[1] {
        f.swap(0, 1);
    }
    if f[1] > f[2] {
        f.swap(1, 2);
    }
    if f[0] > f[1] {
        f.swap(0, 1);
    }
    f
}

/// Extract disjoint exterior boundary electrode patches `E_0 .. E_{L-1}` on the mesh surface.
///
/// Any exterior mesh face (occurring in exactly one tetrahedron, restricted to `scalp_tag` when
/// `Some(tag)` is given) whose centroid lies within `radius_mm` of an electrode center is assigned
/// to the nearest matching electrode. If a coarse mesh has zero face centroids inside `radius_mm`,
/// the closest unassigned exterior face is assigned as a 1-triangle fallback so every patch has
/// strictly positive area.
///
/// # Errors
/// Returns an error if the mesh has no exterior boundary faces or fewer than 2 electrodes.
#[expect(clippy::too_many_lines, reason = "single-pass exterior scalp extraction + disjoint patch assignment + coarse fallback")]
pub fn extract_cem_patches(
    mesh: &TetMesh,
    scalp_tag: Option<u16>,
    specs: &[CemElectrodeSpec],
) -> Result<Vec<CemPatch>, String> {
    if specs.len() < 2 {
        return Err("CEM requires at least 2 electrodes".to_owned());
    }
    let n_nodes = mesh.nodes.len();
    // Mark candidate nodes that belong to a scalp_tag tet (or all nodes if None)
    let mut cand_node = vec![scalp_tag.is_none(); n_nodes];
    if let Some(stag) = scalp_tag {
        for (tet, &tag) in mesh.tets.iter().zip(mesh.tags.iter()) {
            if tag == stag {
                for &v in tet {
                    cand_node[u32_idx(v)] = true;
                }
            }
        }
    }

    // Collect all faces whose 3 vertices are in `cand_node`, along with owner tag.
    // Sorting `(face, tag)` identifies true exterior boundary faces (count == 1) with minimal RAM.
    let mut faces: Vec<([u32; 3], u16)> = Vec::new();
    for (tet, &tag) in mesh.tets.iter().zip(mesh.tags.iter()) {
        let [v0, v1, v2, v3] = *tet;
        let m0 = cand_node[u32_idx(v0)];
        let m1 = cand_node[u32_idx(v1)];
        let m2 = cand_node[u32_idx(v2)];
        let m3 = cand_node[u32_idx(v3)];
        if m0 && m1 && m2 {
            faces.push((sorted_face(v0, v1, v2), tag));
        }
        if m0 && m1 && m3 {
            faces.push((sorted_face(v0, v1, v3), tag));
        }
        if m0 && m2 && m3 {
            faces.push((sorted_face(v0, v2, v3), tag));
        }
        if m1 && m2 && m3 {
            faces.push((sorted_face(v1, v2, v3), tag));
        }
    }
    faces.sort_unstable_by_key(|&(f, _)| f);

    let mut ext_faces: Vec<([u32; 3], f64, [f64; 3])> = Vec::new();
    let mut i = 0;
    while i < faces.len() {
        let mut j = i + 1;
        while j < faces.len() && faces[j].0 == faces[i].0 {
            j += 1;
        }
        if j - i == 1 {
            let (tri, tag) = faces[i];
            if scalp_tag.is_none_or(|st| tag == st) {
                let (area, cent) = tri_area_and_centroid(&mesh.nodes, tri);
                if area > 0.0 {
                    ext_faces.push((tri, area, cent));
                }
            }
        }
        i = j;
    }
    if ext_faces.is_empty() {
        return Err("no exterior scalp boundary faces found for CEM patches".to_owned());
    }

    let mut patches: Vec<CemPatch> = specs
        .iter()
        .enumerate()
        .map(|(idx, sp)| CemPatch {
            elec_idx: idx,
            z_ohm_mm2: sp.z_ohm_mm2,
            total_area_mm2: 0.0,
            triangles: Vec::new(),
        })
        .collect();

    let mut used = vec![false; ext_faces.len()];
    for (fi, &(tri, area, cent)) in ext_faces.iter().enumerate() {
        let mut best_elec: Option<(usize, f64)> = None;
        for (ei, sp) in specs.iter().enumerate() {
            let dx = cent[0] - sp.center[0];
            let dy = cent[1] - sp.center[1];
            let dz = cent[2] - sp.center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= sp.radius_mm * sp.radius_mm && best_elec.is_none_or(|(_, bd2)| d2 < bd2) {
                best_elec = Some((ei, d2));
            }
        }
        if let Some((ei, _)) = best_elec {
            patches[ei].triangles.push((tri, area));
            patches[ei].total_area_mm2 += area;
            used[fi] = true;
        }
    }

    // Fallback for any electrode whose radius was smaller than the local surface edge length
    for (ei, sp) in specs.iter().enumerate() {
        if patches[ei].triangles.is_empty() {
            let mut best_fi: Option<(usize, f64)> = None;
            for (fi, &(_, _, cent)) in ext_faces.iter().enumerate() {
                if used[fi] {
                    continue;
                }
                let dx = cent[0] - sp.center[0];
                let dy = cent[1] - sp.center[1];
                let dz = cent[2] - sp.center[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if best_fi.is_none_or(|(_, bd2)| d2 < bd2) {
                    best_fi = Some((fi, d2));
                }
            }
            let Some((fi, _)) = best_fi else {
                return Err(format!("could not assign any exterior face to electrode {ei}"));
            };
            let (tri, area, _) = ext_faces[fi];
            patches[ei].triangles.push((tri, area));
            patches[ei].total_area_mm2 += area;
            used[fi] = true;
        }
    }

    Ok(patches)
}

/// Assemble the coupled `(N + L) × (N + L)` Complete Electrode Model (CEM) SPD CSR matrix.
///
/// When `pin_electrode_0` is `true`, reference electrode DOF `N + 0` is pinned (`U_0 = 0`)
/// symmetrically with diagonal equal to `D_00 = |E_0| / z_0` (preserving physical scale and
/// AMG conditioning).
///
/// # Errors
/// Returns an error if volume assembly fails or if matrix dimensions overflow `i32`.
pub fn assemble_cem_coupled_csr(
    mesh: &TetMesh,
    sigmas: &BTreeMap<u16, f64>,
    patches: &[CemPatch],
    pin_electrode_0: bool,
    n_threads: usize,
) -> Result<(AssembledCsr, f64), String> {
    let base_k = assemble_p1_stiffness_csr(mesh, sigmas, n_threads)?;
    let n_nodes = base_k.n;
    let n_elec = patches.len();
    let total_n = n_nodes + n_elec;
    if i32::try_from(total_n).is_err() {
        return Err("coupled CEM matrix dimension exceeds i32::MAX".to_owned());
    }

    // Collect sparse surface-coupling additions per row: BTreeMap<col, delta_val>
    // Touching only surface patch nodes keeps memory tiny (< 1 MB even on 35M-tet meshes).
    let mut node_adds: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
    let mut elec_rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n_elec];

    for patch in patches {
        let ell = patch.elec_idx;
        let edof = n_nodes + ell;
        let inv_z = 1.0 / patch.z_ohm_mm2;
        for &(tri, area) in &patch.triangles {
            let diag_v = inv_z * area / 6.0;
            let off_v = inv_z * area / 12.0;
            let coup_v = -inv_z * area / 3.0;
            let vs = [u32_idx(tri[0]), u32_idx(tri[1]), u32_idx(tri[2])];
            for (a, &va) in vs.iter().enumerate() {
                let row_map = node_adds.entry(va).or_default();
                for (b, &vb) in vs.iter().enumerate() {
                    *row_map.entry(vb).or_insert(0.0) += if a == b { diag_v } else { off_v };
                }
                *row_map.entry(edof).or_insert(0.0) += coup_v;
                *elec_rows[ell].entry(va).or_insert(0.0) += coup_v;
            }
            *elec_rows[ell].entry(edof).or_insert(0.0) += inv_z * area;
        }
    }

    let pin_dof = n_nodes; // electrode 0
    let pin_diag = elec_rows[0]
        .get(&pin_dof)
        .copied()
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0);

    // Merge base volume CSR (rows 0..N) with surface additions + electrode rows (N..N+L)
    let mut row_ptr: Vec<i32> = Vec::with_capacity(total_n + 1);
    let mut col_idx: Vec<i32> = Vec::with_capacity(base_k.values.len() + n_elec * 64);
    let mut values: Vec<f64> = Vec::with_capacity(base_k.values.len() + n_elec * 64);
    row_ptr.push(0);

    for r in 0..n_nodes {
        let s = i32_idx(base_k.row_ptr[r]);
        let e = i32_idx(base_k.row_ptr[r + 1]);
        if let Some(adds) = node_adds.get(&r) {
            // Merge sorted base columns with BTreeMap additions
            let mut merged: BTreeMap<usize, f64> = BTreeMap::new();
            for idx in s..e {
                merged.insert(i32_idx(base_k.col_idx[idx]), base_k.values[idx]);
            }
            for (&c, &dv) in adds {
                *merged.entry(c).or_insert(0.0) += dv;
            }
            for (c, v) in merged {
                let val = if pin_electrode_0 && c == pin_dof { 0.0 } else { v };
                col_idx.push(i32::try_from(c).map_err(|_| "col overflow".to_owned())?);
                values.push(val);
            }
        } else {
            for idx in s..e {
                col_idx.push(base_k.col_idx[idx]);
                values.push(base_k.values[idx]);
            }
        }
        row_ptr.push(i32::try_from(col_idx.len()).map_err(|_| "nnz overflow".to_owned())?);
    }

    for (ell, erow) in elec_rows.iter().enumerate() {
        let edof = n_nodes + ell;
        if pin_electrode_0 && edof == pin_dof {
            col_idx.push(i32::try_from(pin_dof).map_err(|_| "pin col overflow".to_owned())?);
            values.push(pin_diag);
        } else {
            for (&c, &v) in erow {
                let val = if pin_electrode_0 && c == pin_dof { 0.0 } else { v };
                col_idx.push(i32::try_from(c).map_err(|_| "elec col overflow".to_owned())?);
                values.push(val);
            }
        }
        row_ptr.push(i32::try_from(col_idx.len()).map_err(|_| "nnz overflow".to_owned())?);
    }

    Ok((
        AssembledCsr {
            n: total_n,
            row_ptr,
            col_idx,
            values,
        },
        pin_diag,
    ))
}

/// Apply the exact Robin surface patch operator `y += scale * (1 / z_ℓ) M_surf^(ℓ) x`
/// on coupled state vectors `x, y ∈ ℝ^{N + L}` (skipping pinned DOF `N + 0` if `zero_pinned_0`).
pub fn spmv_cem_patch_add(
    patch: &CemPatch,
    n_nodes: usize,
    scale: f64,
    x: &[f64],
    y: &mut [f64],
    zero_pinned_0: bool,
) {
    let edof = n_nodes + patch.elec_idx;
    let inv_z = scale / patch.z_ohm_mm2;
    let u_elec = x[edof];
    let mut y_elec_acc = 0.0_f64;

    for &(tri, area) in &patch.triangles {
        let v0 = u32_idx(tri[0]);
        let v1 = u32_idx(tri[1]);
        let v2 = u32_idx(tri[2]);
        let d0 = x[v0] - u_elec;
        let d1 = x[v1] - u_elec;
        let d2 = x[v2] - u_elec;
        let c12 = inv_z * area / 12.0;
        let s = d0 + d1 + d2;
        let r0 = c12 * (d0 + s);
        let r1 = c12 * (d1 + s);
        let r2 = c12 * (d2 + s);
        y[v0] += r0;
        y[v1] += r1;
        y[v2] += r2;
        y_elec_acc -= r0 + r1 + r2;
    }

    if !(zero_pinned_0 && patch.elec_idx == 0) {
        y[edof] += y_elec_acc;
    }
}

/// Apply the sum of all electrode Robin surface patch operators `y += scale * ∑_ℓ (1 / z_ℓ) M_surf^(ℓ) x`.
pub fn spmv_cem_all_patches_add(
    patches: &[CemPatch],
    n_nodes: usize,
    scale: f64,
    x: &[f64],
    y: &mut [f64],
    zero_pinned_0: bool,
) {
    for p in patches {
        spmv_cem_patch_add(p, n_nodes, scale, x, y, zero_pinned_0);
    }
}

/// Apply volume tissue matrix `K^(tag)` embedded inside coupled state `x, y ∈ ℝ^{N + L}` (`y[0..N] += scale * K^(tag) x[0..N]`).
pub fn spmv_cem_volume_tissue_add(
    mesh: &TetMesh,
    target_tag: u16,
    scale: f64,
    x: &[f64],
    y: &mut [f64],
) {
    for (tet, &tag) in mesh.tets.iter().zip(mesh.tags.iter()) {
        if tag != target_tag {
            continue;
        }
        let v = [
            u32_idx(tet[0]),
            u32_idx(tet[1]),
            u32_idx(tet[2]),
            u32_idx(tet[3]),
        ];
        let p0 = mesh.nodes[v[0]];
        let p1 = mesh.nodes[v[1]];
        let p2 = mesh.nodes[v[2]];
        let p3 = mesh.nodes[v[3]];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let e3 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
        let c23 = [
            e2[1] * e3[2] - e2[2] * e3[1],
            e2[2] * e3[0] - e2[0] * e3[2],
            e2[0] * e3[1] - e2[1] * e3[0],
        ];
        let det = e1[0] * c23[0] + e1[1] * c23[1] + e1[2] * c23[2];
        let abs_det = det.abs();
        if abs_det <= 1e-30 {
            continue;
        }
        let inv_det = 1.0 / det;
        let g1 = [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det];
        let c31 = [
            e3[1] * e1[2] - e3[2] * e1[1],
            e3[2] * e1[0] - e3[0] * e1[2],
            e3[0] * e1[1] - e3[1] * e1[0],
        ];
        let g2 = [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det];
        let c12 = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let g3 = [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det];
        let g0 = [-g1[0] - g2[0] - g3[0], -g1[1] - g2[1] - g3[1], -g1[2] - g2[2] - g3[2]];
        let grads = [g0, g1, g2, g3];
        let vol = abs_det / 6.0;
        let grad_u = [
            x[v[0]] * g0[0] + x[v[1]] * g1[0] + x[v[2]] * g2[0] + x[v[3]] * g3[0],
            x[v[0]] * g0[1] + x[v[1]] * g1[1] + x[v[2]] * g2[1] + x[v[3]] * g3[1],
            x[v[0]] * g0[2] + x[v[1]] * g1[2] + x[v[2]] * g2[2] + x[v[3]] * g3[2],
        ];
        let sv = scale * vol;
        for a in 0..4 {
            let dot = grads[a][0] * grad_u[0] + grads[a][1] * grad_u[1] + grads[a][2] * grad_u[2];
            y[v[a]] += sv * dot;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::cem::{
        CemElectrodeSpec, assemble_cem_coupled_csr, extract_cem_patches, spmv_cem_all_patches_add,
        spmv_cem_volume_tissue_add,
    };
    use crate::csr::spmv_csr_parallel;
    use crate::p1_fem::TetMesh;

    fn unit_cube_mesh() -> TetMesh {
        // 8 vertices of [0, 10]^3 cube split into 6 Kuhn tetrahedra
        let nodes = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
            [10.0, 0.0, 10.0],
            [0.0, 10.0, 10.0],
            [10.0, 10.0, 10.0],
        ];
        let tets = vec![
            [0, 1, 3, 7],
            [0, 1, 7, 5],
            [0, 5, 7, 4],
            [0, 2, 3, 7],
            [0, 2, 7, 6],
            [0, 6, 7, 4],
        ];
        let tags = vec![1_u16; 6];
        TetMesh { nodes, tets, tags }
    }

    #[test]
    fn cem_unpinned_constant_nullspace_and_shunting_monotone() {
        let mesh = unit_cube_mesh();
        let mut sigmas = BTreeMap::new();
        sigmas.insert(1_u16, 0.00033);
        let specs_hi = vec![
            CemElectrodeSpec { center: [5.0, 5.0, 0.0], radius_mm: 8.0, z_ohm_mm2: 1.0e5 },
            CemElectrodeSpec { center: [5.0, 5.0, 10.0], radius_mm: 8.0, z_ohm_mm2: 1.0e5 },
        ];
        let specs_lo = vec![
            CemElectrodeSpec { center: [5.0, 5.0, 0.0], radius_mm: 8.0, z_ohm_mm2: 1.0e4 },
            CemElectrodeSpec { center: [5.0, 5.0, 10.0], radius_mm: 8.0, z_ohm_mm2: 1.0e4 },
        ];
        let p_hi = extract_cem_patches(&mesh, Some(1), &specs_hi).expect("patches hi");
        let p_lo = extract_cem_patches(&mesh, Some(1), &specs_lo).expect("patches lo");
        assert!(p_hi[0].total_area_mm2 > 0.0 && p_hi[1].total_area_mm2 > 0.0);

        let (m_hi, _) = assemble_cem_coupled_csr(&mesh, &sigmas, &p_hi, false, 1).expect("asm hi");
        let (m_lo, _) = assemble_cem_coupled_csr(&mesh, &sigmas, &p_lo, false, 1).expect("asm lo");

        // Constant vector (1,...,1) must be in the exact nullspace of unpinned M
        let ones = vec![1.0_f64; m_hi.n];
        let res = spmv_csr_parallel(&m_hi.row_ptr, &m_hi.col_idx, &m_hi.values, &ones, 1.0)
            .expect("spmv nullspace");
        let max_null = res.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(max_null < 1e-13, "constant nullspace residual {max_null}");

        // Shunting monotonicity (Lean theorem cem_shunting_monotone_in_impedance):
        // Z_lo < Z_hi => x^T M(Z_lo) x >= x^T M(Z_hi) x
        let x: Vec<f64> = (0..m_hi.n)
            .map(|i| (f64::from(u32::try_from(i).unwrap_or(0)) * 0.7).sin())
            .collect();
        let y_hi = spmv_csr_parallel(&m_hi.row_ptr, &m_hi.col_idx, &m_hi.values, &x, 1.0)
            .expect("spmv hi");
        let y_lo = spmv_csr_parallel(&m_lo.row_ptr, &m_lo.col_idx, &m_lo.values, &x, 1.0)
            .expect("spmv lo");
        let e_hi: f64 = x.iter().zip(&y_hi).map(|(a, b)| a * b).sum();
        let e_lo: f64 = x.iter().zip(&y_lo).map(|(a, b)| a * b).sum();
        assert!(e_lo > e_hi && e_hi > 0.0, "expected e_lo ({e_lo}) > e_hi ({e_hi}) > 0");

        // Verify spmv_cem_all_patches_add + spmv_cem_volume_tissue_add == M x exactly!
        let mut y_decomp = vec![0.0_f64; m_hi.n];
        spmv_cem_volume_tissue_add(&mesh, 1, 0.00033, &x, &mut y_decomp);
        spmv_cem_all_patches_add(&p_hi, mesh.nodes.len(), 1.0, &x, &mut y_decomp, false);
        let max_diff = y_hi
            .iter()
            .zip(&y_decomp)
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(max_diff < 1e-13, "operator decomposition diff {max_diff}");

        // Verify pinned decomposition: for x with x[N+0] = 0, M_pin x == (K_vol + M_surf_pin) x
        let (m_pin, _) = assemble_cem_coupled_csr(&mesh, &sigmas, &p_hi, true, 1).expect("asm pin");
        let mut x_pin = x;
        x_pin[mesh.nodes.len()] = 0.0;
        let y_pin = spmv_csr_parallel(&m_pin.row_ptr, &m_pin.col_idx, &m_pin.values, &x_pin, 1.0)
            .expect("spmv pin");
        let mut y_pin_decomp = vec![0.0_f64; m_pin.n];
        spmv_cem_volume_tissue_add(&mesh, 1, 0.00033, &x_pin, &mut y_pin_decomp);
        spmv_cem_all_patches_add(&p_hi, mesh.nodes.len(), 1.0, &x_pin, &mut y_pin_decomp, true);
        let max_pin_diff = y_pin
            .iter()
            .zip(&y_pin_decomp)
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(max_pin_diff < 1e-13, "pinned decomposition diff {max_pin_diff}");
    }
}
