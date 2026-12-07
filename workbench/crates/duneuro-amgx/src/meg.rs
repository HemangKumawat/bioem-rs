//! Pure-Rust P1 MEG / Triaxial OPM-MEG Biot-Savart Engine (`#![forbid(unsafe_code)]`).
//!
//! Computes exact P1 secondary Biot-Savart transfer RHS vectors `s` (and per-tissue unit RHS
//! `s^(k)` for zero-setup GPU discrete conductivity adjoints `dT_MEG / d(ln sigma_k)`), exact
//! primary Biot-Savart fields, and exact `local_subtraction` MEG post-processing matching
//! `DUNEuro` C++ (`meg_local_operator.hh`, `physical_flux_local_operator.hh`,
//! `local_subtraction_source_model.hh`) to machine / quadrature precision.
//!
//! Key optimization for triaxial OPM-MEG: for each tetrahedron `T` and unique coil position `x_c`,
//! the vector integral `I_T(x_c) = int_T (x_c - y) / |x_c - y|^3 dV(y)` is computed ONCE and
//! shared across all sensor orientations `v_j` at that coil via the exact scalar triple product
//! `<(sigma_T grad phi_a) x I_T, v_j> = <sigma_T grad phi_a, I_T x v_j>` (3x speedup for
//! triaxial OPM arrays with zero approximation).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;

use crate::p1_fem::TetMesh;
use crate::source_models::{
    LocalSubConfig, MeshAdjacency, build_local_sub_patch, grad_u_infinity, p1_tet_gradients,
    u_infinity,
};

/// A single MEG / OPM sensor position with one or more measurement orientations (projections)
/// and their global output channel indices.
#[derive(Debug, Clone)]
pub struct MegCoilGroup {
    /// Sensor position `x_c` in mesh units (typically mm).
    pub pos: [f64; 3],
    /// Measurement orientations `v_j` (unit vectors) paired with output channel index.
    pub projections: Vec<(usize, [f64; 3])>,
}

/// Quadrature policy for the Biot-Savart volume integral over tetrahedra.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MegQuadOrder {
    /// Distance-adaptive rule per `(tet, coil)`: 14-pt deg-5 (`d < 12h`), 4-pt deg-2 (`d < 80h`), 1-pt centroid (`d >= 80h`).
    Adaptive,
    /// Uniform 1-point centroid rule (exact degree 1).
    Order1,
    /// Uniform 4-point symmetric Hammer-Stroud rule (exact degree 2).
    Order2,
    /// Uniform 14-point symmetric Shunn-Ham / Keast rule (exact degree 5, matches `DUNEuro` `intorderadd=5`).
    Order5,
}

impl MegQuadOrder {
    /// Parse CLI integer (`0` = adaptive, `1`, `2`, `5`).
    ///
    /// # Errors
    /// Returns an error if the string is not one of `0`, `1`, `2`, `5`, or `adaptive`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim() {
            "0" | "adaptive" => Ok(Self::Adaptive),
            "1" => Ok(Self::Order1),
            "2" => Ok(Self::Order2),
            "5" => Ok(Self::Order5),
            other => Err(format!(
                "invalid MEG quad_order '{other}' (expected 0/adaptive, 1, 2, or 5)"
            )),
        }
    }
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(s: f64, a: [f64; 3]) -> [f64; 3] {
    [s * a[0], s * a[1], s * a[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Exact volume `V_T > 0` and P1 basis gradients `grad phi_k` (`k = 0..4`) on a tetrahedron.
#[inline]
pub fn tet_volume_and_grads(verts: [[f64; 3]; 4]) -> (f64, [[f64; 3]; 4]) {
    let e1 = sub3(verts[1], verts[0]);
    let e2 = sub3(verts[2], verts[0]);
    let e3 = sub3(verts[3], verts[0]);
    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let det6 = dot3(e1, c23);
    let vol = det6.abs() / 6.0;
    let inv = 1.0 / det6;
    let g1 = scale3(inv, c23);
    let g2 = scale3(inv, c31);
    let g3 = scale3(inv, c12);
    let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
    (vol, [g0, g1, g2, g3])
}

/// 4-point symmetric Hammer-Stroud degree-2 tetrahedral quadrature rule (barycentric coords, weight sum = 1).
const TET_Q2_A: f64 = 0.585_410_196_624_968_5;
const TET_Q2_B: f64 = 0.138_196_601_125_010_5;
const TET_Q2: [([f64; 4], f64); 4] = [
    ([TET_Q2_A, TET_Q2_B, TET_Q2_B, TET_Q2_B], 0.25),
    ([TET_Q2_B, TET_Q2_A, TET_Q2_B, TET_Q2_B], 0.25),
    ([TET_Q2_B, TET_Q2_B, TET_Q2_A, TET_Q2_B], 0.25),
    ([TET_Q2_B, TET_Q2_B, TET_Q2_B, TET_Q2_A], 0.25),
];

/// 14-point symmetric Shunn-Ham (2012) degree-5 tetrahedral quadrature rule (all interior, positive weights, sum = 1).
const Q5_A1: f64 = 0.721_794_249_067_326_4;
const Q5_B1: f64 = 0.092_735_250_310_891_2;
const Q5_W1: f64 = 0.073_493_043_116_362_07;
const Q5_A2: f64 = 0.067_342_242_210_093_97;
const Q5_B2: f64 = 0.310_885_919_263_302;
const Q5_W2: f64 = 0.112_687_925_718_016_25;
const Q5_C: f64 = 0.454_496_295_874_348_9;
const Q5_D: f64 = 0.045_503_704_125_651_08;
const Q5_W3: f64 = 0.042_546_020_777_081_1;

const TET_Q5: [([f64; 4], f64); 14] = [
    ([Q5_A1, Q5_B1, Q5_B1, Q5_B1], Q5_W1),
    ([Q5_B1, Q5_A1, Q5_B1, Q5_B1], Q5_W1),
    ([Q5_B1, Q5_B1, Q5_A1, Q5_B1], Q5_W1),
    ([Q5_B1, Q5_B1, Q5_B1, Q5_A1], Q5_W1),
    ([Q5_A2, Q5_B2, Q5_B2, Q5_B2], Q5_W2),
    ([Q5_B2, Q5_A2, Q5_B2, Q5_B2], Q5_W2),
    ([Q5_B2, Q5_B2, Q5_A2, Q5_B2], Q5_W2),
    ([Q5_B2, Q5_B2, Q5_B2, Q5_A2], Q5_W2),
    ([Q5_C, Q5_C, Q5_D, Q5_D], Q5_W3),
    ([Q5_C, Q5_D, Q5_C, Q5_D], Q5_W3),
    ([Q5_D, Q5_C, Q5_C, Q5_D], Q5_W3),
    ([Q5_C, Q5_D, Q5_D, Q5_C], Q5_W3),
    ([Q5_D, Q5_C, Q5_D, Q5_C], Q5_W3),
    ([Q5_D, Q5_D, Q5_C, Q5_C], Q5_W3),
];

/// 12-point Dunavant degree-6 triangle quadrature rule (all interior, positive weights, sum = 1).
const T6_A1: f64 = 0.873_821_971_017_003_5;
const T6_B1: f64 = 0.063_089_014_491_498_23;
const T6_W1: f64 = 0.050_844_906_370_200_58;
const T6_A2: f64 = 0.501_426_509_658_086_1;
const T6_B2: f64 = 0.249_286_745_170_956_95;
const T6_W2: f64 = 0.116_786_275_726_295_03;
const T6_C: f64 = 0.636_502_499_121_387_8;
const T6_D: f64 = 0.053_145_049_844_854_47;
const T6_E: f64 = 0.310_352_451_033_757_75;
const T6_W3: f64 = 0.082_851_075_618_418_87;

const TRI_Q6: [([f64; 3], f64); 12] = [
    ([T6_A1, T6_B1, T6_B1], T6_W1),
    ([T6_B1, T6_A1, T6_B1], T6_W1),
    ([T6_B1, T6_B1, T6_A1], T6_W1),
    ([T6_A2, T6_B2, T6_B2], T6_W2),
    ([T6_B2, T6_A2, T6_B2], T6_W2),
    ([T6_B2, T6_B2, T6_A2], T6_W2),
    ([T6_C, T6_D, T6_E], T6_W3),
    ([T6_D, T6_C, T6_E], T6_W3),
    ([T6_C, T6_E, T6_D], T6_W3),
    ([T6_E, T6_C, T6_D], T6_W3),
    ([T6_D, T6_E, T6_C], T6_W3),
    ([T6_E, T6_D, T6_C], T6_W3),
];

/// Four faces of a tetrahedron as `(i0, i1, i2, i_opp)`.
const TET_FACES: [(usize, usize, usize, usize); 4] =
    [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0)];

#[inline]
fn face_outer_normal(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3], opp: [f64; 3]) -> ([f64; 3], f64) {
    let e1 = sub3(c1, c0);
    let e2 = sub3(c2, c0);
    let mut n = cross3(e1, e2);
    let len = norm3(n);
    if len == 0.0 {
        return ([0.0, 0.0, 0.0], 0.0);
    }
    n = scale3(1.0 / len, n);
    if dot3(n, sub3(opp, c0)) > 0.0 {
        n = scale3(-1.0, n);
    }
    (n, 0.5 * len)
}

#[inline]
fn r_over_r3(coil_pos: [f64; 3], y: [f64; 3]) -> [f64; 3] {
    let d = sub3(coil_pos, y);
    let r2 = dot3(d, d);
    let inv_r3 = 1.0 / (r2 * r2.sqrt());
    [d[0] * inv_r3, d[1] * inv_r3, d[2] * inv_r3]
}

#[inline]
fn eval_tet_bary(verts: [[f64; 3]; 4], lam: [f64; 4]) -> [f64; 3] {
    [
        lam[0] * verts[0][0] + lam[1] * verts[1][0] + lam[2] * verts[2][0] + lam[3] * verts[3][0],
        lam[0] * verts[0][1] + lam[1] * verts[1][1] + lam[2] * verts[2][1] + lam[3] * verts[3][1],
        lam[0] * verts[0][2] + lam[1] * verts[1][2] + lam[2] * verts[2][2] + lam[3] * verts[3][2],
    ]
}

#[inline]
fn eval_tri_bary(corners: [[f64; 3]; 3], lam: [f64; 3]) -> [f64; 3] {
    [
        lam[0] * corners[0][0] + lam[1] * corners[1][0] + lam[2] * corners[2][0],
        lam[0] * corners[0][1] + lam[1] * corners[1][1] + lam[2] * corners[2][1],
        lam[0] * corners[0][2] + lam[1] * corners[1][2] + lam[2] * corners[2][2],
    ]
}

/// Integrate `(x_c - y) / |x_c - y|^3` over a tetrahedron using the chosen quadrature rule.
#[inline]
fn integrate_tet_biot_savart_kernel(
    verts: [[f64; 3]; 4],
    vol: f64,
    coil_pos: [f64; 3],
    quad: MegQuadOrder,
) -> [f64; 3] {
    let effective = match quad {
        MegQuadOrder::Order1 => MegQuadOrder::Order1,
        MegQuadOrder::Order2 => MegQuadOrder::Order2,
        MegQuadOrder::Order5 => MegQuadOrder::Order5,
        MegQuadOrder::Adaptive => {
            let cent = [
                0.25 * (verts[0][0] + verts[1][0] + verts[2][0] + verts[3][0]),
                0.25 * (verts[0][1] + verts[1][1] + verts[2][1] + verts[3][1]),
                0.25 * (verts[0][2] + verts[1][2] + verts[2][2] + verts[3][2]),
            ];
            let dc = sub3(coil_pos, cent);
            let d2 = dot3(dc, dc);
            let mut h2 = 0.0_f64;
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let e = sub3(verts[i], verts[j]);
                    h2 = h2.max(dot3(e, e));
                }
            }
            if d2 < 144.0 * h2 {
                MegQuadOrder::Order5
            } else if d2 < 6400.0 * h2 {
                MegQuadOrder::Order2
            } else {
                MegQuadOrder::Order1
            }
        }
    };

    match effective {
        MegQuadOrder::Order1 => {
            let cent = [
                0.25 * (verts[0][0] + verts[1][0] + verts[2][0] + verts[3][0]),
                0.25 * (verts[0][1] + verts[1][1] + verts[2][1] + verts[3][1]),
                0.25 * (verts[0][2] + verts[1][2] + verts[2][2] + verts[3][2]),
            ];
            scale3(vol, r_over_r3(coil_pos, cent))
        }
        MegQuadOrder::Order2 => {
            let mut acc = [0.0; 3];
            for &(lam, w) in &TET_Q2 {
                let y = eval_tet_bary(verts, lam);
                let k = r_over_r3(coil_pos, y);
                acc[0] += w * k[0];
                acc[1] += w * k[1];
                acc[2] += w * k[2];
            }
            scale3(vol, acc)
        }
        MegQuadOrder::Order5 | MegQuadOrder::Adaptive => {
            let mut acc = [0.0; 3];
            for &(lam, w) in &TET_Q5 {
                let y = eval_tet_bary(verts, lam);
                let k = r_over_r3(coil_pos, y);
                acc[0] += w * k[0];
                acc[1] += w * k[1];
                acc[2] += w * k[2];
            }
            scale3(vol, acc)
        }
    }
}

/// Parse MEG coil channels (`x y z vx vy vz` per line, ignoring blank/`#` lines), automatically
/// grouping coincident coil positions (within `1e-12`) so triaxial OPM sensors share one volume
/// integral per coil position while preserving exact output channel indexing.
///
/// Returns `(coil_groups, total_channels)`.
///
/// # Errors
/// Returns an error if the file cannot be read or contains no valid coil entries.
pub fn parse_meg_coils_file(path: &Path) -> Result<(Vec<MegCoilGroup>, usize), String> {
    let txt = std::fs::read_to_string(path)
        .map_err(|e| format!("failed reading MEG coils file '{}': {e}", path.display()))?;
    let mut groups: Vec<MegCoilGroup> = Vec::new();
    let mut n_ch = 0_usize;

    for line in txt.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 6 {
            continue;
        }
        let Ok(x) = parts[0].parse::<f64>() else { continue };
        let Ok(y) = parts[1].parse::<f64>() else { continue };
        let Ok(z) = parts[2].parse::<f64>() else { continue };
        let Ok(vx) = parts[3].parse::<f64>() else { continue };
        let Ok(vy) = parts[4].parse::<f64>() else { continue };
        let Ok(vz) = parts[5].parse::<f64>() else { continue };
        let pos = [x, y, z];
        let proj = [vx, vy, vz];
        let ch_idx = n_ch;
        n_ch += 1;

        if let Some(existing) = groups.iter_mut().find(|g| {
            let d = sub3(g.pos, pos);
            dot3(d, d) < 1e-24
        }) {
            existing.projections.push((ch_idx, proj));
        } else {
            groups.push(MegCoilGroup {
                pos,
                projections: vec![(ch_idx, proj)],
            });
        }
    }
    if n_ch == 0 {
        return Err(format!("no valid MEG coils parsed from '{}'", path.display()));
    }
    Ok((groups, n_ch))
}

/// Assemble exact P1 secondary Biot-Savart RHS vectors for a batch of [`MegCoilGroup`]s.
///
/// - If `only_tag` is `None`, uses physical conductivities `sigmas[&mesh.tags[t]]`.
/// - If `only_tag` is `Some(tag)`, assembles the unit-conductivity tissue RHS `s^(tag)`
///   (`sigma = 1.0` on tetrahedra with `mesh.tags[t] == tag`, `0.0` elsewhere) for exact
///   zero-setup GPU discrete MEG adjoints.
/// - Returns flat channel-major vectors `Vec<(ch_idx, Vec<f64>)>` with entry `0` NOT yet pinned
///   (callers zero entry `0` when solving with `pin_first_dof_csr`, valid because `1^T s == 0`).
///
/// # Panics
/// Panics if a mesh tetrahedron tag is absent from `sigmas` or if an internal worker thread panics.
#[expect(clippy::too_many_lines, reason = "dual coil-parallel and tet-slab-parallel lock-free MEG RHS assembly")]
pub fn assemble_meg_secondary_rhs_batch(
    mesh: &TetMesh,
    sigmas: &BTreeMap<u16, f64>,
    coil_groups: &[MegCoilGroup],
    quad: MegQuadOrder,
    only_tag: Option<u16>,
    threads: usize,
) -> Vec<(usize, Vec<f64>)> {
    let n_nodes = mesh.nodes.len();
    let n_groups = coil_groups.len();
    if n_groups == 0 {
        return Vec::new();
    }

    let n_threads = threads.max(1);
    let total_batch_ch: usize = coil_groups.iter().map(|g| g.projections.len()).sum();

    // If we have enough coil groups to saturate cores, parallelize across coil groups (zero merge).
    // Otherwise parallelize across tetrahedron slabs and reduce cleanly.
    if n_groups >= n_threads || n_groups * 2 >= n_threads {
        let workers = n_threads.min(n_groups);
        let chunk = n_groups.div_ceil(workers);
        let mut results: Vec<(usize, Vec<f64>)> = Vec::with_capacity(total_batch_ch);

        let parts: Vec<Vec<(usize, Vec<f64>)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for w in 0..workers {
                let start = w * chunk;
                if start >= n_groups {
                    break;
                }
                let end = (start + chunk).min(n_groups);
                handles.push(s.spawn(move || {
                    let mut local_out: Vec<(usize, Vec<f64>)> = Vec::new();
                    for g in &coil_groups[start..end] {
                        let np = g.projections.len();
                        let mut accs = vec![vec![0.0_f64; n_nodes]; np];
                        for (tid, &tv) in mesh.tets.iter().enumerate() {
                            let tag = mesh.tags[tid];
                            let sig = match only_tag {
                                Some(target) => {
                                    if tag == target {
                                        1.0
                                    } else {
                                        continue;
                                    }
                                }
                                None => sigmas[&tag],
                            };
                            if sig == 0.0 {
                                continue;
                            }
                            let verts = [
                                mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
                                mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
                                mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
                                mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
                            ];
                            let (vol, grads) = tet_volume_and_grads(verts);
                            let i_vec = integrate_tet_biot_savart_kernel(verts, vol, g.pos, quad);
                            for (p_idx, &(_, proj)) in g.projections.iter().enumerate() {
                                let d_vec = scale3(sig, cross3(i_vec, proj));
                                let dst = &mut accs[p_idx];
                                for a in 0..4 {
                                    let vi = usize::try_from(tv[a]).unwrap_or(0);
                                    dst[vi] += dot3(grads[a], d_vec);
                                }
                            }
                        }
                        for (p_idx, &(ch_idx, _)) in g.projections.iter().enumerate() {
                            local_out.push((ch_idx, std::mem::take(&mut accs[p_idx])));
                        }
                    }
                    local_out
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("MEG RHS worker panicked"))
                .collect()
        });
        for part in parts {
            results.extend(part);
        }
        results.sort_by_key(|&(ch, _)| ch);
        results
    } else {
        // Few coils (e.g. small batch on 35M-tet Ernie): split tetrahedra across all cores
        // and accumulate per-coil cleanly!
        let n_tets = mesh.tets.len();
        let workers = n_threads.min(n_tets.max(1));
        let slab = n_tets.div_ceil(workers);
        let mut ch_meta: Vec<usize> = Vec::with_capacity(total_batch_ch);
        for g in coil_groups {
            for &(ch_idx, _) in &g.projections {
                ch_meta.push(ch_idx);
            }
        }
        let partial_vecs: Vec<Vec<Vec<f64>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for w in 0..workers {
                let t_start = w * slab;
                if t_start >= n_tets {
                    break;
                }
                let t_end = (t_start + slab).min(n_tets);
                handles.push(s.spawn(move || {
                    let mut local = vec![vec![0.0_f64; n_nodes]; total_batch_ch];
                    for tid in t_start..t_end {
                        let tag = mesh.tags[tid];
                        let sig = match only_tag {
                            Some(target) => {
                                if tag == target {
                                    1.0
                                } else {
                                    continue;
                                }
                            }
                            None => sigmas[&tag],
                        };
                        if sig == 0.0 {
                            continue;
                        }
                        let tv = mesh.tets[tid];
                        let verts = [
                            mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
                            mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
                            mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
                            mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
                        ];
                        let (vol, grads) = tet_volume_and_grads(verts);
                        let mut c_off = 0_usize;
                        for g in coil_groups {
                            let i_vec = integrate_tet_biot_savart_kernel(verts, vol, g.pos, quad);
                            for &(_, proj) in &g.projections {
                                let d_vec = scale3(sig, cross3(i_vec, proj));
                                let dst = &mut local[c_off];
                                for a in 0..4 {
                                    let vi = usize::try_from(tv[a]).unwrap_or(0);
                                    dst[vi] += dot3(grads[a], d_vec);
                                }
                                c_off += 1;
                            }
                        }
                    }
                    local
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("MEG slab worker panicked"))
                .collect()
        });
        let mut merged = vec![vec![0.0_f64; n_nodes]; total_batch_ch];
        for part in partial_vecs {
            for c in 0..total_batch_ch {
                let dst = &mut merged[c];
                let src = &part[c];
                for i in 0..n_nodes {
                    dst[i] += src[i];
                }
            }
        }
        let mut out: Vec<(usize, Vec<f64>)> = ch_meta
            .into_iter()
            .zip(merged)
            .collect();
        out.sort_by_key(|&(ch, _)| ch);
        out
    }
}

/// Evaluate exact unscaled primary Biot-Savart field `<p x (x_c - r_0)/|x_c - r_0|^3, v_j>`
/// for all coil channels, matching `DUNEuro`'s `computeMEGPrimaryField`.
pub fn primary_biot_savart_channels(
    dip_pos: [f64; 3],
    dip_mom: [f64; 3],
    coil_groups: &[MegCoilGroup],
    n_ch: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; n_ch];
    for g in coil_groups {
        let kern = r_over_r3(g.pos, dip_pos);
        let cp = cross3(dip_mom, kern);
        for &(ch_idx, proj) in &g.projections {
            out[ch_idx] = dot3(cp, proj);
        }
    }
    out
}

/// Subdivide a tetrahedron into 8 equal-volume sub-tetrahedra (Bey/Freudenthal red refinement)
/// for ultra-accurate near-dipole `fluxFromPatch` integration when `restrict = false`.
fn subdivide_tet_8(v: [[f64; 3]; 4]) -> [[[f64; 3]; 4]; 8] {
    let mid = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [
            f64::midpoint(a[0], b[0]),
            f64::midpoint(a[1], b[1]),
            f64::midpoint(a[2], b[2]),
        ]
    };
    let m01 = mid(v[0], v[1]);
    let m02 = mid(v[0], v[2]);
    let m03 = mid(v[0], v[3]);
    let m12 = mid(v[1], v[2]);
    let m13 = mid(v[1], v[3]);
    let m23 = mid(v[2], v[3]);
    [
        [v[0], m01, m02, m03],
        [m01, v[1], m12, m13],
        [m02, m12, v[2], m23],
        [m03, m13, m23, v[3]],
        [m01, m02, m03, m13],
        [m01, m02, m12, m13],
        [m02, m03, m13, m23],
        [m02, m12, m13, m23],
    ]
}

/// Accumulate a tetrahedron's 0th-, 1st-, and 2nd-order current moments
/// (`m0 = int j dV`, `m1[a] = int dy_a j dV`, `m2[p] = int c_p dy_a dy_b j dV` for the 6 symmetric
/// pairs `(0,0),(0,1),(0,2),(1,1),(1,2),(2,2)` with Taylor weights `0.5, 1, 1, 0.5, 1, 0.5`)
/// against all coil channels via exact 2nd-order Taylor expansion of `K_c(y) = (x_c - y)/|x_c - y|^3`
/// about `y0`:
/// - `dK_i/dy_a = 3 r_a r_i / |r|^5 - delta_{ia} / |r|^3`
/// - `d^2 K_i/(dy_a dy_b) = 15 r_a r_b r_i / |r|^7 - 3 (delta_{ab} r_i + delta_{ia} r_b + delta_{ib} r_a) / |r|^5`
///
/// Decouples near-dipole high-order quadrature (up to 896 points/tet) from `N_coils`,
/// delivering `~100-300x` speedup with `< 1e-5` relative error whenever `|x_c - y0| >= 5 h`.
#[inline]
fn accumulate_tet_multipole_to_coils(
    y0: [f64; 3],
    m0: [f64; 3],
    m1: [[f64; 3]; 3],
    m2: [[f64; 3]; 6],
    coil_groups: &[MegCoilGroup],
    sec_fluxes: &mut [f64],
) {
    const SYM_PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    for g in coil_groups {
        let r = sub3(g.pos, y0);
        let r2 = dot3(r, r);
        let inv_r2 = 1.0 / r2;
        let inv_r3 = inv_r2 * inv_r2.sqrt();
        let three_inv_r5 = 3.0 * inv_r3 * inv_r2;
        let fifteen_inv_r7 = 5.0 * three_inv_r5 * inv_r2;

        let k0 = scale3(inv_r3, r);
        let mut b_vec = cross3(m0, k0);
        for (a, &m1_a) in m1.iter().enumerate() {
            let s = three_inv_r5 * r[a];
            let mut dk = [s * r[0], s * r[1], s * r[2]];
            dk[a] -= inv_r3;
            let cp = cross3(m1_a, dk);
            b_vec[0] += cp[0];
            b_vec[1] += cp[1];
            b_vec[2] += cp[2];
        }
        for (p, &(a, b)) in SYM_PAIRS.iter().enumerate() {
            let s15 = fifteen_inv_r7 * r[a] * r[b];
            let dab = if a == b { three_inv_r5 } else { 0.0 };
            let mut d2k = [
                (s15 - dab) * r[0],
                (s15 - dab) * r[1],
                (s15 - dab) * r[2],
            ];
            d2k[a] -= three_inv_r5 * r[b];
            d2k[b] -= three_inv_r5 * r[a];
            let cp = cross3(m2[p], d2k);
            b_vec[0] += cp[0];
            b_vec[1] += cp[1];
            b_vec[2] += cp[2];
        }
        for &(ch_idx, proj) in &g.projections {
            sec_fluxes[ch_idx] += dot3(b_vec, proj);
        }
    }
}

#[inline]
fn accum_moments(m0: &mut [f64; 3], m1: &mut [[f64; 3]; 3], m2: &mut [[f64; 3]; 6], dy: [f64; 3], j: [f64; 3]) {
    *m0 = add3(*m0, j);
    for a in 0..3 {
        m1[a] = add3(m1[a], scale3(dy[a], j));
    }
    let w2 = [
        0.5 * dy[0] * dy[0],
        dy[0] * dy[1],
        dy[0] * dy[2],
        0.5 * dy[1] * dy[1],
        dy[1] * dy[2],
        0.5 * dy[2] * dy[2],
    ];
    for p in 0..6 {
        m2[p] = add3(m2[p], scale3(w2[p], j));
    }
}

/// Exact `local_subtraction` MEG secondary field post-processing (`fluxFromPatch` +
/// `fluxFromTransition` + `fluxFromDomainBoundary`), matching `DUNEuro`'s
/// `LocalSubtractionSourceModel::postProcessMEG`.
///
/// Adds the local subtraction correction directly onto `sec_fluxes` (`len == n_ch`).
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "3-part local subtraction MEG post-processing: patch, transition, domain boundary"
)]
pub fn post_process_meg_local_subtraction(
    mesh: &TetMesh,
    adj: &MeshAdjacency,
    sigmas: &BTreeMap<u16, f64>,
    tet_id: usize,
    dip_pos: [f64; 3],
    dip_mom: [f64; 3],
    cfg: LocalSubConfig,
    coil_groups: &[MegCoilGroup],
    sec_fluxes: &mut [f64],
) {
    let patch = build_local_sub_patch(mesh, adj, sigmas, tet_id, cfg);
    let sigma_inf = patch.sigma_inf;

    // 1. fluxFromPatch: integral_{patch} ((sigma - sigma_inf) grad u_inf) x (x_c - y)/|x_c - y|^3 · v dV
    // (Identically zero whenever cfg.restrict == true!)
    if !cfg.restrict {
        for &t in &patch.patch_vec {
            let tu = usize::try_from(t).unwrap_or(0);
            let sig_corr = sigmas[&mesh.tags[tu]] - sigma_inf;
            if sig_corr.abs() <= 1e-15 {
                continue;
            }
            let tv = mesh.tets[tu];
            let verts = [
                mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
                mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
                mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
                mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
            ];
            // Check distance / edge ratio; subdivide close tets to match DUNEuro adaptive order 8-14
            let cent = [
                0.25 * (verts[0][0] + verts[1][0] + verts[2][0] + verts[3][0]),
                0.25 * (verts[0][1] + verts[1][1] + verts[2][1] + verts[3][1]),
                0.25 * (verts[0][2] + verts[1][2] + verts[2][2] + verts[3][2]),
            ];
            let dc = sub3(cent, dip_pos);
            let d2 = dot3(dc, dc);
            let mut h2 = 0.0_f64;
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let e = sub3(verts[i], verts[j]);
                    h2 = h2.max(dot3(e, e));
                }
            }
            let sub_tets: Vec<[[f64; 3]; 4]> = if d2 < 2.25 * h2 {
                // 2 levels of refinement for adjacent inhomogeneous tets (64 sub-tets x 14-pt)
                let lvl1 = subdivide_tet_8(verts);
                let mut all = Vec::with_capacity(64);
                for st in lvl1 {
                    all.extend_from_slice(&subdivide_tet_8(st));
                }
                all
            } else {
                subdivide_tet_8(verts).to_vec()
            };
            let use_multipole = coil_groups.iter().all(|g| {
                let dr = sub3(g.pos, cent);
                dot3(dr, dr) >= 25.0 * h2
            });
            if use_multipole {
                let mut m0 = [0.0; 3];
                let mut m1 = [[0.0; 3]; 3];
                let mut m2 = [[0.0; 3]; 6];
                for st in sub_tets {
                    let (vol, _) = tet_volume_and_grads(st);
                    for &(lam, w) in &TET_Q5 {
                        let y = eval_tet_bary(st, lam);
                        let gu = grad_u_infinity(y, dip_pos, dip_mom, sigma_inf);
                        let j_vec = scale3(sig_corr * vol * w, gu);
                        accum_moments(&mut m0, &mut m1, &mut m2, sub3(y, cent), j_vec);
                    }
                }
                accumulate_tet_multipole_to_coils(cent, m0, m1, m2, coil_groups, sec_fluxes);
            } else {
                for st in sub_tets {
                    let (vol, _) = tet_volume_and_grads(st);
                    for &(lam, w) in &TET_Q5 {
                        let y = eval_tet_bary(st, lam);
                        let gu = grad_u_infinity(y, dip_pos, dip_mom, sigma_inf);
                        let j_vec = scale3(sig_corr * vol * w, gu);
                        for g in coil_groups {
                            let kern = r_over_r3(g.pos, y);
                            let cp = cross3(j_vec, kern);
                            for &(ch_idx, proj) in &g.projections {
                                sec_fluxes[ch_idx] += dot3(cp, proj);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. fluxFromTransition: integral_{trans} ((sigma - sigma_inf) grad(chi * u_inf)) x (x_c - y)/|x_c - y|^3 · v dV
    // Uses adaptive near-dipole sub-tetrahedral refinement when the transition element lies close to the
    // dipole singularity (d < 2h, e.g. ultra-shallow cortical dipoles under restrict=true).
    for &t in &patch.trans_vec {
        let tu = usize::try_from(t).unwrap_or(0);
        let sig_corr = sigmas[&mesh.tags[tu]] - sigma_inf;
        if sig_corr.abs() <= 1e-15 {
            continue;
        }
        let tv = mesh.tets[tu];
        let verts = [
            mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
        ];
        let (parent_vol, grads) = tet_volume_and_grads(verts);
        let chi_t = [
            if patch.chi_verts.contains(&tv[0]) { 1.0 } else { 0.0 },
            if patch.chi_verts.contains(&tv[1]) { 1.0 } else { 0.0 },
            if patch.chi_verts.contains(&tv[2]) { 1.0 } else { 0.0 },
            if patch.chi_verts.contains(&tv[3]) { 1.0 } else { 0.0 },
        ];
        let mut grad_chi = [0.0; 3];
        for a in 0..4 {
            grad_chi = add3(grad_chi, scale3(chi_t[a], grads[a]));
        }
        let cent = [
            0.25 * (verts[0][0] + verts[1][0] + verts[2][0] + verts[3][0]),
            0.25 * (verts[0][1] + verts[1][1] + verts[2][1] + verts[3][1]),
            0.25 * (verts[0][2] + verts[1][2] + verts[2][2] + verts[3][2]),
        ];
        let dc = sub3(cent, dip_pos);
        let d2 = dot3(dc, dc);
        let mut h2 = 0.0_f64;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let e = sub3(verts[i], verts[j]);
                h2 = h2.max(dot3(e, e));
            }
        }
        // Build sub-tet list (1, 8, or 64 sub-tets depending on dipole-to-element distance ratio)
        let sub_tets: Vec<[[f64; 3]; 4]> = if d2 < 2.25 * h2 {
            let lvl1 = subdivide_tet_8(verts);
            let mut all = Vec::with_capacity(64);
            for st in lvl1 {
                all.extend_from_slice(&subdivide_tet_8(st));
            }
            all
        } else if d2 < 9.0 * h2 {
            subdivide_tet_8(verts).to_vec()
        } else {
            vec![verts]
        };
        let sub_vol = parent_vol / f64::from(u32::try_from(sub_tets.len()).unwrap_or(1));
        let use_multipole = coil_groups.iter().all(|g| {
            let dr = sub3(g.pos, cent);
            dot3(dr, dr) >= 25.0 * h2
        });
        if use_multipole {
            let mut m0 = [0.0; 3];
            let mut m1 = [[0.0; 3]; 3];
            let mut m2 = [[0.0; 3]; 6];
            for st in sub_tets {
                for &(lam, w) in &TET_Q5 {
                    let y = eval_tet_bary(st, lam);
                    let chi_y = chi_t[0] + dot3(grad_chi, sub3(y, verts[0]));
                    let u_y = u_infinity(y, dip_pos, dip_mom, sigma_inf);
                    let gu_y = grad_u_infinity(y, dip_pos, dip_mom, sigma_inf);
                    let g_chi_u = add3(scale3(u_y, grad_chi), scale3(chi_y, gu_y));
                    let j_vec = scale3(sig_corr * sub_vol * w, g_chi_u);
                    accum_moments(&mut m0, &mut m1, &mut m2, sub3(y, cent), j_vec);
                }
            }
            accumulate_tet_multipole_to_coils(cent, m0, m1, m2, coil_groups, sec_fluxes);
        } else {
            for st in sub_tets {
                for &(lam, w) in &TET_Q5 {
                    let y = eval_tet_bary(st, lam);
                    // Evaluate linear P1 chi(y) directly via chi(v0) + <grad_chi, y - v0> (exact on any sub-tet!)
                    let chi_y = chi_t[0] + dot3(grad_chi, sub3(y, verts[0]));
                    let u_y = u_infinity(y, dip_pos, dip_mom, sigma_inf);
                    let gu_y = grad_u_infinity(y, dip_pos, dip_mom, sigma_inf);
                    let g_chi_u = add3(scale3(u_y, grad_chi), scale3(chi_y, gu_y));
                    let j_vec = scale3(sig_corr * sub_vol * w, g_chi_u);
                    for g in coil_groups {
                        let kern = r_over_r3(g.pos, y);
                        let cp = cross3(j_vec, kern);
                        for &(ch_idx, proj) in &g.projections {
                            sec_fluxes[ch_idx] += dot3(cp, proj);
                        }
                    }
                }
            }
        }
    }

    // 3. fluxFromDomainBoundary: integral_{dOmega cap (patch U trans)} sigma_inf * chi * u_inf * (eta x (x_c - y)/|x_c - y|^3) · v dS
    for &t in patch.patch_vec.iter().chain(patch.trans_vec.iter()) {
        let tu = usize::try_from(t).unwrap_or(0);
        let tv = mesh.tets[tu];
        let verts = [
            mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
        ];
        for &(i0, i1, i2, i_opp) in &TET_FACES {
            let va = tv[i0];
            let vb = tv[i1];
            let vc = tv[i2];
            if adj.face_neighbor(mesh, t, va, vb, vc).is_some() {
                continue;
            }
            let c0 = if patch.chi_verts.contains(&va) { 1.0 } else { 0.0 };
            let c1 = if patch.chi_verts.contains(&vb) { 1.0 } else { 0.0 };
            let c2 = if patch.chi_verts.contains(&vc) { 1.0 } else { 0.0 };
            if c0 + c1 + c2 == 0.0 {
                continue;
            }
            let corners = [verts[i0], verts[i1], verts[i2]];
            let (eta, area) = face_outer_normal(verts[i0], verts[i1], verts[i2], verts[i_opp]);
            for &(lam, w) in &TRI_Q6 {
                let y = eval_tri_bary(corners, lam);
                let chi_y = lam[0] * c0 + lam[1] * c1 + lam[2] * c2;
                let u_y = u_infinity(y, dip_pos, dip_mom, sigma_inf);
                let coeff = sigma_inf * chi_y * u_y * area * w;
                for g in coil_groups {
                    let kern = r_over_r3(g.pos, y);
                    let cp = cross3(eta, kern);
                    for &(ch_idx, proj) in &g.projections {
                        sec_fluxes[ch_idx] += coeff * dot3(cp, proj);
                    }
                }
            }
        }
    }
    let _ = p1_tet_gradients;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn factorial(n: usize) -> f64 {
        (1..=n).fold(1.0_f64, |acc, k| acc * f64::from(u32::try_from(k).unwrap_or(1)))
    }

    #[test]
    fn quadrature_exactness_tet_deg5_and_tri_deg6() {
        // Verify all 56 monomials x^i y^j z^k with i+j+k <= 5 on unit reference tet
        let mut max_tet_err = 0.0_f64;
        for deg in 0..=5 {
            for i in 0..=deg {
                for j in 0..=(deg - i) {
                    let k = deg - i - j;
                    let exact = 6.0 * factorial(i) * factorial(j) * factorial(k)
                        / factorial(deg + 3);
                    let approx: f64 = TET_Q5
                        .iter()
                        .map(|&(lam, w)| {
                            w * lam[1].powi(i32::try_from(i).unwrap_or(0))
                                * lam[2].powi(i32::try_from(j).unwrap_or(0))
                                * lam[3].powi(i32::try_from(k).unwrap_or(0))
                        })
                        .sum();
                    max_tet_err = max_tet_err.max((approx - exact).abs());
                }
            }
        }
        assert!(max_tet_err < 1e-14, "TET_Q5 max error = {max_tet_err}");

        // Verify all 28 monomials x^i y^j with i+j <= 6 on unit reference triangle
        let mut max_tri_err = 0.0_f64;
        for deg in 0..=6 {
            for i in 0..=deg {
                let j = deg - i;
                let exact = 2.0 * factorial(i) * factorial(j) / factorial(deg + 2);
                let approx: f64 = TRI_Q6
                    .iter()
                    .map(|&(lam, w)| {
                        w * lam[1].powi(i32::try_from(i).unwrap_or(0))
                            * lam[2].powi(i32::try_from(j).unwrap_or(0))
                    })
                    .sum();
                max_tri_err = max_tri_err.max((approx - exact).abs());
            }
        }
        assert!(max_tri_err < 1e-14, "TRI_Q6 max error = {max_tri_err}");
    }

    #[test]
    fn meg_secondary_rhs_zero_sum_and_additive_by_tissue() {
        // 2x2x2 cube mesh with 2 tissue compartments
        let mut nodes = Vec::new();
        for iz in 0..3_u32 {
            for iy in 0..3_u32 {
                for ix in 0..3_u32 {
                    nodes.push([f64::from(ix), f64::from(iy), f64::from(iz)]);
                }
            }
        }
        let vid = |ix: u32, iy: u32, iz: u32| -> u32 { iz * 9 + iy * 3 + ix };
        let mut tets = Vec::new();
        let mut tags = Vec::new();
        for iz in 0..2_u32 {
            for iy in 0..2_u32 {
                for ix in 0..2_u32 {
                    let p000 = vid(ix, iy, iz);
                    let p100 = vid(ix + 1, iy, iz);
                    let p010 = vid(ix, iy + 1, iz);
                    let p110 = vid(ix + 1, iy + 1, iz);
                    let p001 = vid(ix, iy, iz + 1);
                    let p101 = vid(ix + 1, iy, iz + 1);
                    let p011 = vid(ix, iy + 1, iz + 1);
                    let p111 = vid(ix + 1, iy + 1, iz + 1);
                    let tag = if iz == 1 { 2_u16 } else { 1_u16 };
                    for tet in [
                        [p000, p100, p110, p111],
                        [p000, p110, p010, p111],
                        [p000, p010, p011, p111],
                        [p000, p011, p001, p111],
                        [p000, p001, p101, p111],
                        [p000, p101, p100, p111],
                    ] {
                        tets.push(tet);
                        tags.push(tag);
                    }
                }
            }
        }
        let mesh = TetMesh { nodes, tets, tags };
        let sigmas = BTreeMap::from([(1_u16, 0.33), (2_u16, 1.79)]);
        let groups = vec![MegCoilGroup {
            pos: [1.0, 1.2, 5.5],
            projections: vec![
                (0, [1.0, 0.0, 0.0]),
                (1, [0.0, 1.0, 0.0]),
                (2, [0.0, 0.0, 1.0]),
            ],
        }];

        let full = assemble_meg_secondary_rhs_batch(&mesh, &sigmas, &groups, MegQuadOrder::Order5, None, 2);
        let u1 = assemble_meg_secondary_rhs_batch(&mesh, &sigmas, &groups, MegQuadOrder::Order5, Some(1), 2);
        let u2 = assemble_meg_secondary_rhs_batch(&mesh, &sigmas, &groups, MegQuadOrder::Order5, Some(2), 2);

        for c in 0..3 {
            let s_vec = &full[c].1;
            let sum_s: f64 = s_vec.iter().sum();
            let l1_s: f64 = s_vec.iter().map(|v| v.abs()).sum();
            assert!(l1_s > 0.0 && sum_s.abs() / l1_s < 1e-14, "ch {c} nonzero sum {sum_s}");

            let mut max_add_err = 0.0_f64;
            for (i, &sv) in s_vec.iter().enumerate() {
                let recon = 0.33 * u1[c].1[i] + 1.79 * u2[c].1[i];
                max_add_err = max_add_err.max((sv - recon).abs());
            }
            assert!(max_add_err / l1_s < 1e-14, "ch {c} additivity err {max_add_err}");
        }
    }

    #[test]
    fn primary_biot_savart_radial_dipole_silent() {
        let dip_pos = [12.0, -7.0, 35.0];
        let dip_mom = [2.5 * dip_pos[0], 2.5 * dip_pos[1], 2.5 * dip_pos[2]]; // radial!
        let coil_pos = [65.0, 40.0, 50.0];
        let r_hat = scale3(1.0 / norm3(coil_pos), coil_pos);
        let groups = vec![MegCoilGroup {
            pos: coil_pos,
            projections: vec![(0, r_hat)],
        }];
        let b = primary_biot_savart_channels(dip_pos, dip_mom, &groups, 1);
        assert!(b[0].abs() < 1e-15, "radial dipole gave nonzero radial B_prim: {}", b[0]);
    }

    #[test]
    fn tet_multipole_matches_direct_biot_savart_quadrature() {
        let verts = [
            [10.0, 20.0, 30.0],
            [11.5, 20.2, 30.1],
            [10.1, 21.4, 30.3],
            [10.3, 20.1, 31.6],
        ];
        let cent = [
            0.25 * (verts[0][0] + verts[1][0] + verts[2][0] + verts[3][0]),
            0.25 * (verts[0][1] + verts[1][1] + verts[2][1] + verts[3][1]),
            0.25 * (verts[0][2] + verts[1][2] + verts[2][2] + verts[3][2]),
        ];
        let (vol, _) = tet_volume_and_grads(verts);
        let dip_pos = [8.5, 19.0, 29.2];
        let dip_mom = [0.6, -0.5, 0.7];
        let groups = vec![MegCoilGroup {
            pos: [26.0, 34.0, 48.0], // ~27 mm from tet (~17h)
            projections: vec![
                (0, [1.0, 0.0, 0.0]),
                (1, [0.0, 1.0, 0.0]),
                (2, [0.0, 0.0, 1.0]),
            ],
        }];

        let mut direct = [0.0_f64; 3];
        let mut m0 = [0.0; 3];
        let mut m1 = [[0.0; 3]; 3];
        let mut m2 = [[0.0; 3]; 6];
        for &(lam, w) in &TET_Q5 {
            let y = eval_tet_bary(verts, lam);
            let j_vec = scale3(vol * w, grad_u_infinity(y, dip_pos, dip_mom, 0.33));
            accum_moments(&mut m0, &mut m1, &mut m2, sub3(y, cent), j_vec);
            let cp = cross3(j_vec, r_over_r3(groups[0].pos, y));
            for &(ch, proj) in &groups[0].projections {
                direct[ch] += dot3(cp, proj);
            }
        }
        let mut multi = [0.0_f64; 3];
        accumulate_tet_multipole_to_coils(cent, m0, m1, m2, &groups, &mut multi);
        let n_ref = (direct[0] * direct[0] + direct[1] * direct[1] + direct[2] * direct[2]).sqrt();
        let n_err = ((direct[0] - multi[0]).powi(2)
            + (direct[1] - multi[1]).powi(2)
            + (direct[2] - multi[2]).powi(2))
        .sqrt();
        assert!(
            n_err / n_ref < 1e-5,
            "multipole rel err {} too high (direct={direct:?}, multi={multi:?})",
            n_err / n_ref
        );
    }
}
