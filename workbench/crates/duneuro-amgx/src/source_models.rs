//! Pure-Rust P1 bioelectromagnetic dipole source models (`partial_integration` & analytical
//! closed-form `local_subtraction` per Höltershinken, Engwer & Wolters, *SIAM J. Sci. Comput.* 2025).
//!
//! Zero external dependencies, zero `unsafe`, 100% deterministic, parallel across dipoles,
//! and memory-compact enough to assemble full-cortex `local_subtraction` lead fields on
//! `34.66M`-tet meshes (`SimNIBS ernie_refined.msh`) where DUNE `UGGrid` exhausts host RAM.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashSet};
use std::f64::consts::PI;

use crate::p1_fem::TetMesh;

/// Compact vertex-to-tetrahedron CSR incidence for fast O(1) patch BFS on 35M-tet meshes.
#[derive(Debug, Clone)]
pub struct MeshAdjacency {
    /// Row pointers of length `n_nodes + 1`.
    pub v2t_ptr: Vec<u32>,
    /// Incident tetrahedron indices of length `4 * n_tets`.
    pub v2t_idx: Vec<u32>,
}

impl MeshAdjacency {
    /// Build compact vertex-to-tet CSR incidence (`4 * n_tets` u32 entries).
    pub fn build(mesh: &TetMesh) -> Self {
        let n_nodes = mesh.nodes.len();
        let mut counts = vec![0_u32; n_nodes];
        for tet in &mesh.tets {
            for &v in tet {
                counts[usize::try_from(v).unwrap_or(0)] += 1;
            }
        }
        let mut v2t_ptr = Vec::with_capacity(n_nodes + 1);
        let mut acc = 0_u32;
        v2t_ptr.push(0);
        for &c in &counts {
            acc += c;
            v2t_ptr.push(acc);
        }
        let mut v2t_idx = vec![0_u32; usize::try_from(acc).unwrap_or(0)];
        let mut cursor = v2t_ptr[..n_nodes].to_vec();
        for (tid, tet) in mesh.tets.iter().enumerate() {
            let tid_u = u32::try_from(tid).unwrap_or(u32::MAX);
            for &v in tet {
                let vi = usize::try_from(v).unwrap_or(0);
                let pos = usize::try_from(cursor[vi]).unwrap_or(0);
                v2t_idx[pos] = tid_u;
                cursor[vi] += 1;
            }
        }
        Self { v2t_ptr, v2t_idx }
    }

    /// Slice of tetrahedron indices incident to vertex `v`.
    #[inline]
    pub fn tets_of_vertex(&self, v: u32) -> &[u32] {
        let vi = usize::try_from(v).unwrap_or(0);
        let s = usize::try_from(self.v2t_ptr[vi]).unwrap_or(0);
        let e = usize::try_from(self.v2t_ptr[vi + 1]).unwrap_or(0);
        &self.v2t_idx[s..e]
    }

    /// Find the neighbor tetrahedron sharing face `(a, b, c)` with `tid` (or `None` on boundary).
    pub fn face_neighbor(&self, mesh: &TetMesh, tid: u32, a: u32, b: u32, c: u32) -> Option<u32> {
        // Iterate over the smallest vertex incidence list for speed.
        let la = self.tets_of_vertex(a);
        let lb = self.tets_of_vertex(b);
        let lc = self.tets_of_vertex(c);
        let list = if la.len() <= lb.len() && la.len() <= lc.len() {
            la
        } else if lb.len() <= lc.len() {
            lb
        } else {
            lc
        };
        for &cand in list {
            if cand == tid {
                continue;
            }
            let tv = mesh.tets[usize::try_from(cand).unwrap_or(0)];
            if tv.contains(&a) && tv.contains(&b) && tv.contains(&c) {
                return Some(cand);
            }
        }
        None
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

/// Exact P1 basis function gradients `grad phi_k` (k = 0..4) on a tetrahedron.
pub fn p1_tet_gradients(verts: [[f64; 3]; 4]) -> [[f64; 3]; 4] {
    let e1 = sub3(verts[1], verts[0]);
    let e2 = sub3(verts[2], verts[0]);
    let e3 = sub3(verts[3], verts[0]);
    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let det6 = dot3(e1, c23);
    let inv = 1.0 / det6;
    let g1 = scale3(inv, c23);
    let g2 = scale3(inv, c31);
    let g3 = scale3(inv, c12);
    let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
    [g0, g1, g2, g3]
}

/// Exact closed-form analytical triangle integrals for 3D P1 Local Subtraction
/// (Graglia / Wilton / Höltershinken SISC 2025).
#[derive(Debug, Clone)]
struct AnalyticTriangle {
    corners: [[f64; 3]; 3],
    edge_dirs: [[f64; 3]; 3],
    edge_lens: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    w_axis: [f64; 3],
    edge_normals: [[f64; 3]; 3],
    u3: f64,
    v3: f64,
    // Dipole-bound coordinates
    u0: f64,
    v0: f64,
    w0: f64,
    sign_w0: f64,
    t_dist: [f64; 3],
    gamma_minus: [f64; 3],
    gamma_plus: [f64; 3],
    r0: [f64; 3],
    r_minus: [f64; 3],
    r_plus: [f64; 3],
    dip_mom: [f64; 3],
}

impl AnalyticTriangle {
    fn new(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3], dip_pos: [f64; 3], dip_mom: [f64; 3]) -> Self {
        let corners = [c0, c1, c2];
        let mut edge_dirs = [[0.0; 3]; 3];
        let mut edge_lens = [0.0; 3];
        for i in 0..3 {
            let diff = sub3(corners[(i + 2) % 3], corners[(i + 1) % 3]);
            let len = norm3(diff);
            edge_lens[i] = len;
            edge_dirs[i] = scale3(1.0 / len, diff);
        }
        let u_axis = edge_dirs[2];
        let w_raw = cross3(edge_dirs[0], edge_dirs[1]);
        let w_axis = scale3(1.0 / norm3(w_raw), w_raw);
        let v_axis = cross3(w_axis, u_axis);
        let mut edge_normals = [[0.0; 3]; 3];
        for i in 0..3 {
            edge_normals[i] = cross3(edge_dirs[i], w_axis);
        }
        let u3 = -edge_lens[1] * dot3(u_axis, edge_dirs[1]);
        let v3 = -edge_lens[1] * dot3(v_axis, edge_dirs[1]);

        let rel = sub3(dip_pos, corners[0]);
        let u0 = dot3(u_axis, rel);
        let v0 = dot3(v_axis, rel);
        let w0 = -dot3(w_axis, rel);
        let sign_w0 = if w0 > 0.0 {
            1.0
        } else if w0 < 0.0 {
            -1.0
        } else {
            0.0
        };

        let t_dist = [
            (v0 * (u3 - edge_lens[2]) + v3 * (edge_lens[2] - u0)) / edge_lens[0],
            (u0 * v3 - v0 * u3) / edge_lens[1],
            v0,
        ];
        let gamma_minus = [
            -((edge_lens[2] - u0) * (edge_lens[2] - u3) + v0 * v3) / edge_lens[0],
            -(u3 * (u3 - u0) + v3 * (v3 - v0)) / edge_lens[1],
            -u0,
        ];
        let gamma_plus = [
            ((u3 - u0) * (u3 - edge_lens[2]) + v3 * (v3 - v0)) / edge_lens[0],
            (u0 * u3 + v0 * v3) / edge_lens[1],
            edge_lens[2] - u0,
        ];
        let r0 = [
            w0.hypot(t_dist[0]),
            w0.hypot(t_dist[1]),
            w0.hypot(t_dist[2]),
        ];
        let r_m0 = ((edge_lens[2] - u0).powi(2) + v0 * v0 + w0 * w0).sqrt();
        let r_m1 = ((u3 - u0).powi(2) + (v3 - v0).powi(2) + w0 * w0).sqrt();
        let r_m2 = (u0 * u0 + v0 * v0 + w0 * w0).sqrt();
        let r_minus = [r_m0, r_m1, r_m2];
        let r_plus = [r_m1, r_m2, r_m0];

        Self {
            corners,
            edge_dirs,
            edge_lens,
            u_axis,
            v_axis,
            w_axis,
            edge_normals,
            u3,
            v3,
            u0,
            v0,
            w0,
            sign_w0,
            t_dist,
            gamma_minus,
            gamma_plus,
            r0,
            r_minus,
            r_plus,
            dip_mom,
        }
    }

    #[inline]
    fn perim_eps(&self) -> f64 {
        100.0 * (self.edge_lens[0] + self.edge_lens[1] + self.edge_lens[2]) * f64::EPSILON
    }

    fn log_f(&self) -> [f64; 3] {
        std::array::from_fn(|i| {
            if self.gamma_minus[i] > 0.0 {
                ((self.r_plus[i] + self.gamma_plus[i]) / (self.r_minus[i] + self.gamma_minus[i])).ln()
            } else {
                ((self.r_minus[i] - self.gamma_minus[i]) / (self.r_plus[i] - self.gamma_plus[i])).ln()
            }
        })
    }

    fn solid_betas(&self) -> [f64; 3] {
        let aw0 = self.w0.abs();
        std::array::from_fn(|i| {
            let r0_sq = self.r0[i] * self.r0[i];
            ((self.t_dist[i] * self.gamma_plus[i]) / (r0_sq + aw0 * self.r_plus[i])).atan()
                - ((self.t_dist[i] * self.gamma_minus[i]) / (r0_sq + aw0 * self.r_minus[i])).atan()
        })
    }

    fn ansatz_transform(&self) -> [[f64; 3]; 3] {
        let l2 = self.edge_lens[2];
        [
            [1.0, 0.0, 0.0],
            [-1.0 / l2, 1.0 / l2, 0.0],
            [(self.u3 / l2 - 1.0) / self.v3, -self.u3 / (l2 * self.v3), 1.0 / self.v3],
        ]
    }

    /// Exact `\int_F <M, x - x_0> / |x - x_0|^3 dS` (used in `lambda_patch_volume`).
    fn patch_factor(&self) -> f64 {
        let f = self.log_f();
        let mut rhs = [0.0; 3];
        if self.w0.abs() > self.perim_eps() {
            let beta = self.solid_betas();
            rhs = add3(rhs, scale3(self.sign_w0 * (beta[0] + beta[1] + beta[2]), self.w_axis));
        }
        for (&fj, &mj) in f.iter().zip(&self.edge_normals) {
            rhs = sub3(rhs, scale3(fj, mj));
        }
        dot3(self.dip_mom, rhs)
    }

    /// Exact `\int_F <sigma_inf grad(u_inf), eta> phi_k dS` for k = 0..3 (`lambda_patch_boundary`).
    fn surface_integral(&self, outer_normal: [f64; 3]) -> [f64; 3] {
        let f = self.log_f();
        let beta = self.solid_betas();
        let eps = self.perim_eps();
        let r_s: [f64; 3] = std::array::from_fn(|i| {
            if self.r0[i].abs() > eps {
                (self.gamma_plus[i] / self.r_plus[i] - self.gamma_minus[i] / self.r_minus[i])
                    / (self.r0[i] * self.r0[i])
            } else {
                let gp = self.gamma_plus[i];
                let gm = self.gamma_minus[i];
                let rp = self.r_plus[i];
                let rm = self.r_minus[i];
                ((gp * gp - gm * gm) / (rp * rp * rm * rm)) / (gp / rp + gm / rm)
            }
        });
        let r_d: [f64; 3] = std::array::from_fn(|i| 1.0 / self.r_minus[i] - 1.0 / self.r_plus[i]);

        let mut rhs0 = [0.0; 3];
        for (i, &rsi) in r_s.iter().enumerate() {
            let term = sub3(scale3(self.w0, self.edge_normals[i]), scale3(self.t_dist[i], self.w_axis));
            rhs0 = add3(rhs0, scale3(rsi, term));
        }
        let i0 = dot3(self.dip_mom, rhs0);

        let mut rhs_u = [0.0; 3];
        let mut rhs_v = [0.0; 3];
        for i in 0..3 {
            let help = add3(
                scale3(r_d[i], self.edge_dirs[i]),
                scale3(self.t_dist[i] * r_s[i], self.edge_normals[i]),
            );
            rhs_u = add3(rhs_u, scale3(dot3(help, self.u_axis), self.edge_normals[i]));
            rhs_v = add3(rhs_v, scale3(dot3(help, self.v_axis), self.edge_normals[i]));
        }
        rhs_u = scale3(self.w0, rhs_u);
        rhs_v = scale3(self.w0, rhs_v);

        let beta_tot = if self.w0.abs() > eps {
            beta[0] + beta[1] + beta[2]
        } else {
            0.0
        };
        let factor = -self.sign_w0 * beta_tot;
        rhs_u = add3(rhs_u, scale3(factor, self.u_axis));
        rhs_v = add3(rhs_v, scale3(factor, self.v_axis));

        let mut help2 = [0.0; 3];
        for i in 0..3 {
            help2 = add3(help2, scale3(r_s[i] * self.w0 * self.w0 - f[i], self.edge_normals[i]));
        }
        rhs_u = add3(rhs_u, scale3(dot3(self.u_axis, help2), self.w_axis));
        rhs_v = add3(rhs_v, scale3(dot3(self.v_axis, help2), self.w_axis));

        let iu = dot3(self.dip_mom, rhs_u);
        let iv = dot3(self.dip_mom, rhs_v);

        let at = self.ansatz_transform();
        let nodal_at_dip = add3(at[0], add3(scale3(self.u0, at[1]), scale3(self.v0, at[2])));
        let inv4pi = 1.0 / (4.0 * PI);
        let mut res = scale3(
            inv4pi,
            add3(
                scale3(i0, nodal_at_dip),
                add3(scale3(iu, at[1]), scale3(iv, at[2])),
            ),
        );
        if dot3(outer_normal, self.w_axis) < 0.0 {
            res = scale3(-1.0, res);
        }
        let _ = self.corners;
        res
    }

    /// Exact `\int_F chi(x) <M, x - x_0> / |x - x_0|^3 dS` (`lambda_transition_volume`).
    fn transition_factor(&self, chi_face: [f64; 3]) -> f64 {
        let f = self.log_f();
        let beta = self.solid_betas();
        let beta_tot = beta[0] + beta[1] + beta[2];
        let eps = self.perim_eps();

        let mut t0 = [0.0; 3];
        if self.w0.abs() > eps {
            t0 = add3(t0, scale3(self.sign_w0 * beta_tot, self.w_axis));
        }
        for (&fi, &mi) in f.iter().zip(&self.edge_normals) {
            t0 = sub3(t0, scale3(fi, mi));
        }

        let mut tu = [0.0; 3];
        let mut tv = [0.0; 3];
        for (i, &fi) in f.iter().enumerate() {
            let vh = sub3(
                scale3(fi * self.t_dist[i], self.edge_dirs[i]),
                scale3(self.r_plus[i] - self.r_minus[i], self.edge_normals[i]),
            );
            tu = add3(tu, scale3(dot3(self.u_axis, self.edge_dirs[i]), vh));
            tv = add3(tv, scale3(dot3(self.v_axis, self.edge_dirs[i]), vh));
        }
        if self.w0.abs() > eps {
            let aw0 = self.w0.abs();
            tu = sub3(tu, scale3(aw0 * beta_tot, self.u_axis));
            tv = sub3(tv, scale3(aw0 * beta_tot, self.v_axis));
        }

        let mut fu = 0.0;
        let mut fv = 0.0;
        for (&fi, &mi) in f.iter().zip(&self.edge_normals) {
            fu += dot3(self.u_axis, mi) * fi;
            fv += dot3(self.v_axis, mi) * fi;
        }
        tu = sub3(tu, scale3(fu * self.w0, self.w_axis));
        tv = sub3(tv, scale3(fv * self.w0, self.w_axis));

        let at = self.ansatz_transform();
        let nodal_at_dip = add3(at[0], add3(scale3(self.u0, at[1]), scale3(self.v0, at[2])));
        let c0 = dot3(nodal_at_dip, chi_face);
        let c1 = dot3(at[1], chi_face);
        let c2 = dot3(at[2], chi_face);

        let comb = add3(scale3(c0, t0), add3(scale3(c1, tu), scale3(c2, tv)));
        dot3(self.dip_mom, comb)
    }
}

/// Outward unit normal for face `(c0, c1, c2)` of tetrahedron with 4th vertex `opp`.
#[inline]
fn face_outer_normal(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3], opp: [f64; 3]) -> [f64; 3] {
    let raw = cross3(sub3(c1, c0), sub3(c2, c0));
    let inv = 1.0 / norm3(raw);
    let n = scale3(inv, raw);
    if dot3(n, sub3(opp, c0)) > 0.0 {
        scale3(-1.0, n)
    } else {
        n
    }
}

/// Local vertex indices of the 4 triangular faces of a tetrahedron `(f0, f1, f2, opp)`.
const TET_FACES: [(usize, usize, usize, usize); 4] = [
    (0, 1, 2, 3),
    (0, 1, 3, 2),
    (0, 2, 3, 1),
    (1, 2, 3, 0),
];

/// Assemble exact P1 Partial Integration (`partial_integration`) sparse RHS (4 entries).
pub fn assemble_partial_integration_rhs(
    mesh: &TetMesh,
    tet_id: usize,
    moment: [f64; 3],
) -> [(u32, f64); 4] {
    let tv = mesh.tets[tet_id];
    let verts = [
        mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
        mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
        mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
        mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
    ];
    let grads = p1_tet_gradients(verts);
    [
        (tv[0], dot3(moment, grads[0])),
        (tv[1], dot3(moment, grads[1])),
        (tv[2], dot3(moment, grads[2])),
        (tv[3], dot3(moment, grads[3])),
    ]
}

/// Configuration for P1 Local Subtraction patch construction.
#[derive(Debug, Clone, Copy)]
pub struct LocalSubConfig {
    /// Number of vertex-neighbor patch extension layers (`0, 1, 2, 3`).
    pub n_layers: usize,
    /// If `true`, restrict patch to elements with identical conductivity to `tet_id`.
    pub restrict: bool,
}

/// Inner patch and 1-ring transition elements for P1 Local Subtraction.
#[derive(Debug, Clone)]
pub struct LocalSubPatch {
    /// Inner patch tetrahedron indices.
    pub patch_vec: Vec<u32>,
    /// Fast membership set of inner patch tetrahedra.
    pub patch_set: HashSet<u32>,
    /// Vertices with `chi = 1` (all vertices of inner patch tetrahedra).
    pub chi_verts: HashSet<u32>,
    /// Transition tetrahedra (1 vertex ring outside the inner patch).
    pub trans_vec: Vec<u32>,
    /// Source compartment isotropic conductivity `sigma_infinity`.
    pub sigma_inf: f64,
}

/// Build the inner patch, `chi = 1` vertex set, and 1-ring transition region around `tet_id`.
pub fn build_local_sub_patch(
    mesh: &TetMesh,
    adj: &MeshAdjacency,
    sigmas: &BTreeMap<u16, f64>,
    tet_id: usize,
    cfg: LocalSubConfig,
) -> LocalSubPatch {
    let tid0 = u32::try_from(tet_id).unwrap_or(0);
    let tag0 = mesh.tags[tet_id];
    let sigma_inf = sigmas[&tag0];

    let mut patch_vec: Vec<u32> = vec![tid0];
    let mut patch_set: HashSet<u32> = HashSet::with_capacity(64);
    patch_set.insert(tid0);

    for _layer in 0..cfg.n_layers {
        let cur_len = patch_vec.len();
        for idx in 0..cur_len {
            let t = patch_vec[idx];
            let tv = mesh.tets[usize::try_from(t).unwrap_or(0)];
            for &v in &tv {
                for &nb in adj.tets_of_vertex(v) {
                    if patch_set.contains(&nb) {
                        continue;
                    }
                    let nb_u = usize::try_from(nb).unwrap_or(0);
                    if cfg.restrict && (sigmas[&mesh.tags[nb_u]] - sigma_inf).abs() >= 1e-8 {
                        continue;
                    }
                    patch_set.insert(nb);
                    patch_vec.push(nb);
                }
            }
        }
    }

    let mut chi_verts: HashSet<u32> = HashSet::with_capacity(patch_vec.len() * 2);
    for &t in &patch_vec {
        for &v in &mesh.tets[usize::try_from(t).unwrap_or(0)] {
            chi_verts.insert(v);
        }
    }
    let mut trans_set: HashSet<u32> = HashSet::with_capacity(patch_vec.len() * 2);
    let mut trans_vec: Vec<u32> = Vec::with_capacity(patch_vec.len() * 2);
    for &v in &chi_verts {
        for &nb in adj.tets_of_vertex(v) {
            if !patch_set.contains(&nb) && trans_set.insert(nb) {
                trans_vec.push(nb);
            }
        }
    }

    LocalSubPatch {
        patch_vec,
        patch_set,
        chi_verts,
        trans_vec,
        sigma_inf,
    }
}

/// Assemble exact closed-form P1 Local Subtraction (`local_subtraction`, Höltershinken SISC 2025)
/// sparse RHS vector `b` for a dipole `(dip_pos, dip_mom)` inside `tet_id`.
///
/// Matches `DUNEuro`'s `LocalSubtractionSourceModel` with `initialization = "single_element"`,
/// `extensions = ["vertex"] * cfg.n_layers`, and `cfg.restrict` conductivity filter.
pub fn assemble_local_subtraction_rhs(
    mesh: &TetMesh,
    adj: &MeshAdjacency,
    sigmas: &BTreeMap<u16, f64>,
    tet_id: usize,
    dip_pos: [f64; 3],
    dip_mom: [f64; 3],
    cfg: LocalSubConfig,
) -> Vec<(u32, f64)> {
    let LocalSubPatch {
        patch_vec,
        patch_set,
        chi_verts,
        trans_vec,
        sigma_inf,
    } = build_local_sub_patch(mesh, adj, sigmas, tet_id, cfg);

    let mut rhs_map: BTreeMap<u32, f64> = BTreeMap::new();
    let inv_4pi_sig = 1.0 / (4.0 * PI * sigma_inf);

    // 3. Patch volume (only where sigma != sigma_inf) + Patch boundary surface integrals
    for &t in &patch_vec {
        let tu = usize::try_from(t).unwrap_or(0);
        let tv = mesh.tets[tu];
        let verts = [
            mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
        ];
        let sig_t = sigmas[&mesh.tags[tu]];
        let sig_corr = sig_t - sigma_inf;

        // 3a. Inhomogeneous patch volume term (lambda_patch_volume)
        if sig_corr.abs() > 1e-15 {
            let grads = p1_tet_gradients(verts);
            let mut face_sum = [0.0; 3];
            for &(i0, i1, i2, i_opp) in &TET_FACES {
                let eta = face_outer_normal(verts[i0], verts[i1], verts[i2], verts[i_opp]);
                let tri = AnalyticTriangle::new(verts[i0], verts[i1], verts[i2], dip_pos, dip_mom);
                face_sum = add3(face_sum, scale3(tri.patch_factor(), eta));
            }
            let coeff = -sig_corr * inv_4pi_sig;
            for k in 0..4 {
                *rhs_map.entry(tv[k]).or_insert(0.0) += coeff * dot3(grads[k], face_sum);
            }
        }

        // 3b. Patch boundary integral (lambda_patch_boundary): faces exiting patch_set
        for &(i0, i1, i2, i_opp) in &TET_FACES {
            let va = tv[i0];
            let vb = tv[i1];
            let vc = tv[i2];
            let is_exit = match adj.face_neighbor(mesh, t, va, vb, vc) {
                None => true,
                Some(nb) => !patch_set.contains(&nb),
            };
            if is_exit {
                let eta = face_outer_normal(verts[i0], verts[i1], verts[i2], verts[i_opp]);
                let tri = AnalyticTriangle::new(verts[i0], verts[i1], verts[i2], dip_pos, dip_mom);
                let sint = tri.surface_integral(eta);
                *rhs_map.entry(va).or_insert(0.0) -= sint[0];
                *rhs_map.entry(vb).or_insert(0.0) -= sint[1];
                *rhs_map.entry(vc).or_insert(0.0) -= sint[2];
            }
        }
    }

    // 4. Transition volume integral (lambda_transition_volume)
    for &t in &trans_vec {
        let tu = usize::try_from(t).unwrap_or(0);
        let tv = mesh.tets[tu];
        let verts = [
            mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
        ];
        let chi_t = [
            if chi_verts.contains(&tv[0]) { 1.0 } else { 0.0 },
            if chi_verts.contains(&tv[1]) { 1.0 } else { 0.0 },
            if chi_verts.contains(&tv[2]) { 1.0 } else { 0.0 },
            if chi_verts.contains(&tv[3]) { 1.0 } else { 0.0 },
        ];
        let grads = p1_tet_gradients(verts);
        let sig_t = sigmas[&mesh.tags[tu]];
        let mut face_sum = [0.0; 3];
        for &(i0, i1, i2, i_opp) in &TET_FACES {
            let eta = face_outer_normal(verts[i0], verts[i1], verts[i2], verts[i_opp]);
            let tri = AnalyticTriangle::new(verts[i0], verts[i1], verts[i2], dip_pos, dip_mom);
            let tf = tri.transition_factor([chi_t[i0], chi_t[i1], chi_t[i2]]);
            face_sum = add3(face_sum, scale3(tf, eta));
        }
        let coeff = -sig_t * inv_4pi_sig;
        for k in 0..4 {
            *rhs_map.entry(tv[k]).or_insert(0.0) += coeff * dot3(grads[k], face_sum);
        }
    }

    rhs_map.into_iter().filter(|&(_, v)| v != 0.0).collect()
}

/// Affine conductivity decomposition of restricted P1 Local Subtraction RHS:
/// `b(sigma) = b_const + sum_{tag} (sigma[tag] / sigma[dip_tag]) * b_trans[tag]`.
#[derive(Debug, Clone)]
pub struct AffineLocalSubRhs {
    /// Physical tissue tag of the tetrahedron containing the dipole (`sigma_inf = sigma[dip_tag]`).
    pub dip_tag: u16,
    /// Conductivity-independent patch boundary contribution (`lambda_patch_boundary`).
    pub b_const: Vec<(u32, f64)>,
    /// Per-tissue transition volume contributions scaled by `1 / (4 pi)` (multiply by `sigma[tag] / sigma[dip_tag]`).
    pub b_trans_by_tag: BTreeMap<u16, Vec<(u32, f64)>>,
}

/// Assemble exact affine conductivity decomposition for restricted P1 Local Subtraction (`restrict = true`).
///
/// Allows exact `O(1)` re-evaluation of the `local_subtraction` RHS for arbitrary tissue conductivities
/// `sigma` without re-evaluating any triangle integrals — mathematically identical to
/// `assemble_local_subtraction_rhs` whenever `restrict = true`.
#[expect(clippy::too_many_lines, reason = "3-stage affine local subtraction: homogeneous BFS, boundary integral, per-tissue transition integral")]
pub fn assemble_local_subtraction_affine(
    mesh: &TetMesh,
    adj: &MeshAdjacency,
    tet_id: usize,
    dip_pos: [f64; 3],
    dip_mom: [f64; 3],
    n_layers: usize,
) -> AffineLocalSubRhs {
    let tid0 = u32::try_from(tet_id).unwrap_or(0);
    let dip_tag = mesh.tags[tet_id];

    // 1. N-ring homogeneous patch BFS (strictly identical tissue tag)
    let mut patch_vec: Vec<u32> = vec![tid0];
    let mut patch_set: HashSet<u32> = HashSet::with_capacity(64);
    patch_set.insert(tid0);
    for _ in 0..n_layers {
        let cur_len = patch_vec.len();
        for idx in 0..cur_len {
            let t = patch_vec[idx];
            let tv = mesh.tets[usize::try_from(t).unwrap_or(0)];
            for &v in &tv {
                for &nb in adj.tets_of_vertex(v) {
                    if patch_set.contains(&nb) {
                        continue;
                    }
                    let nb_u = usize::try_from(nb).unwrap_or(0);
                    if mesh.tags[nb_u] != dip_tag {
                        continue;
                    }
                    patch_set.insert(nb);
                    patch_vec.push(nb);
                }
            }
        }
    }

    let mut chi_verts: HashSet<u32> = HashSet::with_capacity(patch_vec.len() * 2);
    for &t in &patch_vec {
        for &v in &mesh.tets[usize::try_from(t).unwrap_or(0)] {
            chi_verts.insert(v);
        }
    }
    let mut trans_set: HashSet<u32> = HashSet::with_capacity(patch_vec.len() * 2);
    let mut trans_vec: Vec<u32> = Vec::with_capacity(patch_vec.len() * 2);
    for &v in &chi_verts {
        for &nb in adj.tets_of_vertex(v) {
            if !patch_set.contains(&nb) && trans_set.insert(nb) {
                trans_vec.push(nb);
            }
        }
    }

    // 2. Conductivity-independent patch boundary integral
    let mut const_map: BTreeMap<u32, f64> = BTreeMap::new();
    for &t in &patch_vec {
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
            let is_exit = match adj.face_neighbor(mesh, t, va, vb, vc) {
                None => true,
                Some(nb) => !patch_set.contains(&nb),
            };
            if is_exit {
                let eta = face_outer_normal(verts[i0], verts[i1], verts[i2], verts[i_opp]);
                let tri = AnalyticTriangle::new(verts[i0], verts[i1], verts[i2], dip_pos, dip_mom);
                let sint = tri.surface_integral(eta);
                *const_map.entry(va).or_insert(0.0) -= sint[0];
                *const_map.entry(vb).or_insert(0.0) -= sint[1];
                *const_map.entry(vc).or_insert(0.0) -= sint[2];
            }
        }
    }

    // 3. Per-tissue transition volume integral (factored by sigma[tag] / sigma[dip_tag])
    let inv_4pi = 1.0 / (4.0 * PI);
    let mut trans_maps: BTreeMap<u16, BTreeMap<u32, f64>> = BTreeMap::new();
    for &t in &trans_vec {
        let tu = usize::try_from(t).unwrap_or(0);
        let tv = mesh.tets[tu];
        let verts = [
            mesh.nodes[usize::try_from(tv[0]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[1]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[2]).unwrap_or(0)],
            mesh.nodes[usize::try_from(tv[3]).unwrap_or(0)],
        ];
        let chi_t = [
            if chi_verts.contains(&tv[0]) { 1.0 } else { 0.0 },
            if chi_verts.contains(&tv[1]) { 1.0 } else { 0.0 },
            if chi_verts.contains(&tv[2]) { 1.0 } else { 0.0 },
            if chi_verts.contains(&tv[3]) { 1.0 } else { 0.0 },
        ];
        let grads = p1_tet_gradients(verts);
        let mut face_sum = [0.0; 3];
        for &(i0, i1, i2, i_opp) in &TET_FACES {
            let eta = face_outer_normal(verts[i0], verts[i1], verts[i2], verts[i_opp]);
            let tri = AnalyticTriangle::new(verts[i0], verts[i1], verts[i2], dip_pos, dip_mom);
            let tf = tri.transition_factor([chi_t[i0], chi_t[i1], chi_t[i2]]);
            face_sum = add3(face_sum, scale3(tf, eta));
        }
        let tag_t = mesh.tags[tu];
        let entry_map = trans_maps.entry(tag_t).or_default();
        for k in 0..4 {
            *entry_map.entry(tv[k]).or_insert(0.0) -= inv_4pi * dot3(grads[k], face_sum);
        }
    }

    let b_const = const_map.into_iter().filter(|&(_, v)| v != 0.0).collect();
    let b_trans_by_tag = trans_maps
        .into_iter()
        .map(|(tg, mp)| (tg, mp.into_iter().filter(|&(_, v)| v != 0.0).collect()))
        .collect();

    AffineLocalSubRhs {
        dip_tag,
        b_const,
        b_trans_by_tag,
    }
}

/// Evaluate exact `u_inf(x) = <M, x - x_0> / (4 pi sigma_inf |x - x_0|^3)`.
pub fn u_infinity(x: [f64; 3], dip_pos: [f64; 3], dip_mom: [f64; 3], sigma_inf: f64) -> f64 {
    let d = sub3(x, dip_pos);
    let r2 = dot3(d, d);
    dot3(dip_mom, d) / (4.0 * PI * sigma_inf * r2 * r2.sqrt())
}

/// Evaluate exact `grad_x u_inf(x) = (M / r^3 - 3 <M, d> d / r^5) / (4 pi sigma_inf)`.
pub fn grad_u_infinity(
    x: [f64; 3],
    dip_pos: [f64; 3],
    dip_mom: [f64; 3],
    sigma_inf: f64,
) -> [f64; 3] {
    let d = sub3(x, dip_pos);
    let r2 = dot3(d, d);
    let r = r2.sqrt();
    let r3 = r2 * r;
    let r5 = r3 * r2;
    let md = dot3(dip_mom, d);
    let inv = 1.0 / (4.0 * PI * sigma_inf);
    [
        inv * (dip_mom[0] / r3 - 3.0 * md * d[0] / r5),
        inv * (dip_mom[1] / r3 - 3.0 * md * d[1] / r5),
        inv * (dip_mom[2] / r3 - 3.0 * md * d[2] / r5),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grad_u_inf_sig1(x: [f64; 3], x0: [f64; 3], m: [f64; 3]) -> [f64; 3] {
        // grad_x [ <m, x - x0> / (4 pi |x - x0|^3) ]
        // = (1 / 4pi) [ m / r^3 - 3 <m, d> d / r^5 ]
        let d = sub3(x, x0);
        let r2 = dot3(d, d);
        let r = r2.sqrt();
        let r3 = r2 * r;
        let r5 = r3 * r2;
        let md = dot3(m, d);
        let inv4pi = 1.0 / (4.0 * PI);
        [
            inv4pi * (m[0] / r3 - 3.0 * md * d[0] / r5),
            inv4pi * (m[1] / r3 - 3.0 * md * d[1] / r5),
            inv4pi * (m[2] / r3 - 3.0 * md * d[2] / r5),
        ]
    }

    #[test]
    fn analytic_triangle_matches_high_order_quadrature() {
        let c0 = [0.2, -0.1, 0.3];
        let c1 = [1.5, 0.4, -0.2];
        let c2 = [0.6, 1.3, 0.9];
        let dip_pos = [0.55, 0.35, -0.65];
        let dip_mom = [0.7, -0.4, 1.1];
        let chi_face = [1.0, 0.0, 1.0];

        let e1 = sub3(c1, c0);
        let e2 = sub3(c2, c0);
        let area2 = norm3(cross3(e1, e2));
        let eta = scale3(1.0 / area2, cross3(e1, e2));
        let tri = AnalyticTriangle::new(c0, c1, c2, dip_pos, dip_mom);

        // Midpoint-subdivided triangle quadrature (n = 160 -> 25,600 sub-triangles)
        let n = 160_usize;
        let inv_n = 1.0 / f64::from(u32::try_from(n).unwrap_or(1));
        let sub_area = 0.5 * area2 * inv_n * inv_n;

        let mut q_patch = 0.0;
        let mut q_surf = [0.0; 3];
        let mut q_trans = 0.0;

        let mut eval_pt = |l1: f64, l2: f64| {
            let l0 = 1.0 - l1 - l2;
            let x = [
                l0 * c0[0] + l1 * c1[0] + l2 * c2[0],
                l0 * c0[1] + l1 * c1[1] + l2 * c2[1],
                l0 * c0[2] + l1 * c1[2] + l2 * c2[2],
            ];
            let d = sub3(x, dip_pos);
            let r2 = dot3(d, d);
            let r3 = r2 * r2.sqrt();
            let kern = dot3(dip_mom, d) / r3;
            q_patch += kern * sub_area;
            let chi_x = l0 * chi_face[0] + l1 * chi_face[1] + l2 * chi_face[2];
            q_trans += chi_x * kern * sub_area;
            let gn = dot3(grad_u_inf_sig1(x, dip_pos, dip_mom), eta);
            q_surf[0] += gn * l0 * sub_area;
            q_surf[1] += gn * l1 * sub_area;
            q_surf[2] += gn * l2 * sub_area;
        };

        for i in 0..n {
            for j in 0..(n - i) {
                let fi = f64::from(u32::try_from(i).unwrap_or(0));
                let fj = f64::from(u32::try_from(j).unwrap_or(0));
                eval_pt((fi + 1.0 / 3.0) * inv_n, (fj + 1.0 / 3.0) * inv_n);
                if i + j + 1 < n {
                    eval_pt((fi + 2.0 / 3.0) * inv_n, (fj + 2.0 / 3.0) * inv_n);
                }
            }
        }

        let a_patch = tri.patch_factor();
        let a_surf = tri.surface_integral(eta);
        let a_trans = tri.transition_factor(chi_face);

        assert!(
            (a_patch - q_patch).abs() < 1e-4 * q_patch.abs().max(1.0),
            "patch_factor mismatch: analytic={a_patch} quad={q_patch}"
        );
        for k in 0..3 {
            assert!(
                (a_surf[k] - q_surf[k]).abs() < 1e-4 * q_surf[k].abs().max(1.0),
                "surface_integral[{k}] mismatch: analytic={} quad={}",
                a_surf[k],
                q_surf[k]
            );
        }
        assert!(
            (a_trans - q_trans).abs() < 1e-4 * q_trans.abs().max(1.0),
            "transition_factor mismatch: analytic={a_trans} quad={q_trans}"
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "synthetic cube mesh builder + PI, LSUB, and affine LSUB verification")]
    fn pi_and_lsub_conserve_charge_on_cube_mesh() {
        // Build 3x3x3 structured cube mesh (64 vertices, 162 tets, 2 conductivity layers)
        let mut nodes = Vec::new();
        for iz in 0..4_u32 {
            for iy in 0..4_u32 {
                for ix in 0..4_u32 {
                    nodes.push([f64::from(ix), f64::from(iy), f64::from(iz)]);
                }
            }
        }
        let vid = |ix: u32, iy: u32, iz: u32| -> u32 { iz * 16 + iy * 4 + ix };
        let mut tets = Vec::new();
        let mut tags = Vec::new();
        for iz in 0..3_u32 {
            for iy in 0..3_u32 {
                for ix in 0..3_u32 {
                    let p000 = vid(ix, iy, iz);
                    let p100 = vid(ix + 1, iy, iz);
                    let p010 = vid(ix, iy + 1, iz);
                    let p110 = vid(ix + 1, iy + 1, iz);
                    let p001 = vid(ix, iy, iz + 1);
                    let p101 = vid(ix + 1, iy, iz + 1);
                    let p011 = vid(ix, iy + 1, iz + 1);
                    let p111 = vid(ix + 1, iy + 1, iz + 1);
                    let tag = if iz == 2 { 2_u16 } else { 1_u16 };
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
        let adj = MeshAdjacency::build(&mesh);
        let sigmas = BTreeMap::from([(1_u16, 0.33), (2_u16, 1.79)]);
        // Dipole inside center cell (ix=1, iy=1, iz=1), first tet [p000, p100, p110, p111]
        let center_tid: usize = (9 + 3 + 1) * 6;
        let tv = mesh.tets[center_tid];
        let mut dip_pos = [0.0; 3];
        for &v in &tv {
            let p = mesh.nodes[usize::try_from(v).unwrap_or(0)];
            dip_pos[0] += 0.25 * p[0];
            dip_pos[1] += 0.25 * p[1];
            dip_pos[2] += 0.25 * p[2];
        }
        let dip_mom = [0.3, -0.7, 0.5];

        let pi = assemble_partial_integration_rhs(&mesh, center_tid, dip_mom);
        let pi_sum: f64 = pi.iter().map(|&(_, v)| v).sum();
        let pi_l1: f64 = pi.iter().map(|&(_, v)| v.abs()).sum();
        assert!(pi_sum.abs() / pi_l1 < 1e-14, "PI charge imbalance: {pi_sum}");

        for cfg in [
            LocalSubConfig { n_layers: 0, restrict: true },
            LocalSubConfig { n_layers: 1, restrict: true },
            LocalSubConfig { n_layers: 1, restrict: false },
        ] {
            let rhs = assemble_local_subtraction_rhs(&mesh, &adj, &sigmas, center_tid, dip_pos, dip_mom, cfg);
            let sum: f64 = rhs.iter().map(|&(_, v)| v).sum();
            let l1: f64 = rhs.iter().map(|&(_, v)| v.abs()).sum();
            assert!(
                l1 > 0.0 && sum.abs() / l1 < 1e-13,
                "LSUB {cfg:?} charge imbalance: sum={sum} l1={l1}"
            );
        }

        // Verify affine local subtraction matches direct assembly identically across conductivity changes
        let aff = assemble_local_subtraction_affine(&mesh, &adj, center_tid, dip_pos, dip_mom, 1);
        for sig_test in [
            BTreeMap::from([(1_u16, 0.33), (2_u16, 1.79)]),
            BTreeMap::from([(1_u16, 0.50), (2_u16, 0.005)]),
        ] {
            let direct = assemble_local_subtraction_rhs(
                &mesh,
                &adj,
                &sig_test,
                center_tid,
                dip_pos,
                dip_mom,
                LocalSubConfig { n_layers: 1, restrict: true },
            );
            let mut recon: BTreeMap<u32, f64> = BTreeMap::new();
            for &(v, val) in &aff.b_const {
                *recon.entry(v).or_insert(0.0) += val;
            }
            let sig0 = sig_test[&aff.dip_tag];
            for (&tg, vec_t) in &aff.b_trans_by_tag {
                let ratio = sig_test[&tg] / sig0;
                for &(v, val) in vec_t {
                    *recon.entry(v).or_insert(0.0) += ratio * val;
                }
            }
            let direct_map: BTreeMap<u32, f64> = direct.into_iter().collect();
            let mut max_diff = 0.0_f64;
            let mut max_ref = 0.0_f64;
            for (&v, &dv) in &direct_map {
                let rv = recon.get(&v).copied().unwrap_or(0.0);
                max_diff = max_diff.max((dv - rv).abs());
                max_ref = max_ref.max(dv.abs());
            }
            assert!(
                max_diff / max_ref < 1e-14,
                "affine LSUB mismatch: max_diff={max_diff} max_ref={max_ref}"
            );
        }
    }
}
