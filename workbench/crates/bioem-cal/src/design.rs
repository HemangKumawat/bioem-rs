//! Live greedy OPM sensor placement, retained-information curve (`opm_design`),
//! and Lean-certified global convex upper bounds (`OptimalDesign.lean`).

use nalgebra::{DMatrix, DVector};

use crate::fisher::{Design, efficient, prepare, subset};
use crate::model::{
    Bug2Overlay, Dataset, GainMode, MegArray, MegSkullMode, Modality, N_OPM_SITES, PriorArm,
};

/// Held-out retained-information curve across `k = 1..=64` OPM sites.
#[derive(Clone, Debug, PartialEq)]
pub struct DesignCurve {
    /// Ordered site indices `0..64` (greedy or preset).
    pub order: [usize; N_OPM_SITES],
    /// Median fraction `I(k) / I(64)` across evaluated sources for `k = 1..=64`.
    pub retained_median: [f64; N_OPM_SITES],
    /// Smallest `k` reaching `>= 0.90` of full-64 information.
    pub k90: usize,
    /// Smallest `k` reaching `>= 0.95` of full-64 information.
    pub k95: usize,
}

fn median(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        f64::midpoint(vals[n / 2 - 1], vals[n / 2])
    }
}

/// Evaluate the retained-information curve for a given OPM site ordering on `sources`.
pub fn evaluate_order(
    dataset: &Dataset,
    sources: &[usize],
    order: [usize; N_OPM_SITES],
    arm: PriorArm,
    gain: GainMode,
    meg_skull: MegSkullMode,
    overlay: Bug2Overlay,
) -> DesignCurve {
    let all_sites: Vec<usize> = (0..N_OPM_SITES).collect();
    let full_designs: Vec<Design> = sources
        .iter()
        .map(|&s| {
            prepare(
                dataset,
                s,
                MegArray::Triaxial,
                arm,
                gain,
                meg_skull,
                overlay,
                Modality::Joint,
                &all_sites,
            )
        })
        .collect();
    let full_vals: Vec<f64> = full_designs
        .iter()
        .map(|d| efficient(&d.target, &d.nuisance, d.data_rows).efficient)
        .collect();

    let mut retained_median = [0.0_f64; N_OPM_SITES];
    let mut k90 = N_OPM_SITES;
    let mut k95 = N_OPM_SITES;
    let mut found90 = false;
    let mut found95 = false;

    for k in 1..=N_OPM_SITES {
        let prefix = &order[..k];
        let mut fracs = Vec::with_capacity(sources.len());
        for (i, d) in full_designs.iter().enumerate() {
            let sub = subset(d, prefix);
            let val = efficient(&sub.target, &sub.nuisance, sub.data_rows).efficient;
            if full_vals[i] > 0.0 {
                fracs.push(val / full_vals[i]);
            }
        }
        let m = median(fracs);
        retained_median[k - 1] = m;
        if !found90 && m >= 0.90 {
            k90 = k;
            found90 = true;
        }
        if !found95 && m >= 0.95 {
            k95 = k;
            found95 = true;
        }
    }

    DesignCurve {
        order,
        retained_median,
        k90,
        k95,
    }
}

/// Run live greedy OPM site selection maximizing median `ln(I_joint / I_eeg)` over `train_sources`.
pub fn greedy_order(
    dataset: &Dataset,
    train_sources: &[usize],
    arm: PriorArm,
    gain: GainMode,
    meg_skull: MegSkullMode,
    overlay: Bug2Overlay,
) -> [usize; N_OPM_SITES] {
    let all_sites: Vec<usize> = (0..N_OPM_SITES).collect();
    let designs: Vec<Design> = train_sources
        .iter()
        .map(|&s| {
            prepare(
                dataset,
                s,
                MegArray::Triaxial,
                arm,
                gain,
                meg_skull,
                overlay,
                Modality::Joint,
                &all_sites,
            )
        })
        .collect();
    let eeg_vals: Vec<f64> = train_sources
        .iter()
        .map(|&s| {
            let d = prepare(
                dataset,
                s,
                MegArray::Triaxial,
                arm,
                gain,
                meg_skull,
                overlay,
                Modality::Eeg,
                &[],
            );
            efficient(&d.target, &d.nuisance, d.data_rows).efficient
        })
        .collect();

    let mut chosen = Vec::with_capacity(N_OPM_SITES);
    let mut remaining: Vec<usize> = (0..N_OPM_SITES).collect();
    while !remaining.is_empty() {
        let mut best_pos = 0_usize;
        let mut best_score = f64::NEG_INFINITY;
        for (pos, &cand) in remaining.iter().enumerate() {
            chosen.push(cand);
            let mut logs = Vec::with_capacity(designs.len());
            for (i, d) in designs.iter().enumerate() {
                let sub = subset(d, &chosen);
                let val = efficient(&sub.target, &sub.nuisance, sub.data_rows).efficient;
                if eeg_vals[i] > 0.0 && val > 0.0 {
                    logs.push((val / eeg_vals[i]).ln());
                }
            }
            let sc = median(logs);
            chosen.pop();
            if sc > best_score {
                best_score = sc;
                best_pos = pos;
            }
        }
        let picked = remaining.remove(best_pos);
        chosen.push(picked);
    }
    let mut out = [0_usize; N_OPM_SITES];
    out.copy_from_slice(&chosen);
    out
}

/// Per-source decomposed PSD Fisher information blocks `(F_0, F_1, ..., F_N)` of size `(1+q) x (1+q)`,
/// where index `0` is the target skull parameter and `1..=q` are column-normalized nuisances.
#[derive(Clone, Debug)]
pub struct SourceBlocks {
    /// Baseline Fisher matrix `F_0` (fixed EEG rows + prior pseudo-rows).
    pub base: DMatrix<f64>,
    /// Candidate site Fisher matrices `F_i` (`i = 0..n_sites`), each symmetric PSD.
    pub sites: Vec<DMatrix<f64>>,
    /// Number of active nuisance columns `q`.
    pub n_nuisance: usize,
}

/// Build scale-invariant PSD Fisher blocks `(base, sites[0..n_sites])` from a full `Design`.
///
/// The `meg_rows` (`design.eeg_rows..design.data_rows`) are grouped in contiguous blocks of
/// `site_width` channels per candidate site (`3` for triaxial OPM, `1` for radial, `2` for tan).
#[must_use]
pub fn source_blocks_from_design(design: &Design, site_width: usize) -> SourceBlocks {
    let total_rows = design.target.len();
    let eeg_rows = design.eeg_rows;
    let meg_rows = design.data_rows.saturating_sub(eeg_rows);
    let n_sites = meg_rows.checked_div(site_width).unwrap_or(0);
    let tiny = f64::MIN_POSITIVE;

    let mut kept_cols = Vec::with_capacity(design.nuisance.ncols());
    for c in 0..design.nuisance.ncols() {
        let norm = design.nuisance.column(c).norm();
        if norm > tiny {
            kept_cols.push((c, norm));
        }
    }
    let q = kept_cols.len();
    let dim = 1 + q;

    let row_vec = |r: usize| -> DVector<f64> {
        let mut v = DVector::<f64>::zeros(dim);
        v[0] = design.target[r];
        for (j, &(c, norm)) in kept_cols.iter().enumerate() {
            v[1 + j] = design.nuisance[(r, c)] / norm;
        }
        v
    };

    let mut base = DMatrix::<f64>::zeros(dim, dim);
    for r in 0..eeg_rows {
        let v = row_vec(r);
        base += &v * v.transpose();
    }
    for r in design.data_rows..total_rows {
        let v = row_vec(r);
        base += &v * v.transpose();
    }
    // Tiny Tikhonov floor on normalized nuisance columns guarantees strict PosDef D_n(w)
    // (satisfying Lean 4 `OptimalDesign.box_log_efficientInfo_fw_gap` precondition `hDw`)
    // with exact smooth Cholesky solves (zero discontinuous rank-cutoff jumps).
    let ridge = 1e-11_f64;
    for j in 0..q {
        base[(1 + j, 1 + j)] += ridge;
    }

    let mut sites = Vec::with_capacity(n_sites);
    for s in 0..n_sites {
        let mut blk = DMatrix::<f64>::zeros(dim, dim);
        for offset in 0..site_width {
            let r = eeg_rows + s * site_width + offset;
            let v = row_vec(r);
            blk += &v * v.transpose();
        }
        sites.push(blk);
    }

    SourceBlocks {
        base,
        sites,
        n_nuisance: q,
    }
}

/// Evaluate exact Schur-complement efficient information `I(w)` and optimal nuisance vector
/// `e = [1, x*]^T` at weight vector `weights`, matching `OptimalDesign.schur_efficientInfo_dual_linear_bound`.
#[must_use]
pub fn eval_source_schur(blk: &SourceBlocks, weights: &[f64]) -> (f64, DVector<f64>) {
    let dim = 1 + blk.n_nuisance;
    let mut f_mat = blk.base.clone();
    for (&wi, fi) in weights.iter().zip(&blk.sites) {
        if wi != 0.0 {
            for (dst, &src) in f_mat.iter_mut().zip(fi.iter()) {
                *dst += wi * src;
            }
        }
    }
    let diag0 = f_mat[(0, 0)];
    if blk.n_nuisance == 0 {
        return (diag0.max(0.0), DVector::from_element(1, 1.0));
    }
    let n_nuis = blk.n_nuisance;
    let b_vec = DVector::from_fn(n_nuis, |j, _| f_mat[(1 + j, 0)]);
    let dn = f_mat.view((1, 1), (n_nuis, n_nuis)).clone_owned();
    let x_star = if let Some(chol) = dn.clone().cholesky() {
        -chol.solve(&b_vec)
    } else {
        let eig = dn.symmetric_eigen();
        let mut sol = DVector::<f64>::zeros(n_nuis);
        for j in 0..n_nuis {
            let ev = eig.eigenvalues[j];
            if ev > 1e-14 {
                let u_j = eig.eigenvectors.column(j);
                let coeff = -u_j.dot(&b_vec) / ev;
                sol.axpy(coeff, &u_j, 1.0);
            }
        }
        sol
    };
    let mut dir_e = DVector::<f64>::zeros(dim);
    dir_e[0] = 1.0;
    for j in 0..n_nuis {
        dir_e[1 + j] = x_star[j];
    }
    let eff = dir_e.dot(&(&f_mat * &dir_e)).max(0.0);
    (eff, dir_e)
}

/// Global convex optimization result over the cardinality-`k` box polytope `B_k = [0,1]^N, sum w <= k`.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexDesignBound {
    /// Sensor site budget `k`.
    pub k: usize,
    /// Multi-source log-efficient-information objective `Phi(w*)` of the continuous relaxation.
    pub continuous_obj: f64,
    /// Machine-checked global upper bound `UB_k >= max_{|S|<=k} Phi(1_S)` via Frank–Wolfe duality.
    pub certified_upper_bound: f64,
    /// Certified duality gap `UB_k - continuous_obj >= 0`.
    pub fw_gap: f64,
    /// Best discrete `k`-site subset obtained by rounding `w*` / LMO gradient.
    pub rounded_sites: Vec<usize>,
    /// Exact objective `Phi(1_S)` of `rounded_sites`.
    pub rounded_obj: f64,
    /// Provable geometric-mean efficiency lower bound `exp(rounded_obj - UB_k)` in `(0, 1]`.
    pub certified_efficiency: f64,
    /// Continuous optimal weights `w* in [0, 1]^N`.
    pub weights: Vec<f64>,
    /// Number of Frank–Wolfe iterations executed.
    pub iterations: usize,
}

fn eval_multi_source_obj_and_grad(
    sources: &[SourceBlocks],
    alphas: &[f64],
    w: &[f64],
) -> (f64, Vec<f64>) {
    let n_sites = w.len();
    let mut obj = 0.0_f64;
    let mut grad = vec![0.0_f64; n_sites];
    for (blk, &alpha) in sources.iter().zip(alphas) {
        if alpha <= 0.0 {
            continue;
        }
        let (eff, e) = eval_source_schur(blk, w);
        let eff_safe = eff.max(1e-300);
        obj += alpha * eff_safe.ln();
        for (i, fi) in blk.sites.iter().enumerate() {
            let quad = e.dot(&(fi * &e)).max(0.0);
            grad[i] += alpha * (quad / eff_safe);
        }
    }
    (obj, grad)
}

fn eval_multi_source_obj(sources: &[SourceBlocks], alphas: &[f64], w: &[f64]) -> f64 {
    let mut obj = 0.0_f64;
    for (blk, &alpha) in sources.iter().zip(alphas) {
        if alpha <= 0.0 {
            continue;
        }
        let (eff, _) = eval_source_schur(blk, w);
        obj += alpha * eff.max(1e-300).ln();
    }
    obj
}

fn top_k_indices(scores: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    idx.truncate(k.min(scores.len()));
    idx.sort_unstable();
    idx
}

fn usize_to_f64(val: usize) -> f64 {
    f64::from(u32::try_from(val).unwrap_or(u32::MAX))
}

fn project_capped_simplex(u: &[f64], k: f64, out: &mut [f64]) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &val in u {
        if val < lo {
            lo = val;
        }
        if val > hi {
            hi = val;
        }
    }
    let mut left = lo - 1.0;
    let mut right = hi;
    for _ in 0..60 {
        let mid = f64::midpoint(left, right);
        let sum: f64 = u.iter().map(|&val| (val - mid).clamp(0.0, 1.0)).sum();
        if sum > k {
            left = mid;
        } else {
            right = mid;
        }
    }
    let tau = f64::midpoint(left, right);
    for (dst, &val) in out.iter_mut().zip(u) {
        *dst = (val - tau).clamp(0.0, 1.0);
    }
}

fn bb_step_size(prev_w: &[f64], prev_g: &[f64], w: &[f64], grad: &[f64], fallback: f64) -> f64 {
    let mut ss = 0.0_f64;
    let mut sy = 0.0_f64;
    for idx in 0..w.len() {
        let dw = w[idx] - prev_w[idx];
        let dg = prev_g[idx] - grad[idx];
        ss += dw * dw;
        sy += dw * dg;
    }
    if sy > 1e-18 && ss > 1e-18 {
        (ss / sy).clamp(1e-4, 1e4)
    } else {
        fallback
    }
}

fn eval_discrete_subset(
    sources: &[SourceBlocks],
    alphas: &[f64],
    sites: &[usize],
    buf: &mut [f64],
) -> f64 {
    buf.fill(0.0);
    for &i in sites {
        buf[i] = 1.0;
    }
    eval_multi_source_obj(sources, alphas, buf)
}

/// Solve the convex cardinality-`k` box relaxation `max_{w in B_k} sum_s alpha_s ln I_s(w)`
/// using Barzilai–Borwein projected gradient ascent onto `B_k = [0,1]^N, sum w = k` paired with
/// the exact Lean-certified Frank–Wolfe duality upper bound (`OptimalDesign.box_log_efficientInfo_fw_gap`).
#[must_use]
pub fn convex_box_upper_bound(
    sources: &[SourceBlocks],
    alphas: &[f64],
    k: usize,
    max_iters: usize,
    tol: f64,
) -> ConvexDesignBound {
    let n_sites = sources.first().map_or(0, |s| s.sites.len());
    let k_clamped = k.min(n_sites);
    if n_sites == 0 || k_clamped == 0 {
        let w0 = vec![0.0_f64; n_sites];
        let obj0 = eval_multi_source_obj(sources, alphas, &w0);
        return ConvexDesignBound {
            k: k_clamped,
            continuous_obj: obj0,
            certified_upper_bound: obj0,
            fw_gap: 0.0,
            rounded_sites: Vec::new(),
            rounded_obj: obj0,
            certified_efficiency: 1.0,
            weights: w0,
            iterations: 0,
        };
    }

    let k_f = usize_to_f64(k_clamped);
    let init_w = k_f / usize_to_f64(n_sites);
    let mut w = vec![init_w; n_sites];
    let mut best_ub = f64::INFINITY;
    let mut best_disc_obj = f64::NEG_INFINITY;
    let mut best_disc_sites: Vec<usize> = (0..k_clamped).collect();
    let mut iters = 0_usize;
    let mut cur_obj = f64::NEG_INFINITY;

    let mut trial_w = vec![0.0_f64; n_sites];
    let mut cand_u = vec![0.0_f64; n_sites];
    let mut prev_w: Option<Vec<f64>> = None;
    let mut prev_g: Option<Vec<f64>> = None;
    let mut step = 1.0_f64;

    for iter in 0..max_iters {
        iters = iter + 1;
        let (obj, grad) = eval_multi_source_obj_and_grad(sources, alphas, &w);
        cur_obj = obj;

        let s_top = top_k_indices(&grad, k_clamped);
        let lmo_val: f64 = s_top.iter().map(|&i| grad[i]).sum();
        let cur_lin: f64 = w.iter().zip(&grad).map(|(&wi, &gi)| wi * gi).sum();
        let gap = (lmo_val - cur_lin).max(0.0);
        let ub = obj + gap;
        if ub < best_ub {
            best_ub = ub;
        }

        let d_obj = eval_discrete_subset(sources, alphas, &s_top, &mut trial_w);
        if d_obj > best_disc_obj {
            best_disc_obj = d_obj;
            best_disc_sites.clone_from(&s_top);
        }

        if gap <= tol {
            break;
        }

        if let (Some(pw), Some(pg)) = (&prev_w, &prev_g) {
            step = bb_step_size(pw, pg, &w, &grad, step);
        }

        let dir_dot = |nw_slice: &[f64]| -> f64 {
            nw_slice.iter().zip(&w).zip(&grad).map(|((&nw, &ow), &gi)| (nw - ow) * gi).sum()
        };
        let mut accepted = false;
        let mut cur_step = step;
        for _ in 0..24 {
            for idx in 0..n_sites {
                cand_u[idx] = w[idx] + cur_step * grad[idx];
            }
            project_capped_simplex(&cand_u, k_f, &mut trial_w);
            let next_obj = eval_multi_source_obj(sources, alphas, &trial_w);
            if next_obj >= obj + 1e-4 * dir_dot(&trial_w).max(0.0) {
                prev_w = Some(w.clone());
                prev_g = Some(grad);
                w.clone_from(&trial_w);
                cur_obj = next_obj;
                step = (cur_step * 1.5).min(1e4);
                accepted = true;
                break;
            }
            cur_step *= 0.4;
        }
        if !accepted {
            break;
        }
    }

    let w_top = top_k_indices(&w, k_clamped);
    let w_disc_obj = eval_discrete_subset(sources, alphas, &w_top, &mut trial_w);
    if w_disc_obj > best_disc_obj {
        best_disc_obj = w_disc_obj;
        best_disc_sites = w_top;
    }

    let fw_gap = (best_ub - cur_obj).max(0.0);
    let certified_efficiency = (best_disc_obj - best_ub).exp().clamp(0.0, 1.0);
    ConvexDesignBound {
        k: k_clamped,
        continuous_obj: cur_obj,
        certified_upper_bound: best_ub,
        fw_gap,
        rounded_sites: best_disc_sites,
        rounded_obj: best_disc_obj,
        certified_efficiency,
        weights: w,
        iterations: iters,
    }
}

/// Kiefer–Wolfowitz globally D-optimal continuous simplex design result (`sum w_i = 1, w_i >= 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct DOptimalResult {
    /// Parameter dimension `p`.
    pub dim: usize,
    /// Achieved `log det M(w*)`.
    pub log_det: f64,
    /// Kiefer–Wolfowitz sensitivity maximum `D_max = max_i tr(M(w*)^-1 M_i)`.
    pub d_max: f64,
    /// Exact duality gap `D_max - p >= 0` (`OptimalDesign.kiefer_wolfowitz_d_optimal_bound`).
    pub kw_gap: f64,
    /// Guaranteed D-efficiency lower bound `p / D_max` in `(0, 1]`.
    pub d_efficiency_lower_bound: f64,
    /// Count of active support sites with `w_i > 1e-4`.
    pub active_support_count: usize,
    /// Lean-proved Carathéodory upper bound `p * (p + 1) / 2` on the D-optimal hyperplane.
    pub caratheodory_bound: usize,
    /// Optimal simplex weights `w*`.
    pub weights: Vec<f64>,
    /// Number of multiplicative-weight iterations executed.
    pub iterations: usize,
}

/// Solve the Kiefer–Wolfowitz D-optimal continuous design `max_{w in Delta_N} log det(sum w_i M_i)`
/// via monotonic multiplicative-weight updates (`w_i <- w_i * tr(M(w)^-1 M_i) / p`).
#[must_use]
pub fn kiefer_wolfowitz_d_optimal(
    site_blocks: &[DMatrix<f64>],
    max_iters: usize,
    tol: f64,
) -> DOptimalResult {
    let n_sites = site_blocks.len();
    let dim_p = site_blocks.first().map_or(0, DMatrix::nrows);
    let cara = dim_p * (dim_p + 1) / 2;
    if n_sites == 0 || dim_p == 0 {
        return DOptimalResult {
            dim: dim_p,
            log_det: f64::NEG_INFINITY,
            d_max: 0.0,
            kw_gap: 0.0,
            d_efficiency_lower_bound: 1.0,
            active_support_count: 0,
            caratheodory_bound: cara,
            weights: Vec::new(),
            iterations: 0,
        };
    }
    let n_f = usize_to_f64(n_sites);
    let p_f = usize_to_f64(dim_p);

    let mut weights = vec![1.0 / n_f; n_sites];
    let mut log_det = f64::NEG_INFINITY;
    let mut d_max = f64::INFINITY;
    let mut iters = 0_usize;

    for iter in 0..max_iters {
        iters = iter + 1;
        let mut info_mat = DMatrix::<f64>::zeros(dim_p, dim_p);
        for (&wi, fi) in weights.iter().zip(site_blocks) {
            if wi > 0.0 {
                for (dst, &src) in info_mat.iter_mut().zip(fi.iter()) {
                    *dst += wi * src;
                }
            }
        }
        let eig = info_mat.symmetric_eigen();
        let mut ld = 0.0_f64;
        let mut m_inv = DMatrix::<f64>::zeros(dim_p, dim_p);
        for j in 0..dim_p {
            let ev = eig.eigenvalues[j].max(1e-300);
            ld += ev.ln();
            let eigvec = eig.eigenvectors.column(j);
            m_inv += (eigvec * eigvec.transpose()) * (1.0 / ev);
        }
        log_det = ld;

        let mut sens = vec![0.0_f64; n_sites];
        d_max = 0.0;
        for (idx, fi) in site_blocks.iter().enumerate() {
            let tr = m_inv
                .iter()
                .zip(fi.iter())
                .map(|(&lhs, &rhs)| lhs * rhs)
                .sum::<f64>()
                .max(0.0);
            sens[idx] = tr;
            if tr > d_max {
                d_max = tr;
            }
        }
        let gap = (d_max - p_f).max(0.0);
        if gap <= tol {
            break;
        }
        let mut w_sum = 0.0_f64;
        for idx in 0..n_sites {
            weights[idx] *= sens[idx] / p_f;
            w_sum += weights[idx];
        }
        if w_sum > 0.0 {
            for wi in &mut weights {
                *wi /= w_sum;
            }
        }
    }

    let kw_gap = (d_max - p_f).max(0.0);
    let active_support_count = weights.iter().filter(|&&wi| wi > 1e-4).count();
    DOptimalResult {
        dim: dim_p,
        log_det,
        d_max,
        kw_gap,
        d_efficiency_lower_bound: (p_f / d_max.max(p_f)).clamp(0.0, 1.0),
        active_support_count,
        caratheodory_bound: cara,
        weights,
        iterations: iters,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_source_blocks(n_sites: usize, q: usize, seed: u64) -> SourceBlocks {
        let dim = 1 + q;
        let mut state = seed;
        let mut next_f = || -> f64 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let hi32 = u32::try_from(state >> 32).unwrap_or(0);
            let u = f64::from(hi32) / f64::from(u32::MAX);
            2.0 * u - 1.0
        };

        let mut base = DMatrix::<f64>::identity(dim, dim) * 0.25;
        for _ in 0..4 {
            let v = DVector::from_fn(dim, |_, _| next_f());
            base += &v * v.transpose();
        }
        let mut sites = Vec::with_capacity(n_sites);
        for s in 0..n_sites {
            let mut m = DMatrix::<f64>::zeros(dim, dim);
            let scale = if s % 3 == 0 { 2.0 } else { 0.8 };
            for _ in 0..3 {
                let v = DVector::from_fn(dim, |_, _| scale * next_f());
                m += &v * v.transpose();
            }
            sites.push(m);
        }
        SourceBlocks {
            base,
            sites,
            n_nuisance: q,
        }
    }

    #[test]
    fn box_fw_bounds_exhaustive_combinatorial_optimum() {
        let n = 10_usize;
        let k = 3_usize;
        let sources = vec![
            synthetic_source_blocks(n, 4, 11),
            synthetic_source_blocks(n, 4, 29),
            synthetic_source_blocks(n, 4, 47),
        ];
        let alphas = vec![1.0 / 3.0; 3];
        let res = convex_box_upper_bound(&sources, &alphas, k, 400, 1e-8);
        assert!(res.fw_gap < 1e-6, "FW gap did not converge: {}", res.fw_gap);

        // Exhaustively check ALL C(10, 3) = 120 discrete subsets
        let mut best_exact = f64::NEG_INFINITY;
        let mut w = vec![0.0_f64; n];
        for i in 0..n {
            for j in (i + 1)..n {
                for l in (j + 1)..n {
                    w.fill(0.0);
                    w[i] = 1.0;
                    w[j] = 1.0;
                    w[l] = 1.0;
                    let val = eval_multi_source_obj(&sources, &alphas, &w);
                    if val > best_exact {
                        best_exact = val;
                    }
                }
            }
        }
        assert!(
            best_exact <= res.certified_upper_bound + 1e-10,
            "Exact discrete opt {best_exact} exceeded certified UB {}",
            res.certified_upper_bound
        );
        assert!(
            best_exact <= res.continuous_obj + 1e-8,
            "Exact discrete opt {best_exact} exceeded continuous relaxation {}",
            res.continuous_obj
        );
        assert!(
            res.rounded_obj <= best_exact + 1e-10,
            "Rounded discrete {} exceeded exhaustive opt {best_exact}",
            res.rounded_obj
        );
        assert!(res.certified_efficiency > 0.90 && res.certified_efficiency <= 1.0);
    }

    #[test]
    fn triaxial_convex_envelope_dominates_radial() {
        let n = 12_usize;
        let k = 4_usize;
        let rad = synthetic_source_blocks(n, 3, 101);
        let tan = synthetic_source_blocks(n, 3, 202);
        let tri = SourceBlocks {
            base: rad.base.clone(),
            sites: rad
                .sites
                .iter()
                .zip(&tan.sites)
                .map(|(r, t)| r + t)
                .collect(),
            n_nuisance: rad.n_nuisance,
        };
        let alphas = [1.0];
        let res_rad = convex_box_upper_bound(&[rad], &alphas, k, 300, 1e-8);
        let res_tri = convex_box_upper_bound(&[tri], &alphas, k, 300, 1e-8);
        assert!(
            res_tri.continuous_obj >= res_rad.continuous_obj - 1e-10,
            "Triaxial continuous {} < radial {}",
            res_tri.continuous_obj,
            res_rad.continuous_obj
        );
        assert!(
            res_tri.certified_upper_bound >= res_rad.continuous_obj - 1e-10,
            "Triaxial UB {} < radial continuous {}",
            res_tri.certified_upper_bound,
            res_rad.continuous_obj
        );
    }

    #[test]
    fn kiefer_wolfowitz_d_optimal_and_caratheodory_support() {
        let sb = synthetic_source_blocks(36, 3, 777); // dim p = 4 => p(p+1)/2 = 10
        let res = kiefer_wolfowitz_d_optimal(&sb.sites, 4000, 1e-6);
        assert_eq!(res.dim, 4);
        assert_eq!(res.caratheodory_bound, 10);
        assert!(res.kw_gap < 1e-4, "KW gap too large: {}", res.kw_gap);
        assert!(
            res.active_support_count <= res.caratheodory_bound,
            "Support {} exceeded Caratheodory bound {}",
            res.active_support_count,
            res.caratheodory_bound
        );
        assert!(res.d_efficiency_lower_bound > 0.9999);
    }
}
