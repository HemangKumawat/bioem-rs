//! Whitened Schur-complement Fisher information, exact grey-matter identity, and asymptotic ceilings.

use nalgebra::{DMatrix, DVector};

use crate::model::{
    ARCHIVE_EEG_NOISE_V, Bug2Overlay, Dataset, GainMode, IDENT_TOL, MegArray, MegSkullMode,
    Modality, N_EEG, N_MEG, PriorArm, PriorSds, RANK_TOL,
};

/// Whitened linear design `(target, nuisance)` with once-only Gaussian prior pseudo-rows appended.
#[derive(Clone, Debug)]
pub struct Design {
    /// Target skull log-conductivity derivative vector `a` (data rows + zero prior rows).
    pub target: DVector<f64>,
    /// Nuisance Jacobian matrix `N` (data rows + prior pseudo-rows).
    pub nuisance: DMatrix<f64>,
    /// Number of physical sensor data rows before prior pseudo-rows.
    pub data_rows: usize,
    /// Sum of squared prior precisions across common-scale tissue priors.
    pub prior_precision: f64,
    /// Number of EEG data rows (`64` when EEG included, else `0`).
    pub eeg_rows: usize,
    /// Amplifier gain calibration mode used to build this design.
    pub gain_mode: GainMode,
    /// Whether an EEG gain column was retained (for separate-gain mode).
    pub has_eeg_gain: bool,
    /// Whether a MEG gain column was retained (for separate-gain mode).
    pub has_meg_gain: bool,
    /// Number of tissue nuisance columns (including grey when free/prior).
    pub n_tissue_cols: usize,
}

/// Output of the scale-invariant SVD Schur-complement projection `a^T (I - P_N) a`.
#[derive(Clone, Debug, PartialEq)]
pub struct FisherResult {
    /// Unprojected raw skull information `||a||^2`.
    pub raw: f64,
    /// Efficient skull information after projecting out all nuisances `||r||^2`.
    pub efficient: f64,
    /// Numerical rank of the normalized nuisance matrix at `RANK_TOL = 1e-10`.
    pub rank: usize,
    /// Retained information fraction `efficient / raw` in `[0, 1]`.
    pub retained: f64,
    /// Cramér–Rao lower bound SD on `ln(sigma_skull)` when identifiable (`retained > IDENT_TOL`).
    pub crlb_sd: Option<f64>,
    /// Normalized nuisance singular values (descending) for live spectrum inspection.
    pub singular_values: Vec<f64>,
    /// Angle in degrees between target `a` and the nuisance span (`0°` = totally confounded, `90°` = orthogonal).
    pub angle_to_nuisance_deg: f64,
    /// Portion of efficient information paid by prior pseudo-rows (`||r_prior||^2`).
    pub prior_cost: f64,
    /// Portion of efficient information paid by sensor data rows (`||r_data||^2`).
    pub data_cost: f64,
}

impl FisherResult {
    /// Whether skull conductivity is numerically identifiable (`raw > 0` and `retained > IDENT_TOL`).
    pub fn is_identifiable(&self) -> bool {
        self.raw > 0.0 && self.retained > IDENT_TOL
    }
}

/// Combined four-fit evaluation (`joint`, `eeg`, `meg`, `meg_no_prior`) for one source.
#[derive(Clone, Debug, PartialEq)]
pub struct JointEval {
    /// Combined EEG + MEG with once-only priors.
    pub joint: FisherResult,
    /// EEG alone with priors.
    pub eeg: FisherResult,
    /// MEG alone with priors.
    pub meg: FisherResult,
    /// MEG alone without priors (used for superadditivity check).
    pub meg_no_prior: FisherResult,
    /// Unlocking gain `G = I_joint / I_eeg`.
    pub gain_g: Option<f64>,
    /// Synergy `S = I_joint / (I_eeg + I_meg)`.
    pub synergy_s: Option<f64>,
    /// Whether `I_joint(P) >= I_eeg(P) + I_meg(no prior)` within `1e-7`.
    pub superadditive_ok: bool,
    /// Whether `max(r_eeg, r_meg) <= r_joint <= r_eeg + r_meg`.
    pub rank_consistent: bool,
}

/// Compute scale-invariant Schur-complement Fisher information via thin SVD.
pub fn efficient(target: &DVector<f64>, nuisance: &DMatrix<f64>, data_rows: usize) -> FisherResult {
    let raw = target.dot(target);
    let tiny = f64::MIN_POSITIVE;
    let mut kept_cols = Vec::with_capacity(nuisance.ncols());
    for c in 0..nuisance.ncols() {
        let norm = nuisance.column(c).norm();
        if norm > tiny {
            kept_cols.push((c, norm));
        }
    }
    if kept_cols.is_empty() {
        let data_cost = target.rows(0, data_rows).norm_squared();
        let prior_cost = target.rows(data_rows, target.len() - data_rows).norm_squared();
        let retained = if raw > 0.0 { 1.0 } else { 0.0 };
        return FisherResult {
            raw,
            efficient: raw,
            rank: 0,
            retained,
            crlb_sd: (raw > 0.0).then(|| raw.sqrt().recip()),
            singular_values: Vec::new(),
            angle_to_nuisance_deg: if raw > 0.0 { 90.0 } else { 0.0 },
            prior_cost,
            data_cost,
        };
    }

    let mut unit = DMatrix::<f64>::zeros(nuisance.nrows(), kept_cols.len());
    for (j, &(c, norm)) in kept_cols.iter().enumerate() {
        for r in 0..nuisance.nrows() {
            unit[(r, j)] = nuisance[(r, c)] / norm;
        }
    }
    let svd = unit.svd(true, false);
    let svals: Vec<f64> = svd.singular_values.iter().copied().collect();
    let s_max = svals.first().copied().unwrap_or(0.0);
    let rank = svals.iter().filter(|&&s| s > RANK_TOL * s_max).count();

    let mut residual = target.clone();
    if rank > 0
        && let Some(u) = svd.u.as_ref()
    {
        let u_r = u.columns(0, rank);
        let proj = u_r * (u_r.transpose() * target);
        residual -= proj;
    }

    let eff = residual.dot(&residual);
    let data_cost = residual.rows(0, data_rows).norm_squared();
    let prior_cost = residual.rows(data_rows, residual.len() - data_rows).norm_squared();
    let retained = if raw > 0.0 { (eff / raw).clamp(0.0, 1.0) } else { 0.0 };
    let angle_to_nuisance_deg = if raw > 0.0 {
        retained.sqrt().asin().to_degrees()
    } else {
        0.0
    };
    let crlb_sd = (raw > 0.0 && retained > IDENT_TOL).then(|| eff.sqrt().recip());

    FisherResult {
        raw,
        efficient: eff,
        rank,
        retained,
        crlb_sd,
        singular_values: svals,
        angle_to_nuisance_deg,
        prior_cost,
        data_cost,
    }
}

/// Build the whitened design matrix for one source, matching `joint_calibration.information.prepare`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit physical & statistical model parameters assembled in one linear pipeline"
)]
pub fn prepare(
    dataset: &Dataset,
    source: usize,
    array: MegArray,
    arm: PriorArm,
    gain: GainMode,
    meg_skull: MegSkullMode,
    overlay: Bug2Overlay,
    modality: Modality,
    active_opm_sites: &[usize],
) -> Design {
    let want_eeg = matches!(modality, Modality::Joint | Modality::Eeg);
    let want_magnetic = !matches!(modality, Modality::Eeg);
    let with_prior = !matches!(modality, Modality::MegNoPrior);
    let eff_arm = if matches!(modality, Modality::MegNoPrior) && matches!(arm, PriorArm::Prior { .. })
    {
        PriorArm::Free
    } else {
        arm
    };

    let tissue_defs = dataset.head.tissue_cols();
    let include_grey = !matches!(eff_arm, PriorArm::Fixed);
    let n_tissue_cols = tissue_defs.len() + usize::from(include_grey);
    let n_phys = 6 + n_tissue_cols;

    let mut tissue_names: Vec<&'static str> = tissue_defs.iter().map(|&(name, _)| name).collect();
    if include_grey {
        tissue_names.push("grey");
    }

    // Helper: extract (skull, physical[n_phys], signal) for a channel index in 0..320
    let row_values = |ch: usize| -> (f64, Vec<f64>, f64) {
        let skull = if meg_skull == MegSkullMode::Zeroed && ch < N_MEG {
            0.0
        } else {
            dataset.value(ch, source, 0, overlay)
        };
        let signal = dataset.value(ch, source, 7, overlay);
        let mut phys = Vec::with_capacity(n_phys);
        for col in 1..7 {
            phys.push(dataset.value(ch, source, col, overlay));
        }
        let mut common_sum = skull;
        for &(name, col) in tissue_defs {
            let v = dataset.value(ch, source, col, overlay);
            phys.push(v);
            if name != "contrast" {
                common_sum += v;
            }
        }
        if include_grey {
            let grey = if ch >= N_MEG {
                -common_sum - signal
            } else {
                -common_sum
            };
            phys.push(grey);
        }
        (skull, phys, signal)
    };

    let mut a_rows = Vec::<f64>::new();
    let mut phys_rows = Vec::<Vec<f64>>::new();
    let mut eeg_signal = Vec::<f64>::new();
    let mut meg_signal = Vec::<f64>::new();
    let mut eeg_rows = 0_usize;

    if want_eeg {
        eeg_rows = N_EEG;
        let mut blk_a = [0.0_f64; N_EEG];
        let mut blk_p = vec![vec![0.0_f64; n_phys]; N_EEG];
        let mut blk_s = [0.0_f64; N_EEG];
        for i in 0..N_EEG {
            let (sk, ph, sg) = row_values(N_MEG + i);
            blk_a[i] = sk;
            blk_p[i] = ph;
            blk_s[i] = sg;
        }
        // Average-reference EEG BEFORE whitening.
        let mean_a = blk_a.iter().sum::<f64>() / 64.0;
        let mean_s = blk_s.iter().sum::<f64>() / 64.0;
        let mut mean_p = vec![0.0_f64; n_phys];
        for r in &blk_p {
            for (m, &v) in mean_p.iter_mut().zip(r) {
                *m += v / 64.0;
            }
        }
        let mut moment_norm_sq = 0.0_f64;
        let mut sig_norm_sq = 0.0_f64;
        for i in 0..N_EEG {
            let a_w = (blk_a[i] - mean_a) / ARCHIVE_EEG_NOISE_V;
            let s_w = (blk_s[i] - mean_s) / ARCHIVE_EEG_NOISE_V;
            let mut p_w = Vec::with_capacity(n_phys);
            for (c, &v) in blk_p[i].iter().enumerate() {
                let val = (v - mean_p[c]) / ARCHIVE_EEG_NOISE_V;
                if (3..6).contains(&c) {
                    moment_norm_sq += val * val;
                }
                p_w.push(val);
            }
            sig_norm_sq += s_w * s_w;
            a_rows.push(a_w);
            phys_rows.push(p_w);
            eeg_signal.push(s_w);
        }
        if sig_norm_sq.sqrt() <= RANK_TOL * moment_norm_sq.sqrt() * 1e-8 {
            eeg_signal.fill(0.0);
        }
    }

    if want_magnetic {
        // Always sort & dedup site indices so MEG rows match sorted covariance blocks in transform_design.
        let mut sorted_sites = active_opm_sites.to_vec();
        sorted_sites.sort_unstable();
        sorted_sites.dedup();
        let channels = array.channel_indices(&sorted_sites);
        let noise = array.archive_noise_t();
        let mut moment_norm_sq = 0.0_f64;
        let mut sig_norm_sq = 0.0_f64;
        for ch in channels {
            let (sk, ph, sg) = row_values(ch);
            let a_w = sk / noise;
            let s_w = sg / noise;
            let mut p_w = Vec::with_capacity(n_phys);
            for (c, v) in ph.into_iter().enumerate() {
                let val = v / noise;
                if (3..6).contains(&c) {
                    moment_norm_sq += val * val;
                }
                p_w.push(val);
            }
            sig_norm_sq += s_w * s_w;
            a_rows.push(a_w);
            phys_rows.push(p_w);
            meg_signal.push(s_w);
        }
        if sig_norm_sq.sqrt() <= RANK_TOL * moment_norm_sq.sqrt() * 1e-8 {
            meg_signal.fill(0.0);
        }
    }

    let data_rows = a_rows.len();
    let mut gain_cols = Vec::<Vec<f64>>::new();
    let mut eeg_gain_col = false;
    let mut magnetic_gain_col = false;

    match gain {
        GainMode::Shared => {
            let mut col = Vec::with_capacity(data_rows);
            col.extend_from_slice(&eeg_signal);
            col.extend_from_slice(&meg_signal);
            gain_cols.push(col);
            eeg_gain_col = want_eeg && eeg_signal.iter().any(|&v| v != 0.0);
            magnetic_gain_col = want_magnetic && meg_signal.iter().any(|&v| v != 0.0);
        }
        GainMode::Separate => {
            if want_eeg && eeg_signal.iter().any(|&v| v != 0.0) {
                let mut col = vec![0.0_f64; data_rows];
                col[..eeg_rows].copy_from_slice(&eeg_signal);
                gain_cols.push(col);
                eeg_gain_col = true;
            }
            if want_magnetic && meg_signal.iter().any(|&v| v != 0.0) {
                let mut col = vec![0.0_f64; data_rows];
                col[eeg_rows..].copy_from_slice(&meg_signal);
                gain_cols.push(col);
                magnetic_gain_col = true;
            }
        }
    }

    let total_cols = n_phys + gain_cols.len();
    let mut prior_rows_vec = Vec::<Vec<f64>>::new();
    let mut prior_precision = 0.0_f64;
    if with_prior && let PriorArm::Prior { scale } = eff_arm {
        let sds = PriorSds::nominal();
        let pairs = [
            ("scalp", sds.scalp),
            ("csf", sds.csf),
            ("grey", sds.grey),
            ("white", sds.white),
        ];
        for (name, sd) in pairs {
            if let Some(pos) = tissue_names.iter().position(|&n| n == name) {
                let mut row = vec![0.0_f64; total_cols];
                let inv = 1.0 / (sd * scale);
                row[6 + pos] = inv;
                prior_precision += inv * inv;
                prior_rows_vec.push(row);
            }
        }
    }

    let total_rows = data_rows + prior_rows_vec.len();
    let mut target = DVector::<f64>::zeros(total_rows);
    let mut nuisance = DMatrix::<f64>::zeros(total_rows, total_cols);
    for r in 0..data_rows {
        target[r] = a_rows[r];
        for c in 0..n_phys {
            nuisance[(r, c)] = phys_rows[r][c];
        }
        for (g, gcol) in gain_cols.iter().enumerate() {
            nuisance[(r, n_phys + g)] = gcol[r];
        }
    }
    for (p_idx, prow) in prior_rows_vec.iter().enumerate() {
        for (c, &v) in prow.iter().enumerate() {
            nuisance[(data_rows + p_idx, c)] = v;
        }
    }

    Design {
        target,
        nuisance,
        data_rows,
        prior_precision,
        eeg_rows,
        gain_mode: gain,
        has_eeg_gain: eeg_gain_col,
        has_meg_gain: magnetic_gain_col,
        n_tissue_cols,
    }
}

/// Scale only the physical sensor rows of a design by `sqrt(snapshots)`, preserving prior rows.
pub fn scale_snapshots(design: &Design, snapshots: f64) -> Design {
    let mut out = design.clone();
    let f = snapshots.sqrt();
    for r in 0..out.data_rows {
        out.target[r] *= f;
        for c in 0..out.nuisance.ncols() {
            out.nuisance[(r, c)] *= f;
        }
    }
    out
}

/// Subset a full triaxial EEG+OPM design (`data_rows == 256`) to a subset of OPM sites.
pub fn subset(full_design: &Design, sites: &[usize]) -> Design {
    if sites.len() == 64 || full_design.eeg_rows != 64 || full_design.data_rows != 256 {
        return full_design.clone();
    }
    let mut sorted = sites.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let n_prior = full_design.target.len() - full_design.data_rows;
    let new_data_rows = 64 + 3 * sorted.len();
    let new_total = new_data_rows + n_prior;
    let ncols = full_design.nuisance.ncols();

    let mut row_map = Vec::with_capacity(new_total);
    row_map.extend(0..64);
    for &s in &sorted {
        row_map.push(64 + 3 * s);
        row_map.push(64 + 3 * s + 1);
        row_map.push(64 + 3 * s + 2);
    }
    row_map.extend(full_design.data_rows..full_design.target.len());

    let mut target = DVector::<f64>::zeros(new_total);
    let mut nuisance = DMatrix::<f64>::zeros(new_total, ncols);
    for (new_r, &old_r) in row_map.iter().enumerate() {
        target[new_r] = full_design.target[old_r];
        for c in 0..ncols {
            nuisance[(new_r, c)] = full_design.nuisance[(old_r, c)];
        }
    }

    // Re-check MEG gain column nullness on the restricted subset (matching opm_design.information.subset).
    if full_design.gain_mode == GainMode::Separate && full_design.has_meg_gain && ncols > 0 {
        let meg_gain_col = ncols - 1;
        let meg_sig_norm = nuisance.column(meg_gain_col).rows(64, 3 * sorted.len()).norm();
        let mut mom_norm_sq = 0.0_f64;
        for c in 3..6 {
            let nrm = nuisance.column(c).rows(64, 3 * sorted.len()).norm();
            mom_norm_sq += nrm * nrm;
        }
        if meg_sig_norm <= RANK_TOL * mom_norm_sq.sqrt() * 1e-8 {
            for r in 0..new_total {
                nuisance[(r, meg_gain_col)] = 0.0;
            }
        }
    }

    Design {
        target,
        nuisance,
        data_rows: new_data_rows,
        prior_precision: full_design.prior_precision,
        eeg_rows: 64,
        gain_mode: full_design.gain_mode,
        has_eeg_gain: full_design.has_eeg_gain,
        has_meg_gain: full_design.has_meg_gain,
        n_tissue_cols: full_design.n_tissue_cols,
    }
}

/// Compute asymptotic infinite-trial prior ceiling (`calibration_budget.information.ceiling`).
pub fn ceiling(design: &Design) -> Option<f64> {
    let rows = design.data_rows;
    let n_prior = design.target.len().saturating_sub(rows);
    if n_prior == 0 {
        return None;
    }
    let tiny = f64::MIN_POSITIVE;
    let mut kept = Vec::new();
    // Normalize by DATA-block norms (not combined data+prior norms) so the asymptotic
    // N -> infinity ceiling is strictly invariant to exposure scaling.
    for c in 0..design.nuisance.ncols() {
        let norm = design.nuisance.column(c).rows(0, rows).norm();
        if norm > tiny {
            kept.push((c, norm));
        }
    }
    if kept.is_empty() {
        return None;
    }
    let k = kept.len();
    let mut data = DMatrix::<f64>::zeros(rows, k);
    let mut prior = DMatrix::<f64>::zeros(n_prior, k);
    for (j, &(c, norm)) in kept.iter().enumerate() {
        for r in 0..rows {
            data[(r, j)] = design.nuisance[(r, c)] / norm;
        }
        for r in 0..n_prior {
            prior[(r, j)] = design.nuisance[(rows + r, c)] / norm;
        }
    }
    let a_data = design.target.rows(0, rows).into_owned();
    let svd = data.clone().svd(true, true);
    let u = svd.u?;
    let vt = svd.v_t?;
    let s_max = svd.singular_values[0];
    let rank = svd
        .singular_values
        .iter()
        .filter(|&&s| s > RANK_TOL * s_max)
        .count();
    if rank == 0 {
        return None;
    }
    let u_r = u.columns(0, rank);
    let vt_r = vt.rows(0, rank);
    let mut uta = u_r.transpose() * &a_data;
    for i in 0..rank {
        uta[i] /= svd.singular_values[i];
    }
    let beta = vt_r.transpose() * uta;
    let residual = &a_data - &data * &beta;
    if residual.norm() > 1e-10 * a_data.norm() {
        return None;
    }
    let mut cost = &prior * &beta;
    if rank < k {
        let vt_null = vt.rows(rank, k - rank);
        let null_prior = &prior * vt_null.transpose();
        let psvd = null_prior.svd(true, false);
        let cond = s_max / svd.singular_values[rank - 1];
        let tol = RANK_TOL.max(32.0 * f64::EPSILON * cond);
        let prior_norm2 = prior
            .svd(false, false)
            .singular_values
            .as_slice()
            .first()
            .copied()
            .unwrap_or(0.0);
        if let Some(pu) = psvd.u {
            let mut keep_idx = Vec::new();
            for (i, &ps) in psvd.singular_values.iter().enumerate() {
                if ps > tol * prior_norm2 {
                    keep_idx.push(i);
                }
            }
            if !keep_idx.is_empty() {
                let mut u_sub = DMatrix::<f64>::zeros(n_prior, keep_idx.len());
                for (j, &idx) in keep_idx.iter().enumerate() {
                    u_sub.set_column(j, &pu.column(idx));
                }
                let proj = &u_sub * (u_sub.transpose() * &cost);
                cost -= proj;
            }
        }
    }
    Some(cost.dot(&cost))
}

/// Evaluate all four fits (`joint`, `eeg`, `meg`, `meg_no_prior`) and unlocking ratios `G`, `S`.
#[expect(clippy::too_many_arguments, reason = "explicit physical & statistical model parameters")]
pub fn joint_eval(
    dataset: &Dataset,
    source: usize,
    array: MegArray,
    arm: PriorArm,
    gain: GainMode,
    meg_skull: MegSkullMode,
    overlay: Bug2Overlay,
    active_opm_sites: &[usize],
) -> JointEval {
    let design_joint = prepare(
        dataset,
        source,
        array,
        arm,
        gain,
        meg_skull,
        overlay,
        Modality::Joint,
        active_opm_sites,
    );
    let design_eeg = prepare(
        dataset,
        source,
        array,
        arm,
        gain,
        meg_skull,
        overlay,
        Modality::Eeg,
        active_opm_sites,
    );
    let design_magnetic = prepare(
        dataset,
        source,
        array,
        arm,
        gain,
        meg_skull,
        overlay,
        Modality::Meg,
        active_opm_sites,
    );
    let design_bare = prepare(
        dataset,
        source,
        array,
        arm,
        gain,
        meg_skull,
        overlay,
        Modality::MegNoPrior,
        active_opm_sites,
    );

    let joint = efficient(&design_joint.target, &design_joint.nuisance, design_joint.data_rows);
    let eeg = efficient(&design_eeg.target, &design_eeg.nuisance, design_eeg.data_rows);
    let meg = efficient(&design_magnetic.target, &design_magnetic.nuisance, design_magnetic.data_rows);
    let meg_no_prior = efficient(&design_bare.target, &design_bare.nuisance, design_bare.data_rows);

    let (gain_g, synergy_s) = if eeg.is_identifiable() {
        (
            Some(joint.efficient / eeg.efficient),
            Some(joint.efficient / (eeg.efficient + meg.efficient)),
        )
    } else {
        (None, None)
    };
    let rhs = eeg.efficient + meg_no_prior.efficient;
    let superadditive_ok = joint.efficient + 1e-24 + 1e-7 * joint.efficient.abs().max(rhs.abs()) >= rhs;
    let max_single = eeg.rank.max(meg_no_prior.rank);
    let rank_consistent = max_single <= joint.rank && joint.rank <= eeg.rank + meg_no_prior.rank;

    JointEval {
        joint,
        eeg,
        meg,
        meg_no_prior,
        gain_g,
        synergy_s,
        superadditive_ok,
        rank_consistent,
    }
}
