//! Real-life clinical scenario engine: exposure scaling, correlated brain noise, trial/minute
//! budgets, localization ellipsoids, and multi-source `K`-pooling.

use nalgebra::{DMatrix, DVector};

use crate::ellipsoid::{RegionComparison, TargetSensitivity, helmert_contrast, target_sensitivity};
use crate::fisher::{
    Design, JointEval, ceiling, efficient, joint_eval, prepare, scale_snapshots,
};
use crate::model::{
    ARCHIVE_EEG_NOISE_V, Bug2Overlay, Dataset, GainMode, MegArray, Modality, N_EEG, N_MEG,
    N_OPM_SITES, N_SOURCES, ScenarioConfig,
};

/// Normalized spatial brain-noise covariance shapes `(B_eeg 63×63, B_opm 192×192, B_squid 64×64)`.
#[derive(Clone, Debug)]
pub struct BrainShapes {
    /// EEG `(63×63)` Helmert-projected `L L^T / (tr/63)`.
    pub eeg: DMatrix<f64>,
    /// Full 192-channel triaxial OPM `(192×192)` `L L^T / (tr/192)`.
    pub opm: DMatrix<f64>,
    /// Full 64-channel radial SQUID `(64×64)` `L L^T / (tr/64)`.
    pub squid: DMatrix<f64>,
}

/// Compute unscaled spatial brain-noise covariance shapes matching `calibration_minutes.information.brain_shapes`.
pub fn brain_shapes(dataset: &Dataset, overlay: Bug2Overlay) -> BrainShapes {
    let contrast = helmert_contrast(N_EEG);
    let mut lead_eeg = DMatrix::<f64>::zeros(N_EEG, N_SOURCES * 3);
    for s in 0..N_SOURCES {
        for k in 0..3 {
            let mut mean = 0.0;
            for r in 0..N_EEG {
                mean += dataset.value(N_MEG + r, s, 4 + k, overlay) / 64.0;
            }
            for r in 0..N_EEG {
                lead_eeg[(r, s * 3 + k)] = dataset.value(N_MEG + r, s, 4 + k, overlay) - mean;
            }
        }
    }
    let proj = &contrast * &lead_eeg;
    let mut b_eeg = &proj * proj.transpose();
    let mean_eeg = b_eeg.trace() / 63.0;
    b_eeg /= mean_eeg;

    let mut lead_opm = DMatrix::<f64>::zeros(192, N_SOURCES * 3);
    for s in 0..N_SOURCES {
        for k in 0..3 {
            for r in 0..192 {
                lead_opm[(r, s * 3 + k)] = dataset.value(r, s, 4 + k, overlay);
            }
        }
    }
    let mut b_opm = &lead_opm * lead_opm.transpose();
    let mean_opm = b_opm.trace() / 192.0;
    b_opm /= mean_opm;

    let mut lead_squid = DMatrix::<f64>::zeros(64, N_SOURCES * 3);
    for s in 0..N_SOURCES {
        for k in 0..3 {
            for r in 0..64 {
                lead_squid[(r, s * 3 + k)] = dataset.value(192 + r, s, 4 + k, overlay);
            }
        }
    }
    let mut b_squid = &lead_squid * lead_squid.transpose();
    let mean_squid = b_squid.trace() / 64.0;
    if mean_squid > 0.0 {
        b_squid /= mean_squid;
    }

    BrainShapes {
        eeg: b_eeg,
        opm: b_opm,
        squid: b_squid,
    }
}

/// Symmetric inverse square root `((1 - beta) I + beta B)^{-1/2}`.
pub fn symmetric_whitener(shape: &DMatrix<f64>, beta: f64) -> DMatrix<f64> {
    let n = shape.nrows();
    let cov = DMatrix::<f64>::identity(n, n) * (1.0 - beta) + shape * beta;
    let eig = cov.symmetric_eigen();
    let mut scaled_vecs = eig.eigenvectors.clone();
    for j in 0..n {
        let inv_sqrt = eig.eigenvalues[j].max(1e-15).sqrt().recip();
        for i in 0..n {
            scaled_vecs[(i, j)] *= inv_sqrt;
        }
    }
    scaled_vecs * eig.eigenvectors.transpose()
}

/// Exposure scale factor matching `calibration_minutes.scenarios.exposure`.
pub fn exposure(q_nam: f64, sigma: f64, archive_sigma: f64, samples: f64, trials: f64) -> f64 {
    (q_nam / 10.0) * (archive_sigma / sigma) * (samples * trials).sqrt()
}

/// Convert calibration trials into patient chair minutes.
pub fn trials_to_minutes(trials: f64, rate_hz: f64, retention: f64) -> f64 {
    trials / (60.0 * rate_hz * retention)
}

/// Apply physical exposure scaling and optional spatial brain-noise whitening to a design.
pub fn transform_design(
    design: &Design,
    cfg: &ScenarioConfig,
    shapes: Option<&BrainShapes>,
    active_sites: &[usize],
) -> Design {
    let scale_eeg = exposure(
        cfg.q_nam,
        cfg.eeg_uv * 1e-6,
        ARCHIVE_EEG_NOISE_V,
        cfg.samples_per_epoch,
        1.0,
    );
    let scale_magnetic = exposure(
        cfg.q_nam,
        cfg.opm_ft * 1e-15,
        cfg.array.archive_noise_t(),
        cfg.samples_per_epoch,
        1.0,
    );

    let beta = cfg.brain_noise_fraction.clamp(0.0, 0.90);
    let n_prior = design.target.len() - design.data_rows;
    let ncols = design.nuisance.ncols();

    let Some(sh) = shapes.filter(|_| beta > 0.0) else {
        let mut out = design.clone();
        for r in 0..out.eeg_rows {
            out.target[r] *= scale_eeg;
            for c in 0..ncols {
                out.nuisance[(r, c)] *= scale_eeg;
            }
        }
        for r in out.eeg_rows..out.data_rows {
            out.target[r] *= scale_magnetic;
            for c in 0..ncols {
                out.nuisance[(r, c)] *= scale_magnetic;
            }
        }
        return out;
    };
    let contrast = helmert_contrast(N_EEG);
    let mut new_a = Vec::<f64>::new();
    let mut new_n_rows = Vec::<Vec<f64>>::new();
    let mut new_eeg_rows = 0_usize;

    if design.eeg_rows == N_EEG {
        let op_eeg = symmetric_whitener(&sh.eeg, beta) * &contrast;
        let a_blk = (&op_eeg * design.target.rows(0, N_EEG)) * scale_eeg;
        let n_blk = (&op_eeg * design.nuisance.rows(0, N_EEG)) * scale_eeg;
        new_eeg_rows = 63;
        for r in 0..63 {
            new_a.push(a_blk[r]);
            new_n_rows.push((0..ncols).map(|c| n_blk[(r, c)]).collect());
        }
    }

    let meg_len = design.data_rows - design.eeg_rows;
    if meg_len > 0 {
        let mut sorted = active_sites.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let (src_mat, ch_ix): (&DMatrix<f64>, Vec<usize>) = match cfg.array {
            MegArray::Squid => (&sh.squid, sorted),
            MegArray::Triaxial | MegArray::Radial | MegArray::Tangential => {
                (&sh.opm, cfg.array.channel_indices(&sorted))
            }
        };
        let mut sub_shape = DMatrix::<f64>::zeros(ch_ix.len(), ch_ix.len());
        for (ri, &r) in ch_ix.iter().enumerate() {
            for (ci, &c) in ch_ix.iter().enumerate() {
                sub_shape[(ri, ci)] = src_mat[(r, c)];
            }
        }
        let op_meg = symmetric_whitener(&sub_shape, beta);
        let a_blk = (&op_meg * design.target.rows(design.eeg_rows, meg_len)) * scale_magnetic;
        let n_blk = (&op_meg * design.nuisance.rows(design.eeg_rows, meg_len)) * scale_magnetic;
        for r in 0..meg_len {
            new_a.push(a_blk[r]);
            new_n_rows.push((0..ncols).map(|c| n_blk[(r, c)]).collect());
        }
    }

    let new_data_rows = new_a.len();
    let mut target = DVector::<f64>::zeros(new_data_rows + n_prior);
    let mut nuisance = DMatrix::<f64>::zeros(new_data_rows + n_prior, ncols);
    for r in 0..new_data_rows {
        target[r] = new_a[r];
        for c in 0..ncols {
            nuisance[(r, c)] = new_n_rows[r][c];
        }
    }
    for p in 0..n_prior {
        for c in 0..ncols {
            nuisance[(new_data_rows + p, c)] = design.nuisance[(design.data_rows + p, c)];
        }
    }

    Design {
        target,
        nuisance,
        data_rows: new_data_rows,
        prior_precision: design.prior_precision,
        eeg_rows: new_eeg_rows,
        gain_mode: design.gain_mode,
        has_eeg_gain: design.has_eeg_gain,
        has_meg_gain: design.has_meg_gain,
        n_tissue_cols: design.n_tissue_cols,
    }
}

/// Compress one source by projecting out local `(position, moment)` coordinates and taking QR `R`,
/// preserving the exact grey-matter global scale identity (`pooled_calibration.information.compress_source`).
pub fn compress_source(design: &Design, dataset: &Dataset, shared_gain: bool) -> (DMatrix<f64>, DMatrix<f64>, f64) {
    let rows = design.data_rows;
    let nt = design.n_tissue_cols;
    // Only Separate-gain joint designs carry an EEG-only relative gain column at `6 + nt`.
    // Under GainMode::Shared, `6 + nt` holds `[eeg_sig; meg_sig]` (redundant with local moments `q`),
    // so it is NOT a relative EEG gain and grey's `-eeg_sig` component must NOT be overwritten!
    let has_relative_eeg = design.gain_mode == GainMode::Separate
        && design.data_rows > design.eeg_rows
        && design.has_eeg_gain;

    // Local nuisance columns: 6 position/moment cols (+ relative EEG gain if per-source gain)
    let local_cols = 6 + usize::from(has_relative_eeg && !shared_gain);
    let mut local = DMatrix::<f64>::zeros(rows, local_cols);
    for c in 0..6 {
        local.set_column(c, &design.nuisance.column(c).rows(0, rows));
    }
    if has_relative_eeg && !shared_gain {
        local.set_column(6, &design.nuisance.column(6 + nt).rows(0, rows));
    }

    // Shared data columns: [target, nt tissue cols, (optional shared relative EEG gain)]
    let shared_cols = 1 + nt + usize::from(has_relative_eeg && shared_gain);
    let mut data = DMatrix::<f64>::zeros(rows, shared_cols);
    data.set_column(0, &design.target.rows(0, rows));
    for t in 0..nt {
        data.set_column(1 + t, &design.nuisance.column(6 + t).rows(0, rows));
    }
    if has_relative_eeg && shared_gain {
        data.set_column(1 + nt, &design.nuisance.column(6 + nt).rows(0, rows));
    }

    // Project out local span via normalized SVD
    let tiny = f64::MIN_POSITIVE;
    let mut kept = Vec::new();
    for c in 0..local_cols {
        let norm = local.column(c).norm();
        if norm > tiny {
            kept.push((c, norm));
        }
    }
    if !kept.is_empty() {
        let mut unit = DMatrix::<f64>::zeros(rows, kept.len());
        for (j, &(c, norm)) in kept.iter().enumerate() {
            for r in 0..rows {
                unit[(r, j)] = local[(r, c)] / norm;
            }
        }
        let svd = unit.svd(true, false);
        let s_max = svd.singular_values[0];
        let rank = svd
            .singular_values
            .iter()
            .filter(|&&s| s > crate::model::RANK_TOL * s_max)
            .count();
        if rank > 0
            && let Some(u) = svd.u
        {
            let u_r = u.columns(0, rank);
            let proj = u_r * (u_r.transpose() * &data);
            data -= proj;
        }
    }

    // Enforce exact grey identity through elimination only when `eeg_sig` was eliminated or included:
    // - EEG-only: local moments already eliminate `eeg_sig`, so projected `grey = -(skull + tissues)`.
    // - Separate joint: `eeg_sig` is eliminated locally (`!shared_gain`) or carried as `common` col (`shared_gain`).
    // - Shared joint: `eeg_sig` alone is NOT in `span(local)`, so projected `grey` retains `-P_perp eeg_sig`!
    let tissue_defs = dataset.head.tissue_cols();
    let enforce_grey_zero_sum = design.gain_mode == GainMode::Separate || design.data_rows == design.eeg_rows;
    if enforce_grey_zero_sum && nt > tissue_defs.len() {
        let grey_col = 1 + tissue_defs.len();
        let mut common = vec![0_usize];
        for (i, &(name, _)) in tissue_defs.iter().enumerate() {
            if name != "contrast" {
                common.push(1 + i);
            }
        }
        if has_relative_eeg && shared_gain {
            common.push(shared_cols - 1);
        }
        for r in 0..rows {
            let mut sum = 0.0;
            for &c in &common {
                sum += data[(r, c)];
            }
            data[(r, grey_col)] = -sum;
        }
    }

    let r_mat = data.qr().r();
    let n_prior = design.target.len() - rows;
    let mut prior = DMatrix::<f64>::zeros(n_prior, shared_cols - 1);
    for p in 0..n_prior {
        for t in 0..nt {
            prior[(p, t)] = design.nuisance[(rows + p, 6 + t)];
        }
    }
    (r_mat, prior, design.prior_precision)
}

/// Stack compressed QR factors from `K` calibration sources sharing one tissue prior.
pub fn combine_compressed(compressed: &[(DMatrix<f64>, DMatrix<f64>, f64)]) -> Design {
    let total_r: usize = compressed.iter().map(|(r, _, _)| r.nrows()).sum();
    let ncols = compressed[0].0.ncols();
    let mut stacked = DMatrix::<f64>::zeros(total_r, ncols);
    let mut row_off = 0_usize;
    for (r_mat, _, _) in compressed {
        for r in 0..r_mat.nrows() {
            for c in 0..ncols {
                stacked[(row_off + r, c)] = r_mat[(r, c)];
            }
        }
        row_off += r_mat.nrows();
    }
    let r_all = stacked.qr().r();
    let data_rows = r_all.nrows();
    let prior = &compressed[0].1;
    let n_prior = prior.nrows();
    let n_nuis = ncols - 1;

    let mut target = DVector::<f64>::zeros(data_rows + n_prior);
    let mut nuisance = DMatrix::<f64>::zeros(data_rows + n_prior, n_nuis);
    for r in 0..data_rows {
        target[r] = r_all[(r, 0)];
        for c in 0..n_nuis {
            nuisance[(r, c)] = r_all[(r, 1 + c)];
        }
    }
    for p in 0..n_prior {
        for c in 0..prior.ncols() {
            nuisance[(data_rows + p, c)] = prior[(p, c)];
        }
    }

    Design {
        target,
        nuisance,
        data_rows,
        prior_precision: compressed[0].2,
        eeg_rows: 0,
        gain_mode: GainMode::Separate,
        has_eeg_gain: false,
        has_meg_gain: false,
        n_tissue_cols: prior.ncols(),
    }
}

/// Solve continuous `N10` calibration trials (within `[1, 1e8]`) where volume inflation hits `<= 1.10`.
pub fn solve_n10_trials(
    base_design: &Design,
    pool_k: usize,
    target_h_eff: f64,
) -> Option<f64> {
    let kf = f64::from(u32::try_from(pool_k.max(1)).unwrap_or(1));
    let eval_inf = |n_total: f64| -> f64 {
        let d = scale_snapshots(base_design, n_total / kf);
        let eff = efficient(&d.target, &d.nuisance, d.data_rows).efficient;
        if eff <= 0.0 {
            return f64::INFINITY;
        }
        (1.0 + target_h_eff / eff).sqrt()
    };
    if eval_inf(1.0) <= 1.10 {
        return Some(1.0);
    }
    if eval_inf(1e8) > 1.10 {
        return None;
    }
    let mut lo = 0.0_f64; // log10(1)
    let mut hi = 8.0_f64; // log10(1e8)
    for _ in 0..48 {
        let mid = f64::midpoint(lo, hi);
        if eval_inf(10.0_f64.powf(mid)) <= 1.10 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(10.0_f64.powf(hi))
}

/// Per-source summary metric for the 3D head map and sortable source table.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceMetric {
    /// Source ID in `0..64`.
    pub source: usize,
    /// Whether this source is valid in the active dataset.
    pub valid: bool,
    /// Whether October's masked run flagged this source.
    pub oct_valid: bool,
    /// Whether Bug #2 affected this source by `> 1%` on unpatched MEG.
    pub bug2_affected: bool,
    /// Four-fit Fisher evaluation.
    pub eval: JointEval,
}

/// One point along the log-log calibration trial curve (`1..=1e8`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetPoint {
    /// Total calibration trials `N_cal`.
    pub n_cal: f64,
    /// Volume inflation under EEG alone.
    pub inflation_eeg: f64,
    /// Volume inflation under EEG + full 64 OPMs.
    pub inflation_opm64: f64,
    /// Volume inflation under EEG + active `k` OPM sites.
    pub inflation_prefix: f64,
    /// Efficient skull information under EEG alone.
    pub info_eeg: f64,
    /// Efficient skull information under EEG + active `k` OPM sites.
    pub info_prefix: f64,
}

/// Summary row for multi-source pooling comparison (`K = 1, 2, 4, 8`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PooledRow {
    /// Pool size `K`.
    pub pool_k: usize,
    /// Continuous `N10` trials for EEG alone.
    pub n10_eeg: Option<f64>,
    /// Continuous `N10` trials for EEG + active `k` OPMs.
    pub n10_joint: Option<f64>,
    /// Chair minutes for EEG alone.
    pub minutes_eeg: Option<f64>,
    /// Chair minutes for EEG + active `k` OPMs.
    pub minutes_joint: Option<f64>,
    /// Trial saving factor `N10_eeg / N10_joint`.
    pub saving: Option<f64>,
}

/// Complete instant evaluation of the active live scenario (computes in `< 5 ms` in Rust!).
#[derive(Clone, Debug)]
pub struct ScenarioSummary {
    /// Focused calibration source ID.
    pub cal_source: usize,
    /// Focused target seizure/IED source ID.
    pub tgt_source: usize,
    /// Per-source metrics across all 64 sources.
    pub sources: Vec<SourceMetric>,
    /// Median `G = I_joint / I_eeg` across valid sources.
    pub median_g: f64,
    /// Median `S = I_joint / (I_eeg + I_meg)` across valid sources.
    pub median_s: f64,
    /// Number of valid sources with `G >= 2.0` and `S >= 1.25`.
    pub n_unlocking: usize,
    /// Total valid sources.
    pub n_valid: usize,
    /// Focused calibration source four-fit result (at active `opm_k` / custom sites).
    pub focus_eval: JointEval,
    /// Asymptotic infinite-trial prior ceiling for EEG-only vs EEG+OPM (focused source).
    pub ceiling_eeg: Option<f64>,
    /// Asymptotic infinite-trial prior ceiling for EEG+active OPMs (focused source).
    pub ceiling_joint: Option<f64>,
    /// 95% localization ellipsoids at `N_cal = 1200` (EEG-only vs EEG+active OPMs).
    pub region_eeg_at_1200: Option<RegionComparison>,
    /// 95% localization ellipsoids at `N_cal = 1200` for EEG+active OPMs.
    pub region_joint_at_1200: Option<RegionComparison>,
    /// Continuous `N10` trials & chair minutes for focused `(cal_source -> tgt_source)` pair.
    pub n10_eeg: Option<f64>,
    /// Continuous `N10` trials for EEG+full 64 OPMs.
    pub n10_opm64: Option<f64>,
    /// Continuous `N10` trials for EEG+active `k` OPMs.
    pub n10_prefix: Option<f64>,
    /// Chair minutes for EEG alone.
    pub minutes_eeg: Option<f64>,
    /// Chair minutes for EEG+active `k` OPMs.
    pub minutes_prefix: Option<f64>,
    /// Time saving ratio `minutes_eeg / minutes_prefix`.
    pub time_saving: Option<f64>,
    /// 25-point log-log calibration curve from `1` to `1e8` trials.
    pub budget_curve: Vec<BudgetPoint>,
    /// Pooling table for `K = 1, 2, 4, 8`.
    pub pooling: Vec<PooledRow>,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        f64::midpoint(v[n / 2 - 1], v[n / 2])
    }
}

/// Cached 64-source archive-unit fleet sweep (independent of clinical exposure/noise/pooling sliders).
#[derive(Clone, Debug)]
pub struct FleetSummary {
    /// Per-source metrics across all 64 sources.
    pub sources: Vec<SourceMetric>,
    /// Median `G = I_joint / I_eeg` across valid sources.
    pub median_g: f64,
    /// Median `S = I_joint / (I_eeg + I_meg)` across valid sources.
    pub median_s: f64,
    /// Number of valid sources with `G >= 2.0` and `S >= 1.25`.
    pub n_unlocking: usize,
    /// Total valid sources.
    pub n_valid: usize,
}

/// Evaluate all 64 sources at archive units (`joint_eval`) — cached independently of clinical sliders.
pub fn evaluate_fleet(
    dataset: &Dataset,
    cfg: &ScenarioConfig,
    active_sites: &[usize],
) -> FleetSummary {
    let all_sites: Vec<usize> = (0..N_OPM_SITES).collect();
    let sites = if active_sites.is_empty() {
        &all_sites[..]
    } else {
        active_sites
    };

    let mut sources = Vec::with_capacity(N_SOURCES);
    let mut gs = Vec::with_capacity(N_SOURCES);
    let mut ss = Vec::with_capacity(N_SOURCES);
    let mut n_unlocking = 0_usize;
    let mut n_valid = 0_usize;

    for s in 0..N_SOURCES {
        let eval = joint_eval(
            dataset,
            s,
            cfg.array,
            cfg.arm,
            cfg.gain,
            cfg.meg_skull,
            cfg.bug2_overlay,
            sites,
        );
        if dataset.valid[s] {
            n_valid += 1;
            if let (Some(g), Some(sy)) = (eval.gain_g, eval.synergy_s) {
                gs.push(g);
                ss.push(sy);
                if g >= 2.0 && sy >= 1.25 {
                    n_unlocking += 1;
                }
            }
        }
        sources.push(SourceMetric {
            source: s,
            valid: dataset.valid[s],
            oct_valid: dataset.oct_valid[s],
            bug2_affected: dataset.bug2_affected[s],
            eval,
        });
    }

    FleetSummary {
        sources,
        median_g: median(gs),
        median_s: median(ss),
        n_unlocking,
        n_valid,
    }
}

/// Evaluate the complete live clinical + numerical scenario for instant UI display.
pub fn evaluate_scenario(
    dataset: &Dataset,
    cfg: &ScenarioConfig,
    cal_source: usize,
    tgt_source: usize,
    active_sites: &[usize],
    shapes: Option<&BrainShapes>,
) -> ScenarioSummary {
    let fleet = evaluate_fleet(dataset, cfg, active_sites);
    evaluate_scenario_with_fleet(dataset, cfg, cal_source, tgt_source, active_sites, shapes, &fleet)
}

/// Fast clinical scenario evaluation reusing a cached 64-source [`FleetSummary`] and nested QR pooling.
///
/// Compresses the 8-source pooling prefix once per modality and slices `[..k]` for `K = 1, 2, 4, 8`,
/// dropping clinical slider recomputation to `< 2 ms` even with `beta > 0`.
#[expect(
    clippy::too_many_lines,
    reason = "unified clinical evaluation across ellipsoids, budget curve, and nested K-pooling"
)]
pub fn evaluate_scenario_with_fleet(
    dataset: &Dataset,
    cfg: &ScenarioConfig,
    cal_source: usize,
    tgt_source: usize,
    active_sites: &[usize],
    shapes: Option<&BrainShapes>,
    fleet: &FleetSummary,
) -> ScenarioSummary {
    let all_sites: Vec<usize> = (0..N_OPM_SITES).collect();
    let cal_source = cal_source.min(N_SOURCES - 1);
    let tgt_source = tgt_source.min(N_SOURCES - 1);
    let mut clean_sites: Vec<usize> = active_sites
        .iter()
        .copied()
        .filter(|&s| s < N_OPM_SITES)
        .collect();
    clean_sites.sort_unstable();
    clean_sites.dedup();
    let sites: &[usize] = if clean_sites.is_empty() {
        &all_sites[..]
    } else {
        &clean_sites[..]
    };

    let focus_eval = fleet.sources[cal_source].eval.clone();

    // 1. Physical scenario designs for focused calibration source (K = 1 exact path).
    let raw_eeg = prepare(
        dataset,
        cal_source,
        cfg.array,
        cfg.arm,
        cfg.gain,
        cfg.meg_skull,
        cfg.bug2_overlay,
        Modality::Eeg,
        &[],
    );
    let raw_opm64 = prepare(
        dataset,
        cal_source,
        cfg.array,
        cfg.arm,
        cfg.gain,
        cfg.meg_skull,
        cfg.bug2_overlay,
        Modality::Joint,
        &all_sites,
    );
    let raw_prefix = prepare(
        dataset,
        cal_source,
        cfg.array,
        cfg.arm,
        cfg.gain,
        cfg.meg_skull,
        cfg.bug2_overlay,
        Modality::Joint,
        sites,
    );

    let d_eeg = transform_design(&raw_eeg, cfg, shapes, &[]);
    let d_opm64 = transform_design(&raw_opm64, cfg, shapes, &all_sites);
    let d_prefix = transform_design(&raw_prefix, cfg, shapes, sites);

    // 2. Target source localization ellipsoid sensitivity.
    let beta = cfg.brain_noise_fraction.clamp(0.0, 0.90);
    let eeg_w = if beta > 0.0 {
        shapes.map(|sh| symmetric_whitener(&sh.eeg, beta))
    } else {
        None
    };
    let tgt_sens: Option<TargetSensitivity> =
        target_sensitivity(dataset, tgt_source, cfg.bug2_overlay, eeg_w.as_ref());
    let tgt_exp = exposure(
        cfg.q_nam,
        cfg.eeg_uv * 1e-6,
        ARCHIVE_EEG_NOISE_V,
        cfg.samples_per_epoch,
        cfg.target_trials,
    );
    let h_eff = tgt_sens.map_or(0.0, |ts| ts.h_unit * tgt_exp * tgt_exp);

    // 3. Nested 8-source pooling compression (compress each source ONCE, slice `[..k]` for K=2,4,8!).
    let mut pool_ids_8 = vec![cal_source];
    for step in 1..N_SOURCES {
        if pool_ids_8.len() >= 8 {
            break;
        }
        let cand = (cal_source + step * 7) % N_SOURCES;
        if cand != tgt_source && dataset.valid[cand] && !pool_ids_8.contains(&cand) {
            pool_ids_8.push(cand);
        }
    }

    let compress_pool = |ids: &[usize], modality: Modality, active: &[usize]| -> Vec<(DMatrix<f64>, DMatrix<f64>, f64)> {
        ids.iter()
            .map(|&s| {
                let raw = prepare(
                    dataset,
                    s,
                    cfg.array,
                    cfg.arm,
                    cfg.gain,
                    cfg.meg_skull,
                    cfg.bug2_overlay,
                    modality,
                    active,
                );
                let tr = transform_design(&raw, cfg, shapes, active);
                compress_source(&tr, dataset, true)
            })
            .collect()
    };

    let comp_eeg_8 = compress_pool(&pool_ids_8, Modality::Eeg, &[]);
    let comp_pre_8 = compress_pool(&pool_ids_8, Modality::Joint, sites);

    let eff_pool_k = cfg.pool_k.max(1).min(comp_eeg_8.len());
    let active_eeg = if eff_pool_k <= 1 {
        d_eeg.clone()
    } else {
        combine_compressed(&comp_eeg_8[..eff_pool_k])
    };
    let active_prefix = if eff_pool_k <= 1 {
        d_prefix.clone()
    } else {
        combine_compressed(&comp_pre_8[..eff_pool_k])
    };
    let active_opm64 = if eff_pool_k <= 1 {
        d_opm64
    } else if sites.len() == N_OPM_SITES {
        active_prefix.clone()
    } else {
        let comp_64 = compress_pool(&pool_ids_8[..eff_pool_k], Modality::Joint, &all_sites);
        combine_compressed(&comp_64)
    };

    // Ceilings evaluated on the ACTIVE (possibly pooled) designs so K > 1 reflects broken single-source ceilings!
    let ceiling_eeg = ceiling(&active_eeg);
    let ceiling_joint = ceiling(&active_prefix);

    let n10_eeg = solve_n10_trials(&active_eeg, eff_pool_k, h_eff);
    let n10_opm64 = solve_n10_trials(&active_opm64, eff_pool_k, h_eff);
    let n10_prefix = solve_n10_trials(&active_prefix, eff_pool_k, h_eff);
    let minutes_eeg = n10_eeg.map(|n| trials_to_minutes(n, cfg.rate_hz, cfg.retention));
    let minutes_prefix = n10_prefix.map(|n| trials_to_minutes(n, cfg.rate_hz, cfg.retention));
    let time_saving = match (n10_eeg, n10_prefix) {
        (Some(a), Some(b)) if b > 0.0 => Some(a / b),
        _ => None,
    };

    // Ellipsoid comparison at 1200 calibration trials (~10 min at 2 Hz).
    let kf = f64::from(u32::try_from(eff_pool_k).unwrap_or(1));
    let i_eeg_1200 = {
        let d = scale_snapshots(&active_eeg, 1200.0 / kf);
        efficient(&d.target, &d.nuisance, d.data_rows).efficient
    };
    let i_pre_1200 = {
        let d = scale_snapshots(&active_prefix, 1200.0 / kf);
        efficient(&d.target, &d.nuisance, d.data_rows).efficient
    };
    let region_eeg_at_1200 = tgt_sens.and_then(|ts| {
        (i_eeg_1200 > 0.0)
            .then(|| ts.regions(tgt_exp, 1.0 / i_eeg_1200))
            .flatten()
    });
    let region_joint_at_1200 = tgt_sens.and_then(|ts| {
        (i_pre_1200 > 0.0)
            .then(|| ts.regions(tgt_exp, 1.0 / i_pre_1200))
            .flatten()
    });

    // 25-point log-log curve from 10^0 to 10^8.
    let mut budget_curve = Vec::with_capacity(25);
    for idx in 0..25 {
        let exp10 = f64::from(u32::try_from(idx).unwrap_or(0)) / 3.0;
        let n_cal = 10.0_f64.powf(exp10);
        let ie = {
            let d = scale_snapshots(&active_eeg, n_cal / kf);
            efficient(&d.target, &d.nuisance, d.data_rows).efficient
        };
        let i64 = {
            let d = scale_snapshots(&active_opm64, n_cal / kf);
            efficient(&d.target, &d.nuisance, d.data_rows).efficient
        };
        let ip = {
            let d = scale_snapshots(&active_prefix, n_cal / kf);
            efficient(&d.target, &d.nuisance, d.data_rows).efficient
        };
        budget_curve.push(BudgetPoint {
            n_cal,
            inflation_eeg: if ie > 0.0 { (1.0 + h_eff / ie).sqrt() } else { f64::INFINITY },
            inflation_opm64: if i64 > 0.0 { (1.0 + h_eff / i64).sqrt() } else { f64::INFINITY },
            inflation_prefix: if ip > 0.0 { (1.0 + h_eff / ip).sqrt() } else { f64::INFINITY },
            info_eeg: ie,
            info_prefix: ip,
        });
    }

    // Pooling comparison for K = 1, 2, 4, 8 reusing the already-compressed `comp_eeg_8` / `comp_pre_8` prefixes!
    let mut pooling = Vec::with_capacity(4);
    for pk in [1_usize, 2, 4, 8] {
        let eff_pk = pk.min(comp_eeg_8.len()).max(1);
        let pe = if eff_pk == 1 {
            d_eeg.clone()
        } else {
            combine_compressed(&comp_eeg_8[..eff_pk])
        };
        let pj = if eff_pk == 1 {
            d_prefix.clone()
        } else {
            combine_compressed(&comp_pre_8[..eff_pk])
        };
        let ne = solve_n10_trials(&pe, eff_pk, h_eff);
        let nj = solve_n10_trials(&pj, eff_pk, h_eff);
        pooling.push(PooledRow {
            pool_k: pk,
            n10_eeg: ne,
            n10_joint: nj,
            minutes_eeg: ne.map(|n| trials_to_minutes(n, cfg.rate_hz, cfg.retention)),
            minutes_joint: nj.map(|n| trials_to_minutes(n, cfg.rate_hz, cfg.retention)),
            saving: match (ne, nj) {
                (Some(a), Some(b)) if b > 0.0 => Some(a / b),
                _ => None,
            },
        });
    }

    ScenarioSummary {
        cal_source,
        tgt_source,
        sources: fleet.sources.clone(),
        median_g: fleet.median_g,
        median_s: fleet.median_s,
        n_unlocking: fleet.n_unlocking,
        n_valid: fleet.n_valid,
        focus_eval,
        ceiling_eeg,
        ceiling_joint,
        region_eeg_at_1200,
        region_joint_at_1200,
        n10_eeg,
        n10_opm64,
        n10_prefix,
        minutes_eeg,
        minutes_prefix,
        time_saving,
        budget_curve,
        pooling,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{GainMode, HeadKind, MegSkullMode, PriorArm};

    #[test]
    fn arm_b_exact_scale_invariance_zero_information() {
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let all: Vec<usize> = (0..N_OPM_SITES).collect();
        let ev = joint_eval(
            &ds,
            0,
            MegArray::Triaxial,
            PriorArm::Free,
            GainMode::Separate,
            MegSkullMode::Fem,
            Bug2Overlay::CleanPatched,
            &all,
        );
        assert!(ev.joint.retained <= 1e-10, "joint retained {}", ev.joint.retained);
        assert!(ev.eeg.retained <= 1e-10, "eeg retained {}", ev.eeg.retained);
        assert!(ev.meg.retained <= 1e-10, "meg retained {}", ev.meg.retained);
    }

    #[test]
    fn prior_arm_superadditive_and_monotone_in_prior_tightness() {
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let all: Vec<usize> = (0..N_OPM_SITES).collect();
        let ev_loose = joint_eval(
            &ds,
            5,
            MegArray::Triaxial,
            PriorArm::Prior { scale: 2.0 },
            GainMode::Separate,
            MegSkullMode::Fem,
            Bug2Overlay::CleanPatched,
            &all,
        );
        let ev_prior = joint_eval(
            &ds,
            5,
            MegArray::Triaxial,
            PriorArm::Prior { scale: 1.0 },
            GainMode::Separate,
            MegSkullMode::Fem,
            Bug2Overlay::CleanPatched,
            &all,
        );
        let ev_tight = joint_eval(
            &ds,
            5,
            MegArray::Triaxial,
            PriorArm::Prior { scale: 0.5 },
            GainMode::Separate,
            MegSkullMode::Fem,
            Bug2Overlay::CleanPatched,
            &all,
        );
        let d_prior = prepare(
            &ds,
            5,
            MegArray::Triaxial,
            PriorArm::Prior { scale: 1.0 },
            GainMode::Separate,
            MegSkullMode::Fem,
            Bug2Overlay::CleanPatched,
            Modality::Joint,
            &all,
        );
        assert!(ev_prior.superadditive_ok);
        assert!(ev_prior.rank_consistent);
        assert!(
            ev_loose.joint.efficient <= ev_prior.joint.efficient + 1e-12
                && ev_prior.joint.efficient <= ev_tight.joint.efficient + 1e-12,
            "prior monotonicity violated: loose={} nom={} tight={}",
            ev_loose.joint.efficient,
            ev_prior.joint.efficient,
            ev_tight.joint.efficient
        );
        assert!(
            ev_prior.joint.efficient <= d_prior.prior_precision + 1e-12,
            "exceeded prior precision bound: {} > {}",
            ev_prior.joint.efficient,
            d_prior.prior_precision
        );
    }

    #[test]
    fn mixed_rank_theorem_unbiased_iff_exact_prewhitening() {
        use crate::mixed_rank::{MixedRankParams, evaluate_mixed_rank};
        let exact = evaluate_mixed_rank(MixedRankParams {
            whitening_mismatch: 0.0,
            true_rank: 1,
            signal_power: 0.3,
            noise_scale: 2.0,
            n_sensors: 32,
        });
        assert!(exact.dof_rv_unbiased, "dofRv must be unbiased when C = rho N^-1");
        assert!(exact.raw_rv_fooled, "raw rv must be fooled by higher rank at low SNR");

        let mismatched = evaluate_mixed_rank(MixedRankParams {
            whitening_mismatch: 1.0,
            true_rank: 1,
            signal_power: 0.05,
            noise_scale: 2.0,
            n_sensors: 32,
        });
        assert!(
            !mismatched.dof_rv_unbiased,
            "mixed_rank_only_if: C != rho N^-1 must allow a strictly better wrong-location competitor"
        );
    }

    #[test]
    fn evaluate_scenario_monotone_budget_and_finite_ellipsoids() {
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let cfg = ScenarioConfig::central_sep();
        let all: Vec<usize> = (0..N_OPM_SITES).collect();
        let sh = brain_shapes(&ds, Bug2Overlay::CleanPatched);
        let rep = evaluate_scenario(&ds, &cfg, 0, 10, &all[..41], Some(&sh));
        assert_eq!(rep.sources.len(), 64);
        assert!(rep.median_g >= 1.0);
        assert!(rep.region_eeg_at_1200.is_some());
        assert!(rep.region_joint_at_1200.is_some());
        for w in rep.budget_curve.windows(2) {
            assert!(
                w[1].inflation_prefix <= w[0].inflation_prefix + 1e-9,
                "inflation must be monotone non-increasing"
            );
        }
    }

    #[test]
    fn unsorted_active_sites_with_brain_noise_match_sorted_sites() {
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let sh = brain_shapes(&ds, Bug2Overlay::CleanPatched);
        let mut cfg = ScenarioConfig::central_sep();
        cfg.brain_noise_fraction = 0.25;
        cfg.opm_k = 12;
        let unsorted = [49, 61, 54, 28, 62, 2, 50, 38, 44, 41, 46, 30];
        let mut sorted = unsorted;
        sorted.sort_unstable();
        let r_unsorted = evaluate_scenario(&ds, &cfg, 5, 14, &unsorted, Some(&sh));
        let r_sorted = evaluate_scenario(&ds, &cfg, 5, 14, &sorted, Some(&sh));
        let diff = (r_unsorted.focus_eval.joint.efficient - r_sorted.focus_eval.joint.efficient).abs();
        assert!(diff < 1e-12, "unsorted vs sorted joint diff {diff}");
        assert_eq!(r_unsorted.n10_prefix.is_some(), r_sorted.n10_prefix.is_some());
        if let (Some(a), Some(b)) = (r_unsorted.n10_prefix, r_sorted.n10_prefix) {
            assert!((a - b).abs() / b.max(1e-12) < 1e-9, "n10 mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn compress_source_single_source_matches_uncompressed_for_both_gain_modes() {
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let all: Vec<usize> = (0..N_OPM_SITES).collect();
        for gain in [GainMode::Separate, GainMode::Shared] {
            let d = prepare(
                &ds,
                5,
                MegArray::Triaxial,
                PriorArm::Prior { scale: 1.0 },
                gain,
                MegSkullMode::Fem,
                Bug2Overlay::CleanPatched,
                Modality::Joint,
                &all,
            );
            let direct = efficient(&d.target, &d.nuisance, d.data_rows).efficient;
            let comp = compress_source(&d, &ds, true);
            let combined = combine_compressed(&[comp]);
            let pooled = efficient(&combined.target, &combined.nuisance, combined.data_rows).efficient;
            let rel = (direct - pooled).abs() / direct.max(1e-15);
            assert!(rel < 1e-9, "gain={gain:?}: direct={direct} pooled={pooled} rel={rel}");
        }
    }

    #[test]
    fn field_lab_topomaps_finite_confounded_on_eeg_and_skull_immune_on_opm() {
        use crate::field_lab::evaluate_field_lab;
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let cfg = ScenarioConfig::central_sep();
        let all: Vec<usize> = (0..N_OPM_SITES).collect();
        let sh = brain_shapes(&ds, Bug2Overlay::CleanPatched);
        let fl = evaluate_field_lab(&ds, &cfg, 5, &all[..34], 0.35, Some(&sh));
        assert!(fl.drift_norm_mm.is_finite() && fl.drift_norm_mm > 0.0);
        assert!(fl.eeg_true_uv.iter().all(|v| v.is_finite()));
        assert!(fl.eeg_fake_uv.iter().all(|v| v.is_finite()));
        assert!(fl.opm_true_ft.iter().all(|v| v.is_finite()));
        assert!(fl.opm_fake_ft.iter().all(|v| v.is_finite()));
        assert!(
            fl.eeg_confound_corr > 0.5,
            "EEG fake 6-DOF dipole must positively match skull shift: corr={}",
            fl.eeg_confound_corr
        );
        assert!(
            fl.opm_skull_shift_pct < fl.opm_dipole_shift_pct,
            "OPM must shift far less under true skull change ({:.2}%) than fake dipole ({:.2}%)",
            fl.opm_skull_shift_pct,
            fl.opm_dipole_shift_pct
        );
    }

    #[test]
    fn fleet_split_matches_full_evaluate_scenario_exactly() {
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let mut cfg = ScenarioConfig::central_sep();
        cfg.pool_k = 4;
        cfg.brain_noise_fraction = 0.20;
        let all: Vec<usize> = (0..N_OPM_SITES).collect();
        let sh = brain_shapes(&ds, Bug2Overlay::CleanPatched);
        let full = evaluate_scenario(&ds, &cfg, 5, 14, &all[..34], Some(&sh));
        let fleet = evaluate_fleet(&ds, &cfg, &all[..34]);
        let split = evaluate_scenario_with_fleet(&ds, &cfg, 5, 14, &all[..34], Some(&sh), &fleet);
        assert!((full.median_g - split.median_g).abs() < 1e-15);
        assert_eq!(full.pooling.len(), split.pooling.len());
        assert_eq!(full.ceiling_joint, split.ceiling_joint);
        if let (Some(a), Some(b)) = (full.n10_prefix, split.n10_prefix) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn pooling_prefix_slice_matches_direct_compress_to_1e12() {
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let cfg = ScenarioConfig::central_sep();
        let all: Vec<usize> = (0..N_OPM_SITES).collect();
        let sh = brain_shapes(&ds, Bug2Overlay::CleanPatched);
        let sites = &all[..34];
        let mut ids = vec![5_usize];
        for step in 1..N_SOURCES {
            if ids.len() >= 8 {
                break;
            }
            let cand = (5 + step * 7) % N_SOURCES;
            if cand != 14 && ds.valid[cand] && !ids.contains(&cand) {
                ids.push(cand);
            }
        }
        let comp_8: Vec<_> = ids
            .iter()
            .map(|&s| {
                let raw = prepare(&ds, s, cfg.array, cfg.arm, cfg.gain, cfg.meg_skull, cfg.bug2_overlay, Modality::Joint, sites);
                compress_source(&transform_design(&raw, &cfg, Some(&sh), sites), &ds, true)
            })
            .collect();
        let sliced_4 = combine_compressed(&comp_8[..4]);
        let direct_4: Vec<_> = ids[..4]
            .iter()
            .map(|&s| {
                let raw = prepare(&ds, s, cfg.array, cfg.arm, cfg.gain, cfg.meg_skull, cfg.bug2_overlay, Modality::Joint, sites);
                compress_source(&transform_design(&raw, &cfg, Some(&sh), sites), &ds, true)
            })
            .collect();
        let combined_direct = combine_compressed(&direct_4);
        let e1 = efficient(&sliced_4.target, &sliced_4.nuisance, sliced_4.data_rows).efficient;
        let e2 = efficient(&combined_direct.target, &combined_direct.nuisance, combined_direct.data_rows).efficient;
        assert!((e1 - e2).abs() / e2.max(1e-15) < 1e-12, "prefix slice {e1} != direct {e2}");
    }

    #[test]
    fn field_lab_respects_zero_meg_skull_oob_source_and_wwu_nose_up() {
        use crate::field_lab::evaluate_field_lab;
        let ds = Dataset::synthetic(HeadKind::Wwu);
        let mut cfg = ScenarioConfig::central_sep();
        cfg.meg_skull = MegSkullMode::Zeroed;
        cfg.q_nam = f64::NAN; // must gracefully fall back without panicking or emitting NaN
        let fl = evaluate_field_lab(&ds, &cfg, 999, &[0, 999, 1], 0.35, None);
        assert_eq!(fl.source, N_SOURCES - 1, "OOB source must clamp cleanly");
        assert!(
            fl.opm_skull_shift_pct < 1e-12,
            "MegSkullMode::Zeroed must freeze OPM skull shift to 0%, got {}",
            fl.opm_skull_shift_pct
        );
        assert!(fl.eeg_true_uv.iter().all(|v| v.is_finite()));
        assert!(fl.opm_true_ft.iter().all(|v| v.is_finite()));

        // Verify WWU CTF/ALS axis alignment: anterior (+X) maps to +Y (nose UP) and right (-Y) to +X!
        let mut max_x_idx = 0_usize;
        for i in 1..N_EEG {
            if ds.eeg_m[i][0] > ds.eeg_m[max_x_idx][0] {
                max_x_idx = i;
            }
        }
        assert!(
            fl.eeg_xy[max_x_idx][1] > 0.3,
            "WWU anterior (+X) electrode must project to +Y (nose UP), got {:?}",
            fl.eeg_xy[max_x_idx]
        );
    }
}
