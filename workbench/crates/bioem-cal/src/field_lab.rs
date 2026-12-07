//! Live first-order Field & Dipole Topomap Lab (`Tab 2 · Field & Dipole Lab`).
//!
//! Uses columns already stored in `WLT1` (`col 0 = ∂/∂ln σ_skull`, `cols 1..4 = ∂/∂r`,
//! `cols 4..7 = ∂/∂q`, `col 7 = baseline signal`, plus 3D electrode/OPM coordinates) to show
//! the physical skull-depth confounding mechanism directly on sensor topomaps in `< 0.5 ms`:
//!
//! - **EEG maps:** `V(Δσ) = col7 + Δ·col0` vs counterfactual 6-DOF shifted dipole
//!   `V(δr, δq) = col7 + J_p δr + J_m δq` look nearly identical (high cosine similarity).
//! - **Magnetic maps (radial OPM or SQUID):** `B(Δσ) = col7 + Δ·col0` is nearly frozen
//!   (and identically frozen when `MegSkullMode::Zeroed`), whereas `B(δr, δq)` shifts
//!   dramatically — showing visually why OPMs pin down `(r, q)` while EEG measures `σ_skull`.

use nalgebra::{DMatrix, DVector, Vector3};

use crate::ellipsoid::{helmert_contrast, target_sensitivity};
use crate::fisher::{efficient, prepare, scale_snapshots};
use crate::model::{
    Dataset, HeadKind, MegArray, MegSkullMode, Modality, N_EEG, N_MEG, N_OPM_SITES, N_SOURCES,
    RANK_TOL, ScenarioConfig,
};
use crate::scenario::{BrainShapes, symmetric_whitener, transform_design};

/// Complete live output for the Field & Dipole Topomap Lab.
#[derive(Clone, Debug)]
pub struct FieldLabEval {
    /// Source index (`0..64`) currently visualized.
    pub source: usize,
    /// Whether the active magnetic array is cryogenic SQUID (`channels 192..256`) vs radial OPM (`3*s`).
    pub is_squid: bool,
    /// User-chosen log-skull shift `Δ = ln(σ_true / σ_nominal)` in `[-0.70, +0.70]`.
    pub delta_ln_skull: f64,
    /// Skull conductivity ratio `exp(Δ)` (`0.50× .. 2.00×`).
    pub skull_ratio: f64,
    /// 2D azimuthal head-disk coordinates `[-1, 1]^2` for all 64 EEG electrodes (`+Y` = nose UP, `+X` = right ear).
    pub eeg_xy: [[f64; 2]; N_EEG],
    /// 2D azimuthal head-disk coordinates `[-1, 1]^2` for all 64 magnetic sites (`+Y` = nose UP, `+X` = right ear).
    pub opm_xy: [[f64; 2]; N_OPM_SITES],
    /// Average-referenced EEG baseline signal (`col 7`, scaled to `µV` at `cfg.q_nam`).
    pub eeg_base_uv: [f64; N_EEG],
    /// EEG topomap under true skull shift `col7 + Δ·col0` (`µV`).
    pub eeg_true_uv: [f64; N_EEG],
    /// EEG topomap under counterfactual 6-DOF shifted dipole `col7 + J_p δr + J_m δq` (`µV`).
    pub eeg_fake_uv: [f64; N_EEG],
    /// Radial OPM/SQUID baseline signal (`col 7`, scaled to `fT` at `cfg.q_nam`).
    pub opm_base_ft: [f64; N_OPM_SITES],
    /// Radial OPM/SQUID topomap under true skull shift `col7 + Δ·col0` (`fT`; frozen when `Zeroed`).
    pub opm_true_ft: [f64; N_OPM_SITES],
    /// Radial OPM/SQUID topomap under counterfactual 6-DOF shifted dipole (`fT`).
    pub opm_fake_ft: [f64; N_OPM_SITES],
    /// Shared symmetric color scale (`max |V|`) across both EEG maps (`µV`).
    pub eeg_scale_uv: f64,
    /// Shared symmetric color scale (`max |B|`) across both magnetic maps (`fT`).
    pub opm_scale_ft: f64,
    /// First-order linear EEG-only dipole mislocalization vector `δr_fit = -sensitivity_m · Δ` in mm.
    pub drift_mm: [f64; 3],
    /// Magnitude `||δr_fit||` in millimeters.
    pub drift_norm_mm: f64,
    /// Relative dipole moment change `100 * ||δq_fit|| / q_0` (%) needed by the EEG-only solver.
    pub moment_change_pct: f64,
    /// Cosine similarity between EEG skull-shift delta `Δ·col0` and fitted `(δr, δq)` delta (`0..1`).
    pub eeg_confound_corr: f64,
    /// Relative EEG residual `||V_true - V_fake|| / ||ΔV_true||` in `%` (small = severely confounded!).
    pub eeg_residual_pct: f64,
    /// Relative magnetic change under true skull shift `||B_true - B_base|| / ||B_base||` in `%`.
    pub opm_skull_shift_pct: f64,
    /// Relative magnetic change under counterfactual dipole shift `||B_fake - B_base|| / ||B_base||` in `%`.
    pub opm_dipole_shift_pct: f64,
    /// Cramér–Rao SD `σ(ln σ̂_skull)` at `1,200` trials under EEG alone (percent `100 * σ`).
    pub crlb_pct_eeg: Option<f64>,
    /// Cramér–Rao SD `σ(ln σ̂_skull)` at `1,200` trials under EEG + active magnetic sensors (percent `100 * σ`).
    pub crlb_pct_joint: Option<f64>,
}

/// Project 3D scalp/helmet points onto a standard top-down 2D azimuthal equidistant head disk `[-1, 1]^2`
/// with `+Y` = anterior (nose UP) and `+X` = right ear.
///
/// Accounts for coordinate conventions:
/// - `HeadKind::Wwu` uses CTF/ALS-style axes (`+X` anterior/nose, `+Y` left ear, `+Z` superior),
///   so we map `right = -y`, `anterior = +x`.
/// - `HeadKind::Sphere4` is radially symmetric around `+Z` (`right = +x`, `anterior = +y`).
/// - Uses equatorial origin `z0 = 0.0` for upper-hemisphere caps (`min_z >= -0.02 m`) rather than the
///   upper-cap mean `z`, avoiding pole-compression distortion of lower temporal electrodes.
fn project_azimuthal<const N: usize>(pts: &[[f64; 3]; N], head: HeadKind) -> [[f64; 2]; N] {
    let nf = f64::from(u32::try_from(N).unwrap_or(64));
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz_mean = 0.0_f64;
    let mut min_z = f64::INFINITY;
    for p in pts {
        cx += p[0] / nf;
        cy += p[1] / nf;
        cz_mean += p[2] / nf;
        min_z = min_z.min(p[2]);
    }
    let cz = if min_z >= -0.02 { 0.0 } else { cz_mean };

    let mut out = [[0.0_f64; 2]; N];
    let mut max_r = 1e-6_f64;
    for (i, p) in pts.iter().enumerate() {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let dz = p[2] - cz;
        let (right, anterior) = match head {
            HeadKind::Wwu => (-dy, dx),
            HeadKind::Sphere4 => (dx, dy),
        };
        let r3 = (right * right + anterior * anterior + dz * dz)
            .sqrt()
            .max(1e-9);
        let theta = (dz / r3).clamp(-1.0, 1.0).acos();
        let rho = theta / std::f64::consts::FRAC_PI_2;
        let horiz = right.hypot(anterior);
        let (ux, uy) = if horiz > 1e-12 {
            (right / horiz, anterior / horiz)
        } else {
            (0.0, 0.0)
        };
        out[i] = [ux * rho, uy * rho];
        max_r = max_r.max(out[i][0].hypot(out[i][1]));
    }
    if max_r > 0.94 {
        let s = 0.94 / max_r;
        for pt in &mut out {
            pt[0] *= s;
            pt[1] *= s;
        }
    }
    out
}

fn norm_slice(a: &[f64]) -> f64 {
    a.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn diff_norm(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// Evaluate live EEG + magnetic topomaps, counterfactual 6-DOF `(δr, δq)` dipole drift, and skull recovery precision.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained 6-DOF variable-projection counterfactual EEG vs magnetic topomap solver"
)]
pub fn evaluate_field_lab(
    dataset: &Dataset,
    cfg: &ScenarioConfig,
    source: usize,
    active_sites: &[usize],
    delta_ln_skull: f64,
    shapes: Option<&BrainShapes>,
) -> FieldLabEval {
    let source = source.min(N_SOURCES - 1);
    let delta = if delta_ln_skull.is_finite() {
        delta_ln_skull.clamp(-0.70, 0.70)
    } else {
        0.0
    };
    let skull_ratio = delta.exp();
    let safe_q = if cfg.q_nam.is_finite() && cfg.q_nam > 0.0 {
        cfg.q_nam
    } else {
        10.0
    };
    let q_scale = safe_q / 10.0; // WLT1 archive baseline is q = 10 nA·m
    let is_squid = cfg.array == MegArray::Squid;

    // 1. Exact 6-DOF variable-projection EEG-only counterfactual dipole fit `(pos_shift, mom_shift)`:
    //    argmin_{dr, dq} || H_W (J_p dr + J_m dq - Δ J_k) ||^2
    let beta = if cfg.brain_noise_fraction.is_finite() {
        cfg.brain_noise_fraction.clamp(0.0, 0.90)
    } else {
        0.0
    };
    let eeg_w = (beta > 0.0)
        .then(|| shapes.map(|sh| symmetric_whitener(&sh.eeg, beta)))
        .flatten();
    let sens_m = target_sensitivity(dataset, source, cfg.bug2_overlay, eeg_w.as_ref())
        .map_or(Vector3::<f64>::zeros(), |ts| ts.sensitivity_m);
    let pos_shift = -sens_m * delta;
    let drift_mm = [
        pos_shift[0] * 1000.0,
        pos_shift[1] * 1000.0,
        pos_shift[2] * 1000.0,
    ];
    let drift_norm_mm = (drift_mm[0] * drift_mm[0]
        + drift_mm[1] * drift_mm[1]
        + drift_mm[2] * drift_mm[2])
    .sqrt();

    let mut pos_jac = DMatrix::<f64>::zeros(N_EEG, 3);
    let mut mom_jac = DMatrix::<f64>::zeros(N_EEG, 3);
    let mut skull_vec = DVector::<f64>::zeros(N_EEG);
    for i in 0..N_EEG {
        let ch = N_MEG + i;
        skull_vec[i] = dataset.value(ch, source, 0, cfg.bug2_overlay) * delta;
        for c in 0..3 {
            pos_jac[(i, c)] = dataset.value(ch, source, 1 + c, cfg.bug2_overlay);
            mom_jac[(i, c)] = dataset.value(ch, source, 4 + c, cfg.bug2_overlay);
        }
    }
    let contrast = helmert_contrast(N_EEG);
    let mut proj_pos = &contrast * &pos_jac;
    let mut proj_mom = &contrast * &mom_jac;
    let mut proj_skull = &contrast * &skull_vec;
    if let Some(w) = eeg_w.as_ref() {
        proj_pos = w * proj_pos;
        proj_mom = w * proj_mom;
        proj_skull = w * proj_skull;
    }
    let rhs = &proj_skull - &proj_pos * DVector::from_column_slice(pos_shift.as_slice());
    let svd_m = proj_mom.svd(true, true);
    let s_max = svd_m.singular_values[0];
    let mut mom_shift = Vector3::<f64>::zeros();
    if s_max > 0.0
        && let (Some(u), Some(v_t)) = (svd_m.u.as_ref(), svd_m.v_t.as_ref())
    {
        let ut_rhs = u.transpose() * &rhs;
        for k in 0..3 {
            let sv = svd_m.singular_values[k];
            if sv > RANK_TOL * s_max {
                let coeff = ut_rhs[k] / sv;
                for j in 0..3 {
                    mom_shift[j] += v_t[(k, j)] * coeff;
                }
            }
        }
    }
    // Archive moment magnitude is 10 nA·m = 1e-8 A·m
    let moment_change_pct = 100.0 * mom_shift.norm() / 1e-8;

    // 2. EEG topomaps (channels 256..320, average-referenced, converted to µV)
    let mut eeg_base_uv = [0.0_f64; N_EEG];
    let mut eeg_dskull = [0.0_f64; N_EEG];
    let mut eeg_dfake = [0.0_f64; N_EEG];
    for i in 0..N_EEG {
        let ch = N_MEG + i;
        eeg_base_uv[i] = dataset.value(ch, source, 7, cfg.bug2_overlay) * q_scale * 1e6;
        eeg_dskull[i] = skull_vec[i] * q_scale * 1e6;
        let df = pos_jac[(i, 0)] * pos_shift[0]
            + pos_jac[(i, 1)] * pos_shift[1]
            + pos_jac[(i, 2)] * pos_shift[2]
            + mom_jac[(i, 0)] * mom_shift[0]
            + mom_jac[(i, 1)] * mom_shift[1]
            + mom_jac[(i, 2)] * mom_shift[2];
        eeg_dfake[i] = df * q_scale * 1e6;
    }
    // Average-reference EEG
    let mean_base = eeg_base_uv.iter().sum::<f64>() / 64.0;
    let mean_skull = eeg_dskull.iter().sum::<f64>() / 64.0;
    let mean_fake = eeg_dfake.iter().sum::<f64>() / 64.0;
    let mut eeg_true_uv = [0.0_f64; N_EEG];
    let mut eeg_fake_uv = [0.0_f64; N_EEG];
    let mut eeg_scale_uv = 1e-6_f64;
    for i in 0..N_EEG {
        eeg_base_uv[i] -= mean_base;
        eeg_dskull[i] -= mean_skull;
        eeg_dfake[i] -= mean_fake;
        eeg_true_uv[i] = eeg_base_uv[i] + eeg_dskull[i];
        eeg_fake_uv[i] = eeg_base_uv[i] + eeg_dfake[i];
        eeg_scale_uv = eeg_scale_uv
            .max(eeg_true_uv[i].abs())
            .max(eeg_fake_uv[i].abs());
    }

    // Measure how closely the counterfactual 6-DOF shifted dipole mimics the true skull shift on EEG.
    let norm_skull = norm_slice(&eeg_dskull);
    let norm_fake = norm_slice(&eeg_dfake);
    let eeg_confound_corr = if norm_skull > 1e-12 && norm_fake > 1e-12 {
        let dot: f64 = eeg_dskull
            .iter()
            .zip(&eeg_dfake)
            .map(|(a, b)| a * b)
            .sum();
        (dot / (norm_skull * norm_fake)).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let eeg_residual_pct = if norm_skull > 1e-12 {
        100.0 * diff_norm(&eeg_true_uv, &eeg_fake_uv) / norm_skull
    } else {
        0.0
    };

    // 3. Magnetic topomaps (radial OPM `3 * s` or radial SQUID `192 + s`, converted to fT).
    // Respects `MegSkullMode::Zeroed` so toggling `∂B/∂σ = 0` visibly zeroes the true skull shift!
    let mut opm_base_ft = [0.0_f64; N_OPM_SITES];
    let mut opm_true_ft = [0.0_f64; N_OPM_SITES];
    let mut opm_fake_ft = [0.0_f64; N_OPM_SITES];
    let mut opm_scale_ft = 1e-6_f64;
    for s in 0..N_OPM_SITES {
        let ch = if is_squid { 192 + s } else { 3 * s };
        let base = dataset.value(ch, source, 7, cfg.bug2_overlay) * q_scale * 1e15;
        let dsk = if cfg.meg_skull == MegSkullMode::Zeroed {
            0.0
        } else {
            dataset.value(ch, source, 0, cfg.bug2_overlay) * delta * q_scale * 1e15
        };
        let df = (dataset.value(ch, source, 1, cfg.bug2_overlay) * pos_shift[0]
            + dataset.value(ch, source, 2, cfg.bug2_overlay) * pos_shift[1]
            + dataset.value(ch, source, 3, cfg.bug2_overlay) * pos_shift[2]
            + dataset.value(ch, source, 4, cfg.bug2_overlay) * mom_shift[0]
            + dataset.value(ch, source, 5, cfg.bug2_overlay) * mom_shift[1]
            + dataset.value(ch, source, 6, cfg.bug2_overlay) * mom_shift[2])
            * q_scale
            * 1e15;
        opm_base_ft[s] = base;
        opm_true_ft[s] = base + dsk;
        opm_fake_ft[s] = base + df;
        opm_scale_ft = opm_scale_ft
            .max(opm_true_ft[s].abs())
            .max(opm_fake_ft[s].abs());
    }
    let opm_bn = norm_slice(&opm_base_ft).max(1e-12);
    let opm_skull_shift_pct = 100.0 * diff_norm(&opm_true_ft, &opm_base_ft) / opm_bn;
    let opm_dipole_shift_pct = 100.0 * diff_norm(&opm_fake_ft, &opm_base_ft) / opm_bn;

    // 4. Skull recovery precision σ(ln σ̂) = 1 / sqrt(I_eff) at 1,200 trials (EEG vs EEG + active sites)
    let mut clean_sites: Vec<usize> = active_sites
        .iter()
        .copied()
        .filter(|&s| s < N_OPM_SITES)
        .collect();
    clean_sites.sort_unstable();
    clean_sites.dedup();
    if clean_sites.is_empty() {
        clean_sites = (0..N_OPM_SITES).collect();
    }
    let raw_eeg = prepare(
        dataset,
        source,
        cfg.array,
        cfg.arm,
        cfg.gain,
        cfg.meg_skull,
        cfg.bug2_overlay,
        Modality::Eeg,
        &[],
    );
    let raw_jnt = prepare(
        dataset,
        source,
        cfg.array,
        cfg.arm,
        cfg.gain,
        cfg.meg_skull,
        cfg.bug2_overlay,
        Modality::Joint,
        &clean_sites,
    );
    let mut safe_cfg = cfg.clone();
    safe_cfg.q_nam = safe_q;
    safe_cfg.brain_noise_fraction = beta;
    let de = scale_snapshots(&transform_design(&raw_eeg, &safe_cfg, shapes, &[]), 1200.0);
    let dj = scale_snapshots(&transform_design(&raw_jnt, &safe_cfg, shapes, &clean_sites), 1200.0);
    let ie = efficient(&de.target, &de.nuisance, de.data_rows).efficient;
    let ij = efficient(&dj.target, &dj.nuisance, dj.data_rows).efficient;
    let crlb_pct_eeg = (ie > 1e-18).then(|| 100.0 / ie.sqrt());
    let crlb_pct_joint = (ij > 1e-18).then(|| 100.0 / ij.sqrt());

    FieldLabEval {
        source,
        is_squid,
        delta_ln_skull: delta,
        skull_ratio,
        eeg_xy: project_azimuthal(&dataset.eeg_m, dataset.head),
        opm_xy: project_azimuthal(&dataset.opm_m, dataset.head),
        eeg_base_uv,
        eeg_true_uv,
        eeg_fake_uv,
        opm_base_ft,
        opm_true_ft,
        opm_fake_ft,
        eeg_scale_uv,
        opm_scale_ft,
        drift_mm,
        drift_norm_mm,
        moment_change_pct,
        eeg_confound_corr,
        eeg_residual_pct,
        opm_skull_shift_pct,
        opm_dipole_shift_pct,
        crlb_pct_eeg,
        crlb_pct_joint,
    }
}
