//! 95% dipole localization confidence ellipsoids and rank-one skull-uncertainty propagation.
//!
//! Implements the exact variable-projection and delta-method equations from
//! `bioem.uq.confidence_regions` and `calibration_budget.information`.

use nalgebra::{DMatrix, Matrix3, Vector3};

use crate::fisher::prepare;
use crate::model::{
    Bug2Overlay, Dataset, GainMode, MegArray, MegSkullMode, Modality, N_EEG, PriorArm, RANK_TOL,
};

/// Exact `chi2.ppf(0.95, df = 3)` cutoff for 95% 3D confidence ellipsoids.
pub const CHI2_3_95: f64 = 7.814_727_903_251_179;

/// 3D localization confidence ellipsoid at a cortical dipole fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipsoid {
    /// Fitted dipole center in meters.
    pub center_m: [f64; 3],
    /// Position covariance in `m^2`.
    pub covariance: Matrix3<f64>,
    /// Ascending 95% semi-axis lengths in millimeters (`radii_mm[2]` is major semi-axis).
    pub radii_mm: [f64; 3],
    /// Unit eigenvector columns corresponding to `radii_mm`.
    pub axes: Matrix3<f64>,
    /// 95% ellipsoid volume in `mm^3`.
    pub volume_mm3: f64,
}

impl Ellipsoid {
    /// Construct a 95% ellipsoid from a `3×3` symmetric positive-definite covariance in `m^2`.
    pub fn from_covariance(center_m: [f64; 3], covariance: Matrix3<f64>) -> Option<Self> {
        let sym = (covariance + covariance.transpose()) * 0.5;
        let eig = sym.symmetric_eigen();
        let mut pairs: [(f64, Vector3<f64>); 3] = [
            (eig.eigenvalues[0], eig.eigenvectors.column(0).into_owned()),
            (eig.eigenvalues[1], eig.eigenvectors.column(1).into_owned()),
            (eig.eigenvalues[2], eig.eigenvectors.column(2).into_owned()),
        ];
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        if pairs[0].0 <= 0.0 || !pairs[2].0.is_finite() {
            return None;
        }
        let radii_mm = [
            (CHI2_3_95 * pairs[0].0).sqrt() * 1000.0,
            (CHI2_3_95 * pairs[1].0).sqrt() * 1000.0,
            (CHI2_3_95 * pairs[2].0).sqrt() * 1000.0,
        ];
        let axes = Matrix3::from_columns(&[pairs[0].1, pairs[1].1, pairs[2].1]);
        let volume_mm3 = (4.0 * std::f64::consts::PI / 3.0) * radii_mm[0] * radii_mm[1] * radii_mm[2];
        Some(Self {
            center_m,
            covariance: sym,
            radii_mm,
            axes,
            volume_mm3,
        })
    }
}

/// Precomputed target-source dipole sensitivity `(C, s, h)` at 1 unit target exposure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetSensitivity {
    /// Source center in meters.
    pub center_m: [f64; 3],
    /// Noise-only plug-in position covariance `C = (J_p^T J_p)^{-1}` at `exposure = 1` (`m^2`).
    pub cov_unit: Matrix3<f64>,
    /// Position drift per unit `ln(sigma_skull)` (`m`), invariant to scalar exposure scaling!
    pub sensitivity_m: Vector3<f64>,
    /// Rank-one inflation factor `h_unit = s^T C_unit^{-1} s` at `exposure = 1`.
    pub h_unit: f64,
}

/// Plug-in vs skull-uncertainty-inflated 95% localization region comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionComparison {
    /// Noise-only plug-in ellipsoid (assumes skull conductivity known perfectly).
    pub plugin: Ellipsoid,
    /// Delta-inflated ellipsoid including skull-calibration variance `sigma_ln^2`.
    pub delta: Ellipsoid,
    /// Volume inflation factor `V_delta / V_plugin = sqrt(1 + variance * h)`.
    pub volume_inflation: f64,
    /// Additional major semi-axis uncertainty `r_max(delta) - r_max(plugin)` in mm.
    pub delta_major_mm: f64,
}

impl TargetSensitivity {
    /// Evaluate plug-in vs inflated 95% regions at a given target exposure factor (`sqrt(N_eff)`)
    /// and log-skull calibration variance (`1 / I_eff`).
    pub fn regions(&self, target_exposure: f64, log_skull_variance: f64) -> Option<RegionComparison> {
        let inv_e2 = 1.0 / (target_exposure * target_exposure);
        let cov_plugin = self.cov_unit * inv_e2;
        let cov_delta = cov_plugin + (self.sensitivity_m * self.sensitivity_m.transpose()) * log_skull_variance;
        let plugin = Ellipsoid::from_covariance(self.center_m, cov_plugin)?;
        let delta = Ellipsoid::from_covariance(self.center_m, cov_delta)?;
        let h_eff = self.h_unit * target_exposure * target_exposure;
        let volume_inflation = (1.0 + log_skull_variance * h_eff).sqrt();
        Some(RegionComparison {
            delta_major_mm: delta.radii_mm[2] - plugin.radii_mm[2],
            plugin,
            delta,
            volume_inflation,
        })
    }

    /// Analytic rank-one volume inflation `sqrt(1 + variance * h_unit * target_exposure^2)`.
    pub fn inflation(&self, target_exposure: f64, log_skull_variance: f64) -> f64 {
        (1.0 + log_skull_variance * self.h_unit * target_exposure * target_exposure).sqrt()
    }
}

/// Orthonormal `(n-1) × n` Helmert contrast matrix matching `scipy.linalg.helmert(n, full=False)`.
pub fn helmert_contrast(n: usize) -> DMatrix<f64> {
    let mut h = DMatrix::<f64>::zeros(n - 1, n);
    for i in 0..(n - 1) {
        let k = i + 1;
        let kf = f64::from(u32::try_from(k).unwrap_or(u32::MAX));
        let denom = (kf * (kf + 1.0)).sqrt();
        for j in 0..k {
            h[(i, j)] = 1.0 / denom;
        }
        h[(i, k)] = -kf / denom;
    }
    h
}

/// Compute target-source localization sensitivity `(C_unit, s, h_unit)` with optional `(63×63)` EEG whitener.
pub fn target_sensitivity(
    dataset: &Dataset,
    source: usize,
    overlay: Bug2Overlay,
    eeg_whitener_63: Option<&DMatrix<f64>>,
) -> Option<TargetSensitivity> {
    let d = prepare(
        dataset,
        source,
        MegArray::Triaxial,
        PriorArm::Fixed,
        GainMode::Separate,
        MegSkullMode::Fem,
        overlay,
        Modality::Eeg,
        &[],
    );
    let contrast = helmert_contrast(N_EEG);
    let mut jp = &contrast * d.nuisance.columns(0, 3);
    let mut jm = &contrast * d.nuisance.columns(3, 3);
    let mut jk = &contrast * &d.target;

    if let Some(w) = eeg_whitener_63 {
        jp = w * jp;
        jm = w * jm;
        jk = w * jk;
    }

    // Profile out fitted moment via thin SVD (handles rank-deficient moments cleanly).
    let svd = jm.svd(true, false);
    let s_max = svd.singular_values[0];
    let rank = svd
        .singular_values
        .iter()
        .filter(|&&s| s > RANK_TOL * s_max)
        .count();
    if rank > 0
        && let Some(u) = svd.u
    {
        let u_r = u.columns(0, rank);
        let proj = u_r * (u_r.transpose() * &jp);
        jp -= proj;
    }

    let info_dyn = jp.transpose() * &jp;
    let info = Matrix3::from_fn(|r, c| info_dyn[(r, c)]);
    let cov_unit = info.try_inverse()?;
    let jpt_jk_dyn = jp.transpose() * &jk;
    let jpt_jk = Vector3::new(jpt_jk_dyn[0], jpt_jk_dyn[1], jpt_jk_dyn[2]);
    let sensitivity_m = -(cov_unit * jpt_jk);
    let h_unit = sensitivity_m.dot(&(info * sensitivity_m));

    Some(TargetSensitivity {
        center_m: dataset.rr_m[source],
        cov_unit,
        sensitivity_m,
        h_unit,
    })
}
