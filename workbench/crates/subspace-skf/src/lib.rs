//! Exact Invariant-Subspace Standardized Kalman Filtering (RW-SKF & BDF2-CR-SKF)
//! with zero-cost Bayesian marginal log-evidence.
//!
//! Mathematically certified in Lean 4 (`EegOpenProblems.SubspaceKalman`, 6 zero-`sorry` theorems):
//! when `P_0 = theta_0 I`, `Q = q I`, `A = a I` (or Kronecker `A_2 \otimes I` for Lahtinen's
//! BDF2 change-rate SKF, `arXiv:2504.01984`), every predictive covariance `P_{t|t-1}` and its
//! inverse square root `P_{t|t-1}^{-1/2}` remain strictly inside the `r`-dimensional (or `2r`)
//! row space of the lead field `L = R_L^T Q_L^T` (`r <= m`), eliminating the `O(n^3)` Schur
//! decomposition with **zero approximation error**.

#![forbid(unsafe_code)]

use nalgebra::{Cholesky, DMatrix, DVector, SymmetricEigen};
use std::f64::consts::PI;

/// Errors returned by SKF factorization or numerical checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkfError {
    /// Dimension mismatch between lead field, measurements, or noise covariance.
    Dimension(String),
    /// Non-positive-definite covariance or invalid hyperparameter.
    NotPositiveDefinite(String),
}

impl std::fmt::Display for SkfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dimension(msg) => write!(f, "SKF dimension error: {msg}"),
            Self::NotPositiveDefinite(msg) => write!(f, "SKF SPD error: {msg}"),
        }
    }
}

impl std::error::Error for SkfError {}

/// Configuration for Random-Walk or Stationary Ornstein-Uhlenbeck (damped AR(1)) SKF/RTS.
#[derive(Debug, Clone, Copy)]
pub struct RwSkfConfig {
    /// Initial isotropic prior variance `theta_0 > 0`.
    pub theta0: f64,
    /// Scalar state-transition leak `a` (`1.0` = pure random walk; `0 < a < 1` = damped AR(1) / OU).
    pub leak: f64,
    /// Process noise variance `q > 0`.
    pub process_var: f64,
}

impl RwSkfConfig {
    /// Exact Stationary Ornstein-Uhlenbeck (damped AR(1)) prior (`q = (1 - a^2) theta_0`).
    ///
    /// Certified by Lean 4 `stationary_ou_prior_invariant` & `stationary_ou_rts_cov_gap`:
    /// keeps `P_prior(t) ≡ theta_0 I` identically constant for all `t`, eliminating `O(t)`
    /// prior-dilution drift in RTS sLORETA standardization!
    ///
    /// # Errors
    /// Returns [`SkfError::NotPositiveDefinite`] if `theta0 <= 0` or `leak` is outside `(0, 1)`.
    pub fn stationary_ou(theta0: f64, leak: f64) -> Result<Self, SkfError> {
        if theta0 <= 0.0 || !theta0.is_finite() || leak <= 0.0 || leak >= 1.0 || !leak.is_finite() {
            return Err(SkfError::NotPositiveDefinite(
                "stationary OU requires theta0 > 0 and 0 < leak < 1".to_owned(),
            ));
        }
        Ok(Self {
            theta0,
            leak,
            process_var: (1.0 - leak * leak) * theta0,
        })
    }
}

/// Configuration for Exact Stationary Matérn-3/2 (`C^1` damped position-velocity SDE) RTS Smoother.
///
/// Certified by Lean 4 `matern32_stationary_lyapunov_pos`:
/// `F_2 = e^{-u} [[1+u, dt], [-lambda^2 dt, 1-u]]`, `Sigma_0 = diag(theta_x, lambda^2 theta_x)`,
/// `Q_2 = Sigma_0 - F_2 Sigma_0 F_2^T > 0` for every `u = lambda * dt > 0`.
/// Completely cures the `O(t^3)` velocity-RTS prior blowup while observing `y_t = L x_t + r_t`
/// directly (zero `6.5/dt^2` BDF2 finite-difference noise amplification; exact apples-to-apples
/// marginal log-evidence vs RW-SKF and OU-RTS!).
#[derive(Debug, Clone, Copy)]
pub struct Matern32CrConfig {
    /// Stationary position variance `theta_x > 0` (`theta_v = lambda^2 * theta_x`).
    pub theta_x: f64,
    /// Characteristic inverse neural timescale `lambda = 1 / tau > 0` (in `s^{-1}`).
    pub lambda: f64,
    /// Sampling interval `dt > 0` in seconds.
    pub dt: f64,
}

/// Configuration for Lahtinen's BDF2 Change-Rate SKF (`arXiv:2504.01984`, Eq. 6–15).
#[derive(Debug, Clone, Copy)]
pub struct Bdf2CrSkfConfig {
    /// Initial position prior variance `theta_x > 0`.
    pub theta_x: f64,
    /// Initial velocity prior variance `theta_v > 0`.
    pub theta_v: f64,
    /// Process noise base variance `q > 0` (`q_x = 2q/3`, `q_v = 2q/(3 dt^2)`).
    pub process_var: f64,
    /// Sampling interval `dt > 0` in seconds.
    pub dt: f64,
    /// If `true`, include exact instantaneous BDF2 cross-covariance `Cov(r_t, r_{v,t}) = (3/(2 dt)) R`.
    /// If `false`, reproduce Lahtinen (`arXiv:2504.01984`, Eq. 15) block-diagonal `blkdiag(R, 6.5/dt^2 R)`.
    pub exact_cross_cov: bool,
}

/// Output of a Standardized Kalman Filter pass across `T` time steps.
#[derive(Debug, Clone)]
pub struct SkfResult {
    /// Standardized source estimates `z_{t|t}` (`n` rows × `T` time columns).
    pub standardized: DMatrix<f64>,
    /// Unstandardized posterior mean `x_{t|t}` (`n` rows × `T` time columns).
    pub posterior_mean: DMatrix<f64>,
    /// Exact `3x3` dipole-block Hotelling / sLORETA standardized norms `sqrt(w_j^T G_j^{-1} w_j)`
    /// (`n/3` cortical locations × `T` time columns) when `n % 3 == 0` (Lean 4 `subspace_block_sloreta_zero_bias`).
    pub block3_hotelling: Option<DMatrix<f64>>,
    /// Exact marginal log-likelihood `log p(y_{1:T} | theta_0, q, R)` computed free from Cholesky(`S_t`).
    pub log_evidence: f64,
}

/// Orthonormal row-space factorization `L = R_L^T Q_L^T` (`Q_L: n × r`, `R_L: r × m`, `r = min(m, n)`).
#[derive(Debug, Clone)]
pub struct LeadfieldSubspace {
    /// Orthonormal columns `Q_L` (`n × r`, `Q_L^T Q_L = I_r`).
    pub q_basis: DMatrix<f64>,
    /// Compressed sensor factor `R_L` (`r × m`), so `L = R_L^T Q_L^T`.
    pub r_factor: DMatrix<f64>,
}

/// Diagnostics from automatic Gavish–Donoho (2014) SNR-matched leadfield subspace selection.
#[derive(Debug, Clone, Copy)]
pub struct GavishDonohoDiagnostics {
    /// Effective nonzero rank of the whitened leadfield (`sigma_k > 1e-10 * sigma_1`).
    pub m_eff: usize,
    /// Active temporal rank of sensor data (`y_k > 1e-3 * y_1`), guarding against filter stopband zeros.
    pub t_eff: usize,
    /// Aspect ratio `beta = min(m_eff, t_eff) / max(m_eff, t_eff)`.
    pub beta: f64,
    /// Exact Marchenko–Pastur distribution median `mu_beta`.
    pub mp_median: f64,
    /// Gavish–Donoho optimal hard threshold multiplier `omega(beta) = lambda*(beta) / sqrt(mu_beta)`.
    pub omega_beta: f64,
    /// Estimated in-band noise standard deviation in whitened sensor units.
    pub noise_sd_inband: f64,
    /// Number of data singular values exceeding `tau_gd = omega(beta) * y_med`.
    pub n_signal_modes_y: usize,
    /// Selected leadfield subspace rank `r_gd` (`SNR_k >= 1.0`).
    pub selected_rank: usize,
    /// Equivalent relative leadfield singular value cutoff `sigma_{r_gd} / sigma_1`.
    pub effective_sv_rel_tol: f64,
}

/// Exact Marchenko–Pastur distribution median `mu_beta` for aspect ratio `beta in (0, 1]`.
///
/// Uses the singularity-free change of variables `t(theta) = 1 + beta - 2 sqrt(beta) cos(theta)`
/// on `theta in [0, pi]`, yielding the smooth analytic CDF
/// `F_beta(theta0) = (2/pi) int_0^{theta0} sin^2(theta) / (1 + beta - 2 sqrt(beta) cos(theta)) dtheta`
/// evaluated to `< 1e-12` via composite midpoint quadrature and bisection.
#[must_use]
pub fn marchenko_pastur_median(beta: f64) -> f64 {
    let b = beta.clamp(1e-9, 1.0);
    let sb = b.sqrt();
    let integrand = |theta: f64| -> f64 {
        let s = theta.sin();
        let denom = 1.0 + b - 2.0 * sb * theta.cos();
        if denom <= 1e-15 {
            // Limit at beta = 1, theta -> 0: sin^2(theta) / (2*(1 - cos(theta))) = (1 + cos(theta))/2 -> 1
            (2.0 / std::f64::consts::PI) * 0.5 * (1.0 + theta.cos())
        } else {
            (2.0 / std::f64::consts::PI) * (s * s) / denom
        }
    };
    let cdf = |theta_hi: f64| -> f64 {
        let n_pts = 512_u32;
        let h = theta_hi / f64::from(n_pts);
        let mut sum = 0.0_f64;
        for i in 0..n_pts {
            let th = (f64::from(i) + 0.5) * h;
            sum += integrand(th);
        }
        sum * h
    };
    let mut lo = 0.0_f64;
    let mut hi = std::f64::consts::PI;
    for _ in 0..60 {
        let mid = f64::midpoint(lo, hi);
        if cdf(mid) < 0.5 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let th_med = f64::midpoint(lo, hi);
    (1.0 + b - 2.0 * sb * th_med.cos()).max(1e-12)
}

/// Gavish–Donoho (2014) optimal hard-threshold factor `omega(beta) = lambda*(beta) / sqrt(mu_beta)`.
#[must_use]
pub fn gavish_donoho_omega(beta: f64) -> (f64, f64) {
    let b = beta.clamp(1e-9, 1.0);
    let lam_star = (2.0 * (b + 1.0)
        + (8.0 * b) / (b + 1.0 + (b * b + 14.0 * b + 1.0).sqrt()))
    .sqrt();
    let mu_beta = marchenko_pastur_median(b);
    (lam_star / mu_beta.sqrt(), mu_beta)
}

impl LeadfieldSubspace {
    /// Compute thin Householder QR factorization of `L^T` once (`O(n m^2)`).
    ///
    /// # Errors
    /// Returns [`SkfError::Dimension`] if `L` is empty.
    pub fn from_leadfield(leadfield: &DMatrix<f64>) -> Result<Self, SkfError> {
        Self::from_leadfield_truncated(leadfield, 0.0)
    }

    /// Compute orthonormal row-space factorization `L_trunc = R_L^T Q_L^T` with optional
    /// Eckart-Young relative singular-value truncation `sigma_k >= sv_rel_tol * sigma_max`.
    ///
    /// When `sv_rel_tol <= 0.0`, returns the exact full thin QR factorization (`r = min(m, n)`).
    /// When `sv_rel_tol > 0.0`, compresses `R_0` (`r_0 x m`) via SVD and forms
    /// `Q_L = Q_0 U_{1:r}` (`Q_L^T Q_L = I_r`) and `R_L = Sigma_{1:r} V_{1:r}^T`, eliminating
    /// near-nullspace spherical-harmonic modes while preserving every Lean 4 `SubspaceKalman`
    /// invariance theorem identically on the retained `r`-dimensional subspace.
    ///
    /// # Errors
    /// Returns [`SkfError::Dimension`] if `L` is empty or `sv_rel_tol` is invalid.
    pub fn from_leadfield_truncated(
        leadfield: &DMatrix<f64>,
        sv_rel_tol: f64,
    ) -> Result<Self, SkfError> {
        let (m, n) = leadfield.shape();
        if m == 0 || n == 0 {
            return Err(SkfError::Dimension("leadfield must be non-empty".to_owned()));
        }
        if !sv_rel_tol.is_finite() || sv_rel_tol < 0.0 || sv_rel_tol >= 1.0 {
            return Err(SkfError::Dimension(
                "sv_rel_tol must be finite and in [0, 1)".to_owned(),
            ));
        }
        let lt = leadfield.transpose();
        let qr = lt.qr();
        let q_basis = qr.q();
        let r_factor = qr.r();
        if sv_rel_tol == 0.0 {
            return Ok(Self { q_basis, r_factor });
        }

        let svd = r_factor.svd(true, true);
        let (Some(u_mat), Some(vt_mat)) = (svd.u, svd.v_t) else {
            return Err(SkfError::NotPositiveDefinite(
                "SVD failed on QR R-factor".to_owned(),
            ));
        };
        let svals = &svd.singular_values;
        let s_max = svals.iter().copied().fold(0.0_f64, f64::max);
        let thresh = sv_rel_tol * s_max;
        let mut keep = 0_usize;
        for &sv in svals {
            if sv >= thresh && sv > 0.0 {
                keep += 1;
            }
        }
        let keep = keep.max(1);
        let u_keep = u_mat.columns(0, keep).into_owned();
        let q_trunc = &q_basis * &u_keep;
        let mut r_trunc = DMatrix::zeros(keep, m);
        for i in 0..keep {
            let sv = svals[i];
            for j in 0..m {
                r_trunc[(i, j)] = sv * vt_mat[(i, j)];
            }
        }
        Ok(Self {
            q_basis: q_trunc,
            r_factor: r_trunc,
        })
    }

    /// Automatic data-driven leadfield subspace selection via Gavish–Donoho (2014) optimal
    /// singular-value hard thresholding in the `R^{-1/2}`-whitened sensor space.
    ///
    /// Computes the exact Marchenko–Pastur noise floor `sigma_gd` from the active temporal rank
    /// `T_eff` of the projected whitened data `V_w^T R^{-1/2} Y` (immune to narrowband FIR stopband
    /// zeros and exact spatial projector nullspaces such as HFC), estimates the denoised isotropic
    /// source variance `theta_gd` from modes exceeding `tau_gd = omega(beta) * y_med`, and retains
    /// every whitened leadfield mode with prior-predicted Wiener SNR `theta_gd * sigma_k^2 / var_inband >= 1`.
    ///
    /// # Errors
    /// Returns [`SkfError`] if dimensions mismatch, `r_cov` is not SPD, or SVD fails.
    #[expect(
        clippy::too_many_lines,
        reason = "exact whitened-metric Gavish-Donoho noise estimation and Eckart-Young truncation"
    )]
    pub fn from_leadfield_gavish_donoho(
        leadfield: &DMatrix<f64>,
        y: &DMatrix<f64>,
        r_cov: &DMatrix<f64>,
    ) -> Result<(Self, GavishDonohoDiagnostics), SkfError> {
        let (m, n) = leadfield.shape();
        if m == 0 || n == 0 {
            return Err(SkfError::Dimension("leadfield must be non-empty".to_owned()));
        }
        if y.nrows() != m || y.ncols() == 0 {
            return Err(SkfError::Dimension(
                "data matrix Y must have m rows and at least 1 time step".to_owned(),
            ));
        }
        if r_cov.nrows() != m || r_cov.ncols() != m {
            return Err(SkfError::Dimension(
                "noise covariance R must be m x m".to_owned(),
            ));
        }
        let (r_sqrt, r_inv_sqrt) = sym_sqrt_and_inv_sqrt(r_cov)?;
        let lt = leadfield.transpose();
        let qr = lt.qr();
        let q_basis = qr.q();
        let r_factor = qr.r();

        // Whitened leadfield factor: L_w = R^{-1/2} L = (R^{-1/2} R_0^T) Q_0^T = (R_0 R^{-1/2})^T Q_0^T
        let m_w = &r_factor * &r_inv_sqrt;
        let svd_l = m_w.svd(true, true);
        let (Some(u_w), Some(vt_w)) = (svd_l.u, svd_l.v_t) else {
            return Err(SkfError::NotPositiveDefinite(
                "SVD failed on whitened QR R-factor".to_owned(),
            ));
        };
        let s_l = &svd_l.singular_values;
        let lf_sv_max = s_l.iter().copied().fold(0.0_f64, f64::max);
        if lf_sv_max <= 0.0 || !lf_sv_max.is_finite() {
            return Err(SkfError::Dimension(
                "leadfield has zero spectral norm".to_owned(),
            ));
        }
        let m_eff = s_l
            .iter()
            .filter(|&&sv| sv > 1e-10 * lf_sv_max)
            .count()
            .max(1);

        // Project whitened sensor data onto active leadfield left-singular modes V_w[:, 0..m_eff]
        // Note: rows of vt_w are the left singular vectors v_k^T of L_w!
        let y_w = &r_inv_sqrt * y;
        let v_eff_t = vt_w.rows(0, m_eff).into_owned();
        let y_eff = &v_eff_t * &y_w; // [m_eff, T]
        let t_steps = y.ncols();

        let svd_y = y_eff.svd(false, false);
        let s_y = &svd_y.singular_values;
        let data_sv_max = s_y.iter().copied().fold(0.0_f64, f64::max);
        let t_eff = if data_sv_max > 0.0 {
            s_y.iter()
                .filter(|&&sv| sv > 1e-3 * data_sv_max)
                .count()
                .max(1)
        } else {
            1
        };

        let m_eff_f = f64::from(u32::try_from(m_eff).unwrap_or(1));
        let t_eff_f = f64::from(u32::try_from(t_eff).unwrap_or(1));
        let t_steps_f = f64::from(u32::try_from(t_steps).unwrap_or(1));
        let min_dim = m_eff_f.min(t_eff_f);
        let max_dim = m_eff_f.max(t_eff_f);
        let beta = (min_dim / max_dim).clamp(1e-9, 1.0);
        let (omega_beta, mp_median) = gavish_donoho_omega(beta);

        // Exact median of the active descending singular values s_y[0..t_eff]
        let y_med = if t_eff % 2 == 1 {
            s_y[t_eff / 2]
        } else {
            f64::midpoint(s_y[t_eff / 2 - 1], s_y[t_eff / 2])
        };
        let tau_gd = omega_beta * y_med;
        let sigma_gd_raw = y_med / (max_dim * mp_median).sqrt();
        let var_inband = (sigma_gd_raw * sigma_gd_raw) * (t_eff_f / t_steps_f);

        let mut n_sig_y = 0_usize;
        let mut e_sig = 0.0_f64;
        for k in 0..t_eff {
            let sv = s_y[k];
            if sv > tau_gd {
                n_sig_y += 1;
                e_sig += (sv * sv - max_dim * sigma_gd_raw * sigma_gd_raw).max(0.0);
            }
        }

        let keep = if var_inband <= 1e-24 * (data_sv_max * data_sv_max).max(1e-30) {
            m_eff
        } else if e_sig <= 0.0 {
            1
        } else {
            let lf_energy: f64 = (0..m_eff).map(|k| s_l[k] * s_l[k]).sum();
            let theta_gd = (e_sig / t_steps_f) / lf_energy.max(1e-30);
            let mut r_sel = 0_usize;
            for k in 0..m_eff {
                if theta_gd * s_l[k] * s_l[k] >= var_inband {
                    r_sel += 1;
                }
            }
            r_sel.clamp(1, m_eff)
        };

        // Reconstruct R-metric Eckart-Young truncated factors:
        // Q_trunc = Q_0 * U_w[:, 0..keep]  (exact Q_trunc^T Q_trunc = I_keep)
        // R_trunc = Sigma_{0..keep} * V_w[:, 0..keep]^T * R^{1/2}  (so L_trunc = R_trunc^T Q_trunc^T)
        let u_keep = u_w.columns(0, keep).into_owned();
        let q_trunc = &q_basis * &u_keep;
        let vt_keep_unwhitened = vt_w.rows(0, keep).into_owned() * &r_sqrt;
        let mut r_trunc = DMatrix::zeros(keep, m);
        for i in 0..keep {
            let sv = s_l[i];
            for j in 0..m {
                r_trunc[(i, j)] = sv * vt_keep_unwhitened[(i, j)];
            }
        }
        let diag = GavishDonohoDiagnostics {
            m_eff,
            t_eff,
            beta,
            mp_median,
            omega_beta,
            noise_sd_inband: var_inband.sqrt(),
            n_signal_modes_y: n_sig_y,
            selected_rank: keep,
            effective_sv_rel_tol: s_l[keep - 1] / lf_sv_max,
        };
        Ok((
            Self {
                q_basis: q_trunc,
                r_factor: r_trunc,
            },
            diag,
        ))
    }

    /// Number of source DOFs `n`.
    pub fn n_sources(&self) -> usize {
        self.q_basis.nrows()
    }

    /// Subspace rank `r = min(m, n)`.
    pub fn rank(&self) -> usize {
        self.q_basis.ncols()
    }

    /// Number of sensors `m`.
    pub fn n_sensors(&self) -> usize {
        self.r_factor.ncols()
    }
}

fn symmetrize(a: &DMatrix<f64>) -> DMatrix<f64> {
    (a + a.transpose()) * 0.5
}

/// Exact Rutishauser cyclic Jacobi symmetric eigensolver (Demmel–Veselić high relative accuracy
/// on multi-scale SPD matrices where tridiagonal QR loses digits on small eigenvalues).
fn jacobi_sym_eigen(sym: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
    let dim = sym.nrows();
    let mut mat = sym.clone();
    let mut vecs = DMatrix::identity(dim, dim);
    let max_sweeps = 100_usize;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for row_p in 0..dim {
            for row_q in (row_p + 1)..dim {
                let apq = mat[(row_p, row_q)];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                let scale = (mat[(row_p, row_p)].abs() * mat[(row_q, row_q)].abs())
                    .sqrt()
                    .max(1e-300);
                if abs_apq <= 1e-15 * scale {
                    continue;
                }
                let app = mat[(row_p, row_p)];
                let aqq = mat[(row_q, row_q)];
                let tau = (aqq - app) / (2.0 * apq);
                let tan_t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let cos_t = 1.0 / tan_t.hypot(1.0);
                let sin_t = tan_t * cos_t;

                mat[(row_p, row_p)] = app - tan_t * apq;
                mat[(row_q, row_q)] = aqq + tan_t * apq;
                mat[(row_p, row_q)] = 0.0;
                mat[(row_q, row_p)] = 0.0;

                for idx in 0..dim {
                    if idx != row_p && idx != row_q {
                        let akp = mat[(idx, row_p)];
                        let akq = mat[(idx, row_q)];
                        let new_p = cos_t * akp - sin_t * akq;
                        let new_q = sin_t * akp + cos_t * akq;
                        mat[(idx, row_p)] = new_p;
                        mat[(row_p, idx)] = new_p;
                        mat[(idx, row_q)] = new_q;
                        mat[(row_q, idx)] = new_q;
                    }
                    let vkp = vecs[(idx, row_p)];
                    let vkq = vecs[(idx, row_q)];
                    vecs[(idx, row_p)] = cos_t * vkp - sin_t * vkq;
                    vecs[(idx, row_q)] = sin_t * vkp + cos_t * vkq;
                }
            }
        }
        let diag_max = (0..dim)
            .fold(0.0_f64, |acc, i| acc.max(mat[(i, i)].abs()))
            .max(1e-300);
        if max_off <= 1e-14 * diag_max {
            break;
        }
    }
    let vals = DVector::from_fn(dim, |i, _| mat[(i, i)]);
    (vals, vecs)
}

fn sym_sqrt_and_inv_sqrt(a: &DMatrix<f64>) -> Result<(DMatrix<f64>, DMatrix<f64>), SkfError> {
    let sym = symmetrize(a);
    let d = sym.nrows();
    let max_a = sym.abs().max().max(1e-300);
    let (eigenvalues, eigenvectors) = if d <= 256 {
        jacobi_sym_eigen(&sym)
    } else {
        let eig = SymmetricEigen::new(sym.clone());
        let re_err = (&eig.recompose() - &sym).abs().max();
        if re_err / max_a <= 1e-11 {
            (eig.eigenvalues, eig.eigenvectors)
        } else {
            jacobi_sym_eigen(&sym)
        }
    };
    let mut sqrt_diag = DVector::zeros(d);
    let mut isqrt_diag = DVector::zeros(d);
    for i in 0..d {
        let lam = eigenvalues[i];
        if lam <= 0.0 || !lam.is_finite() {
            return Err(SkfError::NotPositiveDefinite(format!(
                "non-positive eigenvalue {lam:e} during matrix square root"
            )));
        }
        sqrt_diag[i] = lam.sqrt();
        isqrt_diag[i] = 1.0 / sqrt_diag[i];
    }
    let mut vecs_pos = eigenvectors.clone();
    let mut vecs_inv = eigenvectors.clone();
    for j in 0..d {
        let s = sqrt_diag[j];
        let is = isqrt_diag[j];
        for i in 0..d {
            vecs_pos[(i, j)] *= s;
            vecs_inv[(i, j)] *= is;
        }
    }
    let vt = eigenvectors.transpose();
    Ok((symmetrize(&(vecs_pos * &vt)), symmetrize(&(vecs_inv * &vt))))
}

/// Symmetric PSD square-root factor `C` such that `C * C^T = A` (clamping tiny negative
/// floating-point noise eigenvalues to `0.0`), used for exact RTS sLORETA standardization
/// `Cov(x_{t|T}) = Q (P_prior - M_{t|T}) Q^T = (Q C) (Q C)^T`.
fn sym_psd_factor(a: &DMatrix<f64>) -> DMatrix<f64> {
    let sym = symmetrize(a);
    let d = sym.nrows();
    let max_a = sym.abs().max().max(1e-300);
    let (eigenvalues, eigenvectors) = if d <= 256 {
        jacobi_sym_eigen(&sym)
    } else {
        let eig = SymmetricEigen::new(sym.clone());
        let re_err = (&eig.recompose() - &sym).abs().max();
        if re_err / max_a <= 1e-11 {
            (eig.eigenvalues, eig.eigenvectors)
        } else {
            jacobi_sym_eigen(&sym)
        }
    };
    let mut factor = eigenvectors;
    for j in 0..d {
        let s = eigenvalues[j].max(0.0).sqrt();
        for i in 0..d {
            factor[(i, j)] *= s;
        }
    }
    factor
}

/// Compute exact `3x3` symmetric Hotelling quadratic form `w^T (G + eps I)^{-1} w` in closed form.
#[inline]
fn sym3_hotelling_sqrt(g00: f64, g11: f64, g22: f64, g01: f64, g02: f64, g12: f64, w: [f64; 3]) -> f64 {
    let tr = g00 + g11 + g22;
    if tr <= 0.0 || !tr.is_finite() {
        return 0.0;
    }
    // Tiny relative ridge guarantees stability on rank-2 MEG dipoles while keeping EEG exact to 1e-10
    let eps = 1e-10 * (tr / 3.0);
    let a00 = g00 + eps;
    let a11 = g11 + eps;
    let a22 = g22 + eps;
    let c00 = a11 * a22 - g12 * g12;
    let c01 = g02 * g12 - g01 * a22;
    let c02 = g01 * g12 - g02 * a11;
    let c11 = a00 * a22 - g02 * g02;
    let c12 = g01 * g02 - a00 * g12;
    let c22 = a00 * a11 - g01 * g01;
    let det = a00 * c00 + g01 * c01 + g02 * c02;
    if det <= 0.0 || !det.is_finite() {
        return 0.0;
    }
    let quad = (w[0] * (c00 * w[0] + 2.0 * (c01 * w[1] + c02 * w[2]))
        + w[1] * (c11 * w[1] + 2.0 * c12 * w[2])
        + w[2] * c22 * w[2])
        / det;
    quad.max(0.0).sqrt()
}

/// Compute `diag(Q * (C * C^T) * Q^T)` AND (when `n % 3 == 0`) exact `3x3` dipole-block Hotelling
/// / sLORETA scores `sqrt(w_j^T G_j^{-1} w_j)` in ONE cache-friendly parallel pass (`O(n r m)`).
#[expect(clippy::too_many_lines, reason = "fused cache-friendly diagonal + 3x3 dipole-block sLORETA parallel kernel")]
fn parallel_diag_and_block3(
    basis: &DMatrix<f64>,
    coeff: &DMatrix<f64>,
    w_vec: &DVector<f64>,
    threads: usize,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let n_rows = basis.nrows();
    let rank = basis.ncols();
    let n_cols = coeff.ncols();
    let do_block3 = n_rows > 0 && n_rows % 3 == 0;

    let mut q_rm = vec![0.0_f64; n_rows * rank];
    for j in 0..rank {
        for i in 0..n_rows {
            q_rm[i * rank + j] = basis[(i, j)];
        }
    }
    let mut c_rm = vec![0.0_f64; rank * n_cols];
    for k in 0..rank {
        for j in 0..n_cols {
            c_rm[k * n_cols + j] = coeff[(k, j)];
        }
    }

    if !do_block3 {
        let n_threads = threads.clamp(1, n_rows.max(1));
        let mut out = vec![0.0_f64; n_rows];
        let chunk = n_rows.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (tid, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let row_start = tid * chunk;
                let q_ref = &q_rm;
                let c_ref = &c_rm;
                s.spawn(move || {
                    let mut acc = vec![0.0_f64; n_cols];
                    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                        let row = row_start + local_i;
                        let q_row = &q_ref[row * rank..(row + 1) * rank];
                        acc.fill(0.0);
                        for (k, &qik) in q_row.iter().enumerate() {
                            let c_row = &c_ref[k * n_cols..(k + 1) * n_cols];
                            for j in 0..n_cols {
                                acc[j] += qik * c_row[j];
                            }
                        }
                        *dst = acc.iter().map(|&v| v * v).sum();
                    }
                });
            }
        });
        return (out, None);
    }

    let n_blocks = n_rows / 3;
    let n_threads = threads.clamp(1, n_blocks.max(1));
    let mut diag_out = vec![0.0_f64; n_rows];
    let mut blk_out = vec![0.0_f64; n_blocks];
    let chunk_b = n_blocks.div_ceil(n_threads);
    let w_slice = w_vec.as_slice();

    std::thread::scope(|s| {
        let mut diag_rest = diag_out.as_mut_slice();
        let mut blk_rest = blk_out.as_mut_slice();
        for tid in 0..n_threads {
            let b_start = tid * chunk_b;
            if b_start >= n_blocks {
                break;
            }
            let b_cnt = (n_blocks - b_start).min(chunk_b);
            let (d_slice, d_next) = diag_rest.split_at_mut(b_cnt * 3);
            let (b_slice, b_next) = blk_rest.split_at_mut(b_cnt);
            diag_rest = d_next;
            blk_rest = b_next;
            let q_ref = &q_rm;
            let c_ref = &c_rm;
            s.spawn(move || {
                let mut u0 = vec![0.0_f64; n_cols];
                let mut u1 = vec![0.0_f64; n_cols];
                let mut u2 = vec![0.0_f64; n_cols];
                for loc in 0..b_cnt {
                    let b = b_start + loc;
                    let r0 = b * 3;
                    let qr0 = &q_ref[r0 * rank..(r0 + 1) * rank];
                    let qr1 = &q_ref[(r0 + 1) * rank..(r0 + 2) * rank];
                    let qr2 = &q_ref[(r0 + 2) * rank..(r0 + 3) * rank];
                    u0.fill(0.0);
                    u1.fill(0.0);
                    u2.fill(0.0);
                    for k in 0..rank {
                        let q0 = qr0[k];
                        let q1 = qr1[k];
                        let q2 = qr2[k];
                        let c_row = &c_ref[k * n_cols..(k + 1) * n_cols];
                        for j in 0..n_cols {
                            let cj = c_row[j];
                            u0[j] += q0 * cj;
                            u1[j] += q1 * cj;
                            u2[j] += q2 * cj;
                        }
                    }
                    let mut g00 = 0.0_f64;
                    let mut g11 = 0.0_f64;
                    let mut g22 = 0.0_f64;
                    let mut g01 = 0.0_f64;
                    let mut g02 = 0.0_f64;
                    let mut g12 = 0.0_f64;
                    for j in 0..n_cols {
                        let a = u0[j];
                        let bv = u1[j];
                        let c = u2[j];
                        g00 += a * a;
                        g11 += bv * bv;
                        g22 += c * c;
                        g01 += a * bv;
                        g02 += a * c;
                        g12 += bv * c;
                    }
                    d_slice[loc * 3] = g00;
                    d_slice[loc * 3 + 1] = g11;
                    d_slice[loc * 3 + 2] = g22;
                    b_slice[loc] = sym3_hotelling_sqrt(
                        g00,
                        g11,
                        g22,
                        g01,
                        g02,
                        g12,
                        [w_slice[r0], w_slice[r0 + 1], w_slice[r0 + 2]],
                    );
                }
            });
        }
    });
    (diag_out, Some(blk_out))
}

/// Exact dense `O(T n^3)` Reference Random-Walk SKF (Lahtinen `arXiv:2504.01984`, §3.2).
/// Used as the published-algorithm gatekeeper against [`subspace_rw_skf`].
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
pub fn dense_rw_skf(
    leadfield: &DMatrix<f64>,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: RwSkfConfig,
) -> Result<SkfResult, SkfError> {
    let (n_sens, n_src) = leadfield.shape();
    let t_steps = measurements.ncols();
    if measurements.nrows() != n_sens || noise_cov.nrows() != n_sens || noise_cov.ncols() != n_sens {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta0 <= 0.0 || cfg.process_var <= 0.0 {
        return Err(SkfError::NotPositiveDefinite(
            "theta0 and process_var must be positive".to_owned(),
        ));
    }

    let mut state = DVector::zeros(n_src);
    let mut cov = DMatrix::from_diagonal_element(n_src, n_src, cfg.theta0);
    let eye_n = DMatrix::identity(n_src, n_src);
    let lt = leadfield.transpose();

    let mut z_out = DMatrix::zeros(n_src, t_steps);
    let mut x_out = DMatrix::zeros(n_src, t_steps);
    let mut log_ev = 0.0_f64;
    let m_f64 = f64::from(u32::try_from(n_sens).unwrap_or(0));

    for t in 0..t_steps {
        let x_pred = &state * cfg.leak;
        let p_pred = &cov * (cfg.leak * cfg.leak) + &eye_n * cfg.process_var;

        let p_lt = &p_pred * &lt;
        let s_mat = symmetrize(&(leadfield * &p_lt + noise_cov));
        let chol = Cholesky::new(s_mat.clone())
            .ok_or_else(|| SkfError::NotPositiveDefinite("S_t not SPD".to_owned()))?;
        let s_inv = chol.inverse();

        let y_t = measurements.column(t);
        let innov = y_t - leadfield * &x_pred;
        let l_s = chol.l();
        let whitened = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..n_sens {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + whitened.norm_squared());

        let k_gain = &p_lt * &s_inv;
        state = &x_pred + &k_gain * &innov;
        let joseph = &eye_n - &k_gain * leadfield;
        cov = symmetrize(
            &(&joseph * &p_pred * joseph.transpose() + &k_gain * noise_cov * k_gain.transpose()),
        );

        let (_, p_isqrt) = sym_sqrt_and_inv_sqrt(&p_pred)?;
        let pk = &p_isqrt * &k_gain;
        let d_mat = &pk * &s_mat * pk.transpose();
        let w_x = &p_isqrt * &state;
        for i in 0..n_src {
            let d_ii = d_mat[(i, i)];
            z_out[(i, t)] = if d_ii > 0.0 { w_x[i] / d_ii.sqrt() } else { 0.0 };
            x_out[(i, t)] = state[i];
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: None,
        log_evidence: log_ev,
    })
}

/// Exact Invariant-Subspace Random-Walk SKF (`O(T (m^3 + n m^2))`, zero `n × n` matrix ever formed).
///
/// Algebraically identical to [`dense_rw_skf`] (machine-checked in Lean 4:
/// `EegOpenProblems.SubspaceKalman`). Uses Joseph-stabilized `r × r` updates and returns exact
/// marginal log-evidence at zero extra cost.
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
pub fn subspace_rw_skf(
    subspace: &LeadfieldSubspace,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: RwSkfConfig,
    threads: usize,
) -> Result<SkfResult, SkfError> {
    let n = subspace.n_sources();
    let r = subspace.rank();
    let m = subspace.n_sensors();
    let t_steps = measurements.ncols();
    if measurements.nrows() != m || noise_cov.nrows() != m || noise_cov.ncols() != m {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta0 <= 0.0 || cfg.process_var <= 0.0 {
        return Err(SkfError::NotPositiveDefinite(
            "theta0 and process_var must be positive".to_owned(),
        ));
    }

    let r_l = &subspace.r_factor;
    let r_lt = r_l.transpose();
    let eye_r = DMatrix::identity(r, r);

    let mut a_hat = DVector::zeros(r);
    let mut m_core = DMatrix::from_diagonal_element(r, r, cfg.theta0);

    let mut z_out = DMatrix::zeros(n, t_steps);
    let mut x_out = DMatrix::zeros(n, t_steps);
    let mut blk3_out = (n % 3 == 0).then(|| DMatrix::zeros(n / 3, t_steps));
    let mut log_ev = 0.0_f64;
    let m_f64 = f64::from(u32::try_from(m).unwrap_or(0));

    for t in 0..t_steps {
        let a_pred = &a_hat * cfg.leak;
        let m_pred = symmetrize(&(&m_core * (cfg.leak * cfg.leak) + &eye_r * cfg.process_var));

        let m_rl = &m_pred * r_l;
        let s_mat = symmetrize(&(&r_lt * &m_rl + noise_cov));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let y_t = measurements.column(t);
        let innov = y_t - &r_lt * &a_pred;
        let u = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + u.norm_squared());

        let k_r = &m_rl * &s_inv;
        a_hat = &a_pred + &k_r * &innov;

        // Joseph-stabilized r x r covariance update guarantees SPD even at high SNR.
        let g_r = &eye_r - &k_r * &r_lt;
        m_core = symmetrize(&(&g_r * &m_pred * g_r.transpose() + &k_r * noise_cov * k_r.transpose()));

        let (core_half, core_inv_half) = sym_sqrt_and_inv_sqrt(&m_pred)?;
        // C_t^T = L_S^{-1} (R_L^T M_pred^{1/2}) => C_t = M_pred^{1/2} R_L L_S^{-T}
        let rhs_c = &r_lt * &core_half;
        let c_t_trans = l_s
            .solve_lower_triangular(&rhs_c)
            .ok_or_else(|| SkfError::NotPositiveDefinite("triangular solve failed".to_owned()))?;
        let c_t = c_t_trans.transpose();

        let x_vec = &subspace.q_basis * &a_hat;
        let w_vec = &subspace.q_basis * (&core_inv_half * &a_hat);
        let (diag_std, blk3_col) = parallel_diag_and_block3(&subspace.q_basis, &c_t, &w_vec, threads);

        for i in 0..n {
            let d_ii = diag_std[i];
            z_out[(i, t)] = if d_ii > 0.0 { w_vec[i] / d_ii.sqrt() } else { 0.0 };
            x_out[(i, t)] = x_vec[i];
        }
        if let (Some(dst_m), Some(col)) = (blk3_out.as_mut(), blk3_col) {
            for (b, &val) in col.iter().enumerate() {
                dst_m[(b, t)] = val;
            }
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: blk3_out,
        log_evidence: log_ev,
    })
}

/// Evaluate exact marginal log-evidence `log p(y_{1:T} | theta_0, q, R)` in `O(T m^3)` sensor-space
/// time ONLY — zero `O(n)` work per hyperparameter evaluation!
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
pub fn rw_skf_log_evidence_only(
    subspace: &LeadfieldSubspace,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: RwSkfConfig,
) -> Result<f64, SkfError> {
    let r = subspace.rank();
    let m = subspace.n_sensors();
    let t_steps = measurements.ncols();
    if measurements.nrows() != m || noise_cov.nrows() != m || noise_cov.ncols() != m {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta0 <= 0.0 || cfg.process_var <= 0.0 {
        return Err(SkfError::NotPositiveDefinite(
            "theta0 and process_var must be positive".to_owned(),
        ));
    }
    let r_l = &subspace.r_factor;
    let r_lt = r_l.transpose();
    let eye_r = DMatrix::identity(r, r);
    let mut a_hat = DVector::zeros(r);
    let mut m_core = DMatrix::from_diagonal_element(r, r, cfg.theta0);
    let mut log_ev = 0.0_f64;
    let m_f64 = f64::from(u32::try_from(m).unwrap_or(0));

    for t in 0..t_steps {
        let a_pred = &a_hat * cfg.leak;
        let m_pred = symmetrize(&(&m_core * (cfg.leak * cfg.leak) + &eye_r * cfg.process_var));
        let m_rl = &m_pred * r_l;
        let s_mat = symmetrize(&(&r_lt * &m_rl + noise_cov));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let innov = measurements.column(t) - &r_lt * &a_pred;
        let u = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + u.norm_squared());

        let k_r = &m_rl * &s_inv;
        a_hat = &a_pred + &k_r * &innov;
        let g_r = &eye_r - &k_r * &r_lt;
        m_core = symmetrize(&(&g_r * &m_pred * g_r.transpose() + &k_r * noise_cov * k_r.transpose()));
    }
    Ok(log_ev)
}

fn build_bdf2_velocity_measurements(y: &DMatrix<f64>, dt: f64) -> DMatrix<f64> {
    let (m, t_steps) = y.shape();
    let mut v_meas = DMatrix::zeros(m, t_steps);
    for t in 0..t_steps {
        for i in 0..m {
            v_meas[(i, t)] = if t >= 2 {
                (1.5 * y[(i, t)] - 2.0 * y[(i, t - 1)] + 0.5 * y[(i, t - 2)]) / dt
            } else if t == 1 {
                (y[(i, 1)] - y[(i, 0)]) / dt
            } else {
                0.0
            };
        }
    }
    v_meas
}

fn build_aug_noise_cov(noise_cov: &DMatrix<f64>, dt: f64, exact_cross_cov: bool) -> DMatrix<f64> {
    let m = noise_cov.nrows();
    let mut r_aug = DMatrix::zeros(2 * m, 2 * m);
    let inv_dt = 1.0 / dt;
    let rv_scale = 6.5 * inv_dt * inv_dt;
    let cross_scale = if exact_cross_cov { 1.5 * inv_dt } else { 0.0 };
    for i in 0..m {
        for j in 0..m {
            let rij = noise_cov[(i, j)];
            r_aug[(i, j)] = rij;
            r_aug[(m + i, m + j)] = rv_scale * rij;
            if exact_cross_cov {
                r_aug[(i, m + j)] = cross_scale * rij;
                r_aug[(m + i, j)] = cross_scale * rij;
            }
        }
    }
    r_aug
}

/// Exact Dense `O(T (2n)^3)` Reference BDF2 Change-Rate SKF (`arXiv:2504.01984`, Eq. 6–15).
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
pub fn dense_bdf2_cr_skf(
    leadfield: &DMatrix<f64>,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: Bdf2CrSkfConfig,
) -> Result<SkfResult, SkfError> {
    let (n_sens, n_src) = leadfield.shape();
    let t_steps = measurements.ncols();
    if measurements.nrows() != n_sens || noise_cov.nrows() != n_sens || noise_cov.ncols() != n_sens {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta_x <= 0.0 || cfg.theta_v <= 0.0 || cfg.process_var <= 0.0 || cfg.dt <= 0.0 {
        return Err(SkfError::NotPositiveDefinite("all CR-SKF scalars must be > 0".to_owned()));
    }

    let n2 = 2 * n_src;
    let m2 = 2 * n_sens;
    let mut a_mat = DMatrix::identity(n2, n2);
    for i in 0..n_src {
        a_mat[(i, n_src + i)] = cfg.dt;
    }
    let q_x = (2.0 / 3.0) * cfg.process_var;
    let q_v = (2.0 / 3.0) * cfg.process_var / (cfg.dt * cfg.dt);
    let mut q_mat = DMatrix::zeros(n2, n2);
    let mut cov = DMatrix::zeros(n2, n2);
    for i in 0..n_src {
        q_mat[(i, i)] = q_x;
        q_mat[(n_src + i, n_src + i)] = q_v;
        cov[(i, i)] = cfg.theta_x;
        cov[(n_src + i, n_src + i)] = cfg.theta_v;
    }
    let mut l_aug = DMatrix::zeros(m2, n2);
    for i in 0..n_sens {
        for j in 0..n_src {
            let val = leadfield[(i, j)];
            l_aug[(i, j)] = val;
            l_aug[(n_sens + i, n_src + j)] = val;
        }
    }
    let l_augt = l_aug.transpose();
    let r_aug = build_aug_noise_cov(noise_cov, cfg.dt, cfg.exact_cross_cov);
    let v_meas = build_bdf2_velocity_measurements(measurements, cfg.dt);
    let eye_2n = DMatrix::identity(n2, n2);

    let mut state = DVector::zeros(n2);
    let mut z_out = DMatrix::zeros(n_src, t_steps);
    let mut x_out = DMatrix::zeros(n_src, t_steps);
    let mut log_ev = 0.0_f64;
    let m2_f64 = f64::from(u32::try_from(m2).unwrap_or(0));

    for t in 0..t_steps {
        let x_pred = &a_mat * &state;
        let p_pred = symmetrize(&(&a_mat * &cov * a_mat.transpose() + &q_mat));

        let p_lt = &p_pred * &l_augt;
        let s_mat = symmetrize(&(&l_aug * &p_lt + &r_aug));
        let chol = Cholesky::new(s_mat.clone())
            .ok_or_else(|| SkfError::NotPositiveDefinite("CR-SKF S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let mut y_aug = DVector::zeros(m2);
        for i in 0..n_sens {
            y_aug[i] = measurements[(i, t)];
            y_aug[n_sens + i] = v_meas[(i, t)];
        }
        let innov = y_aug - &l_aug * &x_pred;
        let whitened = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m2 {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m2_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + whitened.norm_squared());

        let k_gain = &p_lt * &s_inv;
        state = &x_pred + &k_gain * &innov;
        let joseph = &eye_2n - &k_gain * &l_aug;
        cov = symmetrize(
            &(&joseph * &p_pred * joseph.transpose() + &k_gain * &r_aug * k_gain.transpose()),
        );

        let (_, p_isqrt) = sym_sqrt_and_inv_sqrt(&p_pred)?;
        let pk = &p_isqrt * &k_gain;
        let d_mat = &pk * &s_mat * pk.transpose();
        let w_x = &p_isqrt * &state;
        for i in 0..n_src {
            let d_ii = d_mat[(i, i)];
            z_out[(i, t)] = if d_ii > 0.0 { w_x[i] / d_ii.sqrt() } else { 0.0 };
            x_out[(i, t)] = state[i];
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: None,
        log_evidence: log_ev,
    })
}

/// Exact Invariant-Subspace BDF2 Change-Rate SKF (`O(T ((2m)^3 + n m^2))`).
///
/// Exploits the Kronecker invariance of `A = [[1, dt], [0, 1]] \otimes I_n`: the full `2n × 2n`
/// covariance and its inverse square root `P_{t|t-1}^{-1/2}` collapse algebraically to a `2r × 2r`
/// subspace core (`2r <= 2m`), matching [`dense_bdf2_cr_skf`] to `1e-13` with zero approximation!
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
pub fn subspace_bdf2_cr_skf(
    subspace: &LeadfieldSubspace,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: Bdf2CrSkfConfig,
    threads: usize,
) -> Result<SkfResult, SkfError> {
    let n = subspace.n_sources();
    let r = subspace.rank();
    let m = subspace.n_sensors();
    let t_steps = measurements.ncols();
    if measurements.nrows() != m || noise_cov.nrows() != m || noise_cov.ncols() != m {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta_x <= 0.0 || cfg.theta_v <= 0.0 || cfg.process_var <= 0.0 || cfg.dt <= 0.0 {
        return Err(SkfError::NotPositiveDefinite("all CR-SKF scalars must be > 0".to_owned()));
    }

    let r2 = 2 * r;
    let m2 = 2 * m;
    let mut a_2r = DMatrix::identity(r2, r2);
    for i in 0..r {
        a_2r[(i, r + i)] = cfg.dt;
    }
    let q_x = (2.0 / 3.0) * cfg.process_var;
    let q_v = (2.0 / 3.0) * cfg.process_var / (cfg.dt * cfg.dt);
    let mut q_2r = DMatrix::zeros(r2, r2);
    let mut m_core = DMatrix::zeros(r2, r2);
    for i in 0..r {
        q_2r[(i, i)] = q_x;
        q_2r[(r + i, r + i)] = q_v;
        m_core[(i, i)] = cfg.theta_x;
        m_core[(r + i, r + i)] = cfg.theta_v;
    }

    let mut r_aug_l = DMatrix::zeros(r2, m2);
    for i in 0..r {
        for j in 0..m {
            let val = subspace.r_factor[(i, j)];
            r_aug_l[(i, j)] = val;
            r_aug_l[(r + i, m + j)] = val;
        }
    }
    let r_aug_lt = r_aug_l.transpose();
    let r_aug = build_aug_noise_cov(noise_cov, cfg.dt, cfg.exact_cross_cov);
    let v_meas = build_bdf2_velocity_measurements(measurements, cfg.dt);
    let eye_2r = DMatrix::identity(r2, r2);

    let mut a_hat = DVector::zeros(r2);
    let mut z_out = DMatrix::zeros(n, t_steps);
    let mut x_out = DMatrix::zeros(n, t_steps);
    let mut blk3_out = (n % 3 == 0).then(|| DMatrix::zeros(n / 3, t_steps));
    let mut log_ev = 0.0_f64;
    let m2_f64 = f64::from(u32::try_from(m2).unwrap_or(0));

    for t in 0..t_steps {
        let a_pred = &a_2r * &a_hat;
        let m_pred = symmetrize(&(&a_2r * &m_core * a_2r.transpose() + &q_2r));

        let m_rl = &m_pred * &r_aug_l;
        let s_mat = symmetrize(&(&r_aug_lt * &m_rl + &r_aug));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("CR-SKF S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let mut y_aug = DVector::zeros(m2);
        for i in 0..m {
            y_aug[i] = measurements[(i, t)];
            y_aug[m + i] = v_meas[(i, t)];
        }
        let innov = y_aug - &r_aug_lt * &a_pred;
        let u = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m2 {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m2_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + u.norm_squared());

        let k_2r = &m_rl * &s_inv;
        a_hat = &a_pred + &k_2r * &innov;

        let g_2r = &eye_2r - &k_2r * &r_aug_lt;
        m_core = symmetrize(&(&g_2r * &m_pred * g_2r.transpose() + &k_2r * &r_aug * k_2r.transpose()));

        let (core_half, core_inv_half) = sym_sqrt_and_inv_sqrt(&m_pred)?;
        // Top r rows of C_t = (M_pred^{1/2} R_aug_L L_S^{-T}) correspond to the x-block!
        let rhs_c = &r_aug_lt * &core_half;
        let c_t_trans = l_s
            .solve_lower_triangular(&rhs_c)
            .ok_or_else(|| SkfError::NotPositiveDefinite("triangular solve failed".to_owned()))?;
        let c_top = c_t_trans.transpose().rows(0, r).into_owned();

        let a_x = a_hat.rows(0, r).into_owned();
        let w_sub = (&core_inv_half * &a_hat).rows(0, r).into_owned();
        let x_vec = &subspace.q_basis * &a_x;
        let w_vec = &subspace.q_basis * &w_sub;
        let (diag_std_x, blk3_col) =
            parallel_diag_and_block3(&subspace.q_basis, &c_top, &w_vec, threads);

        for i in 0..n {
            let d_ii = diag_std_x[i];
            z_out[(i, t)] = if d_ii > 0.0 { w_vec[i] / d_ii.sqrt() } else { 0.0 };
            x_out[(i, t)] = x_vec[i];
        }
        if let (Some(dst_m), Some(col)) = (blk3_out.as_mut(), blk3_col) {
            for (b, &val) in col.iter().enumerate() {
                dst_m[(b, t)] = val;
            }
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: blk3_out,
        log_evidence: log_ev,
    })
}

/// Exact Dense `O(T n^3)` Reference Random-Walk Rauch-Tung-Striebel (RTS) Smoother with exact
/// sLORETA standardization `Cov(x_{t|T}) = P_{t,prior} - P_{t|T}`.
/// Used as the machine-precision gatekeeper against [`subspace_rw_rts_smoother`].
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
pub fn dense_rw_rts_smoother(
    leadfield: &DMatrix<f64>,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: RwSkfConfig,
) -> Result<SkfResult, SkfError> {
    let (n_sens, n_src) = leadfield.shape();
    let t_steps = measurements.ncols();
    if measurements.nrows() != n_sens || noise_cov.nrows() != n_sens || noise_cov.ncols() != n_sens {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta0 <= 0.0 || cfg.process_var <= 0.0 {
        return Err(SkfError::NotPositiveDefinite(
            "theta0 and process_var must be positive".to_owned(),
        ));
    }
    if t_steps == 0 {
        return Ok(SkfResult {
            standardized: DMatrix::zeros(n_src, 0),
            posterior_mean: DMatrix::zeros(n_src, 0),
            block3_hotelling: None,
            log_evidence: 0.0,
        });
    }

    let eye_n = DMatrix::identity(n_src, n_src);
    let lt = leadfield.transpose();
    let mut state = DVector::zeros(n_src);
    let mut cov = DMatrix::from_diagonal_element(n_src, n_src, cfg.theta0);
    let mut prior_var = cfg.theta0;

    let mut x_filt = Vec::with_capacity(t_steps);
    let mut p_filt = Vec::with_capacity(t_steps);
    let mut x_pred_all = Vec::with_capacity(t_steps);
    let mut p_pred_all = Vec::with_capacity(t_steps);
    let mut c_prior_all = Vec::with_capacity(t_steps);
    let mut log_ev = 0.0_f64;
    let m_f64 = f64::from(u32::try_from(n_sens).unwrap_or(0));

    for t in 0..t_steps {
        let x_p = &state * cfg.leak;
        let p_p = symmetrize(&(&cov * (cfg.leak * cfg.leak) + &eye_n * cfg.process_var));
        prior_var = prior_var * (cfg.leak * cfg.leak) + cfg.process_var;

        let p_lt = &p_p * &lt;
        let s_mat = symmetrize(&(leadfield * &p_lt + noise_cov));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let innov = measurements.column(t) - leadfield * &x_p;
        let whitened = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..n_sens {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + whitened.norm_squared());

        let k_gain = &p_lt * &s_inv;
        state = &x_p + &k_gain * &innov;
        let joseph = &eye_n - &k_gain * leadfield;
        cov = symmetrize(
            &(&joseph * &p_p * joseph.transpose() + &k_gain * noise_cov * k_gain.transpose()),
        );

        x_pred_all.push(x_p);
        p_pred_all.push(p_p);
        x_filt.push(state.clone());
        p_filt.push(cov.clone());
        c_prior_all.push(prior_var);
    }

    let mut x_smooth = x_filt;
    let mut p_smooth = p_filt;
    for t in (0..t_steps.saturating_sub(1)).rev() {
        let chol_p = Cholesky::new(p_pred_all[t + 1].clone())
            .ok_or_else(|| SkfError::NotPositiveDefinite("dense P_{t+1|t} not SPD".to_owned()))?;
        let j_gain = (&p_smooth[t] * cfg.leak) * chol_p.inverse();
        let dx = &x_smooth[t + 1] - &x_pred_all[t + 1];
        let dp = &p_smooth[t + 1] - &p_pred_all[t + 1];
        x_smooth[t] = &x_smooth[t] + &j_gain * &dx;
        p_smooth[t] = symmetrize(&(&p_smooth[t] + &j_gain * &dp * j_gain.transpose()));
    }

    let mut z_out = DMatrix::zeros(n_src, t_steps);
    let mut x_out = DMatrix::zeros(n_src, t_steps);
    for t in 0..t_steps {
        let cov_xhat = &eye_n * c_prior_all[t] - &p_smooth[t];
        for i in 0..n_src {
            let v = cov_xhat[(i, i)];
            z_out[(i, t)] = if v > 0.0 { x_smooth[t][i] / v.sqrt() } else { 0.0 };
            x_out[(i, t)] = x_smooth[t][i];
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: None,
        log_evidence: log_ev,
    })
}

/// Exact Invariant-Subspace Random-Walk RTS Smoother (`O(T (m^3 + n m^2))`, `O(T m^2)` RAM).
///
/// Certified algebraically identical to [`dense_rw_rts_smoother`] in Lean 4
/// (`EegOpenProblems.SubspaceKalman.{subspace_rts_gain_eq, subspace_rts_mean_in_subspace,
/// subspace_rts_cov_in_subspace}`), storing only `T` matrices of size `r × r` instead of `n × n`
/// (`2,800,000x` RAM reduction on 223k-DOF cortical meshes) and computing fused exact `3x3`
/// zero-bias dipole-block Hotelling / sLORETA-RTS maps.
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
pub fn subspace_rw_rts_smoother(
    subspace: &LeadfieldSubspace,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: RwSkfConfig,
    threads: usize,
) -> Result<SkfResult, SkfError> {
    let n = subspace.n_sources();
    let r = subspace.rank();
    let m = subspace.n_sensors();
    let t_steps = measurements.ncols();
    if measurements.nrows() != m || noise_cov.nrows() != m || noise_cov.ncols() != m {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta0 <= 0.0 || cfg.process_var <= 0.0 {
        return Err(SkfError::NotPositiveDefinite(
            "theta0 and process_var must be positive".to_owned(),
        ));
    }
    if t_steps == 0 {
        return Ok(SkfResult {
            standardized: DMatrix::zeros(n, 0),
            posterior_mean: DMatrix::zeros(n, 0),
            block3_hotelling: (n % 3 == 0).then(|| DMatrix::zeros(n / 3, 0)),
            log_evidence: 0.0,
        });
    }

    let r_l = &subspace.r_factor;
    let r_lt = r_l.transpose();
    let eye_r = DMatrix::identity(r, r);

    let mut a_hat = DVector::zeros(r);
    let mut m_core = DMatrix::from_diagonal_element(r, r, cfg.theta0);
    let mut prior_var = cfg.theta0;

    let mut a_filt = Vec::with_capacity(t_steps);
    let mut m_filt = Vec::with_capacity(t_steps);
    let mut a_pred_all = Vec::with_capacity(t_steps);
    let mut m_pred_all = Vec::with_capacity(t_steps);
    let mut c_prior_all = Vec::with_capacity(t_steps);
    let mut log_ev = 0.0_f64;
    let m_f64 = f64::from(u32::try_from(m).unwrap_or(0));

    for t in 0..t_steps {
        let a_p = &a_hat * cfg.leak;
        let m_p = symmetrize(&(&m_core * (cfg.leak * cfg.leak) + &eye_r * cfg.process_var));
        prior_var = prior_var * (cfg.leak * cfg.leak) + cfg.process_var;

        let m_rl = &m_p * r_l;
        let s_mat = symmetrize(&(&r_lt * &m_rl + noise_cov));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let innov = measurements.column(t) - &r_lt * &a_p;
        let u = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + u.norm_squared());

        let k_r = &m_rl * &s_inv;
        a_hat = &a_p + &k_r * &innov;
        let g_r = &eye_r - &k_r * &r_lt;
        m_core = symmetrize(&(&g_r * &m_p * g_r.transpose() + &k_r * noise_cov * k_r.transpose()));

        a_pred_all.push(a_p);
        m_pred_all.push(m_p);
        a_filt.push(a_hat.clone());
        m_filt.push(m_core.clone());
        c_prior_all.push(prior_var);
    }

    // Exact backward RTS pass strictly inside the r x r invariant subspace!
    let mut a_smooth = a_filt;
    let mut m_smooth = m_filt;
    for t in (0..t_steps.saturating_sub(1)).rev() {
        let chol_p = Cholesky::new(m_pred_all[t + 1].clone())
            .ok_or_else(|| SkfError::NotPositiveDefinite("M_{t+1|t} not SPD".to_owned()))?;
        let j_q = (&m_smooth[t] * cfg.leak) * chol_p.inverse();
        let da = &a_smooth[t + 1] - &a_pred_all[t + 1];
        let dm = &m_smooth[t + 1] - &m_pred_all[t + 1];
        a_smooth[t] = &a_smooth[t] + &j_q * &da;
        m_smooth[t] = symmetrize(&(&m_smooth[t] + &j_q * &dm * j_q.transpose()));
    }

    let mut z_out = DMatrix::zeros(n, t_steps);
    let mut x_out = DMatrix::zeros(n, t_steps);
    let mut blk3_out = (n % 3 == 0).then(|| DMatrix::zeros(n / 3, t_steps));

    for t in 0..t_steps {
        // Exact Law of Total Covariance: Cov(x_{t|T}) = P_{t,prior} - P_{t|T} = Q (c_prior I - M_{t|T}) Q^T
        let delta_r = symmetrize(&(&eye_r * c_prior_all[t] - &m_smooth[t]));
        let c_fac = sym_psd_factor(&delta_r);
        let x_vec = &subspace.q_basis * &a_smooth[t];
        let (diag_std, blk3_col) =
            parallel_diag_and_block3(&subspace.q_basis, &c_fac, &x_vec, threads);
        for i in 0..n {
            let v = diag_std[i];
            z_out[(i, t)] = if v > 0.0 { x_vec[i] / v.sqrt() } else { 0.0 };
            x_out[(i, t)] = x_vec[i];
        }
        if let (Some(dst_m), Some(col)) = (blk3_out.as_mut(), blk3_col) {
            for (b, &val) in col.iter().enumerate() {
                dst_m[(b, t)] = val;
            }
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: blk3_out,
        log_evidence: log_ev,
    })
}

/// Exact Dense `O(T (2n)^3)` Reference BDF2 Change-Rate RTS Smoother for gatekeeping
/// [`subspace_bdf2_cr_rts_smoother`].
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
#[expect(clippy::too_many_lines, clippy::similar_names, reason = "explicit dense 2n x 2n BDF2-CR RTS smoother reference with position/velocity scalar variances")]
pub fn dense_bdf2_cr_rts_smoother(
    leadfield: &DMatrix<f64>,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: Bdf2CrSkfConfig,
) -> Result<SkfResult, SkfError> {
    let (n_sens, n_src) = leadfield.shape();
    let t_steps = measurements.ncols();
    if measurements.nrows() != n_sens || noise_cov.nrows() != n_sens || noise_cov.ncols() != n_sens {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta_x <= 0.0 || cfg.theta_v <= 0.0 || cfg.process_var <= 0.0 || cfg.dt <= 0.0 {
        return Err(SkfError::NotPositiveDefinite("all CR-SKF scalars must be > 0".to_owned()));
    }
    if t_steps == 0 {
        return Ok(SkfResult {
            standardized: DMatrix::zeros(n_src, 0),
            posterior_mean: DMatrix::zeros(n_src, 0),
            block3_hotelling: None,
            log_evidence: 0.0,
        });
    }

    let n2 = 2 * n_src;
    let m2 = 2 * n_sens;
    let mut a_mat = DMatrix::identity(n2, n2);
    for i in 0..n_src {
        a_mat[(i, n_src + i)] = cfg.dt;
    }
    let a_mat_t = a_mat.transpose();
    let q_x = (2.0 / 3.0) * cfg.process_var;
    let q_v = (2.0 / 3.0) * cfg.process_var / (cfg.dt * cfg.dt);
    let mut q_mat = DMatrix::zeros(n2, n2);
    let mut cov = DMatrix::zeros(n2, n2);
    for i in 0..n_src {
        q_mat[(i, i)] = q_x;
        q_mat[(n_src + i, n_src + i)] = q_v;
        cov[(i, i)] = cfg.theta_x;
        cov[(n_src + i, n_src + i)] = cfg.theta_v;
    }
    let mut l_aug = DMatrix::zeros(m2, n2);
    for i in 0..n_sens {
        for j in 0..n_src {
            let val = leadfield[(i, j)];
            l_aug[(i, j)] = val;
            l_aug[(n_sens + i, n_src + j)] = val;
        }
    }
    let l_augt = l_aug.transpose();
    let r_aug = build_aug_noise_cov(noise_cov, cfg.dt, cfg.exact_cross_cov);
    let v_meas = build_bdf2_velocity_measurements(measurements, cfg.dt);
    let eye_2n = DMatrix::identity(n2, n2);

    let mut state = DVector::zeros(n2);
    let mut c_xx = cfg.theta_x;
    let mut c_xv = 0.0_f64;
    let mut c_vv = cfg.theta_v;

    let mut x_filt = Vec::with_capacity(t_steps);
    let mut p_filt = Vec::with_capacity(t_steps);
    let mut x_pred_all = Vec::with_capacity(t_steps);
    let mut p_pred_all = Vec::with_capacity(t_steps);
    let mut prior_xx_all = Vec::with_capacity(t_steps);
    let mut log_ev = 0.0_f64;
    let m2_f64 = f64::from(u32::try_from(m2).unwrap_or(0));

    for t in 0..t_steps {
        let x_p = &a_mat * &state;
        let p_p = symmetrize(&(&a_mat * &cov * &a_mat_t + &q_mat));
        let next_xx = c_xx + 2.0 * cfg.dt * c_xv + cfg.dt * cfg.dt * c_vv + q_x;
        let next_xv = c_xv + cfg.dt * c_vv;
        let next_vv = c_vv + q_v;
        c_xx = next_xx;
        c_xv = next_xv;
        c_vv = next_vv;

        let p_lt = &p_p * &l_augt;
        let s_mat = symmetrize(&(&l_aug * &p_lt + &r_aug));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("CR-SKF S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let mut y_aug = DVector::zeros(m2);
        for i in 0..n_sens {
            y_aug[i] = measurements[(i, t)];
            y_aug[n_sens + i] = v_meas[(i, t)];
        }
        let innov = y_aug - &l_aug * &x_p;
        let whitened = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m2 {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m2_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + whitened.norm_squared());

        let k_gain = &p_lt * &s_inv;
        state = &x_p + &k_gain * &innov;
        let joseph = &eye_2n - &k_gain * &l_aug;
        cov = symmetrize(
            &(&joseph * &p_p * joseph.transpose() + &k_gain * &r_aug * k_gain.transpose()),
        );

        x_pred_all.push(x_p);
        p_pred_all.push(p_p);
        x_filt.push(state.clone());
        p_filt.push(cov.clone());
        prior_xx_all.push(c_xx);
    }

    let mut x_smooth = x_filt;
    let mut p_smooth = p_filt;
    for t in (0..t_steps.saturating_sub(1)).rev() {
        let chol_p = Cholesky::new(p_pred_all[t + 1].clone())
            .ok_or_else(|| SkfError::NotPositiveDefinite("dense CR P_{t+1|t} not SPD".to_owned()))?;
        let j_gain = (&p_smooth[t] * &a_mat_t) * chol_p.inverse();
        let dx = &x_smooth[t + 1] - &x_pred_all[t + 1];
        let dp = &p_smooth[t + 1] - &p_pred_all[t + 1];
        x_smooth[t] = &x_smooth[t] + &j_gain * &dx;
        p_smooth[t] = symmetrize(&(&p_smooth[t] + &j_gain * &dp * j_gain.transpose()));
    }

    let mut z_out = DMatrix::zeros(n_src, t_steps);
    let mut x_out = DMatrix::zeros(n_src, t_steps);
    for t in 0..t_steps {
        for i in 0..n_src {
            let v = prior_xx_all[t] - p_smooth[t][(i, i)];
            z_out[(i, t)] = if v > 0.0 { x_smooth[t][i] / v.sqrt() } else { 0.0 };
            x_out[(i, t)] = x_smooth[t][i];
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: None,
        log_evidence: log_ev,
    })
}

/// Exact Invariant-Subspace BDF2 Change-Rate RTS Smoother (`O(T ((2m)^3 + n m^2))`, `O(T (2m)^2)` RAM).
///
/// Exploits Kronecker invariance of `A = [[1, dt], [0, 1]] \otimes I_n`: both the forward filter
/// and the backward RTS smoother remain strictly inside the `2r`-dimensional subspace, matching
/// [`dense_bdf2_cr_rts_smoother`] to `< 1e-12` while eliminating causal phase lag and computing
/// exact zero-bias `3x3` dipole-block sLORETA-RTS maps.
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
#[expect(clippy::too_many_lines, clippy::similar_names, reason = "forward 2r subspace CR-SKF + backward exact RTS smoother + fused 3x3 block sLORETA")]
pub fn subspace_bdf2_cr_rts_smoother(
    subspace: &LeadfieldSubspace,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: Bdf2CrSkfConfig,
    threads: usize,
) -> Result<SkfResult, SkfError> {
    let n = subspace.n_sources();
    let r = subspace.rank();
    let m = subspace.n_sensors();
    let t_steps = measurements.ncols();
    if measurements.nrows() != m || noise_cov.nrows() != m || noise_cov.ncols() != m {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    if cfg.theta_x <= 0.0 || cfg.theta_v <= 0.0 || cfg.process_var <= 0.0 || cfg.dt <= 0.0 {
        return Err(SkfError::NotPositiveDefinite("all CR-SKF scalars must be > 0".to_owned()));
    }
    if t_steps == 0 {
        return Ok(SkfResult {
            standardized: DMatrix::zeros(n, 0),
            posterior_mean: DMatrix::zeros(n, 0),
            block3_hotelling: (n % 3 == 0).then(|| DMatrix::zeros(n / 3, 0)),
            log_evidence: 0.0,
        });
    }

    let r2 = 2 * r;
    let m2 = 2 * m;
    let mut a_2r = DMatrix::identity(r2, r2);
    for i in 0..r {
        a_2r[(i, r + i)] = cfg.dt;
    }
    let a_2rt = a_2r.transpose();
    let q_x = (2.0 / 3.0) * cfg.process_var;
    let q_v = (2.0 / 3.0) * cfg.process_var / (cfg.dt * cfg.dt);
    let mut q_2r = DMatrix::zeros(r2, r2);
    let mut m_core = DMatrix::zeros(r2, r2);
    for i in 0..r {
        q_2r[(i, i)] = q_x;
        q_2r[(r + i, r + i)] = q_v;
        m_core[(i, i)] = cfg.theta_x;
        m_core[(r + i, r + i)] = cfg.theta_v;
    }

    let mut r_aug_l = DMatrix::zeros(r2, m2);
    for i in 0..r {
        for j in 0..m {
            let val = subspace.r_factor[(i, j)];
            r_aug_l[(i, j)] = val;
            r_aug_l[(r + i, m + j)] = val;
        }
    }
    let r_aug_lt = r_aug_l.transpose();
    let r_aug = build_aug_noise_cov(noise_cov, cfg.dt, cfg.exact_cross_cov);
    let v_meas = build_bdf2_velocity_measurements(measurements, cfg.dt);
    let eye_2r = DMatrix::identity(r2, r2);
    let eye_r = DMatrix::identity(r, r);

    let mut a_hat = DVector::zeros(r2);
    let mut c_xx = cfg.theta_x;
    let mut c_xv = 0.0_f64;
    let mut c_vv = cfg.theta_v;

    let mut a_filt = Vec::with_capacity(t_steps);
    let mut m_filt = Vec::with_capacity(t_steps);
    let mut a_pred_all = Vec::with_capacity(t_steps);
    let mut m_pred_all = Vec::with_capacity(t_steps);
    let mut prior_xx_all = Vec::with_capacity(t_steps);
    let mut log_ev = 0.0_f64;
    let m2_f64 = f64::from(u32::try_from(m2).unwrap_or(0));

    for t in 0..t_steps {
        let a_p = &a_2r * &a_hat;
        let m_p = symmetrize(&(&a_2r * &m_core * &a_2rt + &q_2r));
        let next_xx = c_xx + 2.0 * cfg.dt * c_xv + cfg.dt * cfg.dt * c_vv + q_x;
        let next_xv = c_xv + cfg.dt * c_vv;
        let next_vv = c_vv + q_v;
        c_xx = next_xx;
        c_xv = next_xv;
        c_vv = next_vv;

        let m_rl = &m_p * &r_aug_l;
        let s_mat = symmetrize(&(&r_aug_lt * &m_rl + &r_aug));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("CR-SKF S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let mut y_aug = DVector::zeros(m2);
        for i in 0..m {
            y_aug[i] = measurements[(i, t)];
            y_aug[m + i] = v_meas[(i, t)];
        }
        let innov = y_aug - &r_aug_lt * &a_p;
        let u = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m2 {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m2_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + u.norm_squared());

        let k_2r = &m_rl * &s_inv;
        a_hat = &a_p + &k_2r * &innov;
        let g_2r = &eye_2r - &k_2r * &r_aug_lt;
        m_core = symmetrize(&(&g_2r * &m_p * g_2r.transpose() + &k_2r * &r_aug * k_2r.transpose()));

        a_pred_all.push(a_p);
        m_pred_all.push(m_p);
        a_filt.push(a_hat.clone());
        m_filt.push(m_core.clone());
        prior_xx_all.push(c_xx);
    }

    let mut a_smooth = a_filt;
    let mut m_smooth = m_filt;
    for t in (0..t_steps.saturating_sub(1)).rev() {
        let chol_p = Cholesky::new(m_pred_all[t + 1].clone())
            .ok_or_else(|| SkfError::NotPositiveDefinite("CR M_{t+1|t} not SPD".to_owned()))?;
        let j_2r = (&m_smooth[t] * &a_2rt) * chol_p.inverse();
        let da = &a_smooth[t + 1] - &a_pred_all[t + 1];
        let dm = &m_smooth[t + 1] - &m_pred_all[t + 1];
        a_smooth[t] = &a_smooth[t] + &j_2r * &da;
        m_smooth[t] = symmetrize(&(&m_smooth[t] + &j_2r * &dm * j_2r.transpose()));
    }

    let mut z_out = DMatrix::zeros(n, t_steps);
    let mut x_out = DMatrix::zeros(n, t_steps);
    let mut blk3_out = (n % 3 == 0).then(|| DMatrix::zeros(n / 3, t_steps));

    for t in 0..t_steps {
        let m_xx = m_smooth[t].view((0, 0), (r, r)).into_owned();
        let delta_x = symmetrize(&(&eye_r * prior_xx_all[t] - &m_xx));
        let c_fac = sym_psd_factor(&delta_x);
        let a_x = a_smooth[t].rows(0, r).into_owned();
        let x_vec = &subspace.q_basis * &a_x;
        let (diag_std, blk3_col) =
            parallel_diag_and_block3(&subspace.q_basis, &c_fac, &x_vec, threads);
        for i in 0..n {
            let v = diag_std[i];
            z_out[(i, t)] = if v > 0.0 { x_vec[i] / v.sqrt() } else { 0.0 };
            x_out[(i, t)] = x_vec[i];
        }
        if let (Some(dst_m), Some(col)) = (blk3_out.as_mut(), blk3_col) {
            for (b, &val) in col.iter().enumerate() {
                dst_m[(b, t)] = val;
            }
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: blk3_out,
        log_evidence: log_ev,
    })
}

fn matern32_blocks(cfg: Matern32CrConfig) -> Result<([f64; 4], [f64; 4], f64), SkfError> {
    if cfg.theta_x <= 0.0
        || cfg.lambda <= 0.0
        || cfg.dt <= 0.0
        || !cfg.theta_x.is_finite()
        || !cfg.lambda.is_finite()
        || !cfg.dt.is_finite()
    {
        return Err(SkfError::NotPositiveDefinite(
            "Matern-3/2 requires finite positive theta_x, lambda, dt".to_owned(),
        ));
    }
    // Exact dimensionless state [x, v/lambda] matching Lean 4 `matern32NormTransition`!
    // Eliminates the O(lambda^2 ~ 10^6) block conditioning mismatch while keeping y_t = L x_t + r_t
    // and marginal log-evidence mathematically identical to [x, v].
    let u = cfg.lambda * cfg.dt;
    let e = (-u).exp();
    let e2 = e * e;
    let f = [e * (1.0 + u), e * u, -e * u, e * (1.0 - u)];
    // Exact Lyapunov Q_2 = theta_x * (I_2 - F_norm F_norm^T), strictly SPD for all u > 0
    let q00 = cfg.theta_x * (1.0 - e2 * (1.0 + 2.0 * u + 2.0 * u * u));
    let q01 = cfg.theta_x * (2.0 * e2 * u * u);
    let q11 = cfg.theta_x * (1.0 - e2 * (1.0 - 2.0 * u + 2.0 * u * u));
    if q00 <= 0.0 || q11 <= 0.0 || q00 * q11 - q01 * q01 <= 0.0 {
        return Err(SkfError::NotPositiveDefinite(
            "Matern-3/2 discrete Lyapunov Q_2 underflowed SPD (u too small)".to_owned(),
        ));
    }
    Ok((f, [q00, q01, q01, q11], cfg.theta_x))
}

/// Fast `O(T (m^3 + r^2 m))` exact marginal log-evidence `log p(y_{1:T} | theta_x, lambda, R)`
/// for the Stationary Matérn-3/2 `C^1` state-space model exploiting the exact block-scalar
/// transition `F = F_2 ⊗ I_r` (`O(r^2)` prediction with ZERO `2r × 2r` matrix multiplications)
/// and exact Cholesky-whitened covariance updates.
/// Directly comparable (true Bayes factor!) against [`rw_skf_log_evidence_only`] because both
/// observe the identical `m`-channel sensor vector `y_t = L x_t + r_t`.
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
#[expect(
    clippy::similar_names,
    reason = "standard 2x2 position/velocity block covariance notation"
)]
pub fn matern32_log_evidence_only(
    subspace: &LeadfieldSubspace,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: Matern32CrConfig,
) -> Result<f64, SkfError> {
    let r = subspace.rank();
    let m = subspace.n_sensors();
    let t_steps = measurements.ncols();
    if measurements.nrows() != m || noise_cov.nrows() != m || noise_cov.ncols() != m {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    let (f2, q2, theta_v) = matern32_blocks(cfg)?;
    let (f00, f01, f10, f11) = (f2[0], f2[1], f2[2], f2[3]);
    let (q00, q01, q11) = (q2[0], q2[1], q2[3]);

    let r_l = &subspace.r_factor;
    let r_lt = r_l.transpose();

    let mut pos_hat = DVector::zeros(r);
    let mut vel_hat = DVector::zeros(r);
    let mut cov_xx = DMatrix::from_diagonal_element(r, r, cfg.theta_x);
    let mut cov_xv = DMatrix::zeros(r, r);
    let mut cov_vv = DMatrix::from_diagonal_element(r, r, theta_v);

    let mut log_ev = 0.0_f64;
    let m_f64 = f64::from(u32::try_from(m).unwrap_or(0));

    for t in 0..t_steps {
        // Exact O(r^2) block-scalar prediction for F = F_2 ⊗ I_r (zero matrix multiplies!)
        let pos_p = &pos_hat * f00 + &vel_hat * f01;
        let vel_p = &pos_hat * f10 + &vel_hat * f11;
        let cov_vx = cov_xv.transpose();
        let sym_xv = &cov_xv + &cov_vx;

        let mut pred_xx = &cov_xx * (f00 * f00) + &sym_xv * (f00 * f01) + &cov_vv * (f01 * f01);
        let mut pred_xv = &cov_xx * (f00 * f10)
            + &cov_xv * (f00 * f11)
            + &cov_vx * (f01 * f10)
            + &cov_vv * (f01 * f11);
        let mut pred_vv = &cov_xx * (f10 * f10) + &sym_xv * (f10 * f11) + &cov_vv * (f11 * f11);
        for i in 0..r {
            pred_xx[(i, i)] += q00;
            pred_xv[(i, i)] += q01;
            pred_vv[(i, i)] += q11;
        }
        pred_xx = symmetrize(&pred_xx);
        pred_vv = symmetrize(&pred_vv);

        let proj_x = &pred_xx * r_l;
        let proj_v = pred_xv.transpose() * r_l;
        let s_mat = symmetrize(&(&r_lt * &proj_x + noise_cov));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Matern32 S_t not SPD".to_owned()))?;
        let l_s = chol.l();

        let innov = measurements.column(t) - &r_lt * &pos_p;
        let u_vec = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + u_vec.norm_squared());

        let white_x = l_s
            .solve_lower_triangular(&proj_x.transpose())
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let white_v = l_s
            .solve_lower_triangular(&proj_v.transpose())
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let white_xt = white_x.transpose();
        let white_vt = white_v.transpose();

        pos_hat = &pos_p + &white_xt * &u_vec;
        vel_hat = &vel_p + &white_vt * &u_vec;
        cov_xx = symmetrize(&(&pred_xx - &white_xt * &white_x));
        cov_xv = &pred_xv - &white_xt * &white_v;
        cov_vv = symmetrize(&(&pred_vv - &white_vt * &white_v));
    }
    Ok(log_ev)
}

/// Exact Dense `O(T (2n)^3)` Reference Stationary Matérn-3/2 `C^1` RTS Smoother for machine-precision
/// gatekeeping of [`subspace_matern32_rts_smoother`].
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
#[expect(clippy::too_many_lines, reason = "explicit dense 2n x 2n stationary Matern-3/2 RTS reference")]
pub fn dense_matern32_rts_smoother(
    leadfield: &DMatrix<f64>,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: Matern32CrConfig,
) -> Result<SkfResult, SkfError> {
    let (n_sens, n_src) = leadfield.shape();
    let t_steps = measurements.ncols();
    if measurements.nrows() != n_sens || noise_cov.nrows() != n_sens || noise_cov.ncols() != n_sens {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    let (f2, q2, theta_v) = matern32_blocks(cfg)?;
    if t_steps == 0 {
        return Ok(SkfResult {
            standardized: DMatrix::zeros(n_src, 0),
            posterior_mean: DMatrix::zeros(n_src, 0),
            block3_hotelling: None,
            log_evidence: 0.0,
        });
    }

    let n2 = 2 * n_src;
    let mut a_mat = DMatrix::zeros(n2, n2);
    let mut q_mat = DMatrix::zeros(n2, n2);
    let mut cov = DMatrix::zeros(n2, n2);
    for i in 0..n_src {
        a_mat[(i, i)] = f2[0];
        a_mat[(i, n_src + i)] = f2[1];
        a_mat[(n_src + i, i)] = f2[2];
        a_mat[(n_src + i, n_src + i)] = f2[3];
        q_mat[(i, i)] = q2[0];
        q_mat[(i, n_src + i)] = q2[1];
        q_mat[(n_src + i, i)] = q2[2];
        q_mat[(n_src + i, n_src + i)] = q2[3];
        cov[(i, i)] = cfg.theta_x;
        cov[(n_src + i, n_src + i)] = theta_v;
    }
    let a_mat_t = a_mat.transpose();
    let mut h_mat = DMatrix::zeros(n_sens, n2);
    for i in 0..n_sens {
        for j in 0..n_src {
            h_mat[(i, j)] = leadfield[(i, j)];
        }
    }
    let h_mat_t = h_mat.transpose();
    let eye_2n = DMatrix::identity(n2, n2);

    let mut state = DVector::zeros(n2);
    let mut x_filt = Vec::with_capacity(t_steps);
    let mut p_filt = Vec::with_capacity(t_steps);
    let mut x_pred_all = Vec::with_capacity(t_steps);
    let mut p_pred_all = Vec::with_capacity(t_steps);
    let mut log_ev = 0.0_f64;
    let m_f64 = f64::from(u32::try_from(n_sens).unwrap_or(0));

    for t in 0..t_steps {
        let x_p = &a_mat * &state;
        let p_p = symmetrize(&(&a_mat * &cov * &a_mat_t + &q_mat));

        let p_ht = &p_p * &h_mat_t;
        let s_mat = symmetrize(&(&h_mat * &p_ht + noise_cov));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("dense Matern32 S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let innov = measurements.column(t) - &h_mat * &x_p;
        let whitened = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..n_sens {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + whitened.norm_squared());

        let k_gain = &p_ht * &s_inv;
        state = &x_p + &k_gain * &innov;
        let joseph = &eye_2n - &k_gain * &h_mat;
        cov = symmetrize(
            &(&joseph * &p_p * joseph.transpose() + &k_gain * noise_cov * k_gain.transpose()),
        );

        x_pred_all.push(x_p);
        p_pred_all.push(p_p);
        x_filt.push(state.clone());
        p_filt.push(cov.clone());
    }

    let mut x_smooth = x_filt;
    let mut p_smooth = p_filt;
    for t in (0..t_steps.saturating_sub(1)).rev() {
        let chol_p = Cholesky::new(p_pred_all[t + 1].clone())
            .ok_or_else(|| SkfError::NotPositiveDefinite("dense Matern32 P_{t+1|t} not SPD".to_owned()))?;
        let j_gain = (&p_smooth[t] * &a_mat_t) * chol_p.inverse();
        let dx = &x_smooth[t + 1] - &x_pred_all[t + 1];
        let dp = &p_smooth[t + 1] - &p_pred_all[t + 1];
        x_smooth[t] = &x_smooth[t] + &j_gain * &dx;
        p_smooth[t] = symmetrize(&(&p_smooth[t] + &j_gain * &dp * j_gain.transpose()));
    }

    let mut z_out = DMatrix::zeros(n_src, t_steps);
    let mut x_out = DMatrix::zeros(n_src, t_steps);
    for t in 0..t_steps {
        for i in 0..n_src {
            // Exact constant stationary prior theta_x for all t (zero O(t^3) dilution!)
            let v = cfg.theta_x - p_smooth[t][(i, i)];
            z_out[(i, t)] = if v > 0.0 { x_smooth[t][i] / v.sqrt() } else { 0.0 };
            x_out[(i, t)] = x_smooth[t][i];
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: None,
        log_evidence: log_ev,
    })
}

/// Exact Invariant-Subspace Stationary Matérn-3/2 `C^1` Position-Velocity RTS Smoother
/// (`O(T (m^3 + (2r)^3 + n m^2))`, `O(T (2m)^2)` RAM).
///
/// Certified by Lean 4 `matern32_stationary_lyapunov_pos`: `P_prior(t) ≡ diag(theta_x, lambda^2 theta_x) ⊗ I_n`
/// identically for every time step `t = 0..T`, completely curing the `O(t^3)` velocity-RTS prior-dilution
/// collapse while delivering zero-phase `C^1` temporal smoothing, exact `3x3` zero-bias Block-sLORETA,
/// and exact apples-to-apples marginal log-evidence!
///
/// # Errors
/// Returns [`SkfError`] on invalid dimensions or non-SPD matrices.
#[expect(clippy::too_many_lines, reason = "forward 2r subspace Matern-3/2 filter + backward RTS + fused 3x3 block sLORETA")]
pub fn subspace_matern32_rts_smoother(
    subspace: &LeadfieldSubspace,
    measurements: &DMatrix<f64>,
    noise_cov: &DMatrix<f64>,
    cfg: Matern32CrConfig,
    threads: usize,
) -> Result<SkfResult, SkfError> {
    let n = subspace.n_sources();
    let r = subspace.rank();
    let m = subspace.n_sensors();
    let t_steps = measurements.ncols();
    if measurements.nrows() != m || noise_cov.nrows() != m || noise_cov.ncols() != m {
        return Err(SkfError::Dimension("sensor dimension mismatch".to_owned()));
    }
    let (f2, q2, theta_v) = matern32_blocks(cfg)?;
    if t_steps == 0 {
        return Ok(SkfResult {
            standardized: DMatrix::zeros(n, 0),
            posterior_mean: DMatrix::zeros(n, 0),
            block3_hotelling: (n % 3 == 0).then(|| DMatrix::zeros(n / 3, 0)),
            log_evidence: 0.0,
        });
    }

    let r2 = 2 * r;
    let mut a_2r = DMatrix::zeros(r2, r2);
    let mut q_2r = DMatrix::zeros(r2, r2);
    let mut m_core = DMatrix::zeros(r2, r2);
    for i in 0..r {
        a_2r[(i, i)] = f2[0];
        a_2r[(i, r + i)] = f2[1];
        a_2r[(r + i, i)] = f2[2];
        a_2r[(r + i, r + i)] = f2[3];
        q_2r[(i, i)] = q2[0];
        q_2r[(i, r + i)] = q2[1];
        q_2r[(r + i, i)] = q2[2];
        q_2r[(r + i, r + i)] = q2[3];
        m_core[(i, i)] = cfg.theta_x;
        m_core[(r + i, r + i)] = theta_v;
    }
    let a_2rt = a_2r.transpose();
    let mut r_aug_l = DMatrix::zeros(r2, m);
    for i in 0..r {
        for j in 0..m {
            r_aug_l[(i, j)] = subspace.r_factor[(i, j)];
        }
    }
    let r_aug_lt = r_aug_l.transpose();
    let eye_2r = DMatrix::identity(r2, r2);
    let id_pos = DMatrix::identity(r, r);

    let mut a_hat = DVector::zeros(r2);
    let mut a_filt = Vec::with_capacity(t_steps);
    let mut m_filt = Vec::with_capacity(t_steps);
    let mut a_pred_all = Vec::with_capacity(t_steps);
    let mut m_pred_all = Vec::with_capacity(t_steps);
    let mut log_ev = 0.0_f64;
    let m_f64 = f64::from(u32::try_from(m).unwrap_or(0));

    for t in 0..t_steps {
        let a_p = &a_2r * &a_hat;
        let m_p = symmetrize(&(&a_2r * &m_core * &a_2rt + &q_2r));

        let m_rl = &m_p * &r_aug_l;
        let s_mat = symmetrize(&(&r_aug_lt * &m_rl + noise_cov));
        let chol = Cholesky::new(s_mat)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Matern32 S_t not SPD".to_owned()))?;
        let l_s = chol.l();
        let s_inv = chol.inverse();

        let innov = measurements.column(t) - &r_aug_lt * &a_p;
        let u_vec = l_s
            .solve_lower_triangular(&innov)
            .ok_or_else(|| SkfError::NotPositiveDefinite("Cholesky solve failed".to_owned()))?;
        let mut log_det_half = 0.0;
        for j in 0..m {
            log_det_half += l_s[(j, j)].ln();
        }
        log_ev += -0.5 * (m_f64 * (2.0 * PI).ln() + 2.0 * log_det_half + u_vec.norm_squared());

        let k_2r = &m_rl * &s_inv;
        a_hat = &a_p + &k_2r * &innov;
        let g_2r = &eye_2r - &k_2r * &r_aug_lt;
        m_core = symmetrize(&(&g_2r * &m_p * g_2r.transpose() + &k_2r * noise_cov * k_2r.transpose()));

        a_pred_all.push(a_p);
        m_pred_all.push(m_p);
        a_filt.push(a_hat.clone());
        m_filt.push(m_core.clone());
    }

    let mut a_smooth = a_filt;
    let mut m_smooth = m_filt;
    for t in (0..t_steps.saturating_sub(1)).rev() {
        let chol_p = Cholesky::new(m_pred_all[t + 1].clone())
            .ok_or_else(|| SkfError::NotPositiveDefinite("Matern32 M_{t+1|t} not SPD".to_owned()))?;
        let rhs_j = &a_2r * &m_smooth[t];
        let j_2r = chol_p.solve(&rhs_j).transpose();
        let da = &a_smooth[t + 1] - &a_pred_all[t + 1];
        let dm = &m_smooth[t + 1] - &m_pred_all[t + 1];
        a_smooth[t] = &a_smooth[t] + &j_2r * &da;
        m_smooth[t] = symmetrize(&(&m_smooth[t] + &j_2r * &dm * j_2r.transpose()));
    }

    let mut z_out = DMatrix::zeros(n, t_steps);
    let mut x_out = DMatrix::zeros(n, t_steps);
    let mut blk3_out = (n % 3 == 0).then(|| DMatrix::zeros(n / 3, t_steps));

    for t in 0..t_steps {
        // Exact stationary-prior Law of Total Covariance: Cov(x_{t|T}) = Q (theta_x I - M_{t|T}^{xx}) Q^T
        let m_xx = m_smooth[t].view((0, 0), (r, r)).into_owned();
        let delta_x = symmetrize(&(&id_pos * cfg.theta_x - &m_xx));
        let c_fac = sym_psd_factor(&delta_x);
        let a_x = a_smooth[t].rows(0, r).into_owned();
        let x_vec = &subspace.q_basis * &a_x;
        let (diag_std, blk3_col) =
            parallel_diag_and_block3(&subspace.q_basis, &c_fac, &x_vec, threads);
        for i in 0..n {
            let v = diag_std[i];
            z_out[(i, t)] = if v > 0.0 { x_vec[i] / v.sqrt() } else { 0.0 };
            x_out[(i, t)] = x_vec[i];
        }
        if let (Some(dst_m), Some(col)) = (blk3_out.as_mut(), blk3_col) {
            for (b, &val) in col.iter().enumerate() {
                dst_m[(b, t)] = val;
            }
        }
    }

    Ok(SkfResult {
        standardized: z_out,
        posterior_mean: x_out,
        block3_hotelling: blk3_out,
        log_evidence: log_ev,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_leadfield(m: usize, n: usize) -> DMatrix<f64> {
        DMatrix::from_fn(m, n, |i, j| {
            let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
            let fj = f64::from(u32::try_from(j + 1).unwrap_or(1));
            (0.17 * fi * fj).sin() / (1.0 + 0.01 * fj) + 0.3 * (0.05 * fi + 0.13 * fj).cos()
        })
    }

    #[test]
    fn subspace_rw_skf_matches_dense_to_machine_precision() {
        let (m, n, t) = (12, 80, 10);
        let l_mat = synthetic_leadfield(m, n);
        let y = DMatrix::from_fn(m, t, |i, k| {
            let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
            let fk = f64::from(u32::try_from(k + 1).unwrap_or(1));
            (0.4 * fk + 0.2 * fi).sin() + 0.1 * (0.7 * fi * fk).cos()
        });
        let r_cov = DMatrix::from_diagonal_element(m, m, 0.04);
        let cfg = RwSkfConfig {
            theta0: 1.5,
            leak: 0.98,
            process_var: 0.25,
        };

        let dense = dense_rw_skf(&l_mat, &y, &r_cov, cfg).expect("dense RW-SKF");
        let sub = LeadfieldSubspace::from_leadfield(&l_mat).expect("QR");
        let fast = subspace_rw_skf(&sub, &y, &r_cov, cfg, 4).expect("subspace RW-SKF");

        let std_diff = (&dense.standardized - &fast.standardized).abs().max();
        let mean_diff = (&dense.posterior_mean - &fast.posterior_mean).abs().max();
        let ev_diff = (dense.log_evidence - fast.log_evidence).abs();
        let ev_only = rw_skf_log_evidence_only(&sub, &y, &r_cov, cfg).expect("ev_only");
        assert!(std_diff < 1e-12, "RW-SKF standardized diff too large: {std_diff:e}");
        assert!(mean_diff < 1e-12, "RW-SKF mean diff too large: {mean_diff:e}");
        assert!(ev_diff < 1e-11, "RW-SKF log-evidence diff: {ev_diff:e}");
        assert!((ev_only - fast.log_evidence).abs() < 1e-13);
    }

    #[test]
    fn subspace_bdf2_cr_skf_matches_dense_both_diag_and_exact_cross_cov() {
        let (m, n, t) = (10, 60, 8);
        let l_mat = synthetic_leadfield(m, n);
        let y = DMatrix::from_fn(m, t, |i, k| {
            let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
            let fk = f64::from(u32::try_from(k + 1).unwrap_or(1));
            (0.35 * fk + 0.15 * fi).sin()
        });
        let r_cov = DMatrix::from_diagonal_element(m, m, 0.05);
        let sub = LeadfieldSubspace::from_leadfield(&l_mat).expect("QR");

        for exact_cross_cov in [false, true] {
            let cfg = Bdf2CrSkfConfig {
                theta_x: 1.0,
                theta_v: 10.0,
                process_var: 0.2,
                dt: 0.01,
                exact_cross_cov,
            };
            let dense = dense_bdf2_cr_skf(&l_mat, &y, &r_cov, cfg).expect("dense CR-SKF");
            let fast = subspace_bdf2_cr_skf(&sub, &y, &r_cov, cfg, 4).expect("subspace CR-SKF");
            let std_diff = (&dense.standardized - &fast.standardized).abs().max();
            let mean_diff = (&dense.posterior_mean - &fast.posterior_mean).abs().max();
            let ev_diff = (dense.log_evidence - fast.log_evidence).abs();
            let mut worst_t = 0;
            let mut worst_i = 0;
            let mut worst_v = 0.0;
            for ti in 0..t {
                for si in 0..n {
                    let diff = (dense.standardized[(si, ti)] - fast.standardized[(si, ti)]).abs();
                    if diff > worst_v {
                        worst_v = diff;
                        worst_t = ti;
                        worst_i = si;
                    }
                }
            }
            assert!(
                std_diff < 1e-11,
                "CR-SKF (cross={exact_cross_cov}) worst_diff={worst_v:e} at (i={worst_i},t={worst_t}) dense={:.9e} fast={:.9e} x_diff={mean_diff:e} ev_diff={ev_diff:e}",
                dense.standardized[(worst_i, worst_t)],
                fast.standardized[(worst_i, worst_t)],
            );
            assert!(
                mean_diff < 1e-12,
                "CR-SKF (cross={exact_cross_cov}) x diff: {mean_diff:e}"
            );
            assert!(
                ev_diff < 1e-10,
                "CR-SKF (cross={exact_cross_cov}) ev diff: {ev_diff:e}"
            );
        }
    }

    #[test]
    fn adversarial_invalid_inputs_fail_closed() {
        let l_mat = synthetic_leadfield(4, 10);
        let sub = LeadfieldSubspace::from_leadfield(&l_mat).expect("QR");
        let y = DMatrix::zeros(4, 3);
        let r_cov = DMatrix::from_diagonal_element(4, 4, 0.1);
        let bad_cfg = RwSkfConfig {
            theta0: -1.0,
            leak: 1.0,
            process_var: 0.1,
        };
        assert!(matches!(
            subspace_rw_skf(&sub, &y, &r_cov, bad_cfg, 1),
            Err(SkfError::NotPositiveDefinite(_))
        ));
    }

    #[test]
    fn block3_sloreta_skf_has_exact_zero_bias_at_deep_and_shallow_depths() {
        // Verify Lean 4 `subspace_block_sloreta_zero_bias` & `subspace_block_sloreta_scale_invariant`:
        // 32 sensors x 60 3-DOF dipoles spanning strong 10x depth attenuation -> exact 0-index error!
        let m = 32;
        let n_dip = 60;
        let n = 3 * n_dip;
        let mut l_mat = DMatrix::zeros(m, n);
        for d in 0..n_dip {
            let fd = f64::from(u32::try_from(d).unwrap_or(0));
            let depth_scale = 0.1 + 0.9 * (fd / f64::from(u32::try_from(n_dip).unwrap_or(1)));
            for i in 0..m {
                let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
                l_mat[(i, 3 * d)] = depth_scale * (0.19 * fi + 0.31 * (fd + 1.0)).sin();
                l_mat[(i, 3 * d + 1)] = depth_scale * (0.23 * fi - 0.17 * (fd + 1.0)).cos();
                l_mat[(i, 3 * d + 2)] = depth_scale * (0.11 * fi * (fd + 1.0) * 0.07).sin();
            }
        }
        let sub = LeadfieldSubspace::from_leadfield(&l_mat).expect("QR");
        let r_cov = DMatrix::from_diagonal_element(m, m, 1e-4);
        let cfg = RwSkfConfig {
            theta0: 1.0,
            leak: 1.0,
            process_var: 0.05,
        };
        // Test BOTH deepest (d=2, 10x weaker!) and shallowest (d=55) oblique 3D dipoles
        for true_d in [2_usize, 30, 55] {
            let mut y = DMatrix::zeros(m, 3);
            let q = [0.6, -0.5, 0.624_499_8];
            for t in 0..3 {
                let amp = 0.5 + 0.5 * f64::from(u32::try_from(t).unwrap_or(0));
                for i in 0..m {
                    y[(i, t)] = amp
                        * (l_mat[(i, 3 * true_d)] * q[0]
                            + l_mat[(i, 3 * true_d + 1)] * q[1]
                            + l_mat[(i, 3 * true_d + 2)] * q[2]);
                }
            }
            let res = subspace_rw_skf(&sub, &y, &r_cov, cfg, 4).expect("rw block3");
            let blk = res.block3_hotelling.expect("block3 present");
            let mut best_d = 0;
            let mut best_v = -1.0;
            for d in 0..n_dip {
                if blk[(d, 0)] > best_v {
                    best_v = blk[(d, 0)];
                    best_d = d;
                }
            }
            assert_eq!(
                best_d, true_d,
                "Block3 sLORETA-SKF failed exact zero-bias at dipole {true_d}: got {best_d}"
            );
        }
    }

    #[test]
    fn subspace_rw_rts_smoother_matches_dense_to_machine_precision() {
        let (m, n, t) = (12, 80, 12);
        let l_mat = synthetic_leadfield(m, n);
        let y = DMatrix::from_fn(m, t, |i, k| {
            let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
            let fk = f64::from(u32::try_from(k + 1).unwrap_or(1));
            (0.45 * fk + 0.2 * fi).sin() + 0.1 * (0.7 * fi * fk).cos()
        });
        let r_cov = DMatrix::from_diagonal_element(m, m, 0.04);
        let cfg = RwSkfConfig {
            theta0: 1.5,
            leak: 0.96,
            process_var: 0.25,
        };
        let dense = dense_rw_rts_smoother(&l_mat, &y, &r_cov, cfg).expect("dense RW-RTS");
        let sub = LeadfieldSubspace::from_leadfield(&l_mat).expect("QR");
        let fast = subspace_rw_rts_smoother(&sub, &y, &r_cov, cfg, 4).expect("subspace RW-RTS");

        let mean_diff = (&dense.posterior_mean - &fast.posterior_mean).abs().max();
        let std_diff = (&dense.standardized - &fast.standardized).abs().max();
        let ev_diff = (dense.log_evidence - fast.log_evidence).abs();
        assert!(mean_diff < 1e-12, "RW-RTS mean diff too large: {mean_diff:e}");
        assert!(std_diff < 1e-11, "RW-RTS std diff too large: {std_diff:e}");
        assert!(ev_diff < 1e-11, "RW-RTS log_ev diff too large: {ev_diff:e}");
    }

    #[test]
    fn subspace_bdf2_cr_rts_smoother_matches_dense_both_diag_and_exact_cross_cov() {
        let (m, n, t) = (10, 60, 10);
        let l_mat = synthetic_leadfield(m, n);
        let y = DMatrix::from_fn(m, t, |i, k| {
            let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
            let fk = f64::from(u32::try_from(k + 1).unwrap_or(1));
            (0.35 * fk + 0.15 * fi).sin()
        });
        let r_cov = DMatrix::from_diagonal_element(m, m, 0.05);
        let sub = LeadfieldSubspace::from_leadfield(&l_mat).expect("QR");

        for exact_cross_cov in [false, true] {
            let cfg = Bdf2CrSkfConfig {
                theta_x: 1.0,
                theta_v: 10.0,
                process_var: 0.2,
                dt: 0.01,
                exact_cross_cov,
            };
            let dense =
                dense_bdf2_cr_rts_smoother(&l_mat, &y, &r_cov, cfg).expect("dense CR-RTS");
            let fast = subspace_bdf2_cr_rts_smoother(&sub, &y, &r_cov, cfg, 4)
                .expect("subspace CR-RTS");
            let mean_diff = (&dense.posterior_mean - &fast.posterior_mean).abs().max();
            let std_diff = (&dense.standardized - &fast.standardized).abs().max();
            let ev_diff = (dense.log_evidence - fast.log_evidence).abs();
            assert!(
                mean_diff < 1e-12,
                "CR-RTS (cross={exact_cross_cov}) mean diff: {mean_diff:e}"
            );
            assert!(
                std_diff < 1e-10,
                "CR-RTS (cross={exact_cross_cov}) std diff: {std_diff:e}"
            );
            assert!(
                ev_diff < 1e-10,
                "CR-RTS (cross={exact_cross_cov}) ev diff: {ev_diff:e}"
            );
        }
    }

    #[test]
    fn rts_smoother_removes_causal_phase_lag_and_has_zero_spatial_bias() {
        let m = 32;
        let n_dip = 60;
        let n = 3 * n_dip;
        let t_steps = 25;
        let mut l_mat = DMatrix::zeros(m, n);
        for d in 0..n_dip {
            let fd = f64::from(u32::try_from(d).unwrap_or(0));
            let depth_scale = 0.15 + 0.85 * (fd / f64::from(u32::try_from(n_dip).unwrap_or(1)));
            for i in 0..m {
                let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
                l_mat[(i, 3 * d)] = depth_scale * (0.19 * fi + 0.31 * (fd + 1.0)).sin();
                l_mat[(i, 3 * d + 1)] = depth_scale * (0.23 * fi - 0.17 * (fd + 1.0)).cos();
                l_mat[(i, 3 * d + 2)] = depth_scale * (0.11 * fi * (fd + 1.0) * 0.07).sin();
            }
        }
        let sub = LeadfieldSubspace::from_leadfield(&l_mat).expect("QR");
        let true_d = 4_usize; // deep dipole!
        let true_peak_t = 12_usize;
        let q = [0.6, -0.5, 0.624_499_8];

        // 1. Exact 0-index spatial zero-bias on RTS Block3 sLORETA under matched-bandwidth SNR!
        let mut y_stat = DMatrix::zeros(m, 5);
        for t in 0..5 {
            for i in 0..m {
                y_stat[(i, t)] = l_mat[(i, 3 * true_d)] * q[0]
                    + l_mat[(i, 3 * true_d + 1)] * q[1]
                    + l_mat[(i, 3 * true_d + 2)] * q[2];
            }
        }
        let r_stat = DMatrix::from_diagonal_element(m, m, 1e-4);
        let cfg_stat = RwSkfConfig {
            theta0: 1.0,
            leak: 1.0,
            process_var: 0.05,
        };
        let rts_stat = subspace_rw_rts_smoother(&sub, &y_stat, &r_stat, cfg_stat, 4).expect("rts_stat");
        let blk = rts_stat.block3_hotelling.as_ref().expect("block3");
        let mut best_d = 0;
        let mut best_v = -1.0;
        for d in 0..n_dip {
            if blk[(d, 2)] > best_v {
                best_v = blk[(d, 2)];
                best_d = d;
            }
        }
        assert_eq!(best_d, true_d, "RTS Block3 zero-bias failed: got {best_d}");

        // 2. Causal filter has positive phase lag (peaks AFTER true_peak_t), while RTS peaks at exact true_peak_t!
        let mut y = DMatrix::zeros(m, t_steps);
        for t in 0..t_steps {
            let dt_p = f64::from(i32::try_from(t).unwrap_or(0) - i32::try_from(true_peak_t).unwrap_or(0));
            let amp = (-0.5 * (dt_p / 2.2).powi(2)).exp();
            for i in 0..m {
                y[(i, t)] = amp
                    * (l_mat[(i, 3 * true_d)] * q[0]
                        + l_mat[(i, 3 * true_d + 1)] * q[1]
                        + l_mat[(i, 3 * true_d + 2)] * q[2]);
            }
        }
        let r_cov = DMatrix::from_diagonal_element(m, m, 0.25);
        let cfg = RwSkfConfig {
            theta0: 0.2,
            leak: 1.0,
            process_var: 0.02,
        };
        let filt = subspace_rw_skf(&sub, &y, &r_cov, cfg, 4).expect("filt");
        let rts = subspace_rw_rts_smoother(&sub, &y, &r_cov, cfg, 4).expect("rts");
        let peak_time = |mat: &DMatrix<f64>| -> usize {
            let mut bt = 0;
            let mut bv = -1.0;
            for t in 0..t_steps {
                let norm = (mat[(3 * true_d, t)].powi(2)
                    + mat[(3 * true_d + 1, t)].powi(2)
                    + mat[(3 * true_d + 2, t)].powi(2))
                .sqrt();
                if norm > bv {
                    bv = norm;
                    bt = t;
                }
            }
            bt
        };
        let t_filt = peak_time(&filt.posterior_mean);
        let t_rts = peak_time(&rts.posterior_mean);
        assert!(
            t_filt > true_peak_t && t_rts == true_peak_t,
            "expected causal lag t_filt={t_filt} > {true_peak_t} and exact acausal t_rts={t_rts} == {true_peak_t}"
        );
    }

    #[test]
    fn subspace_cr_rts_is_scale_invariant_at_si_whitened_magnitude() {
        // Adversarial SI-whitened scaling test: L scaled by 1e11 => theta_x ~ 1e-22!
        // Catches any hard-coded 1.0 convergence floor in Jacobi eigendecomposition.
        let m = 10;
        let n = 36;
        let t_steps = 8;
        let l_unit = synthetic_leadfield(m, n);
        let y = DMatrix::from_fn(m, t_steps, |i, t| {
            let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
            let ft = f64::from(u32::try_from(t + 1).unwrap_or(1));
            (0.4 * ft + 0.2 * fi).sin() + 0.3 * (0.25 * ft - 0.1 * fi).cos()
        });
        let r_cov = DMatrix::identity(m, m);
        let dt = 1.0 / 1200.0;

        let sub1 = LeadfieldSubspace::from_leadfield(&l_unit).expect("qr unit");
        let cfg1 = Bdf2CrSkfConfig {
            theta_x: 1.0,
            theta_v: 1.0 / (dt * dt),
            process_var: 0.25,
            dt,
            exact_cross_cov: true,
        };
        let res1 = subspace_bdf2_cr_rts_smoother(&sub1, &y, &r_cov, cfg1, 2).expect("rts unit");

        let scale = 1e11_f64;
        let l_si = &l_unit * scale;
        let sub_si = LeadfieldSubspace::from_leadfield(&l_si).expect("qr si");
        let inv_s2 = 1.0 / (scale * scale);
        let cfg_si = Bdf2CrSkfConfig {
            theta_x: inv_s2,
            theta_v: inv_s2 / (dt * dt),
            process_var: 0.25 * inv_s2,
            dt,
            exact_cross_cov: true,
        };
        let res_si = subspace_bdf2_cr_rts_smoother(&sub_si, &y, &r_cov, cfg_si, 2).expect("rts si");

        let z_diff = (&res1.standardized - &res_si.standardized).abs().max();
        assert!(z_diff < 1e-9, "SI-whitened scale-invariance broken: z_diff={z_diff:e}");
        let b1 = res1.block3_hotelling.as_ref().expect("b1");
        let b2 = res_si.block3_hotelling.as_ref().expect("b2");
        let b_diff = (b1 - b2).abs().max();
        assert!(b_diff < 1e-9, "SI-whitened block3 invariance broken: b_diff={b_diff:e}");
    }

    #[test]
    fn stationary_ou_and_matern32_rts_match_dense_and_cure_long_horizon_dilution() {
        let (m, n, t_steps) = (10, 48, 25);
        let l_mat = synthetic_leadfield(m, n);
        let true_d = 5_usize;
        let q = [0.6, -0.5, 0.624_499_8];
        let mut y = DMatrix::zeros(m, t_steps);
        for t in 0..t_steps {
            let dt_p = f64::from(i32::try_from(t).unwrap_or(0) - 18);
            let amp = (-0.5 * (dt_p / 3.0).powi(2)).exp();
            for i in 0..m {
                y[(i, t)] = amp
                    * (l_mat[(i, 3 * true_d)] * q[0]
                        + l_mat[(i, 3 * true_d + 1)] * q[1]
                        + l_mat[(i, 3 * true_d + 2)] * q[2]);
            }
        }
        let r_cov = DMatrix::from_diagonal_element(m, m, 1e-3);
        let sub = LeadfieldSubspace::from_leadfield(&l_mat).expect("QR");

        // 1. Exact dense-vs-subspace gatekeep for Stationary OU-RTS
        let ou_cfg = RwSkfConfig::stationary_ou(1.2, 0.92).expect("OU cfg");
        let d_ou = dense_rw_rts_smoother(&l_mat, &y, &r_cov, ou_cfg).expect("dense OU");
        let s_ou = subspace_rw_rts_smoother(&sub, &y, &r_cov, ou_cfg, 2).expect("sub OU");
        assert!((&d_ou.standardized - &s_ou.standardized).abs().max() < 1e-11);
        assert!((&d_ou.posterior_mean - &s_ou.posterior_mean).abs().max() < 1e-12);
        assert!((d_ou.log_evidence - s_ou.log_evidence).abs() < 1e-10);

        // 2. Exact dense-vs-subspace gatekeep for Stationary Matern-3/2 C^1 RTS
        let m32_cfg = Matern32CrConfig {
            theta_x: 1.2,
            lambda: 80.0,
            dt: 1.0 / 1200.0,
        };
        let d_m32 = dense_matern32_rts_smoother(&l_mat, &y, &r_cov, m32_cfg).expect("dense M32");
        let s_m32 = subspace_matern32_rts_smoother(&sub, &y, &r_cov, m32_cfg, 2).expect("sub M32");
        let ev_m32 = matern32_log_evidence_only(&sub, &y, &r_cov, m32_cfg).expect("ev M32");
        assert!((&d_m32.standardized - &s_m32.standardized).abs().max() < 1e-10);
        assert!((&d_m32.posterior_mean - &s_m32.posterior_mean).abs().max() < 1e-12);
        assert!((d_m32.log_evidence - s_m32.log_evidence).abs() < 1e-10);
        assert!((ev_m32 - s_m32.log_evidence).abs() < 1e-12);

        // 3. Zero-bias Block3 localization at late peak t=18 (where non-stationary CR-RTS dilutes!)
        for (name, blk_opt) in [
            ("OU-RTS", s_ou.block3_hotelling.as_ref()),
            ("Matern32-RTS", s_m32.block3_hotelling.as_ref()),
        ] {
            let blk = blk_opt.expect("block3");
            let mut best_d = 0;
            let mut best_v = -1.0;
            for d in 0..(n / 3) {
                if blk[(d, 18)] > best_v {
                    best_v = blk[(d, 18)];
                    best_d = d;
                }
            }
            assert_eq!(best_d, true_d, "{name} late-peak Block3 zero-bias failed: got {best_d}");
        }
    }

    #[test]
    fn truncated_svd_subspace_preserves_orthonormality_and_exact_dense_parity() {
        let (m, n, t_steps) = (16, 48, 12);
        // Construct rank-6 leadfield plus tiny 1e-5 noise modes (mimicking spherical MEG harmonics)
        let mut l_mat = DMatrix::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
                let fj = f64::from(u32::try_from(j + 1).unwrap_or(1));
                let mut v = 0.0;
                for k in 1..=6_u32 {
                    let fk = f64::from(k);
                    v += (0.21 * fk * fi).sin() * (0.13 * fk * fj).cos() / fk;
                }
                v += 1e-5 * (0.37 * fi * fj).sin();
                l_mat[(i, j)] = v;
            }
        }
        let sub = LeadfieldSubspace::from_leadfield_truncated(&l_mat, 1e-3).expect("trunc svd");
        assert_eq!(sub.rank(), 6, "expected rank 6 after 1e-3 SV truncation");
        let qtq = sub.q_basis.transpose() * &sub.q_basis;
        let ortho_err = (qtq - DMatrix::identity(6, 6)).abs().max();
        assert!(ortho_err < 1e-13, "Q not orthonormal: {ortho_err:e}");

        // Verify exact dense parity against L_trunc = R_L^T Q_L^T!
        let l_trunc = sub.r_factor.transpose() * sub.q_basis.transpose();
        let y = DMatrix::from_fn(m, t_steps, |i, t| {
            let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
            let ft = f64::from(u32::try_from(t + 1).unwrap_or(1));
            (0.3 * ft + 0.17 * fi).sin() + 0.2 * (0.5 * ft - 0.11 * fi).cos()
        });
        let r_cov = DMatrix::from_diagonal_element(m, m, 0.05);
        let cfg = Matern32CrConfig {
            theta_x: 0.8,
            lambda: 50.0,
            dt: 0.002,
        };
        let d_m32 = dense_matern32_rts_smoother(&l_trunc, &y, &r_cov, cfg).expect("dense trunc");
        let s_m32 = subspace_matern32_rts_smoother(&sub, &y, &r_cov, cfg, 2).expect("sub trunc");
        let ev_fast = matern32_log_evidence_only(&sub, &y, &r_cov, cfg).expect("ev trunc");
        assert!((&d_m32.standardized - &s_m32.standardized).abs().max() < 1e-10);
        assert!((d_m32.log_evidence - s_m32.log_evidence).abs() < 1e-10);
        assert!((ev_fast - s_m32.log_evidence).abs() < 1e-11);
    }

    #[test]
    fn gavish_donoho_mp_median_and_snr_selection_verified() {
        // 1. Exact Marchenko-Pastur median & Gavish-Donoho Table I check at beta = 1.0 and beta = 0.5
        let (omega1, mu1) = gavish_donoho_omega(1.0);
        assert!(
            (omega1 - 2.858_26).abs() < 5e-4,
            "omega(1) mismatch vs Gavish-Donoho Table I (2.858): got {omega1} (mu={mu1})"
        );
        let (omega05, _mu05) = gavish_donoho_omega(0.5);
        assert!(
            (omega05 - 2.177).abs() < 2e-2,
            "omega(0.5) mismatch vs Gavish-Donoho Table I (~2.177): got {omega05}"
        );

        // 2. Bandlimited + rank-deficient projected synthetic MEG test (zero NaN/div-by-zero,
        // selects physically informative modes and preserves exact Q^T Q = I_r!)
        let (m, n, t_steps) = (32, 96, 40);
        let mut l_mat = DMatrix::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                let fi = f64::from(u32::try_from(i + 1).unwrap_or(1));
                let fj = f64::from(u32::try_from(j + 1).unwrap_or(1));
                let mut v = 0.0;
                for k in 1..=20_u32 {
                    let fk = f64::from(k);
                    let decay = (-0.28 * fk).exp();
                    v += decay * (0.19 * fk * fi).sin() * (0.11 * fk * fj).cos();
                }
                l_mat[(i, j)] = v;
            }
        }
        // Make last 2 sensor rows strictly zero (simulating HFC nullspace)
        for j in 0..n {
            l_mat[(m - 1, j)] = 0.0;
            l_mat[(m - 2, j)] = 0.0;
        }
        // Deterministic pseudo-Gaussian noise (sd = 0.05) + rank-1 cortical pulse
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        let mut next_g = || -> f64 {
            let mut nu = || -> f64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (f64::from(u32::try_from((state >> 32) & 0xFFFF_FFFF).unwrap_or(0)) + 0.5)
                    / f64::from(u32::MAX)
            };
            (-2.0 * nu().max(1e-12).ln()).sqrt() * (2.0 * std::f64::consts::PI * nu()).cos()
        };
        let mut y = DMatrix::zeros(m, t_steps);
        for t in 0..t_steps {
            let ft = f64::from(u32::try_from(t).unwrap_or(0));
            let amp = 8.0 * (-0.5 * ((ft - 18.0) / 4.0).powi(2)).exp();
            for i in 0..(m - 2) {
                y[(i, t)] = l_mat[(i, 12)] * amp + 0.05 * next_g();
            }
        }
        let r_cov = DMatrix::identity(m, m);
        let (sub, diag) =
            LeadfieldSubspace::from_leadfield_gavish_donoho(&l_mat, &y, &r_cov).expect("gd sub");
        assert!(diag.m_eff <= m - 2, "must exclude exact nullspace rows: m_eff={}", diag.m_eff);
        assert!(
            (diag.noise_sd_inband - 0.05).abs() < 0.015,
            "GD noise SD estimate far from 0.05: got {}",
            diag.noise_sd_inband
        );
        assert!(diag.n_signal_modes_y >= 1, "must detect dipole signal mode");
        assert!(
            (3..diag.m_eff).contains(&sub.rank()),
            "expected nontrivial SNR-matched truncation, got r={}/{}",
            sub.rank(),
            diag.m_eff
        );
        let qtq = sub.q_basis.transpose() * &sub.q_basis;
        assert!((qtq - DMatrix::identity(sub.rank(), sub.rank())).abs().max() < 1e-12);
    }
}
