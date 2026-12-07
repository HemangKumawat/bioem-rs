//! Live interactive companion to our Lean 4 `MixedRank.lean` formal proof (Höltershinken et al. 2026).
//!
//! Demonstrates the exact closed-form expectations of `raw rv`, `naive (||d||^2 - rv)/rank`,
//! scale-free `dofRv = rv / (m - rank(L))`, and additive Mallows-Cp `rv + rho * rank(L)` across
//! mixed leadfield ranks (`r = 1, 2, 3`) and weighting matrices `C = (1 - alpha) N^{-1} + alpha C_bad`.

use nalgebra::{DMatrix, DVector};

/// Parameters for the interactive `MixedRank` theorem explorer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedRankParams {
    /// Number of sensors `m` (`6..=64`).
    pub n_sensors: usize,
    /// True source leadfield rank `r0` (`1..=3`).
    pub true_rank: usize,
    /// Signal power `E[s^2]` (`0.1..=50.0`).
    pub signal_power: f64,
    /// Noise variance scale `rho` (`0.1..=10.0`).
    pub noise_scale: f64,
    /// Mis-whitening mismatch `alpha` in `[0.0, 1.0]` (`0.0` => exact `C = rho * N^{-1}`).
    pub whitening_mismatch: f64,
}

impl Default for MixedRankParams {
    fn default() -> Self {
        Self {
            n_sensors: 32,
            true_rank: 1,
            signal_power: 2.0,
            noise_scale: 1.0,
            whitening_mismatch: 0.0,
        }
    }
}

/// Closed-form expected scores for one candidate rank `r in {1, 2, 3}` (at exact true source vs
/// best wrong-rank competitor).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankRow {
    /// Candidate rank (`1`, `2`, or `3`).
    pub rank: usize,
    /// Expected raw residual variance `E[rv_C(d, L)]` (lower is "better" -> biased to HIGHER rank!).
    pub raw_rv: f64,
    /// Expected scale-free `E[dofRv] = E[rv_C(d, L)] / (m - r)` (UNBIASED iff `alpha == 0`).
    pub dof_rv: f64,
    /// Expected additive Mallows-Cp `E[rv_C(d, L)] + rho * r` (UNBIASED iff `alpha == 0`).
    pub mallows_cp: f64,
    /// Expected naive score `E[(||d||^2 - rv) / r]` (higher is "better" -> biased to LOWER rank!).
    pub naive_score: f64,
    /// Signal distortion term `E[s^2] * rv_C(L0 M, L)`.
    pub signal_term: f64,
    /// Noise expectation term `tr(C (I - P_L) N)`.
    pub noise_term: f64,
}

/// Complete live output of the `MixedRank` theorem explorer.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedRankEval {
    /// Evaluated candidates: `[true source (r0), false rank-1, false rank-2, false rank-3]`.
    pub true_row: RankRow,
    /// Competitor rows for candidate ranks 1, 2, 3 (slightly misaligned from `L0 M`).
    pub competitors: [RankRow; 3],
    /// Whether `dofRv` uniquely selects the true source (`true_row.dof_rv <= all competitors`).
    pub dof_rv_unbiased: bool,
    /// Whether `raw rv` gets fooled by a higher-rank false competitor.
    pub raw_rv_fooled: bool,
    /// Whether `naive score / rank` gets fooled by a lower-rank competitor.
    pub naive_fooled: bool,
}

fn eval_projector(
    c_mat: &DMatrix<f64>,
    n_mat: &DMatrix<f64>,
    sig_vec: &DVector<f64>,
    basis: &DMatrix<f64>,
    rank: usize,
    signal_power: f64,
    rho: f64,
) -> RankRow {
    let m = c_mat.nrows();
    let mf = f64::from(u32::try_from(m).expect("m fits u32"));
    let rf = f64::from(u32::try_from(rank).expect("rank <= 3"));

    // Orthonormalize basis under C inner product: P_L = B (B^T C B)^{-1} B^T C
    let g = basis.transpose() * c_mat * basis;
    let g_inv = g.try_inverse().expect("candidate basis full column rank");
    let proj = basis * g_inv * basis.transpose() * c_mat;
    let eye = DMatrix::<f64>::identity(m, m);
    let q = &eye - &proj;

    // Signal residual rv_C(L0 M, L) = (Q s)^T C (Q s)
    let qs = &q * sig_vec;
    let signal_term = signal_power * qs.dot(&(c_mat * &qs));
    // Noise expectation E[(Q n)^T C (Q n)] = tr(Q^T C Q N) = tr(C Q N)
    let cqn = c_mat * &q * n_mat;
    let noise_term = cqn.trace();
    let raw_rv = signal_term + noise_term;
    let total_norm2 = signal_power * sig_vec.dot(&(c_mat * sig_vec)) + (c_mat * n_mat).trace();

    RankRow {
        rank,
        raw_rv,
        dof_rv: raw_rv / (mf - rf),
        mallows_cp: raw_rv + rho * rf,
        naive_score: (total_norm2 - raw_rv) / rf,
        signal_term,
        noise_term,
    }
}

/// Evaluate the exact closed-form expectations of Theorem 5 (`MixedRank.lean`) for live params.
pub fn evaluate_mixed_rank(p: MixedRankParams) -> MixedRankEval {
    let m = p.n_sensors.clamp(6, 64);
    let r0 = p.true_rank.clamp(1, 3);
    let signal_power = if p.signal_power.is_finite() {
        p.signal_power.max(0.0)
    } else {
        0.0
    };
    let noise_scale = if p.noise_scale.is_finite() {
        p.noise_scale.max(1e-6)
    } else {
        1.0
    };
    let mismatch = if p.whitening_mismatch.is_finite() {
        p.whitening_mismatch.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Construct diagonal noise covariance N with 4x anisotropy so C != rho*N^-1 breaks unbiasedness.
    let mut n_mat = DMatrix::<f64>::zeros(m, m);
    let mut c_mat = DMatrix::<f64>::zeros(m, m);
    for i in 0..m {
        let t = f64::from(u32::try_from(i).unwrap_or(0))
            / f64::from(u32::try_from(m - 1).unwrap_or(1));
        let var = 0.5 + 3.5 * t;
        n_mat[(i, i)] = var;
        let ideal = noise_scale / var;
        // Anisotropic mis-weighting puts heavy C*N weight on high-index channels e_{m-1},
        // directly instantiating the eigenbasis-swap counterexample in Lean `mixed_rank_only_if`.
        let bad = noise_scale * (0.25 + 3.5 * t);
        c_mat[(i, i)] = (1.0 - mismatch) * ideal + mismatch * bad;
    }

    // True source basis spans e_0..e_{r0-1} (low noise / high mismatch weight if alpha > 0)
    // True dipole signal lies along e_0 (so any basis containing e_0 has 0 signal error,
    // while misaligned competitor along e_{m-1} tests the `only_if` eigenbasis swap!)
    let mut true_basis = DMatrix::<f64>::zeros(m, r0);
    for j in 0..r0 {
        true_basis[(j, j)] = 1.0;
    }
    let mut sig_vec = DVector::<f64>::zeros(m);
    sig_vec[0] = 1.0;

    let true_row = eval_projector(
        &c_mat,
        &n_mat,
        &sig_vec,
        &true_basis,
        r0,
        signal_power,
        noise_scale,
    );

    // Three false competitors of ranks 1, 2, 3:
    // - Higher-rank competitor includes a slightly tilted copy of e_0 + extra high-variance directions
    //   (testing raw_rv upward rank bias AND C != rho N^-1 eigenbasis swap from mixed_rank_only_if!).
    let mut competitors = [true_row; 3];
    for r in 1..=3 {
        let mut comp = DMatrix::<f64>::zeros(m, r);
        // Column 0: slightly misaligned from e_0 toward high-noise channel e_{m-1}
        let eps: f64 = 0.35;
        comp[(0, 0)] = (1.0 - eps * eps).sqrt();
        comp[(m - 1, 0)] = eps;
        for j in 1..r {
            // Extra columns grab highest-variance channels (m - 1 - j) to exploit noise trace
            comp[(m - 1 - j, j)] = 1.0;
        }
        competitors[r - 1] = eval_projector(
            &c_mat,
            &n_mat,
            &sig_vec,
            &comp,
            r,
            signal_power,
            noise_scale,
        );
    }

    let dof_rv_unbiased = competitors.iter().all(|c| true_row.dof_rv <= c.dof_rv + 1e-12);
    let raw_rv_fooled = competitors.iter().any(|c| c.raw_rv + 1e-12 < true_row.raw_rv);
    let naive_fooled = competitors
        .iter()
        .any(|c| c.naive_score > true_row.naive_score + 1e-12);

    MixedRankEval {
        true_row,
        competitors,
        dof_rv_unbiased,
        raw_rv_fooled,
        naive_fooled,
    }
}
