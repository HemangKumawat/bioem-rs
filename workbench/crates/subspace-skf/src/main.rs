//! CLI benchmark & published-algorithm gatekeeper for Exact Invariant-Subspace SKF.
//!
//! Subcommands:
//!   subspace-skf gatekeep [m=74] [n=1200] [t=15] [threads=16]
//!   subspace-skf scale    [m=74] [n=150000] [t=50] [threads=16]
//!   subspace-skf ablate-bdf2 [m=74] [n=3000] [t=60] [trials=30] [threads=16]

#![forbid(unsafe_code)]

use nalgebra::DMatrix;
use std::env;
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use subspace_skf::{
    Bdf2CrSkfConfig, LeadfieldSubspace, Matern32CrConfig, RwSkfConfig, dense_bdf2_cr_rts_smoother,
    dense_bdf2_cr_skf, dense_matern32_rts_smoother, dense_rw_rts_smoother, dense_rw_skf,
    matern32_log_evidence_only, rw_skf_log_evidence_only, subspace_bdf2_cr_rts_smoother,
    subspace_bdf2_cr_skf, subspace_matern32_rts_smoother, subspace_rw_rts_smoother,
    subspace_rw_skf,
};

fn build_cortical_leadfield(m: usize, n: usize) -> DMatrix<f64> {
    // Smooth dipole-like lead field with realistic depth attenuation and spatial structure.
    let mut elec = Vec::with_capacity(m);
    let m_f = f64::from(u32::try_from(m).unwrap_or(1));
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    for i in 0..m {
        let fi = f64::from(u32::try_from(i).unwrap_or(0));
        let z = 1.0 - 1.35 * (fi + 0.5) / m_f;
        let rad = (1.0 - z * z).max(0.0).sqrt();
        let phi = fi * golden;
        elec.push([0.090 * rad * phi.cos(), 0.090 * rad * phi.sin(), 0.090 * z]);
    }
    let n_dip = n.div_ceil(3);
    let n_dip_f = f64::from(u32::try_from(n_dip).unwrap_or(1));
    let mut mat = DMatrix::zeros(m, n);
    for d in 0..n_dip {
        let fd = f64::from(u32::try_from(d).unwrap_or(0));
        let z = 1.0 - 1.6 * (fd + 0.5) / n_dip_f;
        let rad = (1.0 - z * z).max(0.0).sqrt();
        let phi = fd * golden * 1.13;
        let shell_r = 0.045 + 0.030 * ((fd * 0.618_033_988_75).fract());
        let px = shell_r * rad * phi.cos();
        let py = shell_r * rad * phi.sin();
        let pz = shell_r * z;
        for i in 0..m {
            let dx = elec[i][0] - px;
            let dy = elec[i][1] - py;
            let dz = elec[i][2] - pz;
            let r2 = dx * dx + dy * dy + dz * dz + 1e-6;
            let inv_r3 = 1.0 / (r2 * r2.sqrt());
            let base = 3 * d;
            if base < n {
                mat[(i, base)] = dx * inv_r3;
            }
            if base + 1 < n {
                mat[(i, base + 1)] = dy * inv_r3;
            }
            if base + 2 < n {
                mat[(i, base + 2)] = dz * inv_r3;
            }
        }
    }
    // Average-reference columns like EEG and normalize global scale.
    for j in 0..n {
        let mut mean = 0.0;
        for i in 0..m {
            mean += mat[(i, j)];
        }
        mean /= m_f;
        for i in 0..m {
            mat[(i, j)] = (mat[(i, j)] - mean) * 1e-3;
        }
    }
    mat
}

fn make_sep_data(l_mat: &DMatrix<f64>, true_idx: usize, t_steps: usize, noise_sd: f64, seed: u64) -> DMatrix<f64> {
    let m = l_mat.nrows();
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_gauss = || -> f64 {
        let mut next_u = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = u32::try_from((state >> 32) & 0xFFFF_FFFF).unwrap_or(0);
            (f64::from(bits) + 0.5) / f64::from(u32::MAX)
        };
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };

    let mut y = DMatrix::zeros(m, t_steps);
    let t_f = f64::from(u32::try_from(t_steps).unwrap_or(1));
    for t in 0..t_steps {
        let ft = f64::from(u32::try_from(t).unwrap_or(0));
        // Smooth biphasic SEP-like pulse (N20 / P30 waveform)
        let phase = (ft - 0.35 * t_f) / (0.12 * t_f);
        let amp = (-0.5 * phase * phase).exp() - 0.6 * (-0.5 * (phase - 1.6) * (phase - 1.6)).exp();
        for i in 0..m {
            y[(i, t)] = l_mat[(i, true_idx)] * amp + noise_sd * next_gauss();
        }
    }
    y
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "dense-vs-subspace gatekeeper comparing paired filter/RTS x/z outputs"
)]
fn run_gatekeep(args: &[String], out: &mut impl Write) -> ExitCode {
    let m: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(74);
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1200);
    let t_steps: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(10);
    let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(16);

    let l_mat = build_cortical_leadfield(m, n);
    let y = make_sep_data(&l_mat, n / 3, t_steps, 0.05, 42);
    let r_cov = DMatrix::from_diagonal_element(m, m, 0.05 * 0.05);

    let rw_cfg = RwSkfConfig {
        theta0: 1.0,
        leak: 1.0,
        process_var: 0.1,
    };

    let t0 = Instant::now();
    let dense_rw = match dense_rw_skf(&l_mat, &y, &r_cov, rw_cfg) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "dense_rw error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let dense_rw_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let sub = match LeadfieldSubspace::from_leadfield(&l_mat) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "qr error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let qr_s = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let fast_rw = match subspace_rw_skf(&sub, &y, &r_cov, rw_cfg, threads) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "subspace_rw error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let fast_rw_s = t2.elapsed().as_secs_f64();

    let rw_z_diff = (&dense_rw.standardized - &fast_rw.standardized).abs().max();
    let rw_ev_diff = (dense_rw.log_evidence - fast_rw.log_evidence).abs();

    // Also gatekeep BDF2-CR-SKF at n_cr = min(n, 600) (since dense CR-SKF is 2n x 2n = 1200 x 1200!)
    let n_cr = n.min(600);
    let l_cr = l_mat.columns(0, n_cr).into_owned();
    let y_cr = make_sep_data(&l_cr, n_cr / 3, t_steps, 0.05, 99);
    let cr_cfg = Bdf2CrSkfConfig {
        theta_x: 1.0,
        theta_v: 100.0,
        process_var: 0.1,
        dt: 1.0 / 1200.0,
        exact_cross_cov: false,
    };
    let t3 = Instant::now();
    let dense_cr = match dense_bdf2_cr_skf(&l_cr, &y_cr, &r_cov, cr_cfg) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "dense_cr error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let dense_cr_s = t3.elapsed().as_secs_f64();

    let t4 = Instant::now();
    let sub_cr = match LeadfieldSubspace::from_leadfield(&l_cr) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "qr_cr error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let fast_cr = match subspace_bdf2_cr_skf(&sub_cr, &y_cr, &r_cov, cr_cfg, threads) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "subspace_cr error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let fast_cr_s = t4.elapsed().as_secs_f64();
    let cr_z_diff = (&dense_cr.standardized - &fast_cr.standardized).abs().max();
    let cr_ev_diff = (dense_cr.log_evidence - fast_cr.log_evidence).abs();

    // Also gatekeep Exact Invariant-Subspace RTS Smoother (RW-RTS + BDF2-CR-RTS) vs dense!
    let t_drts = Instant::now();
    let dense_rw_rts = match dense_rw_rts_smoother(&l_mat, &y, &r_cov, rw_cfg) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "dense_rw_rts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let dense_rw_rts_s = t_drts.elapsed().as_secs_f64();
    let t_srts = Instant::now();
    let fast_rw_rts = match subspace_rw_rts_smoother(&sub, &y, &r_cov, rw_cfg, threads) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "subspace_rw_rts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let fast_rw_rts_s = t_srts.elapsed().as_secs_f64();
    let rw_rts_z_diff = (&dense_rw_rts.standardized - &fast_rw_rts.standardized).abs().max();
    let rw_rts_x_diff = (&dense_rw_rts.posterior_mean - &fast_rw_rts.posterior_mean).abs().max();

    let t_dcrrts = Instant::now();
    let dense_cr_rts = match dense_bdf2_cr_rts_smoother(&l_cr, &y_cr, &r_cov, cr_cfg) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "dense_cr_rts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let dense_cr_rts_s = t_dcrrts.elapsed().as_secs_f64();
    let t_scrrts = Instant::now();
    let fast_cr_rts = match subspace_bdf2_cr_rts_smoother(&sub_cr, &y_cr, &r_cov, cr_cfg, threads) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "subspace_cr_rts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let fast_cr_rts_s = t_scrrts.elapsed().as_secs_f64();
    let cr_rts_z_diff = (&dense_cr_rts.standardized - &fast_cr_rts.standardized).abs().max();
    let cr_rts_x_diff = (&dense_cr_rts.posterior_mean - &fast_cr_rts.posterior_mean).abs().max();

    // Also gatekeep Stationary OU-RTS & Stationary Matern-3/2 C^1 RTS vs exact dense references!
    let ou_cfg = match RwSkfConfig::stationary_ou(1.0, 0.94) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "ou cfg error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let dense_ou_rts = match dense_rw_rts_smoother(&l_mat, &y, &r_cov, ou_cfg) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "dense_ou_rts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let fast_ou_rts = match subspace_rw_rts_smoother(&sub, &y, &r_cov, ou_cfg, threads) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "subspace_ou_rts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ou_rts_z_diff = (&dense_ou_rts.standardized - &fast_ou_rts.standardized).abs().max();

    let m32_cfg = Matern32CrConfig {
        theta_x: 1.0,
        lambda: 120.0,
        dt: 1.0 / 1200.0,
    };
    let dense_m32_rts = match dense_matern32_rts_smoother(&l_cr, &y_cr, &r_cov, m32_cfg) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "dense_m32_rts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let fast_m32_rts = match subspace_matern32_rts_smoother(&sub_cr, &y_cr, &r_cov, m32_cfg, threads) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "subspace_m32_rts error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let m32_rts_z_diff = (&dense_m32_rts.standardized - &fast_m32_rts.standardized).abs().max();
    let m32_rts_x_diff = (&dense_m32_rts.posterior_mean - &fast_m32_rts.posterior_mean).abs().max();

    let _ = writeln!(
        out,
        "{{\"mode\":\"gatekeep\",\"m\":{m},\"n_rw\":{n},\"t_steps\":{t_steps},\"dense_rw_s\":{dense_rw_s:.4},\"qr_s\":{qr_s:.4},\"subspace_rw_s\":{fast_rw_s:.4},\"rw_speedup\":{:.1},\"rw_max_z_diff\":{rw_z_diff:.3e},\"rw_ev_diff\":{rw_ev_diff:.3e},\"n_cr\":{n_cr},\"dense_cr_s\":{dense_cr_s:.4},\"subspace_cr_s\":{fast_cr_s:.4},\"cr_speedup\":{:.1},\"cr_max_z_diff\":{cr_z_diff:.3e},\"cr_ev_diff\":{cr_ev_diff:.3e},\"dense_rw_rts_s\":{dense_rw_rts_s:.4},\"subspace_rw_rts_s\":{fast_rw_rts_s:.4},\"rw_rts_speedup\":{:.1},\"rw_rts_max_z_diff\":{rw_rts_z_diff:.3e},\"rw_rts_max_x_diff\":{rw_rts_x_diff:.3e},\"dense_cr_rts_s\":{dense_cr_rts_s:.4},\"subspace_cr_rts_s\":{fast_cr_rts_s:.4},\"cr_rts_speedup\":{:.1},\"cr_rts_max_z_diff\":{cr_rts_z_diff:.3e},\"cr_rts_max_x_diff\":{cr_rts_x_diff:.3e},\"ou_rts_max_z_diff\":{ou_rts_z_diff:.3e},\"m32_rts_max_z_diff\":{m32_rts_z_diff:.3e},\"m32_rts_max_x_diff\":{m32_rts_x_diff:.3e}}}",
        dense_rw_s / fast_rw_s.max(1e-9),
        dense_cr_s / fast_cr_s.max(1e-9),
        dense_rw_rts_s / fast_rw_rts_s.max(1e-9),
        dense_cr_rts_s / fast_cr_rts_s.max(1e-9),
    );
    if rw_z_diff < 1e-11
        && cr_z_diff < 1e-9
        && rw_rts_z_diff < 1e-11
        && rw_rts_x_diff < 1e-12
        && cr_rts_z_diff < 1e-10
        && cr_rts_x_diff < 1e-12
        && ou_rts_z_diff < 1e-11
        && m32_rts_z_diff < 1e-10
        && m32_rts_x_diff < 1e-12
    {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_scale(args: &[String], out: &mut impl Write) -> ExitCode {
    let m: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(74);
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(150_000);
    let t_steps: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(50);
    let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(16);

    let t_build = Instant::now();
    let l_mat = build_cortical_leadfield(m, n);
    let build_s = t_build.elapsed().as_secs_f64();
    let y = make_sep_data(&l_mat, n / 4, t_steps, 0.05, 7);
    let r_cov = DMatrix::from_diagonal_element(m, m, 0.05 * 0.05);

    let t_qr = Instant::now();
    let sub = match LeadfieldSubspace::from_leadfield(&l_mat) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "qr error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let qr_s = t_qr.elapsed().as_secs_f64();

    // Free sensor-space Bayesian evidence grid search over 25 (theta0, q) hyperparameters!
    let t_ev = Instant::now();
    let mut best_ev = f64::NEG_INFINITY;
    let mut best_theta = 1.0_f64;
    let mut best_q = 0.1_f64;
    for &th in &[1e-3, 1e-2, 1e-1, 1.0, 10.0] {
        for &q in &[1e-4, 1e-3, 1e-2, 1e-1, 1.0] {
            if let Ok(ev) = rw_skf_log_evidence_only(
                &sub,
                &y,
                &r_cov,
                RwSkfConfig {
                    theta0: th,
                    leak: 1.0,
                    process_var: q,
                },
            ) && ev > best_ev
            {
                best_ev = ev;
                best_theta = th;
                best_q = q;
            }
        }
    }
    let ev_grid_s = t_ev.elapsed().as_secs_f64();

    let t_rw = Instant::now();
    let rw_res = match subspace_rw_skf(
        &sub,
        &y,
        &r_cov,
        RwSkfConfig {
            theta0: best_theta,
            leak: 1.0,
            process_var: best_q,
        },
        threads,
    ) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "rw error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let rw_s = t_rw.elapsed().as_secs_f64();

    let cr_start = Instant::now();
    let cr_res = match subspace_bdf2_cr_skf(
        &sub,
        &y,
        &r_cov,
        Bdf2CrSkfConfig {
            theta_x: best_theta,
            theta_v: best_theta * 100.0,
            process_var: best_q,
            dt: 1.0 / 1200.0,
            exact_cross_cov: true,
        },
        threads,
    ) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "cr error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cr_s = cr_start.elapsed().as_secs_f64();

    // Check dense memory that would have been required for P_{t|t-1}: n^2 * 8 bytes (and 4*n^2*8 for CR-SKF)
    let n_f = f64::from(u32::try_from(n).unwrap_or(0));
    let m_f = f64::from(u32::try_from(m).unwrap_or(0));
    let dense_rw_gib = n_f * n_f * 8.0 / (1024.0 * 1024.0 * 1024.0);
    let dense_cr_gib = 4.0 * dense_rw_gib;
    let subspace_mib = n_f * m_f * 8.0 / (1024.0 * 1024.0);

    let _ = writeln!(
        out,
        "{{\"mode\":\"scale\",\"m\":{m},\"n\":{n},\"t_steps\":{t_steps},\"threads\":{threads},\"build_s\":{build_s:.3},\"qr_s\":{qr_s:.3},\"ev_grid_25_s\":{ev_grid_s:.4},\"best_theta0\":{best_theta:e},\"best_q\":{best_q:e},\"best_log_evidence\":{best_ev:.2},\"subspace_rw_s\":{rw_s:.3},\"subspace_cr_s\":{cr_s:.3},\"rw_log_ev\":{:.2},\"cr_log_ev\":{:.2},\"subspace_basis_mib\":{subspace_mib:.1},\"avoided_dense_rw_gib\":{dense_rw_gib:.1},\"avoided_dense_cr_gib\":{dense_cr_gib:.1}}}",
        rw_res.log_evidence, cr_res.log_evidence
    );
    ExitCode::SUCCESS
}

fn run_ablate_bdf2(args: &[String], out: &mut impl Write) -> ExitCode {
    let m: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(74);
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3000);
    let t_steps: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(60);
    let trials: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(30);
    let threads: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(16);

    let l_mat = build_cortical_leadfield(m, n);
    let sub = match LeadfieldSubspace::from_leadfield(&l_mat) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "qr error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let noise_sd = 0.08;
    let r_cov = DMatrix::from_diagonal_element(m, m, noise_sd * noise_sd);
    let peak_t = (0.35 * f64::from(u32::try_from(t_steps).unwrap_or(1)))
        .round()
        .clamp(3.0, f64::from(u32::try_from(t_steps - 1).unwrap_or(3)));
    #[expect(clippy::as_conversions, clippy::cast_sign_loss, clippy::cast_possible_truncation, reason = "clamped positive step index")]
    let peak_idx = peak_t as usize;

    let mut diag_ev_sum = 0.0;
    let mut exact_ev_sum = 0.0;
    let mut diag_peak_z_sum = 0.0;
    let mut exact_peak_z_sum = 0.0;
    let mut exact_ev_wins = 0_usize;

    for tr in 0..trials {
        let true_src = (tr * 97 + 13) % n;
        let y = make_sep_data(&l_mat, true_src, t_steps, noise_sd, u64::try_from(tr + 1).unwrap_or(1) * 1009);
        let cfg_diag = Bdf2CrSkfConfig {
            theta_x: 0.5,
            theta_v: 50.0,
            process_var: 0.05,
            dt: 1.0 / 1200.0,
            exact_cross_cov: false,
        };
        let cfg_exact = Bdf2CrSkfConfig {
            exact_cross_cov: true,
            ..cfg_diag
        };
        let Ok(res_diag) = subspace_bdf2_cr_skf(&sub, &y, &r_cov, cfg_diag, threads) else {
            return ExitCode::FAILURE;
        };
        let Ok(res_exact) = subspace_bdf2_cr_skf(&sub, &y, &r_cov, cfg_exact, threads) else {
            return ExitCode::FAILURE;
        };
        diag_ev_sum += res_diag.log_evidence;
        exact_ev_sum += res_exact.log_evidence;
        if res_exact.log_evidence > res_diag.log_evidence {
            exact_ev_wins += 1;
        }
        diag_peak_z_sum += res_diag.standardized[(true_src, peak_idx)].abs();
        exact_peak_z_sum += res_exact.standardized[(true_src, peak_idx)].abs();
    }
    let tf = f64::from(u32::try_from(trials).unwrap_or(1));
    let _ = writeln!(
        out,
        "{{\"mode\":\"ablate-bdf2\",\"trials\":{trials},\"m\":{m},\"n\":{n},\"t_steps\":{t_steps},\"mean_log_ev_diag\":{:.2},\"mean_log_ev_exact_cross\":{:.2},\"delta_log_ev\":{:.2},\"exact_cross_ev_wins\":{exact_ev_wins},\"mean_true_peak_z_diag\":{:.3},\"mean_true_peak_z_exact_cross\":{:.3}}}",
        diag_ev_sum / tf,
        exact_ev_sum / tf,
        (exact_ev_sum - diag_ev_sum) / tf,
        diag_peak_z_sum / tf,
        exact_peak_z_sum / tf
    );
    ExitCode::SUCCESS
}

fn read_f64_bin(path: &str, expected_len: usize) -> Result<Vec<f64>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed reading {path}: {e}"))?;
    if bytes.len() != expected_len * 8 {
        return Err(format!(
            "{path}: expected {} bytes ({expected_len} f64s), got {}",
            expected_len * 8,
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.chunks_exact(8) {
        let arr: [u8; 8] = chunk.try_into().map_err(|_| "chunk size".to_owned())?;
        out.push(f64::from_le_bytes(arr));
    }
    Ok(out)
}

fn eval_grid_parallel<T: Sync, F: Fn(&T) -> f64 + Sync>(
    items: &[T],
    threads: usize,
    eval_fn: F,
) -> Vec<f64> {
    let n_workers = threads.max(1).min(items.len().max(1));
    if n_workers <= 1 {
        return items.iter().map(eval_fn).collect();
    }
    let chunk_size = items.len().div_ceil(n_workers);
    let mut results = vec![f64::NEG_INFINITY; items.len()];
    std::thread::scope(|s| {
        for (in_chunk, out_chunk) in items
            .chunks(chunk_size)
            .zip(results.chunks_mut(chunk_size))
        {
            let f_ref = &eval_fn;
            s.spawn(move || {
                for (item, slot) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *slot = f_ref(item);
                }
            });
        }
    });
    results
}

fn write_f64_bin(path: &str, data: &[f64]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &bytes).map_err(|e| format!("failed writing {path}: {e}"))
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "end-to-end real-data binary I/O + 49-pt Bayesian evidence tuning + RW/BDF2-CR filter and RTS smoother"
)]
fn run_real(args: &[String], out: &mut impl Write) -> ExitCode {
    // Usage: subspace-skf run-real <lf_nxm.bin> <m> <n> <y_mxt.bin> <t> <rcov_mxm.bin> <dt> <out_prefix> [threads=16]
    let (
        Some(lf_path),
        Some(m_s),
        Some(n_s),
        Some(y_path),
        Some(t_s),
        Some(r_path),
        Some(dt_s),
        Some(out_prefix),
    ) = (
        args.get(2),
        args.get(3),
        args.get(4),
        args.get(5),
        args.get(6),
        args.get(7),
        args.get(8),
        args.get(9),
    )
    else {
        let _ = writeln!(
            out,
            "Usage: subspace-skf run-real <lf_nxm.bin> <m> <n> <y_mxt.bin> <t> <rcov_mxm.bin> <dt> <out_prefix> [threads=16]"
        );
        return ExitCode::from(2);
    };
    let (Ok(m), Ok(n), Ok(t_steps), Ok(dt)) = (
        m_s.parse::<usize>(),
        n_s.parse::<usize>(),
        t_s.parse::<usize>(),
        dt_s.parse::<f64>(),
    ) else {
        let _ = writeln!(io::stderr().lock(), "invalid numeric argument");
        return ExitCode::from(2);
    };
    let threads: usize = args.get(10).and_then(|s| s.parse().ok()).unwrap_or(16);
    let rts_mode = args.get(11).map_or("filter", String::as_str);
    let run_rts = rts_mode == "both" || rts_mode == "rts" || rts_mode == "all";
    let run_stationary = rts_mode == "all" || rts_mode == "stationary";
    let avg_ref_flag: bool = args
        .get(12)
        .is_none_or(|s| s != "0" && s != "false" && s != "none");
    let sv_arg = args.get(13).map_or("0", String::as_str);
    let use_gavish_donoho = matches!(sv_arg, "auto" | "gd" | "gavish-donoho");
    let sv_rel_tol: f64 = if use_gavish_donoho {
        0.0
    } else {
        sv_arg.parse().unwrap_or(0.0)
    };

    let t_load = Instant::now();
    let lf_raw = match read_f64_bin(lf_path, n * m) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            return ExitCode::FAILURE;
        }
    };
    let y_raw = match read_f64_bin(y_path, m * t_steps) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            return ExitCode::FAILURE;
        }
    };
    let r_raw = match read_f64_bin(r_path, m * m) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            return ExitCode::FAILURE;
        }
    };

    // Build L (m x n) from row-major [n, m], optionally average-referenced per column (EEG=1, MEG/EMEG=0)
    let mut l_mat = DMatrix::zeros(m, n);
    let m_f = f64::from(u32::try_from(m).unwrap_or(1));
    let mut lf_fro2 = 0.0_f64;
    for j in 0..n {
        let mean = if avg_ref_flag {
            let mut acc = 0.0;
            for i in 0..m {
                acc += lf_raw[j * m + i];
            }
            acc / m_f
        } else {
            0.0
        };
        for i in 0..m {
            let v = lf_raw[j * m + i] - mean;
            l_mat[(i, j)] = v;
            lf_fro2 += v * v;
        }
    }
    let mut y_mat = DMatrix::zeros(m, t_steps);
    let mut y_fro2 = 0.0_f64;
    for i in 0..m {
        for t in 0..t_steps {
            let v = y_raw[i * t_steps + t];
            y_mat[(i, t)] = v;
            y_fro2 += v * v;
        }
    }
    let mut r_cov = DMatrix::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            r_cov[(i, j)] = r_raw[i * m + j];
        }
    }
    let load_s = t_load.elapsed().as_secs_f64();

    // Scale-invariant reference source variance: E[||y||^2] ≈ tr(L L^T) * theta_ref
    let t_f = f64::from(u32::try_from(t_steps).unwrap_or(1));
    let theta_ref = (y_fro2 / t_f) / lf_fro2.max(1e-30);

    let t_qr = Instant::now();
    let (sub, gd_diag_opt) = if use_gavish_donoho {
        match LeadfieldSubspace::from_leadfield_gavish_donoho(&l_mat, &y_mat, &r_cov) {
            Ok((s, d)) => (s, Some(d)),
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "gavish-donoho qr/svd error: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        match LeadfieldSubspace::from_leadfield_truncated(&l_mat, sv_rel_tol) {
            Ok(s) => (s, None),
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "qr/svd error: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    let qr_s = t_qr.elapsed().as_secs_f64();
    let sub_rank = sub.rank();
    let eff_sv_rel_tol = gd_diag_opt.map_or(sv_rel_tol, |d| d.effective_sv_rel_tol);
    let sv_mode = if use_gavish_donoho {
        "gavish-donoho"
    } else {
        "fixed"
    };

    // 49-point exact sensor-space Bayesian marginal log-evidence grid over (theta0, q/theta0)
    let t_ev = Instant::now();
    let mults = [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3];
    let q_ratios = [1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0];
    let mut rw_grid: Vec<(f64, f64)> = Vec::with_capacity(mults.len() * q_ratios.len());
    for &tm in &mults {
        for &qr in &q_ratios {
            rw_grid.push((theta_ref * tm, theta_ref * tm * qr));
        }
    }
    let rw_scores = eval_grid_parallel(&rw_grid, threads, |&(th, qv)| {
        rw_skf_log_evidence_only(
            &sub,
            &y_mat,
            &r_cov,
            RwSkfConfig {
                theta0: th,
                leak: 1.0,
                process_var: qv,
            },
        )
        .unwrap_or(f64::NEG_INFINITY)
    });
    let mut best_ev = f64::NEG_INFINITY;
    let mut best_theta = theta_ref;
    let mut best_q = 0.1 * theta_ref;
    for (&(th, qv), &ev) in rw_grid.iter().zip(&rw_scores) {
        if ev > best_ev {
            best_ev = ev;
            best_theta = th;
            best_q = qv;
        }
    }
    let ev_grid_s = t_ev.elapsed().as_secs_f64();

    let t_rw = Instant::now();
    let rw_res = match subspace_rw_skf(
        &sub,
        &y_mat,
        &r_cov,
        RwSkfConfig {
            theta0: best_theta,
            leak: 1.0,
            process_var: best_q,
        },
        threads,
    ) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "rw error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let rw_s = t_rw.elapsed().as_secs_f64();

    let cr_timer = Instant::now();
    let cr_res = match subspace_bdf2_cr_skf(
        &sub,
        &y_mat,
        &r_cov,
        Bdf2CrSkfConfig {
            theta_x: best_theta,
            theta_v: best_theta / (dt * dt),
            process_var: best_q,
            dt,
            exact_cross_cov: true,
        },
        threads,
    ) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "cr error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cr_s = cr_timer.elapsed().as_secs_f64();

    // Optional Exact Invariant-Subspace RTS Smoother (RW-RTS + BDF2-CR-RTS)
    let mut rw_rts_s = 0.0_f64;
    let mut cr_rts_s = 0.0_f64;
    let (rw_rts_opt, cr_rts_opt) = if run_rts {
        let t_rr = Instant::now();
        let rw_rts = match subspace_rw_rts_smoother(
            &sub,
            &y_mat,
            &r_cov,
            RwSkfConfig {
                theta0: best_theta,
                leak: 1.0,
                process_var: best_q,
            },
            threads,
        ) {
            Ok(r) => r,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "rw_rts error: {e}");
                return ExitCode::FAILURE;
            }
        };
        rw_rts_s = t_rr.elapsed().as_secs_f64();

        let t_cr_r = Instant::now();
        let cr_rts = match subspace_bdf2_cr_rts_smoother(
            &sub,
            &y_mat,
            &r_cov,
            Bdf2CrSkfConfig {
                theta_x: best_theta,
                theta_v: best_theta / (dt * dt),
                process_var: best_q,
                dt,
                exact_cross_cov: true,
            },
            threads,
        ) {
            Ok(r) => r,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "cr_rts error: {e}");
                return ExitCode::FAILURE;
            }
        };
        cr_rts_s = t_cr_r.elapsed().as_secs_f64();
        (Some(rw_rts), Some(cr_rts))
    } else {
        (None, None)
    };

    // Optional Stationary OU-RTS + Stationary Matérn-3/2 C^1 RTS (cures O(t) & O(t^3) prior-dilution!)
    let mut ou_rts_s = 0.0_f64;
    let mut m32_rts_s = 0.0_f64;
    let mut best_ou_theta = best_theta;
    let mut best_ou_leak = 0.94_f64;
    let mut best_ou_ev = f64::NEG_INFINITY;
    let mut best_m32_theta = best_theta;
    let mut best_m32_lambda = 100.0_f64;
    let mut best_m32_ev = f64::NEG_INFINITY;
    let (ou_rts_opt, m32_rts_opt) = if run_stationary {
        let leaks = [0.50, 0.70, 0.85, 0.92, 0.96, 0.985, 0.995];
        let mut ou_grid: Vec<(f64, f64)> = Vec::with_capacity(mults.len() * leaks.len());
        for &tm in &mults {
            for &lk in &leaks {
                ou_grid.push((theta_ref * tm, lk));
            }
        }
        let ou_scores = eval_grid_parallel(&ou_grid, threads, |&(th, lk)| {
            RwSkfConfig::stationary_ou(th, lk)
                .and_then(|cfg_ou| rw_skf_log_evidence_only(&sub, &y_mat, &r_cov, cfg_ou))
                .unwrap_or(f64::NEG_INFINITY)
        });
        for (&(th, lk), &ev) in ou_grid.iter().zip(&ou_scores) {
            if ev > best_ou_ev {
                best_ou_ev = ev;
                best_ou_theta = th;
                best_ou_leak = lk;
            }
        }
        let t_ou = Instant::now();
        let ou_cfg = match RwSkfConfig::stationary_ou(best_ou_theta, best_ou_leak) {
            Ok(c) => c,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "ou cfg error: {e}");
                return ExitCode::FAILURE;
            }
        };
        let ou_rts = match subspace_rw_rts_smoother(&sub, &y_mat, &r_cov, ou_cfg, threads) {
            Ok(r) => r,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "ou_rts error: {e}");
                return ExitCode::FAILURE;
            }
        };
        ou_rts_s = t_ou.elapsed().as_secs_f64();

        // Empirical-Bayes grid over neural timescale tau (ms) -> lambda = 1000 / tau_ms (s^-1)
        let taus_ms = [1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0];
        let mut m32_grid: Vec<(f64, f64)> = Vec::with_capacity(mults.len() * taus_ms.len());
        for &tm in &mults {
            for &tau_ms in &taus_ms {
                m32_grid.push((theta_ref * tm, 1000.0 / tau_ms));
            }
        }
        let m32_scores = eval_grid_parallel(&m32_grid, threads, |&(th, lam)| {
            matern32_log_evidence_only(
                &sub,
                &y_mat,
                &r_cov,
                Matern32CrConfig {
                    theta_x: th,
                    lambda: lam,
                    dt,
                },
            )
            .unwrap_or(f64::NEG_INFINITY)
        });
        for (&(th, lam), &ev) in m32_grid.iter().zip(&m32_scores) {
            if ev > best_m32_ev {
                best_m32_ev = ev;
                best_m32_theta = th;
                best_m32_lambda = lam;
            }
        }
        let t_m32 = Instant::now();
        let m32_rts = match subspace_matern32_rts_smoother(
            &sub,
            &y_mat,
            &r_cov,
            Matern32CrConfig {
                theta_x: best_m32_theta,
                lambda: best_m32_lambda,
                dt,
            },
            threads,
        ) {
            Ok(r) => r,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "m32_rts error: {e}");
                return ExitCode::FAILURE;
            }
        };
        m32_rts_s = t_m32.elapsed().as_secs_f64();
        (Some(ou_rts), Some(m32_rts))
    } else {
        (None, None)
    };

    // Save row-major [n, T] standardized & posterior mean binaries
    let save_mat = |mat: &DMatrix<f64>, suffix: &str| -> Result<(), String> {
        let rows = mat.nrows();
        let cols = mat.ncols();
        let mut flat = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for t in 0..cols {
                flat.push(mat[(i, t)]);
            }
        }
        write_f64_bin(&format!("{out_prefix}_{suffix}.bin"), &flat)
    };
    if let Err(e) = save_mat(&rw_res.standardized, "rw_z")
        .and_then(|()| save_mat(&rw_res.posterior_mean, "rw_mean"))
        .and_then(|()| save_mat(&cr_res.standardized, "cr_z"))
        .and_then(|()| save_mat(&cr_res.posterior_mean, "cr_mean"))
        .and_then(|()| {
            if let Some(b) = rw_res.block3_hotelling.as_ref() {
                save_mat(b, "rw_block3")?;
            }
            if let Some(b) = cr_res.block3_hotelling.as_ref() {
                save_mat(b, "cr_block3")?;
            }
            if let Some(r_rts) = rw_rts_opt.as_ref() {
                save_mat(&r_rts.standardized, "rw_rts_z")?;
                save_mat(&r_rts.posterior_mean, "rw_rts_mean")?;
                if let Some(b) = r_rts.block3_hotelling.as_ref() {
                    save_mat(b, "rw_rts_block3")?;
                }
            }
            if let Some(c_rts) = cr_rts_opt.as_ref() {
                save_mat(&c_rts.standardized, "cr_rts_z")?;
                save_mat(&c_rts.posterior_mean, "cr_rts_mean")?;
                if let Some(b) = c_rts.block3_hotelling.as_ref() {
                    save_mat(b, "cr_rts_block3")?;
                }
            }
            if let Some(o_rts) = ou_rts_opt.as_ref() {
                save_mat(&o_rts.standardized, "ou_rts_z")?;
                save_mat(&o_rts.posterior_mean, "ou_rts_mean")?;
                if let Some(b) = o_rts.block3_hotelling.as_ref() {
                    save_mat(b, "ou_rts_block3")?;
                }
            }
            if let Some(m_rts) = m32_rts_opt.as_ref() {
                save_mat(&m_rts.standardized, "m32_rts_z")?;
                save_mat(&m_rts.posterior_mean, "m32_rts_mean")?;
                if let Some(b) = m_rts.block3_hotelling.as_ref() {
                    save_mat(b, "m32_rts_block3")?;
                }
            }
            Ok(())
        })
    {
        let _ = writeln!(io::stderr().lock(), "{e}");
        return ExitCode::FAILURE;
    }

    let n_f = f64::from(u32::try_from(n).unwrap_or(0));
    let t_f64 = f64::from(u32::try_from(t_steps).unwrap_or(1));
    let dense_rw_gib = n_f * n_f * 8.0 / (1024.0 * 1024.0 * 1024.0);
    let dense_rts_tib = dense_rw_gib * t_f64 / 1024.0;
    let ou_log_ev = ou_rts_opt.as_ref().map_or(0.0, |r| r.log_evidence);
    let m32_log_ev = m32_rts_opt.as_ref().map_or(0.0, |r| r.log_evidence);
    let gd_m_eff = gd_diag_opt.map_or(m, |d| d.m_eff);
    let gd_t_eff = gd_diag_opt.map_or(t_steps, |d| d.t_eff);
    let gd_omega = gd_diag_opt.map_or(0.0, |d| d.omega_beta);
    let gd_noise_sd = gd_diag_opt.map_or(0.0, |d| d.noise_sd_inband);
    let gd_n_sig_y = gd_diag_opt.map_or(0, |d| d.n_signal_modes_y);
    let _ = writeln!(
        out,
        "{{\"mode\":\"run-real\",\"m\":{m},\"rank\":{sub_rank},\"sv_mode\":\"{sv_mode}\",\"sv_rel_tol\":{eff_sv_rel_tol:e},\"gd_m_eff\":{gd_m_eff},\"gd_t_eff\":{gd_t_eff},\"gd_omega\":{gd_omega:.5},\"gd_noise_sd\":{gd_noise_sd:.6},\"gd_n_sig_y\":{gd_n_sig_y},\"n\":{n},\"t_steps\":{t_steps},\"dt\":{dt:e},\"threads\":{threads},\"avg_ref\":{avg_ref_flag},\"rts_enabled\":{run_rts},\"stationary_enabled\":{run_stationary},\"load_s\":{load_s:.3},\"qr_s\":{qr_s:.3},\"ev_grid_49_s\":{ev_grid_s:.4},\"theta_ref\":{theta_ref:.4e},\"best_theta0\":{best_theta:.4e},\"best_q\":{best_q:.4e},\"best_log_evidence\":{best_ev:.2},\"rw_s\":{rw_s:.3},\"cr_s\":{cr_s:.3},\"rw_rts_s\":{rw_rts_s:.3},\"cr_rts_s\":{cr_rts_s:.3},\"ou_rts_s\":{ou_rts_s:.3},\"m32_rts_s\":{m32_rts_s:.3},\"best_ou_theta\":{best_ou_theta:.4e},\"best_ou_leak\":{best_ou_leak:.4},\"ou_log_ev\":{ou_log_ev:.2},\"best_m32_theta\":{best_m32_theta:.4e},\"best_m32_tau_ms\":{:.3},\"m32_log_ev\":{m32_log_ev:.2},\"rw_log_ev\":{:.2},\"cr_log_ev\":{:.2},\"avoided_dense_rw_gib\":{dense_rw_gib:.2},\"avoided_dense_rw_rts_tib\":{dense_rts_tib:.2}}}",
        1000.0 / best_m32_lambda,
        rw_res.log_evidence,
        cr_res.log_evidence
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut out = io::stdout().lock();
    match args.get(1).map(String::as_str) {
        Some("gatekeep") => run_gatekeep(&args, &mut out),
        Some("scale") => run_scale(&args, &mut out),
        Some("ablate-bdf2") => run_ablate_bdf2(&args, &mut out),
        Some("run-real") => run_real(&args, &mut out),
        _ => {
            let _ = writeln!(
                out,
                "Usage:\n  subspace-skf gatekeep [m=74] [n=1200] [t=10] [threads=16]\n  subspace-skf scale [m=74] [n=150000] [t=50] [threads=16]\n  subspace-skf ablate-bdf2 [m=74] [n=3000] [t=60] [trials=30] [threads=16]\n  subspace-skf run-real <lf_nxm.bin> <m> <n> <y_mxt.bin> <t> <rcov_mxm.bin> <dt> <out_prefix> [threads=16]"
            );
            ExitCode::from(2)
        }
    }
}
