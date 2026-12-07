//! Pure-Rust CLI certifying global convex upper bounds for discrete `k`-site triaxial and radial
//! OPM sensor placement on `WLT1` FEM derivative bundles (`OptimalDesign.lean`).

#![forbid(unsafe_code)]

use std::env;
use std::io::{self, Write};
use std::process::ExitCode;

use bioem_cal::design::{
    SourceBlocks, convex_box_upper_bound, eval_source_schur, greedy_order,
    source_blocks_from_design,
};
use bioem_cal::model::{Bug2Overlay, N_OPM_SITES};
use bioem_cal::{
    GainMode, HeadKind, MegArray, MegSkullMode, Modality, PriorArm, TensorBundle, efficient,
    prepare,
};

fn build_blocks(
    dataset: &bioem_cal::Dataset,
    sources: &[usize],
    array: MegArray,
    arm: PriorArm,
    gain: GainMode,
) -> (Vec<SourceBlocks>, Vec<f64>, f64) {
    let all_sites: Vec<usize> = (0..N_OPM_SITES).collect();
    let mut blocks = Vec::with_capacity(sources.len());
    let mut eeg_vals = Vec::with_capacity(sources.len());
    let mut max_rel_parity = 0.0_f64;

    for &src in sources {
        let full = prepare(
            dataset,
            src,
            array,
            arm,
            gain,
            MegSkullMode::Fem,
            Bug2Overlay::CleanPatched,
            Modality::Joint,
            &all_sites,
        );
        let eeg = prepare(
            dataset,
            src,
            array,
            arm,
            gain,
            MegSkullMode::Fem,
            Bug2Overlay::CleanPatched,
            Modality::Eeg,
            &[],
        );
        let eff_ref = efficient(&full.target, &full.nuisance, full.data_rows).efficient;
        let eeg_ref = efficient(&eeg.target, &eeg.nuisance, eeg.data_rows).efficient;
        let sb = source_blocks_from_design(&full, array.width());
        let ones = vec![1.0_f64; sb.sites.len()];
        let (eff_blk, _) = eval_source_schur(&sb, &ones);
        if eff_ref > 1e-12 {
            let rel = (eff_blk - eff_ref).abs() / eff_ref;
            if rel > max_rel_parity {
                max_rel_parity = rel;
            }
        }
        blocks.push(sb);
        eeg_vals.push(eeg_ref);
    }
    (blocks, eeg_vals, max_rel_parity)
}

fn eval_subset_geo_gain(blocks: &[SourceBlocks], eeg_vals: &[f64], sites: &[usize]) -> f64 {
    let n_sites = blocks.first().map_or(0, |b| b.sites.len());
    let mut w = vec![0.0_f64; n_sites];
    for &s in sites {
        if s < n_sites {
            w[s] = 1.0;
        }
    }
    let mut sum_log = 0.0_f64;
    let mut cnt = 0_u32;
    for (blk, &ev) in blocks.iter().zip(eeg_vals) {
        if ev > 0.0 {
            let (eff, _) = eval_source_schur(blk, &w);
            if eff > 0.0 {
                sum_log += (eff / ev).ln();
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        1.0
    } else {
        (sum_log / f64::from(cnt)).exp()
    }
}

fn format_curve_row(
    k: usize,
    active_tri: &[SourceBlocks],
    active_rad: &[SourceBlocks],
    active_eeg: &[f64],
    alphas: &[f64],
    mean_log_eeg: f64,
    greedy: &[usize],
) -> String {
    let bt = convex_box_upper_bound(active_tri, alphas, k, 250, 1e-7);
    let br = convex_box_upper_bound(active_rad, alphas, k, 250, 1e-7);
    let greedy_gain = eval_subset_geo_gain(active_tri, active_eeg, &greedy[..k]);
    let tri_round_gain = (bt.rounded_obj - mean_log_eeg).exp();
    let tri_cont_gain = (bt.continuous_obj - mean_log_eeg).exp();
    let tri_ub_gain = (bt.certified_upper_bound - mean_log_eeg).exp();
    let rad_round_gain = (br.rounded_obj - mean_log_eeg).exp();
    let rad_ub_gain = (br.certified_upper_bound - mean_log_eeg).exp();
    let greedy_eff = (greedy_gain / tri_ub_gain).clamp(0.0, 1.0);
    let best_disc_gain = greedy_gain.max(tri_round_gain);
    let best_disc_eff = (best_disc_gain / tri_ub_gain).clamp(0.0, 1.0);
    assert!(
        best_disc_gain <= tri_ub_gain * (1.0 + 1e-7),
        "Triaxial discrete {best_disc_gain} > UB {tri_ub_gain} at k={k}"
    );
    assert!(
        tri_cont_gain <= tri_ub_gain * (1.0 + 1e-7),
        "Triaxial continuous {tri_cont_gain} > UB {tri_ub_gain} at k={k}"
    );
    assert!(
        rad_round_gain <= rad_ub_gain * (1.0 + 1e-7),
        "Radial discrete {rad_round_gain} > UB {rad_ub_gain} at k={k}"
    );
    format!(
        concat!(
            "    {{\"k\": {}, \"tri_greedy_geo_gain\": {:.6}, \"tri_fw_rounded_geo_gain\": {:.6}, ",
            "\"tri_best_discrete_geo_gain\": {:.6}, \"tri_continuous_geo_gain\": {:.6}, ",
            "\"tri_certified_ub_geo_gain\": {:.6}, \"tri_fw_gap\": {:.3e}, ",
            "\"tri_greedy_cert_eff_pct\": {:.3}, \"tri_best_cert_eff_pct\": {:.3}, ",
            "\"rad_fw_rounded_geo_gain\": {:.6}, \"rad_certified_ub_geo_gain\": {:.6}, ",
            "\"rad_fw_gap\": {:.3e}}}"
        ),
        k,
        greedy_gain,
        tri_round_gain,
        best_disc_gain,
        tri_cont_gain,
        tri_ub_gain,
        bt.fw_gap,
        100.0 * greedy_eff,
        100.0 * best_disc_eff,
        rad_round_gain,
        rad_ub_gain,
        br.fw_gap
    )
}

fn main() -> ExitCode {
    let mut err_out = io::stderr().lock();
    let args: Vec<String> = env::args().collect();
    let Some(bundle_path) = args.get(1) else {
        let _ = writeln!(err_out, "Usage: opm_design_bounds <path/to/bioem_tensors.wlt1>");
        return ExitCode::FAILURE;
    };
    let bundle = match TensorBundle::load(bundle_path) {
        Ok(b) => b,
        Err(err) => {
            let _ = writeln!(err_out, "Failed to load bundle: {err}");
            return ExitCode::FAILURE;
        }
    };
    let Some(dataset) = bundle
        .datasets
        .iter()
        .find(|d| d.head == HeadKind::Wwu)
        .or_else(|| bundle.datasets.first())
    else {
        let _ = writeln!(err_out, "No datasets in bundle");
        return ExitCode::FAILURE;
    };

    let sources = dataset.valid_ids();
    let arm = PriorArm::Prior { scale: 1.0 };
    let gain = GainMode::Shared;

    let (tri_blocks, eeg_vals, tri_parity) =
        build_blocks(dataset, &sources, MegArray::Triaxial, arm, gain);
    let (rad_blocks, _, rad_parity) =
        build_blocks(dataset, &sources, MegArray::Radial, arm, gain);

    let greedy = greedy_order(dataset, &sources, arm, gain, MegSkullMode::Fem, Bug2Overlay::CleanPatched);

    let active_idx: Vec<usize> = eeg_vals
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v > 1e-18).then_some(i))
        .collect();
    let active_tri: Vec<SourceBlocks> = active_idx.iter().map(|&i| tri_blocks[i].clone()).collect();
    let active_rad: Vec<SourceBlocks> = active_idx.iter().map(|&i| rad_blocks[i].clone()).collect();
    let active_eeg: Vec<f64> = active_idx.iter().map(|&i| eeg_vals[i]).collect();

    let n_active = u32::try_from(active_tri.len()).unwrap_or(1);
    let alphas = vec![1.0 / f64::from(n_active); active_tri.len()];
    let mean_log_eeg: f64 =
        active_eeg.iter().map(|v| v.ln()).sum::<f64>() / f64::from(n_active);

    let full_tri_gain = eval_subset_geo_gain(&active_tri, &active_eeg, &(0..N_OPM_SITES).collect::<Vec<_>>());
    let full_rad_gain = eval_subset_geo_gain(&active_rad, &active_eeg, &(0..N_OPM_SITES).collect::<Vec<_>>());

    let ks = [2_usize, 4, 8, 12, 16, 20, 24, 28, 32, 34, 40, 48, 56, 64];
    let rows: Vec<String> = ks
        .iter()
        .map(|&k| {
            format_curve_row(
                k,
                &active_tri,
                &active_rad,
                &active_eeg,
                &alphas,
                mean_log_eeg,
                &greedy,
            )
        })
        .collect();

    let mut out = io::stdout().lock();
    let body = rows.join(",\n");
    let _ = writeln!(
        out,
        "{{\n  \"dataset\": \"{}\",\n  \"n_sources\": {},\n  \"n_opm_sites\": {N_OPM_SITES},\n  \"max_rel_schur_parity_tri\": {tri_parity:.3e},\n  \"max_rel_schur_parity_rad\": {rad_parity:.3e},\n  \"full_64_tri_geo_gain\": {full_tri_gain:.6},\n  \"full_64_rad_geo_gain\": {full_rad_gain:.6},\n  \"curve\": [\n{body}\n  ]\n}}",
        dataset.name,
        active_tri.len()
    );
    ExitCode::SUCCESS
}
