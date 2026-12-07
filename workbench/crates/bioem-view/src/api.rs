//! Stateful pure-Rust evaluation engine, two-level cache, and JSON DTOs for `bioem-view`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use bioem_cal::design::{DesignCurve, evaluate_order, greedy_order};
use bioem_cal::field_lab::{FieldLabEval, evaluate_field_lab};
use bioem_cal::mixed_rank::{MixedRankEval, MixedRankParams, evaluate_mixed_rank};
use bioem_cal::model::{
    Bug2Overlay, Dataset, GainMode, HeadKind, MegArray, MegSkullMode, N_OPM_SITES, N_SOURCES,
    PriorArm, ScenarioConfig, TensorBundle,
};
use bioem_cal::scenario::{
    BrainShapes, FleetSummary, ScenarioSummary, brain_shapes, evaluate_fleet,
    evaluate_scenario_with_fleet,
};

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// Typed key for `PriorArm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ArmKey {
    Fixed,
    Free,
    Prior(u64),
}

impl From<PriorArm> for ArmKey {
    fn from(arm: PriorArm) -> Self {
        match arm {
            PriorArm::Fixed => Self::Fixed,
            PriorArm::Free => Self::Free,
            PriorArm::Prior { scale } => Self::Prior(scale.to_bits()),
        }
    }
}

/// Level-1 fleet cache key (reused across clinical slider drags).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FleetKey {
    dataset_idx: usize,
    array_id: u8,
    arm: ArmKey,
    flags: u8,
    sites: Vec<usize>,
}

/// Design curve cache key (`k = 1..64`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CurveKey {
    dataset_idx: usize,
    arm: ArmKey,
    flags: u8,
    order: [usize; N_OPM_SITES],
}

/// Incoming JSON payload for `POST /api/eval` (every field has sane SEP defaults).
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(crate) struct EvalRequest {
    pub(crate) dataset_idx: usize,
    pub(crate) cal_source: usize,
    pub(crate) tgt_source: usize,
    pub(crate) delta_ln_skull: f64,
    pub(crate) q_nam: f64,
    pub(crate) eeg_uv: f64,
    pub(crate) opm_ft: f64,
    pub(crate) samples_per_epoch: f64,
    pub(crate) rate_hz: f64,
    pub(crate) retention: f64,
    pub(crate) brain_noise_fraction: f64,
    pub(crate) target_trials: f64,
    pub(crate) pool_k: usize,
    pub(crate) array_idx: usize,
    pub(crate) opm_k: usize,
    pub(crate) arm_idx: usize,
    pub(crate) prior_scale: f64,
    pub(crate) gain_idx: usize,
    pub(crate) meg_skull_idx: usize,
    pub(crate) bug2_idx: usize,
    pub(crate) mr_m: usize,
    pub(crate) mr_r0: usize,
    pub(crate) mr_sig: f64,
    pub(crate) mr_rho: f64,
    pub(crate) mr_alpha: f64,
    pub(crate) custom_order: Option<Vec<usize>>,
}

impl Default for EvalRequest {
    fn default() -> Self {
        Self {
            dataset_idx: 0,
            cal_source: 41,
            tgt_source: 28,
            delta_ln_skull: 0.35,
            q_nam: 20.5,
            eeg_uv: 5.0,
            opm_ft: 300.0,
            samples_per_epoch: 2.0,
            rate_hz: 2.0,
            retention: 1.0,
            brain_noise_fraction: 0.0,
            target_trials: 1200.0,
            pool_k: 1,
            array_idx: 0,
            opm_k: 34,
            arm_idx: 0,
            prior_scale: 1.0,
            gain_idx: 0,
            meg_skull_idx: 0,
            bug2_idx: 0,
            mr_m: 32,
            mr_r0: 2,
            mr_sig: 4.0,
            mr_rho: 1.0,
            mr_alpha: 0.0,
            custom_order: None,
        }
    }
}

/// Incoming JSON payload for `POST /api/greedy`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct GreedyRequest {
    pub(crate) dataset_idx: usize,
    pub(crate) arm_idx: usize,
    pub(crate) prior_scale: f64,
    pub(crate) gain_idx: usize,
    pub(crate) meg_skull_idx: usize,
    pub(crate) bug2_idx: usize,
}

#[derive(Serialize)]
pub(crate) struct DatasetMetaDto {
    name: String,
    head: &'static str,
    n_valid: usize,
    n_bug2: usize,
    valid: Vec<bool>,
    oct_valid: Vec<bool>,
    bug2_affected: Vec<bool>,
    rr_m: Vec<[f64; 3]>,
    opm_m: Vec<[f64; 3]>,
    eeg_m: Vec<[f64; 3]>,
    greedy_order: Vec<usize>,
}

#[derive(Serialize)]
pub(crate) struct MetaResponse {
    is_synthetic: bool,
    bundle_warning: Option<String>,
    datasets: Vec<DatasetMetaDto>,
}

#[derive(Serialize)]
struct FisherDto {
    raw: Option<f64>,
    efficient: Option<f64>,
    rank: usize,
    retained: Option<f64>,
    angle_deg: Option<f64>,
    singular_values: Vec<f64>,
    prior_cost: Option<f64>,
    data_cost: Option<f64>,
}

#[derive(Serialize)]
struct JointEvalDto {
    joint: FisherDto,
    eeg: FisherDto,
    meg: FisherDto,
    gain_g: Option<f64>,
    synergy_s: Option<f64>,
    superadditive_ok: bool,
    rank_consistent: bool,
}

#[derive(Serialize)]
struct SourceRowDto {
    source: usize,
    valid: bool,
    oct_valid: bool,
    bug2_affected: bool,
    i_eeg: Option<f64>,
    i_joint: Option<f64>,
    i_meg: Option<f64>,
    gain_g: Option<f64>,
    synergy_s: Option<f64>,
    angle_joint_deg: Option<f64>,
}

#[derive(Serialize)]
struct RegionDto {
    plugin_radii_mm: [f64; 3],
    delta_radii_mm: [f64; 3],
    plugin_vol_mm3: f64,
    delta_vol_mm3: f64,
    volume_inflation: f64,
    delta_major_mm: f64,
}

#[derive(Serialize)]
struct BudgetPointDto {
    n_cal: f64,
    inflation_eeg: Option<f64>,
    inflation_opm64: Option<f64>,
    inflation_prefix: Option<f64>,
}

#[derive(Serialize)]
struct PooledRowDto {
    pool_k: usize,
    n10_eeg: Option<f64>,
    n10_joint: Option<f64>,
    minutes_eeg: Option<f64>,
    minutes_joint: Option<f64>,
    saving: Option<f64>,
}

#[derive(Serialize)]
struct ScenarioDto {
    cal_source: usize,
    tgt_source: usize,
    median_g: f64,
    median_s: f64,
    n_unlocking: usize,
    n_valid: usize,
    focus_eval: JointEvalDto,
    ceiling_eeg: Option<f64>,
    ceiling_joint: Option<f64>,
    region_eeg_at_1200: Option<RegionDto>,
    region_joint_at_1200: Option<RegionDto>,
    n10_eeg: Option<f64>,
    n10_opm64: Option<f64>,
    n10_prefix: Option<f64>,
    minutes_eeg: Option<f64>,
    minutes_prefix: Option<f64>,
    time_saving: Option<f64>,
    budget_curve: Vec<BudgetPointDto>,
    pooling: Vec<PooledRowDto>,
    sources: Vec<SourceRowDto>,
}

#[derive(Serialize)]
struct FieldLabDto {
    source: usize,
    is_squid: bool,
    delta_ln_skull: f64,
    skull_ratio: f64,
    eeg_xy: Vec<[f64; 2]>,
    opm_xy: Vec<[f64; 2]>,
    eeg_true_uv: Vec<f64>,
    eeg_fake_uv: Vec<f64>,
    opm_true_ft: Vec<f64>,
    opm_fake_ft: Vec<f64>,
    eeg_scale_uv: f64,
    opm_scale_ft: f64,
    drift_mm: [f64; 3],
    drift_norm_mm: f64,
    moment_change_pct: f64,
    eeg_confound_corr: f64,
    eeg_residual_pct: f64,
    opm_skull_shift_pct: f64,
    opm_dipole_shift_pct: f64,
    crlb_pct_eeg: Option<f64>,
    crlb_pct_joint: Option<f64>,
}

#[derive(Serialize)]
struct DesignCurveDto {
    order: Vec<usize>,
    retained_median: Vec<f64>,
    k90: usize,
    k95: usize,
}

#[derive(Serialize)]
struct RankRowDto {
    rank: usize,
    raw_rv: f64,
    dof_rv: f64,
    mallows_cp: f64,
    naive_score: f64,
    signal_term: f64,
    noise_term: f64,
}

#[derive(Serialize)]
struct MixedRankDto {
    true_row: RankRowDto,
    competitors: Vec<RankRowDto>,
    dof_rv_unbiased: bool,
    raw_rv_fooled: bool,
    naive_fooled: bool,
}

#[derive(Serialize)]
pub(crate) struct EvalResponse {
    dataset_name: String,
    active_sites: Vec<usize>,
    compute_ms: f64,
    scenario: ScenarioDto,
    field_lab: FieldLabDto,
    design_curve: DesignCurveDto,
    mixed_rank: MixedRankDto,
}

#[derive(Serialize)]
pub(crate) struct GreedyResponse {
    order: Vec<usize>,
    design_curve: DesignCurveDto,
    compute_ms: f64,
}

/// Level-2 clinical cache key (reused when only `delta_ln_skull` or `MixedRank` sliders move).
#[derive(Clone, Debug, PartialEq, Eq)]
struct ClinicalKey {
    fleet: FleetKey,
    cal_source: usize,
    tgt_source: usize,
    pool_k: usize,
    q_bits: u64,
    eeg_bits: u64,
    opm_bits: u64,
    samp_bits: u64,
    rate_bits: u64,
    ret_bits: u64,
    beta_bits: u64,
    tgt_tr_bits: u64,
}

struct ServerCache {
    shapes: HashMap<(usize, bool), BrainShapes>,
    fleet_key: Option<FleetKey>,
    fleet: Option<FleetSummary>,
    clinical_key: Option<ClinicalKey>,
    summary: Option<ScenarioSummary>,
    curve_key: Option<CurveKey>,
    curve: Option<DesignCurve>,
}

/// Shared pure-Rust calculation server holding the loaded `WLT1` tensors and two-level cache.
pub(crate) struct WebEngine {
    bundle: TensorBundle,
    pub(crate) is_synthetic: bool,
    pub(crate) bundle_warning: Option<String>,
    cache: Mutex<ServerCache>,
}

impl WebEngine {
    /// Load `WLT1` tensor bundle from disk (or surface explicit synthetic fallback warning).
    #[expect(
        clippy::print_stderr,
        reason = "explicit --bundle failures must surface on stderr in addition to UI banner"
    )]
    pub(crate) fn load(bundle_path: Option<PathBuf>) -> Self {
        let mut is_synthetic = false;
        let mut bundle_warning: Option<String> = None;

        let loaded = if let Some(path) = bundle_path {
            match TensorBundle::load(&path) {
                Ok(b) => Some(b),
                Err(err) => {
                    let msg = format!(
                        "Failed to load --bundle '{}': {err} — running synthetic preview fallback",
                        path.display()
                    );
                    eprintln!("[bioem-view] WARNING: {msg}");
                    bundle_warning = Some(msg);
                    None
                }
            }
        } else {
            let candidates = [
                PathBuf::from("data/bioem_tensors.wlt1"),
                PathBuf::from("workbench/data/bioem_tensors.wlt1"),
                PathBuf::from("../data/bioem_tensors.wlt1"),
            ];
            candidates.into_iter().find_map(|p| TensorBundle::load(p).ok())
        };

        let bundle = loaded.unwrap_or_else(|| {
            is_synthetic = true;
            if bundle_warning.is_none() {
                bundle_warning = Some(
                    "No bioem_tensors.wlt1 bundle found — displaying synthetic preview tensors"
                        .to_owned(),
                );
            }
            TensorBundle {
                datasets: vec![
                    Dataset::synthetic(HeadKind::Wwu),
                    Dataset::synthetic(HeadKind::Sphere4),
                ],
            }
        });

        Self {
            bundle,
            is_synthetic,
            bundle_warning,
            cache: Mutex::new(ServerCache {
                shapes: HashMap::new(),
                fleet_key: None,
                fleet: None,
                clinical_key: None,
                summary: None,
                curve_key: None,
                curve: None,
            }),
        }
    }

    pub(crate) fn dataset_count(&self) -> usize {
        self.bundle.datasets.len()
    }

    pub(crate) fn meta(&self) -> MetaResponse {
        let datasets = self
            .bundle
            .datasets
            .iter()
            .map(|ds| DatasetMetaDto {
                name: ds.name.clone(),
                head: match ds.head {
                    HeadKind::Wwu => "wwu",
                    HeadKind::Sphere4 => "sphere4",
                },
                n_valid: ds.valid.iter().filter(|&&v| v).count(),
                n_bug2: ds.bug2_affected.iter().filter(|&&v| v).count(),
                valid: ds.valid.to_vec(),
                oct_valid: ds.oct_valid.to_vec(),
                bug2_affected: ds.bug2_affected.to_vec(),
                rr_m: ds.rr_m.to_vec(),
                opm_m: ds.opm_m.to_vec(),
                eeg_m: ds.eeg_m.to_vec(),
                greedy_order: ds.greedy_order.to_vec(),
            })
            .collect();
        MetaResponse {
            is_synthetic: self.is_synthetic,
            bundle_warning: self.bundle_warning.clone(),
            datasets,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "evaluates cached fleet/curve plus live scenario, field lab, and mixed rank in one call"
    )]
    pub(crate) fn evaluate(&self, req: &EvalRequest) -> EvalResponse {
        let t0 = Instant::now();
        let ds_idx = req.dataset_idx.min(self.bundle.datasets.len().saturating_sub(1));
        let ds = &self.bundle.datasets[ds_idx];
        let (cfg, mr_params, order) = decode_request(req, ds);
        let active_sites: Vec<usize> = order[..cfg.opm_k.clamp(1, N_OPM_SITES)].to_vec();
        let bug2_on = cfg.bug2_overlay == Bug2Overlay::InjectUnpatchedBug2;
        let flags = u8::from(cfg.gain == GainMode::Shared)
            | (u8::from(cfg.meg_skull == MegSkullMode::Zeroed) << 1)
            | (u8::from(bug2_on) << 2);
        let array_id = match cfg.array {
            MegArray::Triaxial => 0,
            MegArray::Radial => 1,
            MegArray::Tangential => 2,
            MegArray::Squid => 3,
        };
        let fleet_key = FleetKey {
            dataset_idx: ds_idx,
            array_id,
            arm: ArmKey::from(cfg.arm),
            flags,
            sites: active_sites.clone(),
        };
        let curve_key = CurveKey {
            dataset_idx: ds_idx,
            arm: ArmKey::from(cfg.arm),
            flags,
            order,
        };

        let cal = req.cal_source.min(N_SOURCES - 1);
        let tgt = req.tgt_source.min(N_SOURCES - 1);
        let clinical_key = ClinicalKey {
            fleet: fleet_key.clone(),
            cal_source: cal,
            tgt_source: tgt,
            pool_k: cfg.pool_k,
            q_bits: cfg.q_nam.to_bits(),
            eeg_bits: cfg.eeg_uv.to_bits(),
            opm_bits: cfg.opm_ft.to_bits(),
            samp_bits: cfg.samples_per_epoch.to_bits(),
            rate_bits: cfg.rate_hz.to_bits(),
            ret_bits: cfg.retention.to_bits(),
            beta_bits: cfg.brain_noise_fraction.to_bits(),
            tgt_tr_bits: cfg.target_trials.to_bits(),
        };

        let (shapes, summary, design_curve) = {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sh = guard
                .shapes
                .entry((ds_idx, bug2_on))
                .or_insert_with(|| brain_shapes(ds, cfg.bug2_overlay))
                .clone();
            if guard.fleet_key.as_ref() != Some(&fleet_key) {
                guard.fleet = Some(evaluate_fleet(ds, &cfg, &active_sites));
                guard.fleet_key = Some(fleet_key);
                guard.clinical_key = None;
            }
            if guard.clinical_key.as_ref() != Some(&clinical_key) {
                let fl_ref = guard
                    .fleet
                    .as_ref()
                    .expect("fleet populated immediately above");
                guard.summary = Some(evaluate_scenario_with_fleet(
                    ds,
                    &cfg,
                    cal,
                    tgt,
                    &active_sites,
                    Some(&sh),
                    fl_ref,
                ));
                guard.clinical_key = Some(clinical_key);
            }
            if guard.curve_key.as_ref() != Some(&curve_key) {
                let valid_ids = ds.valid_ids();
                guard.curve = Some(evaluate_order(
                    ds,
                    &valid_ids,
                    order,
                    cfg.arm,
                    cfg.gain,
                    cfg.meg_skull,
                    cfg.bug2_overlay,
                ));
                guard.curve_key = Some(curve_key);
            }
            let sum = guard
                .summary
                .clone()
                .expect("summary populated immediately above");
            let cv = guard
                .curve
                .clone()
                .expect("curve populated immediately above");
            (sh, sum, cv)
        };

        let field_lab = evaluate_field_lab(
            ds,
            &cfg,
            cal,
            &active_sites,
            req.delta_ln_skull,
            Some(&shapes),
        );
        let mr_eval = evaluate_mixed_rank(mr_params);
        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;

        EvalResponse {
            dataset_name: ds.name.clone(),
            active_sites,
            compute_ms,
            scenario: map_scenario(&summary),
            field_lab: map_field_lab(&field_lab),
            design_curve: map_curve(&design_curve),
            mixed_rank: map_mixed_rank(&mr_eval),
        }
    }

    pub(crate) fn recompute_greedy(&self, req: &GreedyRequest) -> GreedyResponse {
        let t0 = Instant::now();
        let ds_idx = req.dataset_idx.min(self.bundle.datasets.len().saturating_sub(1));
        let ds = &self.bundle.datasets[ds_idx];
        let prior_scale = if req.prior_scale.is_finite() {
            req.prior_scale.clamp(0.1, 10.0)
        } else {
            1.0
        };
        let arm = match req.arm_idx {
            1 => PriorArm::Fixed,
            2 => PriorArm::Free,
            _ => PriorArm::Prior { scale: prior_scale },
        };
        let gain = if req.gain_idx == 1 {
            GainMode::Shared
        } else {
            GainMode::Separate
        };
        let meg_skull = if req.meg_skull_idx == 1 {
            MegSkullMode::Zeroed
        } else {
            MegSkullMode::Fem
        };
        let bug2 = if req.bug2_idx == 1 {
            Bug2Overlay::InjectUnpatchedBug2
        } else {
            Bug2Overlay::CleanPatched
        };
        let all_valid = ds.valid_ids();
        let stride = (all_valid.len() / 16).max(1);
        let sample: Vec<usize> = all_valid.iter().copied().step_by(stride).collect();
        let ord = greedy_order(ds, &sample, arm, gain, meg_skull, bug2);
        let curve = evaluate_order(ds, &all_valid, ord, arm, gain, meg_skull, bug2);
        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        GreedyResponse {
            order: ord.to_vec(),
            design_curve: map_curve(&curve),
            compute_ms,
        }
    }
}

fn sanitize_pos(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

fn decode_request(req: &EvalRequest, ds: &Dataset) -> (ScenarioConfig, MixedRankParams, [usize; N_OPM_SITES]) {
    let array = match req.array_idx {
        1 => MegArray::Radial,
        2 => MegArray::Tangential,
        3 => MegArray::Squid,
        _ => MegArray::Triaxial,
    };
    let prior_scale = sanitize_pos(req.prior_scale, 0.1, 10.0, 1.0);
    let arm = match req.arm_idx {
        1 => PriorArm::Fixed,
        2 => PriorArm::Free,
        _ => PriorArm::Prior { scale: prior_scale },
    };
    let gain = if req.gain_idx == 1 {
        GainMode::Shared
    } else {
        GainMode::Separate
    };
    let meg_skull = if req.meg_skull_idx == 1 {
        MegSkullMode::Zeroed
    } else {
        MegSkullMode::Fem
    };
    let bug2_overlay = if req.bug2_idx == 1 {
        Bug2Overlay::InjectUnpatchedBug2
    } else {
        Bug2Overlay::CleanPatched
    };
    let pool_k = match req.pool_k {
        2 => 2,
        4 => 4,
        8 => 8,
        _ => 1,
    };
    let cfg = ScenarioConfig {
        array,
        arm,
        gain,
        meg_skull,
        bug2_overlay,
        q_nam: sanitize_pos(req.q_nam, 0.5, 200.0, 20.5),
        eeg_uv: sanitize_pos(req.eeg_uv, 0.1, 50.0, 5.0),
        opm_ft: sanitize_pos(req.opm_ft, 1.0, 5000.0, 300.0),
        samples_per_epoch: sanitize_pos(req.samples_per_epoch, 1.0, 64.0, 2.0),
        rate_hz: sanitize_pos(req.rate_hz, 0.1, 20.0, 2.0),
        retention: sanitize_pos(req.retention, 0.1, 1.0, 1.0),
        brain_noise_fraction: sanitize_pos(req.brain_noise_fraction, 0.0, 0.90, 0.0),
        target_trials: sanitize_pos(req.target_trials, 1.0, 20_000.0, 1200.0),
        pool_k,
        opm_k: req.opm_k.clamp(1, N_OPM_SITES),
    };
    let mr = MixedRankParams {
        n_sensors: req.mr_m.clamp(6, 64),
        true_rank: req.mr_r0.clamp(1, 3),
        signal_power: sanitize_pos(req.mr_sig, 0.05, 50.0, 4.0),
        noise_scale: sanitize_pos(req.mr_rho, 0.05, 10.0, 1.0),
        whitening_mismatch: sanitize_pos(req.mr_alpha, 0.0, 1.0, 0.0),
    };
    let mut order = ds.greedy_order;
    if let Some(custom) = req.custom_order.as_ref()
        && custom.len() == N_OPM_SITES
    {
        let mut seen = [false; N_OPM_SITES];
        let mut ok = true;
        let mut parsed = [0_usize; N_OPM_SITES];
        for (slot, &idx) in parsed.iter_mut().zip(custom) {
            if idx >= N_OPM_SITES || seen[idx] {
                ok = false;
                break;
            }
            seen[idx] = true;
            *slot = idx;
        }
        if ok {
            order = parsed;
        }
    }
    (cfg, mr, order)
}

fn map_fisher(f: &bioem_cal::FisherResult) -> FisherDto {
    FisherDto {
        raw: finite(f.raw),
        efficient: finite(f.efficient),
        rank: f.rank,
        retained: finite(f.retained),
        angle_deg: finite(f.angle_to_nuisance_deg),
        singular_values: f.singular_values.clone(),
        prior_cost: finite(f.prior_cost),
        data_cost: finite(f.data_cost),
    }
}

fn map_region(r: &bioem_cal::RegionComparison) -> RegionDto {
    RegionDto {
        plugin_radii_mm: r.plugin.radii_mm,
        delta_radii_mm: r.delta.radii_mm,
        plugin_vol_mm3: r.plugin.volume_mm3,
        delta_vol_mm3: r.delta.volume_mm3,
        volume_inflation: r.volume_inflation,
        delta_major_mm: r.delta_major_mm,
    }
}

fn map_scenario(s: &ScenarioSummary) -> ScenarioDto {
    ScenarioDto {
        cal_source: s.cal_source,
        tgt_source: s.tgt_source,
        median_g: s.median_g,
        median_s: s.median_s,
        n_unlocking: s.n_unlocking,
        n_valid: s.n_valid,
        focus_eval: JointEvalDto {
            joint: map_fisher(&s.focus_eval.joint),
            eeg: map_fisher(&s.focus_eval.eeg),
            meg: map_fisher(&s.focus_eval.meg),
            gain_g: s.focus_eval.gain_g.and_then(finite),
            synergy_s: s.focus_eval.synergy_s.and_then(finite),
            superadditive_ok: s.focus_eval.superadditive_ok,
            rank_consistent: s.focus_eval.rank_consistent,
        },
        ceiling_eeg: s.ceiling_eeg.and_then(finite),
        ceiling_joint: s.ceiling_joint.and_then(finite),
        region_eeg_at_1200: s.region_eeg_at_1200.as_ref().map(map_region),
        region_joint_at_1200: s.region_joint_at_1200.as_ref().map(map_region),
        n10_eeg: s.n10_eeg.and_then(finite),
        n10_opm64: s.n10_opm64.and_then(finite),
        n10_prefix: s.n10_prefix.and_then(finite),
        minutes_eeg: s.minutes_eeg.and_then(finite),
        minutes_prefix: s.minutes_prefix.and_then(finite),
        time_saving: s.time_saving.and_then(finite),
        budget_curve: s
            .budget_curve
            .iter()
            .map(|pt| BudgetPointDto {
                n_cal: pt.n_cal,
                inflation_eeg: finite(pt.inflation_eeg),
                inflation_opm64: finite(pt.inflation_opm64),
                inflation_prefix: finite(pt.inflation_prefix),
            })
            .collect(),
        pooling: s
            .pooling
            .iter()
            .map(|pr| PooledRowDto {
                pool_k: pr.pool_k,
                n10_eeg: pr.n10_eeg.and_then(finite),
                n10_joint: pr.n10_joint.and_then(finite),
                minutes_eeg: pr.minutes_eeg.and_then(finite),
                minutes_joint: pr.minutes_joint.and_then(finite),
                saving: pr.saving.and_then(finite),
            })
            .collect(),
        sources: s
            .sources
            .iter()
            .map(|m| SourceRowDto {
                source: m.source,
                valid: m.valid,
                oct_valid: m.oct_valid,
                bug2_affected: m.bug2_affected,
                i_eeg: finite(m.eval.eeg.efficient),
                i_joint: finite(m.eval.joint.efficient),
                i_meg: finite(m.eval.meg.efficient),
                gain_g: m.eval.gain_g.and_then(finite),
                synergy_s: m.eval.synergy_s.and_then(finite),
                angle_joint_deg: finite(m.eval.joint.angle_to_nuisance_deg),
            })
            .collect(),
    }
}

fn map_field_lab(fl: &FieldLabEval) -> FieldLabDto {
    FieldLabDto {
        source: fl.source,
        is_squid: fl.is_squid,
        delta_ln_skull: fl.delta_ln_skull,
        skull_ratio: fl.skull_ratio,
        eeg_xy: fl.eeg_xy.to_vec(),
        opm_xy: fl.opm_xy.to_vec(),
        eeg_true_uv: fl.eeg_true_uv.to_vec(),
        eeg_fake_uv: fl.eeg_fake_uv.to_vec(),
        opm_true_ft: fl.opm_true_ft.to_vec(),
        opm_fake_ft: fl.opm_fake_ft.to_vec(),
        eeg_scale_uv: fl.eeg_scale_uv,
        opm_scale_ft: fl.opm_scale_ft,
        drift_mm: fl.drift_mm,
        drift_norm_mm: fl.drift_norm_mm,
        moment_change_pct: fl.moment_change_pct,
        eeg_confound_corr: fl.eeg_confound_corr,
        eeg_residual_pct: fl.eeg_residual_pct,
        opm_skull_shift_pct: fl.opm_skull_shift_pct,
        opm_dipole_shift_pct: fl.opm_dipole_shift_pct,
        crlb_pct_eeg: fl.crlb_pct_eeg.and_then(finite),
        crlb_pct_joint: fl.crlb_pct_joint.and_then(finite),
    }
}

fn map_curve(c: &DesignCurve) -> DesignCurveDto {
    DesignCurveDto {
        order: c.order.to_vec(),
        retained_median: c.retained_median.to_vec(),
        k90: c.k90,
        k95: c.k95,
    }
}

fn map_rank_row(r: bioem_cal::mixed_rank::RankRow) -> RankRowDto {
    RankRowDto {
        rank: r.rank,
        raw_rv: r.raw_rv,
        dof_rv: r.dof_rv,
        mallows_cp: r.mallows_cp,
        naive_score: r.naive_score,
        signal_term: r.signal_term,
        noise_term: r.noise_term,
    }
}

fn map_mixed_rank(ev: &MixedRankEval) -> MixedRankDto {
    MixedRankDto {
        true_row: map_rank_row(ev.true_row),
        competitors: ev.competitors.iter().copied().map(map_rank_row).collect(),
        dof_rv_unbiased: ev.dof_rv_unbiased,
        raw_rv_fooled: ev.raw_rv_fooled,
        naive_fooled: ev.naive_fooled,
    }
}
