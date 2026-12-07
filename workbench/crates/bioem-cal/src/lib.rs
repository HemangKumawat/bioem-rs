//! Pure-Rust EEG/OPM skull-calibration, sensor design, localization ellipsoid, and `MixedRank` engine.
//!
//! Operates directly on precomputed 320-channel × 64-source FEM derivative tensors (`WLT1` binary
//! format) exported from patched `DUNEuro`, reproducing Studies 1–5 (`joint_calibration`,
//! `opm_design`, `calibration_budget`, `calibration_minutes`, `pooled_calibration`) to `1e-10`
//! relative accuracy in sub-millisecond interactive time.

#![forbid(unsafe_code)]

pub mod design;
pub mod ellipsoid;
pub mod field_lab;
pub mod fisher;
pub mod mixed_rank;
pub mod model;
pub mod scenario;

pub use design::{
    ConvexDesignBound, DOptimalResult, DesignCurve, SourceBlocks, convex_box_upper_bound,
    evaluate_order, greedy_order, kiefer_wolfowitz_d_optimal, source_blocks_from_design,
};
pub use ellipsoid::{Ellipsoid, RegionComparison, TargetSensitivity, target_sensitivity};
pub use field_lab::{FieldLabEval, evaluate_field_lab};
pub use fisher::{Design, FisherResult, JointEval, ceiling, efficient, joint_eval, prepare, subset};
pub use mixed_rank::{MixedRankEval, MixedRankParams, evaluate_mixed_rank};
pub use model::{
    ARCHIVE_EEG_NOISE_V, ARCHIVE_OPM_NOISE_T, ARCHIVE_SQUID_NOISE_T, BundleError, Dataset,
    GainMode, HeadKind, MegArray, MegSkullMode, Modality, N_CHANNELS, N_SOURCES, PriorArm,
    ScenarioConfig, TensorBundle,
};
pub use scenario::{
    BudgetPoint, FleetSummary, PooledRow, ScenarioSummary, SourceMetric, brain_shapes,
    evaluate_fleet, evaluate_scenario, evaluate_scenario_with_fleet,
};
