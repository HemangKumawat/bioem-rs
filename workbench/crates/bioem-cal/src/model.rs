//! Domain types, physical constants, and compact `WLT1` FEM derivative bundle loader.

use std::fmt;
use std::fs;
use std::path::Path;

/// Total sensor channels in the registered layout (`0..192` OPM, `192..256` SQUID, `256..320` EEG).
pub const N_CHANNELS: usize = 320;
/// Number of cortical/spherical volume source locations.
pub const N_SOURCES: usize = 64;
/// Number of OPM sensor sites (triaxial -> 192 channels).
pub const N_OPM_SITES: usize = 64;
/// Number of EEG electrodes (average-referenced).
pub const N_EEG: usize = 64;
/// Number of MEG channels (`192` OPM + `64` SQUID).
pub const N_MEG: usize = 256;

/// Archived per-snapshot EEG RMS noise in Volts (`1 µV`).
pub const ARCHIVE_EEG_NOISE_V: f64 = 1e-6;
/// Archived per-snapshot OPM RMS noise in Tesla (`15 fT/sqrt(Hz) * sqrt(40 Hz)`).
pub const ARCHIVE_OPM_NOISE_T: f64 = 9.486_832_980_505_138e-14;
/// Archived per-snapshot SQUID RMS noise in Tesla (`3 fT/sqrt(Hz) * sqrt(40 Hz)`).
pub const ARCHIVE_SQUID_NOISE_T: f64 = 1.897_366_596_101_027_5e-14;

/// Relative singular-value rank cutoff matching `bioem.opm_skull_info.information.RANK_TOL`.
pub const RANK_TOL: f64 = 1e-10;
/// Relative identifiability cutoff matching `bioem.opm_skull_info.information.IDENT_TOL`.
pub const IDENT_TOL: f64 = 1e-10;

/// Tissue log-conductivity prior SDs from Vorwerk et al. 2026 Table 1 (`ln(hi/lo) / sqrt(12)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriorSds {
    /// Scalp range 280–870 mS/m.
    pub scalp: f64,
    /// CSF range 1769.6–1810.4 mS/m.
    pub csf: f64,
    /// Grey matter / brain range 220–670 mS/m.
    pub grey: f64,
    /// White matter range 90–290 mS/m.
    pub white: f64,
}

impl PriorSds {
    /// Nominal Vorwerk et al. (2026) Table 1 prior standard deviations.
    pub fn nominal() -> Self {
        let s = 12.0_f64.sqrt();
        Self {
            scalp: (870.0_f64 / 280.0_f64).ln() / s,
            csf: (1810.4_f64 / 1769.6_f64).ln() / s,
            grey: (670.0_f64 / 220.0_f64).ln() / s,
            white: (290.0_f64 / 90.0_f64).ln() / s,
        }
    }
}

/// Volume conductor geometry type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeadKind {
    /// 4-layer concentric sphere (11 derivative columns: CSF at col 8, scalp at col 9).
    Sphere4,
    /// 6-compartment realistic WWU head (13 columns: scalp 8, contrast 9, CSF 10, white 11).
    Wwu,
}

impl HeadKind {
    /// Number of derivative columns per source.
    pub const fn n_cols(self) -> usize {
        match self {
            Self::Sphere4 => 11,
            Self::Wwu => 13,
        }
    }

    /// Column indices and prior names for nuisance conductivities (excluding skull col 0 and grey).
    pub const fn tissue_cols(self) -> &'static [(&'static str, usize)] {
        match self {
            Self::Sphere4 => &[("csf", 8), ("scalp", 9)],
            Self::Wwu => &[("scalp", 8), ("contrast", 9), ("csf", 10), ("white", 11)],
        }
    }
}

/// Magnetic sensor array geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MegArray {
    /// 64 triaxial OPMs (192 channels).
    Triaxial,
    /// 64 radial OPM components (64 channels).
    Radial,
    /// 64 dual tangential OPM components (128 channels).
    Tangential,
    /// 64 radial cryogenic SQUID magnetometers (64 channels).
    Squid,
}

impl MegArray {
    /// Channels per spatial site.
    pub const fn width(self) -> usize {
        match self {
            Self::Triaxial => 3,
            Self::Tangential => 2,
            Self::Radial | Self::Squid => 1,
        }
    }

    /// Channel indices in `0..256` for a sorted slice of site IDs in `0..64`.
    pub fn channel_indices(self, sites: &[usize]) -> Vec<usize> {
        let mut out = Vec::with_capacity(sites.len() * self.width());
        for &s in sites {
            match self {
                Self::Triaxial => {
                    out.push(3 * s);
                    out.push(3 * s + 1);
                    out.push(3 * s + 2);
                }
                Self::Radial => out.push(3 * s),
                Self::Tangential => {
                    out.push(3 * s + 1);
                    out.push(3 * s + 2);
                }
                Self::Squid => out.push(192 + s),
            }
        }
        out
    }

    /// Archived per-snapshot RMS noise in Tesla.
    pub const fn archive_noise_t(self) -> f64 {
        match self {
            Self::Squid => ARCHIVE_SQUID_NOISE_T,
            Self::Triaxial | Self::Radial | Self::Tangential => ARCHIVE_OPM_NOISE_T,
        }
    }
}

/// Conductivity nuisance regularization arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PriorArm {
    /// Arm a: grey/brain fixed as reference conductivity (upper bound).
    Fixed,
    /// Arm b: grey/brain free with zero priors (identifiability null test under separate gains).
    Free,
    /// Arm c: grey/brain free with Gaussian log-conductivity priors scaled by `scale` (`1.0` = nominal).
    Prior {
        /// Multiplier on nominal Vorwerk 2026 prior SD (`0.5` = tighter, `2.0` = looser).
        scale: f64,
    },
}

/// EEG/MEG relative amplifier gain calibration model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GainMode {
    /// One shared baseline signal column across EEG+MEG (redundant with shared dipole moments).
    Shared,
    /// Separate EEG and MEG relative gain columns (realistic uncalibrated amplitude ratio).
    Separate,
}

/// Whether MEG direct skull sensitivity (`col 0` on channels `0..256`) is retained or zeroed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MegSkullMode {
    /// Full FEM skull derivative on MEG channels.
    Fem,
    /// Analytically zero MEG skull derivative (isolates pure source-constraint unlocking!).
    Zeroed,
}

/// Which sensor subset is evaluated in a Fisher projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Modality {
    /// Combined EEG + MEG with priors.
    Joint,
    /// EEG alone with priors.
    Eeg,
    /// MEG alone with priors.
    Meg,
    /// MEG alone without priors (for once-only prior superadditivity checks).
    MegNoPrior,
}

/// Whether `DUNEuro` Bug #2 error (measured via exact zero-TM delta) is injected for A/B inspection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bug2Overlay {
    /// Clean patched `DUNEuro` (`intorder_meg_patch=20`, zero Bug #2 contamination).
    CleanPatched,
    /// Inject exact Bug #2 unpatched `p0` error onto MEG `cols 4:7, 7, 10, 11`.
    InjectUnpatchedBug2,
}

/// Complete live user-editable configuration for interactive clinical & numerical exploration.
#[derive(Clone, Debug, PartialEq)]
pub struct ScenarioConfig {
    /// Magnetic sensor array type.
    pub array: MegArray,
    /// Tissue prior regularization arm.
    pub arm: PriorArm,
    /// Amplifier gain calibration mode.
    pub gain: GainMode,
    /// FEM vs zero-MEG-skull mechanism control.
    pub meg_skull: MegSkullMode,
    /// Toggle exact Bug #2 MEG quadrature corruption ON/OFF on clean tensors.
    pub bug2_overlay: Bug2Overlay,
    /// Evoked dipole moment strength in `nA·m` (baseline archive = `10.0`, central SEP = `20.5`).
    pub q_nam: f64,
    /// Per-epoch EEG RMS noise in `µV` (archive = `1.0`, central SEP = `5.0`).
    pub eeg_uv: f64,
    /// Per-epoch OPM/MEG RMS noise in `fT` (archive = `94.87`, central SEP = `300.0`).
    pub opm_ft: f64,
    /// Independent time samples averaged per evoked epoch.
    pub samples_per_epoch: f64,
    /// Stimulus repetition rate in Hz (for converting epochs to patient chair minutes).
    pub rate_hz: f64,
    /// Fraction of trials retained after artifact rejection in `(0, 1]`.
    pub retention: f64,
    /// Correlated background brain-noise variance fraction `beta` in `[0, 0.9)`.
    pub brain_noise_fraction: f64,
    /// Target evoked/IED trials whose 95% localization ellipsoid is evaluated.
    pub target_trials: f64,
    /// Number of pooled calibration sources (`K` in `1..=8`).
    pub pool_k: usize,
    /// Number of active OPM sites (`1..=64`) taken from the active site order.
    pub opm_k: usize,
}

impl Default for ScenarioConfig {
    fn default() -> Self {
        Self::central_sep()
    }
}

impl ScenarioConfig {
    /// Registered Study 4/5 physical central SEP scenario (`20.5 nA·m`, `5 µV`, `300 fT`, `2 Hz`).
    pub fn central_sep() -> Self {
        Self {
            array: MegArray::Triaxial,
            arm: PriorArm::Prior { scale: 1.0 },
            gain: GainMode::Separate,
            meg_skull: MegSkullMode::Fem,
            bug2_overlay: Bug2Overlay::CleanPatched,
            q_nam: 20.5,
            eeg_uv: 5.0,
            opm_ft: 300.0,
            samples_per_epoch: 2.0,
            rate_hz: 2.0,
            retention: 1.0,
            brain_noise_fraction: 0.0,
            target_trials: 1200.0,
            pool_k: 1,
            opm_k: 34,
        }
    }

    /// Archive-equivalent unit snapshot (`10 nA·m`, `1 µV`, `94.87 fT`, 1 sample).
    pub fn archive_unit() -> Self {
        Self {
            q_nam: 10.0,
            eeg_uv: 1.0,
            opm_ft: ARCHIVE_OPM_NOISE_T * 1e15,
            samples_per_epoch: 1.0,
            target_trials: 100.0,
            opm_k: 64,
            ..Self::central_sep()
        }
    }
}

/// Errors while reading or validating a `WLT1` tensor bundle.
#[derive(Debug)]
pub enum BundleError {
    /// Underlying filesystem error.
    Io(std::io::Error),
    /// Invalid file header, truncated payload, or non-finite value.
    Format(String),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "bundle i/o error: {err}"),
            Self::Format(msg) => write!(f, "invalid WLT1 bundle: {msg}"),
        }
    }
}

impl std::error::Error for BundleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Format(_) => None,
        }
    }
}

impl From<std::io::Error> for BundleError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// One precomputed FEM head-model derivative dataset (`320 × 64 × n_cols`).
#[derive(Clone, Debug)]
pub struct Dataset {
    /// Human-readable dataset label.
    pub name: String,
    /// Geometry kind (`Wwu` or `Sphere4`).
    pub head: HeadKind,
    /// Valid source flags (length 64).
    pub valid: [bool; N_SOURCES],
    /// Sources with `> 1%` Bug #2 error on unpatched MEG columns (length 64).
    pub bug2_affected: [bool; N_SOURCES],
    /// Sources valid under October's masked central-difference mask (length 64).
    pub oct_valid: [bool; N_SOURCES],
    /// Cortical source coordinates in meters.
    pub rr_m: [[f64; 3]; N_SOURCES],
    /// OPM sensor site coordinates in meters.
    pub opm_m: [[f64; 3]; N_OPM_SITES],
    /// EEG electrode coordinates in meters.
    pub eeg_m: [[f64; 3]; N_EEG],
    /// Precomputed greedy OPM site ordering (`0..64` permutation).
    pub greedy_order: [usize; N_OPM_SITES],
    /// Flat row-major `(channel, source, col)` tensor of length `320 * 64 * head.n_cols()`.
    pub tensor: Vec<f64>,
    /// Optional exact Bug #2 MEG error (`unpatched - patched`, shape `256 × 64 × 6`:
    /// `lead_x, lead_y, lead_z, signal, csf, white`) so users can toggle Bug #2 live.
    pub bug2_delta: Option<Vec<f64>>,
}

impl Dataset {
    /// Read derivative value at `(channel, source, col)`, applying optional Bug #2 overlay.
    #[inline]
    pub fn value(&self, ch: usize, source: usize, col: usize, overlay: Bug2Overlay) -> f64 {
        let ncols = self.head.n_cols();
        let base = self.tensor[(ch * N_SOURCES + source) * ncols + col];
        if overlay == Bug2Overlay::InjectUnpatchedBug2
            && ch < N_MEG
            && let Some(delta) = self.bug2_delta.as_deref()
        {
            let slot = match col {
                4 => Some(0),
                5 => Some(1),
                6 => Some(2),
                7 => Some(3),
                10 if self.head == HeadKind::Wwu => Some(4),
                11 if self.head == HeadKind::Wwu => Some(5),
                _ => None,
            };
            if let Some(dcol) = slot {
                return base + delta[(ch * N_SOURCES + source) * 6 + dcol];
            }
        }
        base
    }

    /// Number of valid sources in this dataset.
    pub fn valid_count(&self) -> usize {
        self.valid.iter().filter(|&&v| v).count()
    }

    /// List of valid source IDs.
    pub fn valid_ids(&self) -> Vec<usize> {
        self.valid
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect()
    }

    /// Deterministic synthetic 64-source dipole dataset for unit testing and fallback preview.
    #[expect(clippy::too_many_lines, reason = "self-contained synthetic EEG+OPM dipole surrogate")]
    pub fn synthetic(head: HeadKind) -> Self {
        let ncols = head.n_cols();
        let mut rr_m = [[0.0_f64; 3]; N_SOURCES];
        let mut opm_m = [[0.0_f64; 3]; N_OPM_SITES];
        let mut eeg_m = [[0.0_f64; 3]; N_EEG];
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        for i in 0..N_SOURCES {
            let fi = f64::from(u32::try_from(i).unwrap_or(0));
            let z = 1.0 - (fi + 0.5) / 64.0 * 1.4;
            let r_xy = (1.0 - z * z).max(0.0).sqrt();
            let th = golden * fi;
            let u = [r_xy * th.cos(), r_xy * th.sin(), z];
            rr_m[i] = [u[0] * 0.068, u[1] * 0.068, u[2] * 0.068];
            eeg_m[i] = [u[0] * 0.092, u[1] * 0.092, u[2] * 0.092];
            opm_m[i] = [u[0] * 0.102, u[1] * 0.102, u[2] * 0.102];
        }
        let mut tensor = vec![0.0_f64; N_CHANNELS * N_SOURCES * ncols];
        // Analytic dipole-like surrogate preserving exact physical scaling & MEG global-scale null
        for (s, &r0) in rr_m.iter().enumerate() {
            let norm_r = (r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]).sqrt();
            let rad = [r0[0] / norm_r, r0[1] / norm_r, r0[2] / norm_r];
            let tan_raw = [-rad[1], rad[0], 0.15];
            let tn = (tan_raw[0] * tan_raw[0] + tan_raw[1] * tan_raw[1] + tan_raw[2] * tan_raw[2]).sqrt();
            let nn = [
                (rad[0] + tan_raw[0] / tn) / std::f64::consts::SQRT_2,
                (rad[1] + tan_raw[1] / tn) / std::f64::consts::SQRT_2,
                (rad[2] + tan_raw[2] / tn) / std::f64::consts::SQRT_2,
            ];
            let q = [nn[0] * 1e-8, nn[1] * 1e-8, nn[2] * 1e-8];
            for ch in 0..N_CHANNELS {
                let (pos, is_eeg, axis) = if ch >= N_MEG {
                    (eeg_m[ch - N_MEG], true, [0.0; 3])
                } else if ch >= 192 {
                    let p = opm_m[ch - 192];
                    let pn = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                    (p, false, [p[0] / pn, p[1] / pn, p[2] / pn])
                } else {
                    let site = ch / 3;
                    let comp = ch % 3;
                    let p = opm_m[site];
                    let pn = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                    let er = [p[0] / pn, p[1] / pn, p[2] / pn];
                    let et1_raw = [-er[1], er[0], 1e-3];
                    let et1n = (et1_raw[0] * et1_raw[0] + et1_raw[1] * et1_raw[1] + et1_raw[2] * et1_raw[2]).sqrt();
                    let et1 = [et1_raw[0] / et1n, et1_raw[1] / et1n, et1_raw[2] / et1n];
                    let et2 = [
                        er[1] * et1[2] - er[2] * et1[1],
                        er[2] * et1[0] - er[0] * et1[2],
                        er[0] * et1[1] - er[1] * et1[0],
                    ];
                    let ax = match comp {
                        0 => er,
                        1 => et1,
                        _ => et2,
                    };
                    (p, false, ax)
                };
                let d = [pos[0] - r0[0], pos[1] - r0[1], pos[2] - r0[2]];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let r3 = r2 * r2.sqrt();
                let r5 = r3 * r2;
                let base_idx = (ch * N_SOURCES + s) * ncols;
                if is_eeg {
                    // Leadfield V / (A m)
                    let scale = 1.0 / (4.0 * std::f64::consts::PI * 0.3 * r3);
                    let lead = [d[0] * scale, d[1] * scale, d[2] * scale];
                    let sig = lead[0] * q[0] + lead[1] * q[1] + lead[2] * q[2];
                    let dq = d[0] * q[0] + d[1] * q[1] + d[2] * q[2];
                    for ax in 0..3 {
                        tensor[base_idx + 1 + ax] =
                            (-q[ax] / r3 + 3.0 * dq * d[ax] / r5) / (4.0 * std::f64::consts::PI * 0.3);
                        tensor[base_idx + 4 + ax] = lead[ax];
                    }
                    tensor[base_idx + 7] = sig;
                    // Distinct linearly independent spatial patterns for skull vs scalp/contrast/csf/white
                    let cos_ang = (d[0] * rad[0] + d[1] * rad[1] + d[2] * rad[2]) / r2.sqrt();
                    let az = d[1].atan2(d[0]);
                    tensor[base_idx] = sig * (0.32 + 0.24 * (2.5 * cos_ang).sin() + 0.14 * az.cos());
                    if head == HeadKind::Wwu {
                        tensor[base_idx + 8] = sig * (-0.35 + 0.12 * cos_ang * cos_ang);
                        tensor[base_idx + 9] = sig * (0.05 * cos_ang);
                        tensor[base_idx + 10] = sig * (-0.22 - 0.08 * (1.7 * cos_ang).cos());
                        tensor[base_idx + 11] = sig * (-0.10 + 0.06 * az.sin());
                        tensor[base_idx + 12] = -sig;
                    } else {
                        tensor[base_idx + 8] = sig * (-0.22 - 0.08 * (1.7 * cos_ang).cos());
                        tensor[base_idx + 9] = sig * (-0.35 + 0.12 * cos_ang * cos_ang);
                        tensor[base_idx + 10] = -sig;
                    }
                } else {
                    // Biot-Savart primary field in T: (mu0/4pi) * (q x d) / r^3
                    let c = 1e-7 / r3;
                    let lx = c * (0.0 * axis[0] + d[2] * axis[1] - d[1] * axis[2]);
                    let ly = c * (-d[2] * axis[0] + 0.0 * axis[1] + d[0] * axis[2]);
                    let lz = c * (d[1] * axis[0] - d[0] * axis[1] + 0.0 * axis[2]);
                    let lead = [lx, ly, lz];
                    let sig = lead[0] * q[0] + lead[1] * q[1] + lead[2] * q[2];
                    let qxd = [
                        q[1] * d[2] - q[2] * d[1],
                        q[2] * d[0] - q[0] * d[2],
                        q[0] * d[1] - q[1] * d[0],
                    ];
                    let qxd_dot_a = qxd[0] * axis[0] + qxd[1] * axis[1] + qxd[2] * axis[2];
                    for ax in 0..3 {
                        // d/dr0_ax [(q x (p - r0)) . a / r^3]
                        let mut e = [0.0; 3];
                        e[ax] = -1.0;
                        let qxe = [
                            q[1] * e[2] - q[2] * e[1],
                            q[2] * e[0] - q[0] * e[2],
                            q[0] * e[1] - q[1] * e[0],
                        ];
                        let t1 = (qxe[0] * axis[0] + qxe[1] * axis[1] + qxe[2] * axis[2]) / r3;
                        let t2 = 3.0 * qxd_dot_a * d[ax] / r5;
                        tensor[base_idx + 1 + ax] = 1e-7 * (t1 + t2);
                        tensor[base_idx + 4 + ax] = lead[ax];
                    }
                    tensor[base_idx + 7] = sig;
                    let cos_ang = (d[0] * rad[0] + d[1] * rad[1] + d[2] * rad[2]) / r2.sqrt();
                    // Tiny realistic MEG skull sensitivity (0 for sphere, ~2% for WWU)
                    tensor[base_idx] = if head == HeadKind::Wwu {
                        sig * 0.015 * cos_ang
                    } else {
                        0.0
                    };
                    if head == HeadKind::Wwu {
                        tensor[base_idx + 8] = sig * 0.01 * cos_ang;
                        tensor[base_idx + 9] = sig * 0.005 * cos_ang;
                        tensor[base_idx + 10] = sig * (-0.04 * cos_ang);
                        tensor[base_idx + 11] = sig * 0.02 * cos_ang;
                        tensor[base_idx + 12] = 0.0;
                    } else {
                        tensor[base_idx + 8] = 0.0;
                        tensor[base_idx + 9] = 0.0;
                        tensor[base_idx + 10] = 0.0;
                    }
                }
            }
        }
        let mut greedy_order = [0_usize; N_OPM_SITES];
        for (i, slot) in greedy_order.iter_mut().enumerate() {
            *slot = i;
        }
        Self {
            name: match head {
                HeadKind::Wwu => "Synthetic WWU Surrogate".to_owned(),
                HeadKind::Sphere4 => "Synthetic Sphere4 Surrogate".to_owned(),
            },
            head,
            valid: [true; N_SOURCES],
            bug2_affected: [false; N_SOURCES],
            oct_valid: [true; N_SOURCES],
            rr_m,
            opm_m,
            eeg_m,
            greedy_order,
            tensor,
            bug2_delta: None,
        }
    }
}

/// Collection of precomputed FEM datasets loaded from a single `WLT1` file.
#[derive(Clone, Debug)]
pub struct TensorBundle {
    /// Available datasets in display order.
    pub datasets: Vec<Dataset>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], BundleError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| BundleError::Format("integer overflow reading bundle".to_owned()))?;
        if end > self.bytes.len() {
            return Err(BundleError::Format(format!(
                "truncated WLT1 bundle at byte {} (needed {n}, len {})",
                self.pos,
                self.bytes.len()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, BundleError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, BundleError> {
        let b: [u8; 4] = self
            .take(4)?
            .try_into()
            .expect("take(4) returns 4 bytes");
        Ok(u32::from_le_bytes(b))
    }

    fn f64(&mut self) -> Result<f64, BundleError> {
        let b: [u8; 8] = self
            .take(8)?
            .try_into()
            .expect("take(8) returns 8 bytes");
        let v = f64::from_le_bytes(b);
        if !v.is_finite() {
            return Err(BundleError::Format("non-finite f64 in WLT1 bundle".to_owned()));
        }
        Ok(v)
    }

    fn bool_mask(&mut self) -> Result<[bool; N_SOURCES], BundleError> {
        let raw = self.take(N_SOURCES)?;
        let mut out = [false; N_SOURCES];
        for (dst, &b) in out.iter_mut().zip(raw) {
            *dst = b != 0;
        }
        Ok(out)
    }

    fn coords(&mut self) -> Result<[[f64; 3]; N_SOURCES], BundleError> {
        let mut out = [[0.0; 3]; N_SOURCES];
        for pt in &mut out {
            pt[0] = self.f64()?;
            pt[1] = self.f64()?;
            pt[2] = self.f64()?;
        }
        Ok(out)
    }
}

impl TensorBundle {
    /// Load a `WLT1` binary bundle from disk.
    ///
    /// # Errors
    /// Returns [`BundleError`] if the file cannot be read or fails structural/finiteness validation.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, BundleError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Decode a `WLT1` binary bundle from an in-memory byte slice.
    ///
    /// # Errors
    /// Returns [`BundleError`] if the header magic, dimensions, or float finiteness fail validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        let mut cur = Cursor { bytes, pos: 0 };
        if cur.take(4)? != b"WLT1" {
            return Err(BundleError::Format("bad magic (expected WLT1)".to_owned()));
        }
        let count = usize::try_from(cur.u32()?)
            .map_err(|_| BundleError::Format("dataset count exceeds usize".to_owned()))?;
        if count == 0 || count > 16 {
            return Err(BundleError::Format(format!("unexpected dataset count {count}")));
        }
        let mut datasets = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = usize::try_from(cur.u32()?)
                .map_err(|_| BundleError::Format("name length exceeds usize".to_owned()))?;
            let name = String::from_utf8(cur.take(name_len)?.to_vec())
                .map_err(|e| BundleError::Format(format!("invalid UTF-8 dataset name: {e}")))?;
            let head = match cur.u8()? {
                0 => HeadKind::Sphere4,
                1 => HeadKind::Wwu,
                other => {
                    return Err(BundleError::Format(format!("unknown head kind {other}")));
                }
            };
            let n_cols = usize::try_from(cur.u32()?)
                .map_err(|_| BundleError::Format("n_cols exceeds usize".to_owned()))?;
            let n_sources = usize::try_from(cur.u32()?)
                .map_err(|_| BundleError::Format("n_sources exceeds usize".to_owned()))?;
            let n_channels = usize::try_from(cur.u32()?)
                .map_err(|_| BundleError::Format("n_channels exceeds usize".to_owned()))?;
            if n_cols != head.n_cols() || n_sources != N_SOURCES || n_channels != N_CHANNELS {
                return Err(BundleError::Format(format!(
                    "dimension mismatch for {name}: ({n_channels}, {n_sources}, {n_cols})"
                )));
            }
            let valid = cur.bool_mask()?;
            let bug2_affected = cur.bool_mask()?;
            let oct_valid = cur.bool_mask()?;
            let rr_m = cur.coords()?;
            let opm_m = cur.coords()?;
            let eeg_m = cur.coords()?;
            let raw_order = cur.take(N_OPM_SITES)?;
            let mut greedy_order = [0_usize; N_OPM_SITES];
            let mut seen = [false; N_OPM_SITES];
            for (dst, &b) in greedy_order.iter_mut().zip(raw_order) {
                let idx = usize::from(b);
                if idx >= N_OPM_SITES || seen[idx] {
                    return Err(BundleError::Format(format!(
                        "invalid greedy_order permutation in {name}"
                    )));
                }
                seen[idx] = true;
                *dst = idx;
            }
            let total = N_CHANNELS * N_SOURCES * n_cols;
            let mut tensor = Vec::with_capacity(total);
            for _ in 0..total {
                tensor.push(cur.f64()?);
            }
            let has_bug2 = cur.u8()? != 0;
            let bug2_delta = if has_bug2 {
                let len = N_MEG * N_SOURCES * 6;
                let mut buf = Vec::with_capacity(len);
                for _ in 0..len {
                    buf.push(cur.f64()?);
                }
                Some(buf)
            } else {
                None
            };
            datasets.push(Dataset {
                name,
                head,
                valid,
                bug2_affected,
                oct_valid,
                rr_m,
                opm_m,
                eeg_m,
                greedy_order,
                tensor,
                bug2_delta,
            });
        }
        if cur.pos != bytes.len() {
            return Err(BundleError::Format(format!(
                "trailing bytes in WLT1 bundle: parsed {} of {} bytes",
                cur.pos,
                bytes.len()
            )));
        }
        Ok(Self { datasets })
    }
}
