//! Safe zero-dependency FFI wrapper around NVIDIA AMGX (`libamgxsh.so`, BSD-3).
//!
//! Uses `dlopen`/`dlsym` so the crate compiles cleanly on CPU-only hosts (e.g. `TheBigDeck`)
//! and binds natively to `libamgxsh.so` on GPU hosts (e.g. `ROG_Beast` RTX 5070 Ti).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::sync::{OnceLock, RwLock};
use std::time::Instant;

use crate::csr::{CsrError, residual_csr_parallel, true_relative_residual_parallel, validate_csr};
use crate::resourced::ResourcedContext;

/// Default portable AMGX shared library soname (resolved via `AMGX_LIB_PATH` or `LD_LIBRARY_PATH`).
pub const DEFAULT_AMGX_LIB: &str = "libamgxsh.so";

/// `AMGX_mode_dDDI` (device FP64 matrix, FP64 vectors, int32 indices; `amgx_config.h:109`).
const AMGX_MODE_DDDI: c_int = 8193;
/// `AMGX_mode_dFFI` (device FP32 matrix, FP32 vectors, int32 indices; `amgx_config.h:111`).
const AMGX_MODE_DFFI: c_int = 8465;
const AMGX_RC_OK: c_int = 0;
const AMGX_SOLVE_SUCCESS: c_int = 0;
const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

/// Solver preconditioner preset for SPD bioelectromagnetic FEM stiffness matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmgxPreset {
    /// PCG + Classical PMIS D2 AMG with L1 Jacobi smoother (best observed on 5.3M-tet WWU 6c).
    PcgClassical,
    /// PCG + Classical PMIS D2 AMG with order-2 Chebyshev smoother.
    PcgClassicalCheb,
    /// PCG + Aggregation `SIZE_4` AMG with L1 Jacobi smoother.
    PcgAggregation,
    /// External declarative JSON configuration loaded dynamically from `registry/solvers/*.json`.
    ExternalJson,
}

impl AmgxPreset {
    /// Parse preset from CLI / FFI string.
    ///
    /// # Errors
    /// Returns [`AmgxError::InvalidConfig`] on unknown preset names.
    pub fn parse(name: &str) -> Result<Self, AmgxError> {
        match name {
            "pcg_classical" => Ok(Self::PcgClassical),
            "pcg_classical_cheb" => Ok(Self::PcgClassicalCheb),
            "pcg_aggregation" => Ok(Self::PcgAggregation),
            other => Err(AmgxError::InvalidConfig(format!(
                "unknown AMGX preset '{other}' (expected pcg_classical|pcg_classical_cheb|pcg_aggregation)"
            ))),
        }
    }

    /// Canonical name for reporting.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PcgClassical => "pcg_classical",
            Self::PcgClassicalCheb => "pcg_classical_cheb",
            Self::PcgAggregation => "pcg_aggregation",
            Self::ExternalJson => "external_json",
        }
    }

    fn config_json(self, tol: f64, max_iters: i32) -> String {
        let (outer, precond) = match self {
            Self::PcgClassical => (
                "PCG",
                r#"{"scope":"amg","solver":"AMG","algorithm":"CLASSICAL","selector":"PMIS","interpolator":"D2","strength_threshold":0.25,"aggressive_levels":1,"interp_max_elements":4,"cycle":"V","max_levels":50,"max_iters":1,"presweeps":1,"postsweeps":1,"coarse_solver":"NOSOLVER","smoother":{"scope":"jacobi","solver":"JACOBI_L1","monitor_residual":0,"print_solve_stats":0},"monitor_residual":0,"print_solve_stats":0,"print_grid_stats":0}"#,
            ),
            Self::PcgClassicalCheb => (
                // AMGX Chebyshev smoother requires presweeps=0, postsweeps=3 (see official
                // NVIDIA AMG_CLASSICAL_AGGRESSIVE_CHEB_L1_TRUNC.json) + Flexible PCG (PCGF)
                // with Gershgorin-safe L1-Jacobi bounds [0.13, 1.05].
                "PCGF",
                r#"{"scope":"amg","solver":"AMG","algorithm":"CLASSICAL","selector":"PMIS","interpolator":"D2","strength_threshold":0.25,"aggressive_levels":1,"interp_max_elements":4,"max_row_sum":0.9,"cycle":"V","max_levels":50,"max_iters":1,"presweeps":0,"postsweeps":3,"coarse_solver":"NOSOLVER","smoother":{"scope":"cheb","solver":"CHEBYSHEV","chebyshev_polynomial_order":2,"chebyshev_lambda_estimate_mode":3,"cheby_max_lambda":1.05,"cheby_min_lambda":0.13,"preconditioner":{"solver":"JACOBI_L1","max_iters":1},"monitor_residual":0,"print_solve_stats":0},"monitor_residual":0,"print_solve_stats":0,"print_grid_stats":0}"#,
            ),
            Self::PcgAggregation | Self::ExternalJson => (
                // Strictly symmetric presweeps == postsweeps == 1 preserves SPD preconditioner for PCG.
                "PCG",
                r#"{"scope":"amg","solver":"AMG","algorithm":"AGGREGATION","selector":"SIZE_4","cycle":"V","max_levels":50,"max_iters":1,"presweeps":1,"postsweeps":1,"coarse_solver":"NOSOLVER","smoother":{"scope":"jacobi","solver":"JACOBI_L1","relaxation_factor":0.85,"monitor_residual":0,"print_solve_stats":0},"monitor_residual":0,"print_solve_stats":0,"print_grid_stats":0}"#,
            ),
        };
        format!(
            r#"{{"config_version":2,"determinism_flag":1,"solver":{{"scope":"main","solver":"{outer}","preconditioner":{precond},"convergence":"RELATIVE_INI","tolerance":{tol:e},"max_iters":{max_iters},"norm":"L2","monitor_residual":1,"print_solve_stats":0,"obtain_timings":0}}}}"#
        )
    }
}

/// Errors produced by AMGX loading, solving, residual verification, or cooperative yield.
#[derive(Debug)]
pub enum AmgxError {
    /// Failed to `dlopen` `libamgxsh.so` or resolve a symbol.
    Load(String),
    /// Invalid preset or argument.
    InvalidConfig(String),
    /// CSR structural validation error.
    Csr(CsrError),
    /// Non-zero `AMGX_RC` return code.
    Api {
        /// API call name.
        call: &'static str,
        /// Return code from AMGX.
        rc: i32,
    },
    /// AMGX solve reported non-convergence or divergence on RHS `rhs_index`.
    SolveFailed {
        /// Zero-based RHS index.
        rhs_index: usize,
        /// `AMGX_SOLVE_STATUS` value.
        status: i32,
        /// Iterations executed before failure.
        iters: i32,
    },
    /// Independent FP64 CPU CSR residual check exceeded `max_true_rel`.
    ResidualGateFailed {
        /// Zero-based RHS index.
        rhs_index: usize,
        /// Measured `||K x - b||_2 / ||b||_2`.
        residual: f64,
        /// Allowed ceiling.
        limit: f64,
    },
    /// `resourced` requested cooperative yield after completing `completed_rhs` RHS vectors.
    Yielded {
        /// Number of RHS vectors already solved before yielding.
        completed_rhs: usize,
    },
}

impl From<CsrError> for AmgxError {
    fn from(value: CsrError) -> Self {
        Self::Csr(value)
    }
}

impl fmt::Display for AmgxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load(msg) => write!(f, "AMGX load error: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "AMGX config error: {msg}"),
            Self::Csr(err) => write!(f, "{err}"),
            Self::Api { call, rc } => write!(f, "{call} failed with AMGX_RC={rc}"),
            Self::SolveFailed {
                rhs_index,
                status,
                iters,
            } => write!(
                f,
                "AMGX solve failed on RHS {rhs_index}: status={status} after {iters} iters"
            ),
            Self::ResidualGateFailed {
                rhs_index,
                residual,
                limit,
            } => write!(
                f,
                "true FP64 residual gate failed on RHS {rhs_index}: {residual:.3e} > {limit:.3e}"
            ),
            Self::Yielded { completed_rhs } => {
                write!(f, "resourced cooperative yield after {completed_rhs} RHS")
            }
        }
    }
}

impl std::error::Error for AmgxError {}

/// Summary metrics for a batch of GPU AMGX solves.
#[derive(Debug, Clone)]
pub struct SolveReport {
    /// Number of right-hand sides solved.
    pub n_rhs: usize,
    /// AMG hierarchy setup time in seconds.
    pub setup_seconds: f64,
    /// Pure GPU upload + solve + download time in seconds.
    pub pure_gpu_seconds: f64,
    /// Independent parallel CPU true-residual verification time in seconds.
    pub verify_seconds: f64,
    /// Sum of PCG iterations across all RHS.
    pub total_iterations: usize,
    /// Maximum PCG iteration count on any single RHS.
    pub max_iterations: usize,
    /// Maximum true FP64 relative residual `||K x - b||_2 / ||b||_2` across all RHS.
    pub max_true_rel_residual: f64,
    /// Preset name used.
    pub preset: AmgxPreset,
}

type FnInit = unsafe extern "C" fn() -> c_int;
type FnConfigCreate = unsafe extern "C" fn(*mut *mut c_void, *const c_char) -> c_int;
type FnDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnResourcesCreateSimple = unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> c_int;
type FnCreateMode = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_int) -> c_int;
type FnSolverCreate =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_int, *mut c_void) -> c_int;
type FnMatrixUpload = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_int,
    *const c_int,
    *const c_void,
    *const c_void,
) -> c_int;
type FnMatrixReplace =
    unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_void, *const c_void) -> c_int;
type FnVectorUpload = unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_void) -> c_int;
type FnVectorSetZero = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
type FnVectorDownload = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnSolverSetup = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnSolverSolve = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> c_int;
type FnSolverGetInt = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;

struct AmgxApi {
    config_create: FnConfigCreate,
    config_destroy: FnDestroy,
    resources_create_simple: FnResourcesCreateSimple,
    resources_destroy: FnDestroy,
    matrix_create: FnCreateMode,
    matrix_destroy: FnDestroy,
    matrix_upload_all: FnMatrixUpload,
    matrix_replace_coefficients: FnMatrixReplace,
    vector_create: FnCreateMode,
    vector_destroy: FnDestroy,
    vector_upload: FnVectorUpload,
    vector_set_zero: FnVectorSetZero,
    vector_download: FnVectorDownload,
    solver_create: FnSolverCreate,
    solver_destroy: FnDestroy,
    solver_setup: FnSolverSetup,
    solver_solve: FnSolverSolve,
    solver_solve_zero: FnSolverSolve,
    solver_get_iters: FnSolverGetInt,
    solver_get_status: FnSolverGetInt,
}

// SAFETY: AMGX function pointers are process-global immutable code addresses loaded once via dlopen.
unsafe impl Send for AmgxApi {}
// SAFETY: Same as above.
unsafe impl Sync for AmgxApi {}

static GLOBAL_API: OnceLock<RwLock<Option<&'static AmgxApi>>> = OnceLock::new();

fn last_dlerror() -> String {
    // SAFETY: `dlerror` returns either NULL or a valid C string owned by libdl.
    let ptr = unsafe { dlerror() };
    if ptr.is_null() {
        return "unknown dlerror".to_owned();
    }
    // SAFETY: Non-null pointer returned by `dlerror` is NUL-terminated.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, AmgxError> {
    let cname = CString::new(name)
        .map_err(|_| AmgxError::Load(format!("symbol contains NUL byte: {name}")))?;
    // SAFETY: `handle` is a live `dlopen` handle and `cname` is a valid C string.
    let sym = unsafe { dlsym(handle, cname.as_ptr()) };
    if sym.is_null() {
        return Err(AmgxError::Load(format!(
            "missing symbol {name}: {}",
            last_dlerror()
        )));
    }
    // SAFETY: Caller guarantees `T` matches the exact C ABI function pointer signature in `amgx_c.h`.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
}

fn load_amgx(lib_path: &str) -> Result<&'static AmgxApi, AmgxError> {
    let lock = GLOBAL_API.get_or_init(|| RwLock::new(None));
    if let Ok(guard) = lock.read()
        && let Some(api) = *guard
    {
        return Ok(api);
    }
    let mut guard = lock
        .write()
        .map_err(|_| AmgxError::Load("poisoned AMGX init lock".to_owned()))?;
    if let Some(api) = *guard {
        return Ok(api);
    }

    let cpath = CString::new(lib_path)
        .map_err(|_| AmgxError::Load("library path contains NUL byte".to_owned()))?;
    // SAFETY: `cpath` is NUL-terminated; `RTLD_NOW | RTLD_GLOBAL` loads `libamgxsh.so` and CUDA deps.
    let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
    if handle.is_null() {
        return Err(AmgxError::Load(format!(
            "dlopen({lib_path}) failed: {}",
            last_dlerror()
        )));
    }

    // SAFETY: `AMGX_initialize` matches `amgx_c.h`.
    let initialize: FnInit = unsafe { load_sym(handle, "AMGX_initialize") }?;
    // SAFETY: Initializes process-global AMGX runtime once while holding the write lock.
    let rc = unsafe { initialize() };
    check_rc(rc, "AMGX_initialize")?;

    let api = AmgxApi {
        // SAFETY: Each symbol signature matches `amgx_c.h`.
        config_create: unsafe { load_sym(handle, "AMGX_config_create") }?,
        // SAFETY: Matches `amgx_c.h`.
        config_destroy: unsafe { load_sym(handle, "AMGX_config_destroy") }?,
        // SAFETY: Matches `amgx_c.h`.
        resources_create_simple: unsafe { load_sym(handle, "AMGX_resources_create_simple") }?,
        // SAFETY: Matches `amgx_c.h`.
        resources_destroy: unsafe { load_sym(handle, "AMGX_resources_destroy") }?,
        // SAFETY: Matches `amgx_c.h`.
        matrix_create: unsafe { load_sym(handle, "AMGX_matrix_create") }?,
        // SAFETY: Matches `amgx_c.h`.
        matrix_destroy: unsafe { load_sym(handle, "AMGX_matrix_destroy") }?,
        // SAFETY: Matches `amgx_c.h`.
        matrix_upload_all: unsafe { load_sym(handle, "AMGX_matrix_upload_all") }?,
        // SAFETY: Matches `amgx_c.h`.
        matrix_replace_coefficients: unsafe {
            load_sym(handle, "AMGX_matrix_replace_coefficients")
        }?,
        // SAFETY: Matches `amgx_c.h`.
        vector_create: unsafe { load_sym(handle, "AMGX_vector_create") }?,
        // SAFETY: Matches `amgx_c.h`.
        vector_destroy: unsafe { load_sym(handle, "AMGX_vector_destroy") }?,
        // SAFETY: Matches `amgx_c.h`.
        vector_upload: unsafe { load_sym(handle, "AMGX_vector_upload") }?,
        // SAFETY: Matches `amgx_c.h`.
        vector_set_zero: unsafe { load_sym(handle, "AMGX_vector_set_zero") }?,
        // SAFETY: Matches `amgx_c.h`.
        vector_download: unsafe { load_sym(handle, "AMGX_vector_download") }?,
        // SAFETY: Matches `amgx_c.h`.
        solver_create: unsafe { load_sym(handle, "AMGX_solver_create") }?,
        // SAFETY: Matches `amgx_c.h`.
        solver_destroy: unsafe { load_sym(handle, "AMGX_solver_destroy") }?,
        // SAFETY: Matches `amgx_c.h`.
        solver_setup: unsafe { load_sym(handle, "AMGX_solver_setup") }?,
        // SAFETY: Matches `amgx_c.h`.
        solver_solve: unsafe { load_sym(handle, "AMGX_solver_solve") }?,
        // SAFETY: Matches `amgx_c.h`.
        solver_solve_zero: unsafe { load_sym(handle, "AMGX_solver_solve_with_0_initial_guess") }?,
        // SAFETY: Matches `amgx_c.h`.
        solver_get_iters: unsafe { load_sym(handle, "AMGX_solver_get_iterations_number") }?,
        // SAFETY: Matches `amgx_c.h`.
        solver_get_status: unsafe { load_sym(handle, "AMGX_solver_get_status") }?,
    };
    let leaked: &'static AmgxApi = Box::leak(Box::new(api));
    *guard = Some(leaked);
    Ok(leaked)
}

const fn check_rc(rc: c_int, call: &'static str) -> Result<(), AmgxError> {
    if rc == AMGX_RC_OK {
        Ok(())
    } else {
        Err(AmgxError::Api { call, rc })
    }
}

/// Reusable RAII handle to an FP64 NVIDIA AMGX solver on a fixed CSR sparsity graph.
pub struct AmgxSolver {
    api: &'static AmgxApi,
    preset: AmgxPreset,
    n: usize,
    nnz: usize,
    row_ptr: Vec<i32>,
    col_idx: Vec<i32>,
    values: Vec<f64>,
    last_setup_seconds: f64,
    cfg: *mut c_void,
    rsc: *mut c_void,
    mtx: *mut c_void,
    rhs: *mut c_void,
    sol: *mut c_void,
    slv: *mut c_void,
}

impl fmt::Debug for AmgxSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AmgxSolver")
            .field("preset", &self.preset)
            .field("n", &self.n)
            .field("nnz", &self.nnz)
            .field("last_setup_seconds", &self.last_setup_seconds)
            .finish_non_exhaustive()
    }
}

impl AmgxSolver {
    /// Upload CSR matrix `K` to GPU and run AMGX AMG hierarchy setup using a named built-in preset.
    ///
    /// # Errors
    /// Returns [`AmgxError`] on CSR validation error, library load failure, or CUDA/AMGX error.
    pub fn new(
        row_ptr: Vec<i32>,
        col_idx: Vec<i32>,
        values: Vec<f64>,
        preset: AmgxPreset,
        tol: f64,
        max_iters: i32,
        lib_path: &str,
    ) -> Result<Self, AmgxError> {
        let cfg_json = preset.config_json(tol, max_iters);
        Self::create_with_json(row_ptr, col_idx, values, preset, &cfg_json, lib_path)
    }

    /// Upload CSR matrix `K` to GPU using an external AMGX JSON configuration string (zero recompile).
    ///
    /// # Errors
    /// Returns [`AmgxError`] on CSR validation error, invalid JSON/NUL, library load failure, or CUDA/AMGX error.
    pub fn from_config_json(
        row_ptr: Vec<i32>,
        col_idx: Vec<i32>,
        values: Vec<f64>,
        config_json: &str,
        lib_path: &str,
    ) -> Result<Self, AmgxError> {
        if config_json.trim().is_empty() {
            return Err(AmgxError::InvalidConfig(
                "external AMGX config JSON is empty".to_owned(),
            ));
        }
        Self::create_with_json(
            row_ptr,
            col_idx,
            values,
            AmgxPreset::ExternalJson,
            config_json,
            lib_path,
        )
    }

    fn create_with_json(
        row_ptr: Vec<i32>,
        col_idx: Vec<i32>,
        values: Vec<f64>,
        preset: AmgxPreset,
        config_json: &str,
        lib_path: &str,
    ) -> Result<Self, AmgxError> {
        let (n, nnz) = validate_csr(&row_ptr, &col_idx, &values)?;
        let n_i32 = i32::try_from(n)
            .map_err(|_| AmgxError::InvalidConfig(format!("n={n} exceeds i32::MAX")))?;
        let nnz_i32 = i32::try_from(nnz)
            .map_err(|_| AmgxError::InvalidConfig(format!("nnz={nnz} exceeds i32::MAX")))?;

        let api = load_amgx(lib_path)?;
        let cfg_str = CString::new(config_json)
            .map_err(|_| AmgxError::InvalidConfig("config JSON contains NUL".to_owned()))?;

        let mut solver = Self {
            api,
            preset,
            n,
            nnz,
            row_ptr,
            col_idx,
            values,
            last_setup_seconds: 0.0,
            cfg: std::ptr::null_mut(),
            rsc: std::ptr::null_mut(),
            mtx: std::ptr::null_mut(),
            rhs: std::ptr::null_mut(),
            sol: std::ptr::null_mut(),
            slv: std::ptr::null_mut(),
        };

        solver.init_handles(&cfg_str)?;
        solver.upload_and_setup(n_i32, nnz_i32)?;
        Ok(solver)
    }

    fn init_handles(&mut self, cfg_str: &CString) -> Result<(), AmgxError> {
        // SAFETY: `&raw mut self.cfg` is valid writable storage; `cfg_str` is NUL-terminated.
        let rc = unsafe { (self.api.config_create)(&raw mut self.cfg, cfg_str.as_ptr()) };
        check_rc(rc, "AMGX_config_create")?;

        // SAFETY: `self.cfg` was just created; `&raw mut self.rsc` is writable.
        let rc = unsafe { (self.api.resources_create_simple)(&raw mut self.rsc, self.cfg) };
        check_rc(rc, "AMGX_resources_create_simple")?;

        // SAFETY: `self.rsc` is live; mode is `AMGX_MODE_DDDI`.
        let rc = unsafe { (self.api.matrix_create)(&raw mut self.mtx, self.rsc, AMGX_MODE_DDDI) };
        check_rc(rc, "AMGX_matrix_create")?;

        // SAFETY: `self.rsc` is live; mode is `AMGX_MODE_DDDI`.
        let rc = unsafe { (self.api.vector_create)(&raw mut self.rhs, self.rsc, AMGX_MODE_DDDI) };
        check_rc(rc, "AMGX_vector_create(rhs)")?;

        // SAFETY: `self.rsc` is live; mode is `AMGX_MODE_DDDI`.
        let rc = unsafe { (self.api.vector_create)(&raw mut self.sol, self.rsc, AMGX_MODE_DDDI) };
        check_rc(rc, "AMGX_vector_create(sol)")?;

        // SAFETY: `self.rsc` and `self.cfg` are live handles.
        let rc = unsafe {
            (self.api.solver_create)(&raw mut self.slv, self.rsc, AMGX_MODE_DDDI, self.cfg)
        };
        check_rc(rc, "AMGX_solver_create")?;
        Ok(())
    }

    fn upload_and_setup(&mut self, n_i32: c_int, nnz_i32: c_int) -> Result<(), AmgxError> {
        let t0 = Instant::now();
        // SAFETY: CSR arrays were validated to match `n_i32` and `nnz_i32`; `self.mtx` is live.
        let rc = unsafe {
            (self.api.matrix_upload_all)(
                self.mtx,
                n_i32,
                nnz_i32,
                1,
                1,
                self.row_ptr.as_ptr(),
                self.col_idx.as_ptr(),
                self.values.as_ptr().cast::<c_void>(),
                std::ptr::null(),
            )
        };
        check_rc(rc, "AMGX_matrix_upload_all")?;

        // SAFETY: `self.slv` and uploaded `self.mtx` are live.
        let rc = unsafe { (self.api.solver_setup)(self.slv, self.mtx) };
        check_rc(rc, "AMGX_solver_setup")?;
        self.last_setup_seconds = t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// Matrix dimension `N`.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Matrix CSR nonzeros `nnz`.
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.nnz
    }

    /// Cached CSR row pointers (length `N + 1`).
    #[must_use]
    pub fn row_ptr(&self) -> &[i32] {
        &self.row_ptr
    }

    /// Cached CSR column indices (length `nnz`).
    #[must_use]
    pub fn col_idx(&self) -> &[i32] {
        &self.col_idx
    }

    /// Cached CSR nonzero values (length `nnz`).
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Replace CSR nonzero values on the same sparsity graph and re-run AMG setup.
    ///
    /// # Errors
    /// Returns [`AmgxError`] if length mismatches `nnz` or AMGX returns an error.
    pub fn update_values(&mut self, values: Vec<f64>) -> Result<f64, AmgxError> {
        if values.len() != self.nnz {
            return Err(AmgxError::InvalidConfig(format!(
                "expected {} values, got {}",
                self.nnz,
                values.len()
            )));
        }
        let n_i32 = i32::try_from(self.n)
            .map_err(|_| AmgxError::InvalidConfig("n exceeds i32::MAX".to_owned()))?;
        let nnz_i32 = i32::try_from(self.nnz)
            .map_err(|_| AmgxError::InvalidConfig("nnz exceeds i32::MAX".to_owned()))?;
        self.values = values;
        let t0 = Instant::now();
        // SAFETY: `self.mtx` is initialized and `self.values` has length `nnz`.
        let rc = unsafe {
            (self.api.matrix_replace_coefficients)(
                self.mtx,
                n_i32,
                nnz_i32,
                self.values.as_ptr().cast::<c_void>(),
                std::ptr::null(),
            )
        };
        check_rc(rc, "AMGX_matrix_replace_coefficients")?;
        // SAFETY: `self.slv` and `self.mtx` are live handles.
        let rc = unsafe { (self.api.solver_setup)(self.slv, self.mtx) };
        check_rc(rc, "AMGX_solver_setup")?;
        self.last_setup_seconds = t0.elapsed().as_secs_f64();
        Ok(self.last_setup_seconds)
    }

    fn solve_one_rhs(
        &self,
        rhs_index: usize,
        n_i32: c_int,
        b: &[f64],
        x0: Option<&[f64]>,
        out: &mut [f64],
    ) -> Result<(f64, usize), AmgxError> {
        let tg0 = Instant::now();
        // SAFETY: `self.rhs` is live and `b` has length `n_i32`.
        let rc =
            unsafe { (self.api.vector_upload)(self.rhs, n_i32, 1, b.as_ptr().cast::<c_void>()) };
        check_rc(rc, "AMGX_vector_upload(rhs)")?;

        if let Some(guess) = x0 {
            // SAFETY: `self.sol` is live and `guess` has length `n_i32`.
            let rc = unsafe {
                (self.api.vector_upload)(self.sol, n_i32, 1, guess.as_ptr().cast::<c_void>())
            };
            check_rc(rc, "AMGX_vector_upload(x0)")?;
            // SAFETY: `self.slv`, `self.rhs`, and `self.sol` are live.
            let rc = unsafe { (self.api.solver_solve)(self.slv, self.rhs, self.sol) };
            check_rc(rc, "AMGX_solver_solve")?;
        } else {
            // SAFETY: `self.sol` is live.
            let rc = unsafe { (self.api.vector_set_zero)(self.sol, n_i32, 1) };
            check_rc(rc, "AMGX_vector_set_zero")?;
            // SAFETY: `self.slv`, `self.rhs`, and `self.sol` are live.
            let rc = unsafe { (self.api.solver_solve_zero)(self.slv, self.rhs, self.sol) };
            check_rc(rc, "AMGX_solver_solve_with_0_initial_guess")?;
        }

        let mut status: c_int = -1;
        // SAFETY: `self.slv` is live and `&raw mut status` is valid stack storage.
        let rc = unsafe { (self.api.solver_get_status)(self.slv, &raw mut status) };
        check_rc(rc, "AMGX_solver_get_status")?;

        let mut iters: c_int = 0;
        // SAFETY: `self.slv` is live and `&raw mut iters` is valid stack storage.
        let rc = unsafe { (self.api.solver_get_iters)(self.slv, &raw mut iters) };
        check_rc(rc, "AMGX_solver_get_iterations_number")?;

        if status != AMGX_SOLVE_SUCCESS {
            return Err(AmgxError::SolveFailed {
                rhs_index,
                status,
                iters,
            });
        }
        // SAFETY: `self.sol` is live and `out` has length `n_i32`.
        let rc = unsafe { (self.api.vector_download)(self.sol, out.as_mut_ptr().cast::<c_void>()) };
        check_rc(rc, "AMGX_vector_download")?;

        Ok((tg0.elapsed().as_secs_f64(), usize::try_from(iters).unwrap_or(0)))
    }

    /// Solve `K * x_i = rhs[i]` for `M` row-major right-hand sides (`rhs.len() == M * N`).
    ///
    /// If `check_true_residual` is enabled, independently computes `||K x_i - b_i||_2 / ||b_i||_2`
    /// in parallel FP64 on CPU and fails closed if any row exceeds `max_true_rel`.
    ///
    /// # Errors
    /// Returns [`AmgxError`] on shape mismatch, non-convergence, yield, or failed residual gate.
    pub fn solve_many(
        &self,
        rhs_flat: &[f64],
        x0_flat: Option<&[f64]>,
        check_true_residual: bool,
        max_true_rel: f64,
    ) -> Result<(Vec<f64>, SolveReport), AmgxError> {
        self.solve_many_with_resourced(rhs_flat, x0_flat, check_true_residual, max_true_rel, None)
    }

    /// Like [`Self::solve_many`], checking `resourced` cooperative yield and writing heartbeats.
    ///
    /// # Errors
    /// Returns [`AmgxError`] on shape mismatch, non-convergence, yield, or failed residual gate.
    pub fn solve_many_with_resourced(
        &self,
        rhs_flat: &[f64],
        x0_flat: Option<&[f64]>,
        check_true_residual: bool,
        max_true_rel: f64,
        resourced: Option<&ResourcedContext>,
    ) -> Result<(Vec<f64>, SolveReport), AmgxError> {
        if self.n == 0 || rhs_flat.len() % self.n != 0 {
            return Err(AmgxError::InvalidConfig(format!(
                "rhs_flat len {} not a multiple of n={}",
                rhs_flat.len(),
                self.n
            )));
        }
        if let Some(x0) = x0_flat
            && x0.len() != rhs_flat.len()
        {
            return Err(AmgxError::InvalidConfig(format!(
                "x0_flat len {} != rhs_flat len {}",
                x0.len(),
                rhs_flat.len()
            )));
        }
        let m = rhs_flat.len() / self.n;
        let n_i32 = i32::try_from(self.n)
            .map_err(|_| AmgxError::InvalidConfig("n exceeds i32::MAX".to_owned()))?;
        let mut sol_flat = vec![0.0_f64; rhs_flat.len()];
        let mut pure_gpu_seconds = 0.0_f64;
        let mut verify_seconds = 0.0_f64;
        let mut total_iterations: usize = 0;
        let mut max_iterations: usize = 0;
        let mut max_true_rel_residual = 0.0_f64;

        for i in 0..m {
            if let Some(ctx) = resourced {
                if ctx.yield_requested() {
                    return Err(AmgxError::Yielded { completed_rhs: i });
                }
                if i % 16 == 0 {
                    let _ = ctx.write_heartbeat("gpu_solve", i, m);
                }
            }
            let offset = i * self.n;
            let b = &rhs_flat[offset..offset + self.n];
            let out = &mut sol_flat[offset..offset + self.n];
            let b_sq: f64 = b.iter().map(|v| v * v).sum();
            if b_sq == 0.0 {
                out.fill(0.0);
                continue;
            }
            let guess = x0_flat.map(|x0| &x0[offset..offset + self.n]);
            let (gpu_s, it_u) = self.solve_one_rhs(i, n_i32, b, guess, out)?;
            pure_gpu_seconds += gpu_s;
            total_iterations += it_u;
            max_iterations = max_iterations.max(it_u);

            if check_true_residual {
                let tv0 = Instant::now();
                let rel = true_relative_residual_parallel(
                    &self.row_ptr,
                    &self.col_idx,
                    &self.values,
                    out,
                    b,
                )?;
                verify_seconds += tv0.elapsed().as_secs_f64();
                max_true_rel_residual = max_true_rel_residual.max(rel);
                if rel > max_true_rel {
                    return Err(AmgxError::ResidualGateFailed {
                        rhs_index: i,
                        residual: rel,
                        limit: max_true_rel,
                    });
                }
            }
        }

        if let Some(ctx) = resourced {
            let _ = ctx.write_heartbeat("gpu_solve_done", m, m);
        }

        Ok((
            sol_flat,
            SolveReport {
                n_rhs: m,
                setup_seconds: self.last_setup_seconds,
                pure_gpu_seconds,
                verify_seconds,
                total_iterations,
                max_iterations,
                max_true_rel_residual,
                preset: self.preset,
            },
        ))
    }
}

impl Drop for AmgxSolver {
    fn drop(&mut self) {
        if !self.slv.is_null() {
            // SAFETY: Destroy in reverse creation order; null check prevents double-free.
            let _ = unsafe { (self.api.solver_destroy)(self.slv) };
        }
        if !self.sol.is_null() {
            // SAFETY: Non-null handle created by `AMGX_vector_create`.
            let _ = unsafe { (self.api.vector_destroy)(self.sol) };
        }
        if !self.rhs.is_null() {
            // SAFETY: Non-null handle created by `AMGX_vector_create`.
            let _ = unsafe { (self.api.vector_destroy)(self.rhs) };
        }
        if !self.mtx.is_null() {
            // SAFETY: Non-null handle created by `AMGX_matrix_create`.
            let _ = unsafe { (self.api.matrix_destroy)(self.mtx) };
        }
        if !self.rsc.is_null() {
            // SAFETY: Non-null handle created by `AMGX_resources_create_simple`.
            let _ = unsafe { (self.api.resources_destroy)(self.rsc) };
        }
        if !self.cfg.is_null() {
            // SAFETY: Non-null handle created by `AMGX_config_create`.
            let _ = unsafe { (self.api.config_destroy)(self.cfg) };
        }
    }
}

/// Mixed-precision GPU solver: FP32 AMG hierarchy (`AMGX_mode_dFFI`, half VRAM + Blackwell FP32
/// throughput) wrapped in exact FP64 scaled defect-correction Iterative Refinement (`IR`),
/// certifying exact IEEE-754 FP64 true residuals `< 1e-12` with zero Neumann drift.
pub struct AmgxIrSolver {
    api: &'static AmgxApi,
    preset: AmgxPreset,
    n: usize,
    nnz: usize,
    row_ptr: Vec<i32>,
    col_idx: Vec<i32>,
    values_f64: Vec<f64>,
    last_setup_seconds: f64,
    cfg: *mut c_void,
    rsc: *mut c_void,
    mtx: *mut c_void,
    rhs: *mut c_void,
    sol: *mut c_void,
    slv: *mut c_void,
}

impl fmt::Debug for AmgxIrSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AmgxIrSolver")
            .field("preset", &self.preset)
            .field("n", &self.n)
            .field("nnz", &self.nnz)
            .field("last_setup_seconds", &self.last_setup_seconds)
            .finish_non_exhaustive()
    }
}

impl AmgxIrSolver {
    /// Build an FP32 (`AMGX_mode_dFFI`) GPU AMG hierarchy while retaining exact FP64 CSR values
    /// on host for exact FP64 outer residuals.
    ///
    /// # Errors
    /// Returns [`AmgxError`] on CSR validation error, library load failure, or CUDA/AMGX error.
    pub fn new(
        row_ptr: Vec<i32>,
        col_idx: Vec<i32>,
        values_f64: Vec<f64>,
        preset: AmgxPreset,
        inner_tol_f32: f64,
        inner_max_iters: i32,
        lib_path: &str,
    ) -> Result<Self, AmgxError> {
        let (n, nnz) = validate_csr(&row_ptr, &col_idx, &values_f64)?;
        let n_i32 = i32::try_from(n)
            .map_err(|_| AmgxError::InvalidConfig(format!("n={n} exceeds i32::MAX")))?;
        let nnz_i32 = i32::try_from(nnz)
            .map_err(|_| AmgxError::InvalidConfig(format!("nnz={nnz} exceeds i32::MAX")))?;
        let api = load_amgx(lib_path)?;
        let cfg_json = preset.config_json(inner_tol_f32, inner_max_iters);
        let cfg_str = CString::new(cfg_json)
            .map_err(|_| AmgxError::InvalidConfig("config JSON contains NUL".to_owned()))?;

        #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "intentional FP32 preconditioner quantization; exact FP64 matrix retained for outer defect correction")]
        let values_f32: Vec<f32> = values_f64.iter().map(|&v| v as f32).collect();

        let mut solver = Self {
            api,
            preset,
            n,
            nnz,
            row_ptr,
            col_idx,
            values_f64,
            last_setup_seconds: 0.0,
            cfg: std::ptr::null_mut(),
            rsc: std::ptr::null_mut(),
            mtx: std::ptr::null_mut(),
            rhs: std::ptr::null_mut(),
            sol: std::ptr::null_mut(),
            slv: std::ptr::null_mut(),
        };

        // SAFETY: `&raw mut solver.cfg` is valid writable storage; `cfg_str` is NUL-terminated.
        let rc = unsafe { (solver.api.config_create)(&raw mut solver.cfg, cfg_str.as_ptr()) };
        check_rc(rc, "AMGX_config_create(f32)")?;
        // SAFETY: `solver.cfg` is initialized.
        let rc = unsafe { (solver.api.resources_create_simple)(&raw mut solver.rsc, solver.cfg) };
        check_rc(rc, "AMGX_resources_create_simple(f32)")?;
        // SAFETY: `solver.rsc` is live; `AMGX_MODE_DFFI` is FP32 device mode.
        let rc = unsafe { (solver.api.matrix_create)(&raw mut solver.mtx, solver.rsc, AMGX_MODE_DFFI) };
        check_rc(rc, "AMGX_matrix_create(f32)")?;
        // SAFETY: `solver.rsc` is live.
        let rc = unsafe { (solver.api.vector_create)(&raw mut solver.rhs, solver.rsc, AMGX_MODE_DFFI) };
        check_rc(rc, "AMGX_vector_create(rhs,f32)")?;
        // SAFETY: `solver.rsc` is live.
        let rc = unsafe { (solver.api.vector_create)(&raw mut solver.sol, solver.rsc, AMGX_MODE_DFFI) };
        check_rc(rc, "AMGX_vector_create(sol,f32)")?;
        // SAFETY: `solver.rsc` and `solver.cfg` are live.
        let rc = unsafe { (solver.api.solver_create)(&raw mut solver.slv, solver.rsc, AMGX_MODE_DFFI, solver.cfg) };
        check_rc(rc, "AMGX_solver_create(f32)")?;

        let t0 = Instant::now();
        // SAFETY: CSR buffers match `n_i32` / `nnz_i32` and `values_f32` matches `AMGX_MODE_DFFI`.
        let rc = unsafe {
            (solver.api.matrix_upload_all)(
                solver.mtx,
                n_i32,
                nnz_i32,
                1,
                1,
                solver.row_ptr.as_ptr(),
                solver.col_idx.as_ptr(),
                values_f32.as_ptr().cast::<c_void>(),
                std::ptr::null(),
            )
        };
        check_rc(rc, "AMGX_matrix_upload_all(f32)")?;
        // SAFETY: `solver.slv` and `solver.mtx` are initialized.
        let rc = unsafe { (solver.api.solver_setup)(solver.slv, solver.mtx) };
        check_rc(rc, "AMGX_solver_setup(f32)")?;
        solver.last_setup_seconds = t0.elapsed().as_secs_f64();
        Ok(solver)
    }

    /// Solve `M` right-hand sides to exact FP64 target relative residual `target_rel` using
    /// unit-normalized FP32 AMG defect correction steps + exact FP64 outer residuals.
    ///
    /// # Errors
    /// Returns [`AmgxError`] on invalid lengths, CUDA/AMGX error, or residual gate failure.
    pub fn solve_ir_many(
        &self,
        rhs_flat: &[f64],
        target_rel: f64,
        max_outer: usize,
    ) -> Result<(Vec<f64>, SolveReport, usize), AmgxError> {
        if rhs_flat.is_empty() || rhs_flat.len() % self.n != 0 {
            return Err(AmgxError::InvalidConfig(format!(
                "rhs_flat len {} must be a positive multiple of n={}",
                rhs_flat.len(),
                self.n
            )));
        }
        let m = rhs_flat.len() / self.n;
        let n_i32 = i32::try_from(self.n)
            .map_err(|_| AmgxError::InvalidConfig("n exceeds i32::MAX".to_owned()))?;
        let mut sol_flat = vec![0.0_f64; rhs_flat.len()];
        let mut r_f32 = vec![0.0_f32; self.n];
        let mut dx_f32 = vec![0.0_f32; self.n];

        let mut pure_gpu_seconds = 0.0_f64;
        let mut outer_cpu_seconds = 0.0_f64;
        let mut total_inner_iters: usize = 0;
        let mut max_inner_iters: usize = 0;
        let mut max_outer_steps: usize = 0;
        let mut max_true_rel: f64 = 0.0;

        for idx in 0..m {
            let offset = idx * self.n;
            let b = &rhs_flat[offset..offset + self.n];
            let x = &mut sol_flat[offset..offset + self.n];
            let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
            if b_norm == 0.0 {
                x.fill(0.0);
                continue;
            }
            let mut rhs_inner_iters: usize = 0;
            let mut final_rel = 1.0_f64;

            for outer in 0..=max_outer {
                let tc0 = Instant::now();
                let (res_f64, r_norm) = residual_csr_parallel(
                    &self.row_ptr,
                    &self.col_idx,
                    &self.values_f64,
                    x,
                    b,
                )?;
                let rel = r_norm / b_norm;
                final_rel = rel;
                outer_cpu_seconds += tc0.elapsed().as_secs_f64();

                if rel <= target_rel {
                    max_outer_steps = max_outer_steps.max(outer);
                    break;
                }
                if outer == max_outer {
                    return Err(AmgxError::ResidualGateFailed {
                        rhs_index: idx,
                        residual: rel,
                        limit: target_rel,
                    });
                }

                // Scale residual to unit norm before FP32 quantization to prevent underflow.
                let inv_r = 1.0 / r_norm;
                for (dst, &val) in r_f32.iter_mut().zip(&res_f64) {
                    #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "unit-scaled FP32 defect vector")]
                    {
                        *dst = (val * inv_r) as f32;
                    }
                }

                let tg0 = Instant::now();
                // SAFETY: `self.rhs` is initialized for `AMGX_MODE_DFFI` and `r_f32` has len `n_i32`.
                let rc = unsafe { (self.api.vector_upload)(self.rhs, n_i32, 1, r_f32.as_ptr().cast::<c_void>()) };
                check_rc(rc, "AMGX_vector_upload(ir_rhs)")?;
                // SAFETY: `self.sol` is live.
                let rc = unsafe { (self.api.vector_set_zero)(self.sol, n_i32, 1) };
                check_rc(rc, "AMGX_vector_set_zero(ir_sol)")?;
                // SAFETY: `self.slv`, `self.rhs`, and `self.sol` are live.
                let rc = unsafe { (self.api.solver_solve_zero)(self.slv, self.rhs, self.sol) };
                check_rc(rc, "AMGX_solver_solve(ir)")?;
                // SAFETY: `dx_f32` has len `n_i32` matching `AMGX_MODE_DFFI`.
                let rc = unsafe { (self.api.vector_download)(self.sol, dx_f32.as_mut_ptr().cast::<c_void>()) };
                check_rc(rc, "AMGX_vector_download(ir_sol)")?;
                let mut iters: c_int = 0;
                // SAFETY: `self.slv` is live.
                let rc = unsafe { (self.api.solver_get_iters)(self.slv, &raw mut iters) };
                check_rc(rc, "AMGX_solver_get_iterations_number(ir)")?;
                pure_gpu_seconds += tg0.elapsed().as_secs_f64();

                let it_u = usize::try_from(iters.max(0)).unwrap_or(0);
                rhs_inner_iters += it_u;
                for (xi, &dxi) in x.iter_mut().zip(&dx_f32) {
                    *xi += r_norm * f64::from(dxi);
                }
            }
            total_inner_iters += rhs_inner_iters;
            max_inner_iters = max_inner_iters.max(rhs_inner_iters);
            max_true_rel = max_true_rel.max(final_rel);
        }

        Ok((
            sol_flat,
            SolveReport {
                n_rhs: m,
                setup_seconds: self.last_setup_seconds,
                pure_gpu_seconds,
                verify_seconds: outer_cpu_seconds,
                total_iterations: total_inner_iters,
                max_iterations: max_inner_iters,
                max_true_rel_residual: max_true_rel,
                preset: self.preset,
            },
            max_outer_steps,
        ))
    }
}

impl Drop for AmgxIrSolver {
    fn drop(&mut self) {
        if !self.slv.is_null() {
            // SAFETY: Destroy in reverse creation order.
            let _ = unsafe { (self.api.solver_destroy)(self.slv) };
        }
        if !self.sol.is_null() {
            // SAFETY: Non-null AMGX vector handle.
            let _ = unsafe { (self.api.vector_destroy)(self.sol) };
        }
        if !self.rhs.is_null() {
            // SAFETY: Non-null AMGX vector handle.
            let _ = unsafe { (self.api.vector_destroy)(self.rhs) };
        }
        if !self.mtx.is_null() {
            // SAFETY: Non-null AMGX matrix handle.
            let _ = unsafe { (self.api.matrix_destroy)(self.mtx) };
        }
        if !self.rsc.is_null() {
            // SAFETY: Non-null AMGX resources handle.
            let _ = unsafe { (self.api.resources_destroy)(self.rsc) };
        }
        if !self.cfg.is_null() {
            // SAFETY: Non-null AMGX config handle.
            let _ = unsafe { (self.api.config_destroy)(self.cfg) };
        }
    }
}
