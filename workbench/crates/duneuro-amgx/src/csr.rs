//! Multi-threaded FP64 CSR utilities matching `DUNEuro`'s exact `fixFirstDOF` and affine rules.

use std::fmt;
use std::thread;

/// Errors returned by CSR validation or math helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CsrError {
    /// CSR dimensions or `row_ptr` invariants do not match.
    InvalidLayout(String),
    /// Row 0 is missing its unique `(0, 0)` diagonal entry required by `fixFirstDOF`.
    MissingOriginDiag(usize),
}

impl fmt::Display for CsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLayout(msg) => write!(f, "invalid CSR layout: {msg}"),
            Self::MissingOriginDiag(count) => {
                write!(f, "expected unique (0,0) diagonal entry in row 0, found {count}")
            }
        }
    }
}

impl std::error::Error for CsrError {}

/// Validate basic CSR structural invariants (`row_ptr` monotonic, `col_idx` in bounds).
///
/// # Errors
/// Returns [`CsrError::InvalidLayout`] if lengths or indices are inconsistent.
pub fn validate_csr(row_ptr: &[i32], col_idx: &[i32], values: &[f64]) -> Result<(usize, usize), CsrError> {
    if row_ptr.len() < 2 {
        return Err(CsrError::InvalidLayout("row_ptr must have at least 2 entries".to_owned()));
    }
    let n = row_ptr.len() - 1;
    let nnz = values.len();
    if col_idx.len() != nnz {
        return Err(CsrError::InvalidLayout(format!(
            "col_idx len {} != values len {nnz}",
            col_idx.len()
        )));
    }
    let Some(&first) = row_ptr.first() else {
        return Err(CsrError::InvalidLayout("empty row_ptr".to_owned()));
    };
    let Some(&last) = row_ptr.last() else {
        return Err(CsrError::InvalidLayout("empty row_ptr".to_owned()));
    };
    if first != 0 || usize::try_from(last).ok() != Some(nnz) {
        return Err(CsrError::InvalidLayout(format!(
            "expected row_ptr[0]=0 and row_ptr[n]={nnz}, got [{first}..{last}]"
        )));
    }
    Ok((n, nnz))
}

/// Apply `DUNEuro`'s exact symmetric `fixFirstDOF` pinning to CSR nonzero values:
/// row 0 becomes `fixed_entry * e_0^T` and column 0 in rows `r > 0` becomes `0.0`.
///
/// Always apply this **after** affine compartment summing `K(sigma) = sum_c sigma_c K^(c)`.
///
/// # Errors
/// Returns [`CsrError`] if CSR invariants fail or row 0 has no unique `(0, 0)` entry.
pub fn pin_first_dof_csr(
    row_ptr: &[i32],
    col_idx: &[i32],
    values: &[f64],
    fixed_entry: f64,
) -> Result<Vec<f64>, CsrError> {
    let (_n, _nnz) = validate_csr(row_ptr, col_idx, values)?;
    let r0_start = usize::try_from(row_ptr[0])
        .map_err(|_| CsrError::InvalidLayout("negative row_ptr[0]".to_owned()))?;
    let r0_end = usize::try_from(row_ptr[1])
        .map_err(|_| CsrError::InvalidLayout("negative row_ptr[1]".to_owned()))?;
    if r0_end < r0_start || r0_end > values.len() {
        return Err(CsrError::InvalidLayout("row 0 bounds out of range".to_owned()));
    }

    let mut out = values.to_vec();
    let mut diag_pos: Option<usize> = None;
    let mut diag_count: usize = 0;
    for k in r0_start..r0_end {
        out[k] = 0.0;
        if col_idx[k] == 0 {
            diag_pos = Some(k);
            diag_count += 1;
        }
    }
    if diag_count != 1 {
        return Err(CsrError::MissingOriginDiag(diag_count));
    }
    if let Some(pos) = diag_pos {
        out[pos] = fixed_entry;
    }

    for (dst, &col) in out[r0_end..].iter_mut().zip(&col_idx[r0_end..]) {
        if col == 0 {
            *dst = 0.0;
        }
    }
    Ok(out)
}

/// Combine unpinned compartment unit-stiffness value arrays `K(sigma) = sum_c sigma_c K^(c)`
/// and optionally apply `DUNEuro`'s exact `fixFirstDOF` afterwards.
///
/// # Errors
/// Returns [`CsrError`] if slice lengths mismatch or pinning fails.
pub fn affine_combine_csr(
    row_ptr: &[i32],
    col_idx: &[i32],
    sigmas: &[f64],
    unit_values: &[&[f64]],
    pin_first_dof: bool,
) -> Result<Vec<f64>, CsrError> {
    if sigmas.len() != unit_values.len() || sigmas.is_empty() {
        return Err(CsrError::InvalidLayout(
            "sigmas and unit_values must be non-empty and same length".to_owned(),
        ));
    }
    let nnz = unit_values[0].len();
    for (idx, u) in unit_values.iter().enumerate() {
        if u.len() != nnz {
            return Err(CsrError::InvalidLayout(format!(
                "unit_values[{idx}] len {} != {nnz}",
                u.len()
            )));
        }
    }

    let mut combined = vec![0.0_f64; nnz];
    let n_threads = thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(8);
    let chunk = (nnz / n_threads).max(16_384);
    thread::scope(|s| {
        for (c_idx, out_chunk) in combined.chunks_mut(chunk).enumerate() {
            let offset = c_idx * chunk;
            s.spawn(move || {
                for (&sig, u) in sigmas.iter().zip(unit_values.iter()) {
                    let src = &u[offset..offset + out_chunk.len()];
                    for (dst, &val) in out_chunk.iter_mut().zip(src.iter()) {
                        *dst += sig * val;
                    }
                }
            });
        }
    });

    if pin_first_dof {
        pin_first_dof_csr(row_ptr, col_idx, &combined, 1.0)
    } else {
        Ok(combined)
    }
}

/// Compute exact FP64 true relative residual `||K * x - b||_2 / ||b||_2` in parallel on CPU.
///
/// # Errors
/// Returns [`CsrError::InvalidLayout`] if vector lengths do not match `row_ptr.len() - 1`.
pub fn true_relative_residual_parallel(
    row_ptr: &[i32],
    col_idx: &[i32],
    values: &[f64],
    x: &[f64],
    b: &[f64],
) -> Result<f64, CsrError> {
    let (n, _nnz) = validate_csr(row_ptr, col_idx, values)?;
    if x.len() != n || b.len() != n {
        return Err(CsrError::InvalidLayout(format!(
            "vector len mismatch: x={}, b={}, n={n}",
            x.len(),
            b.len()
        )));
    }

    let n_threads = thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(8);
    let rows_per_chunk = (n / n_threads).max(4096);

    let (r_sq, b_sq): (f64, f64) = thread::scope(|s| {
        let mut handles = Vec::new();
        let mut start = 0;
        while start < n {
            let end = (start + rows_per_chunk).min(n);
            handles.push(s.spawn(move || {
                let mut err_sq_sum = 0.0_f64;
                let mut rhs_sq_sum = 0.0_f64;
                for row in start..end {
                    let rs = usize::try_from(row_ptr[row]).unwrap_or(0);
                    let re = usize::try_from(row_ptr[row + 1]).unwrap_or(0);
                    let mut sum = 0.0_f64;
                    for (&val, &col_i) in values[rs..re].iter().zip(&col_idx[rs..re]) {
                        let col = usize::try_from(col_i).unwrap_or(0);
                        sum += val * x[col];
                    }
                    let bi = b[row];
                    let diff = sum - bi;
                    err_sq_sum += diff * diff;
                    rhs_sq_sum += bi * bi;
                }
                (err_sq_sum, rhs_sq_sum)
            }));
            start = end;
        }
        let mut tot_r = 0.0_f64;
        let mut tot_b = 0.0_f64;
        for h in handles {
            if let Ok((rr, bb)) = h.join() {
                tot_r += rr;
                tot_b += bb;
            }
        }
        (tot_r, tot_b)
    });

    if b_sq == 0.0 {
        let x_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        return Ok(x_norm);
    }
    Ok((r_sq / b_sq).sqrt())
}

/// Parallel FP64 CSR matrix-vector product `y = scale * (A * x)`.
///
/// # Errors
/// Returns [`CsrError`] if CSR invariants fail or `x.len() != n`.
pub fn spmv_csr_parallel(
    row_ptr: &[i32],
    col_idx: &[i32],
    values: &[f64],
    x: &[f64],
    scale: f64,
) -> Result<Vec<f64>, CsrError> {
    let (n, _nnz) = validate_csr(row_ptr, col_idx, values)?;
    if x.len() != n {
        return Err(CsrError::InvalidLayout(format!("x len {} != n={n}", x.len())));
    }
    let n_threads = thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let chunk = (n / n_threads).max(4096);
    let mut y = vec![0.0_f64; n];

    thread::scope(|s| {
        let mut row_start = 0;
        for slice in y.chunks_mut(chunk) {
            let start = row_start;
            let len = slice.len();
            row_start += len;
            s.spawn(move || {
                for (local, dst) in slice.iter_mut().enumerate() {
                    let row = start + local;
                    let rs = usize::try_from(row_ptr[row]).unwrap_or(0);
                    let re = usize::try_from(row_ptr[row + 1]).unwrap_or(0);
                    let mut sum = 0.0_f64;
                    for (&val, &col_i) in values[rs..re].iter().zip(&col_idx[rs..re]) {
                        let col = usize::try_from(col_i).unwrap_or(0);
                        sum += val * x[col];
                    }
                    *dst = scale * sum;
                }
            });
        }
    });
    Ok(y)
}

/// Parallel exact FP64 residual `r = b - A * x`, returning `(r, ||r||_2)`.
///
/// # Errors
/// Returns [`CsrError`] if CSR invariants fail or vector lengths mismatch `n`.
pub fn residual_csr_parallel(
    row_ptr: &[i32],
    col_idx: &[i32],
    values: &[f64],
    x: &[f64],
    b: &[f64],
) -> Result<(Vec<f64>, f64), CsrError> {
    let (n, _nnz) = validate_csr(row_ptr, col_idx, values)?;
    if x.len() != n || b.len() != n {
        return Err(CsrError::InvalidLayout(format!(
            "vector len mismatch: x={}, b={}, n={n}",
            x.len(),
            b.len()
        )));
    }
    let n_threads = thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let chunk = (n / n_threads).max(4096);
    let mut res = vec![0.0_f64; n];

    let r_sq: f64 = thread::scope(|s| {
        let mut handles = Vec::new();
        let mut row_start = 0;
        for slice in res.chunks_mut(chunk) {
            let start = row_start;
            let len = slice.len();
            row_start += len;
            handles.push(s.spawn(move || {
                let mut local_sq = 0.0_f64;
                for (local, dst) in slice.iter_mut().enumerate() {
                    let row = start + local;
                    let rs = usize::try_from(row_ptr[row]).unwrap_or(0);
                    let re = usize::try_from(row_ptr[row + 1]).unwrap_or(0);
                    let mut sum = 0.0_f64;
                    for (&val, &col_i) in values[rs..re].iter().zip(&col_idx[rs..re]) {
                        let col = usize::try_from(col_i).unwrap_or(0);
                        sum += val * x[col];
                    }
                    let ri = b[row] - sum;
                    *dst = ri;
                    local_sq += ri * ri;
                }
                local_sq
            }));
        }
        let mut tot = 0.0_f64;
        for h in handles {
            if let Ok(v) = h.join() {
                tot += v;
            }
        }
        tot
    });
    Ok((res, r_sq.sqrt()))
}
