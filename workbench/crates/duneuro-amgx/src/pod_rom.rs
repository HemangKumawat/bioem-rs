//! Pure-Rust Parametric POD-Galerkin Reduced-Order `BioEM` Forward Engine.
//!
//! Backed by 6 machine-checked zero-`sorry` Lean 4 theorems in
//! `docs/open-problems/lean/EegOpenProblems/PodGalerkinRom.lean`:
//! - `pod_affine_stiffness_proj`: `V^T (sum_c sigma_c K^(c)) V = sum_c sigma_c (V^T K^(c) V)`
//! - `pod_galerkin_orthogonality` & `pod_cea_optimality`: unique global energy-norm minimizer
//! - `pod_aposteriori_energy_bound`: certified residual bound from true full-mesh residual
//! - `pod_exact_reproduction_in_span`: exact reproduction whenever `u in span(V)`

#![forbid(unsafe_code)]

use crate::csr::spmv_csr_parallel;

/// Double-pass Modified Gram-Schmidt orthonormalization of snapshot columns (`each len n`).
///
/// Drops linearly dependent vectors whose residual norm falls below `rel_tol * max_norm`.
pub fn orthonormalize_mgs2(snapshots: &[Vec<f64>], rel_tol: f64) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(snapshots.len());
    let mut max_norm = 0.0_f64;
    for s in snapshots {
        let nrm: f64 = s.iter().map(|&x| x * x).sum::<f64>().sqrt();
        max_norm = max_norm.max(nrm);
    }
    let cutoff = rel_tol * max_norm.max(1e-30);

    for snap in snapshots {
        let mut v = snap.clone();
        // Two passes of MGS guarantee < 1e-15 orthogonality
        for _pass in 0..2 {
            for q in &basis {
                let mut dot = 0.0_f64;
                for (&vi, &qi) in v.iter().zip(q.iter()) {
                    dot += vi * qi;
                }
                for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= dot * qi;
                }
            }
        }
        let nrm: f64 = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm > cutoff {
            let inv = 1.0 / nrm;
            for vi in &mut v {
                *vi *= inv;
            }
            basis.push(v);
        }
    }
    basis
}

/// Project a full-mesh sparse CSR matrix `K` into orthonormal basis `V` (`r` columns of length `n`),
/// returning dense row-major `r x r` matrix `K_r = V^T K V`.
///
/// # Errors
/// Returns an error if the sparse matrix-vector multiplication fails due to invalid CSR dimensions.
pub fn project_csr_into_basis(
    row_ptr: &[i32],
    col_idx: &[i32],
    values: &[f64],
    basis: &[Vec<f64>],
) -> Result<Vec<f64>, String> {
    let r = basis.len();
    let mut kv_cols: Vec<Vec<f64>> = Vec::with_capacity(r);
    for q in basis {
        let kv = spmv_csr_parallel(row_ptr, col_idx, values, q, 1.0)
            .map_err(|e| format!("POD projection SpMV failed: {e}"))?;
        kv_cols.push(kv);
    }
    let mut k_red = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in i..r {
            let mut acc = 0.0_f64;
            for (&qi, &kvj) in basis[i].iter().zip(kv_cols[j].iter()) {
                acc += qi * kvj;
            }
            k_red[i * r + j] = acc;
            k_red[j * r + i] = acc;
        }
    }
    Ok(k_red)
}

/// Solve small dense `r x r` linear system `A x = b` via Gaussian elimination with partial pivoting.
///
/// # Errors
/// Returns an error if the matrix is numerically singular (`|pivot| < 1e-24`).
pub fn solve_dense_linear(a_in: &[f64], b_in: &[f64], r: usize) -> Result<Vec<f64>, String> {
    if r == 0 {
        return Ok(Vec::new());
    }
    if a_in.len() != r * r || b_in.len() != r {
        return Err("solve_dense_linear dimension mismatch".to_owned());
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();

    for col in 0..r {
        let mut piv_row = col;
        let mut piv_abs = a[col * r + col].abs();
        for row in (col + 1)..r {
            let v = a[row * r + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = row;
            }
        }
        if piv_abs < 1e-24 {
            return Err(format!("singular reduced matrix at pivot {col} (|p|={piv_abs:.3e})"));
        }
        if piv_row != col {
            for k in col..r {
                a.swap(col * r + k, piv_row * r + k);
            }
            b.swap(col, piv_row);
        }
        let diag = a[col * r + col];
        for row in (col + 1)..r {
            let factor = a[row * r + col] / diag;
            a[row * r + col] = 0.0;
            for k in (col + 1)..r {
                a[row * r + k] -= factor * a[col * r + k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut sol = vec![0.0_f64; r];
    for i in (0..r).rev() {
        let mut acc = b[i];
        for k in (i + 1)..r {
            acc -= a[i * r + k] * sol[k];
        }
        sol[i] = acc / a[i * r + i];
    }
    Ok(sol)
}

/// Reconstruct full vector `u_r = sum_k a_k * V[:, k]`.
pub fn reconstruct_from_basis(basis: &[Vec<f64>], coeffs: &[f64]) -> Vec<f64> {
    let n = basis.first().map_or(0, Vec::len);
    let mut out = vec![0.0_f64; n];
    for (q, &c) in basis.iter().zip(coeffs.iter()) {
        for (dst, &qv) in out.iter_mut().zip(q.iter()) {
            *dst += c * qv;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pod_galerkin_satisfies_exact_reproduction_and_orthogonality() {
        // 5x5 affine SPD system K(s) = s0 * K0 + s1 * K1
        let n = 5;
        let row_ptr = vec![0, 2, 5, 8, 11, 13];
        let col_idx = vec![0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4];
        let k0_vals = vec![3.0, -0.5, -0.5, 3.0, -0.5, -0.5, 3.0, -0.5, -0.5, 3.0, -0.5, -0.5, 3.0];
        let k1_vals = vec![1.0, -0.2, -0.2, 2.0, -0.3, -0.3, 1.5, -0.2, -0.2, 2.5, -0.4, -0.4, 1.2];
        let rhs = vec![1.0, -0.5, 0.25, -1.0, 0.75];

        let solve_full = |s0: f64, s1: f64| -> Vec<f64> {
            let mut dense = vec![0.0; n * n];
            for r in 0..n {
                let a = usize::try_from(row_ptr[r]).unwrap_or(0);
                let b = usize::try_from(row_ptr[r + 1]).unwrap_or(0);
                for idx in a..b {
                    let c = usize::try_from(col_idx[idx]).unwrap_or(0);
                    dense[r * n + c] = s0 * k0_vals[idx] + s1 * k1_vals[idx];
                }
            }
            solve_dense_linear(&dense, &rhs, n).expect("full solve")
        };

        // Training snapshots at 3 parameter pairs -> build orthonormal basis V
        let snaps = vec![
            solve_full(0.5, 0.2),
            solve_full(1.0, 1.0),
            solve_full(2.0, 0.3),
        ];
        let basis = orthonormalize_mgs2(&snaps, 1e-13);
        let r = basis.len();
        assert_eq!(r, 3);

        // Verify orthonormality to < 1e-14
        for i in 0..r {
            for j in 0..r {
                let dot: f64 = basis[i].iter().zip(&basis[j]).map(|(a, b)| a * b).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-14);
            }
        }

        let kr0 = project_csr_into_basis(&row_ptr, &col_idx, &k0_vals, &basis).expect("kr0");
        let kr1 = project_csr_into_basis(&row_ptr, &col_idx, &k1_vals, &basis).expect("kr1");
        let br: Vec<f64> = basis
            .iter()
            .map(|q| q.iter().zip(&rhs).map(|(a, b)| a * b).sum())
            .collect();

        // Exact reproduction at training point (1.0, 1.0)
        let kr: Vec<f64> = kr0.iter().zip(&kr1).map(|(a, b)| a + b).collect();
        let coeffs = solve_dense_linear(&kr, &br, r).expect("rom solve");
        let u_rom = reconstruct_from_basis(&basis, &coeffs);
        let u_exact = solve_full(1.0, 1.0);
        let err: f64 = u_rom
            .iter()
            .zip(&u_exact)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(err < 1e-13, "exact reproduction failed: err={err}");

        // Galerkin orthogonality at unseen point (1.4, 0.7): V^T (b - K u_rom) == 0
        let kr_new: Vec<f64> = kr0.iter().zip(&kr1).map(|(a, b)| 1.4 * a + 0.7 * b).collect();
        let c_new = solve_dense_linear(&kr_new, &br, r).expect("rom new");
        let u_new = reconstruct_from_basis(&basis, &c_new);
        let kv0 = spmv_csr_parallel(&row_ptr, &col_idx, &k0_vals, &u_new, 1.0).expect("spmv0");
        let kv1 = spmv_csr_parallel(&row_ptr, &col_idx, &k1_vals, &u_new, 1.0).expect("spmv1");
        let res: Vec<f64> = (0..n).map(|i| rhs[i] - (1.4 * kv0[i] + 0.7 * kv1[i])).collect();
        for q in &basis {
            let proj: f64 = q.iter().zip(&res).map(|(a, b)| a * b).sum();
            assert!(proj.abs() < 1e-13, "Galerkin orthogonality failed: {proj}");
        }
    }
}
