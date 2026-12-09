//! Zero-dependency pure-Rust P1 tetrahedral FEM stiffness assembler and Gmsh v2 reader.
//!
//! Designed to assemble extreme-resolution bioelectromagnetic head meshes (e.g., `SimNIBS`
//! `ernie_refined.msh`: `5.97M` nodes, `34.66M` tetrahedra) in ~`2.4 GiB` host RAM without
//! hitting DUNE `UGGrid`'s ~`80 GiB` object overhead, while matching `DUNEuro`'s exact P1 stiffness
//! matrix `K` to `< 1e-13` relative L2 error.
//!
//! Algorithm:
//! 1. Stream Gmsh v2.0/v2.2 (binary or ASCII) nodes and tetrahedral elements (`etype == 4`).
//! 2. Build compact vertex-to-tetrahedron CSR incidence (`4 * n_tets` u32 entries).
//! 3. In parallel across contiguous vertex slabs (zero locks, 100% deterministic):
//!    - Gather & deduplicate neighbor vertices for each row `i` -> exact sorted CSR structure.
//!    - Compute exact closed-form P1 shape gradients `grad phi_a` on each incident tetrahedron
//!      and accumulate `sigma_T * V_T * (grad phi_i . grad phi_b)` directly into row `i`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::thread;

/// Compact in-memory tetrahedral volume conductor mesh.
#[derive(Debug, Clone)]
pub struct TetMesh {
    /// Vertex coordinates `(x, y, z)` in mesh units (typically mm).
    pub nodes: Vec<[f64; 3]>,
    /// Tetrahedral vertex indices (0-based into `nodes`).
    pub tets: Vec<[u32; 4]>,
    /// Physical entity tag per tetrahedron (tissue compartment ID).
    pub tags: Vec<u16>,
}

/// Assembled compressed sparse row (CSR) FP64 matrix matching AMGX `i32` indexing.
#[derive(Debug, Clone)]
pub struct AssembledCsr {
    /// Number of rows/columns (`n_nodes`).
    pub n: usize,
    /// Row pointer array of length `n + 1`.
    pub row_ptr: Vec<i32>,
    /// Sorted column indices of length `nnz`.
    pub col_idx: Vec<i32>,
    /// Matrix values of length `nnz`.
    pub values: Vec<f64>,
}

fn read_line_trimmed<R: BufRead>(reader: &mut R, buf: &mut String) -> Result<String, String> {
    buf.clear();
    let n = reader
        .read_line(buf)
        .map_err(|e| format!("I/O error reading Gmsh header: {e}"))?;
    if n == 0 {
        return Err("unexpected EOF while reading Gmsh file".to_owned());
    }
    Ok(buf.trim().to_owned())
}

fn read_exact_bytes<R: Read>(reader: &mut R, dst: &mut [u8]) -> Result<(), String> {
    reader
        .read_exact(dst)
        .map_err(|e| format!("unexpected EOF reading binary Gmsh payload: {e}"))
}

fn le_i32(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn le_f64(b: &[u8]) -> f64 {
    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Load a Gmsh v2.0 or v2.2 tetrahedral mesh (binary or ASCII), keeping only tetrahedra (`etype == 4`).
///
/// # Errors
/// Returns an error if the file cannot be opened, is not Gmsh v2 format, or contains invalid indices.
#[expect(clippy::too_many_lines, reason = "streaming binary + ASCII Gmsh v2 parser kept inline for clarity and zero overhead")]
pub fn load_gmsh2_tets(path: &Path) -> Result<TetMesh, String> {
    let file = File::open(path).map_err(|e| format!("failed opening '{}': {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut line = String::new();

    let hdr = read_line_trimmed(&mut reader, &mut line)?;
    if hdr != "$MeshFormat" {
        return Err(format!("expected '$MeshFormat', got '{hdr}'"));
    }
    let fmt = read_line_trimmed(&mut reader, &mut line)?;
    let fmt_parts: Vec<&str> = fmt.split_whitespace().collect();
    if fmt_parts.len() < 3 {
        return Err(format!("malformed $MeshFormat line: '{fmt}'"));
    }
    let is_binary = fmt_parts[1] == "1";
    if is_binary {
        let mut one_bytes = [0_u8; 4];
        read_exact_bytes(&mut reader, &mut one_bytes)?;
        if le_i32(&one_bytes) != 1 {
            return Err("unsupported big-endian binary Gmsh file".to_owned());
        }
        // Consume trailing newline after binary endian marker
        let _ = read_line_trimmed(&mut reader, &mut line);
    }
    loop {
        let s = read_line_trimmed(&mut reader, &mut line)?;
        if s == "$EndMeshFormat" {
            break;
        }
    }

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut id_map: Vec<u32> = Vec::new();
    let mut max_node_id: usize = 0;
    let mut dense_one_based = true;
    let mut tets: Vec<[u32; 4]> = Vec::new();
    let mut tags: Vec<u16> = Vec::new();

    // Scan sections until $Elements is done
    while let Ok(sec) = read_line_trimmed(&mut reader, &mut line) {
        if sec == "$Nodes" {
            let n_str = read_line_trimmed(&mut reader, &mut line)?;
            let n_nodes: usize = n_str
                .parse()
                .map_err(|e| format!("invalid node count '{n_str}': {e}"))?;
            nodes.reserve_exact(n_nodes);
            let mut raw_ids: Vec<u32> = Vec::with_capacity(n_nodes);

            if is_binary {
                let mut rec = [0_u8; 28];
                for i in 0..n_nodes {
                    read_exact_bytes(&mut reader, &mut rec)?;
                    let nid = u32::try_from(le_i32(&rec[0..4]))
                        .map_err(|_| "negative Gmsh node ID".to_owned())?;
                    let x = le_f64(&rec[4..12]);
                    let y = le_f64(&rec[12..20]);
                    let z = le_f64(&rec[20..28]);
                    let expected = u32::try_from(i + 1).unwrap_or(u32::MAX);
                    if nid != expected {
                        dense_one_based = false;
                    }
                    let nid_usize = usize::try_from(nid).unwrap_or(0);
                    if nid_usize > max_node_id {
                        max_node_id = nid_usize;
                    }
                    raw_ids.push(nid);
                    nodes.push([x, y, z]);
                }
            } else {
                for i in 0..n_nodes {
                    let row = read_line_trimmed(&mut reader, &mut line)?;
                    let mut it = row.split_whitespace();
                    let nid: u32 = it
                        .next()
                        .ok_or_else(|| "missing node id".to_owned())?
                        .parse()
                        .map_err(|e| format!("bad node id: {e}"))?;
                    let x: f64 = it
                        .next()
                        .ok_or_else(|| "missing node x".to_owned())?
                        .parse()
                        .map_err(|e| format!("bad node x: {e}"))?;
                    let y: f64 = it
                        .next()
                        .ok_or_else(|| "missing node y".to_owned())?
                        .parse()
                        .map_err(|e| format!("bad node y: {e}"))?;
                    let z: f64 = it
                        .next()
                        .ok_or_else(|| "missing node z".to_owned())?
                        .parse()
                        .map_err(|e| format!("bad node z: {e}"))?;
                    let expected = u32::try_from(i + 1).unwrap_or(u32::MAX);
                    if nid != expected {
                        dense_one_based = false;
                    }
                    let nid_usize = usize::try_from(nid).unwrap_or(0);
                    if nid_usize > max_node_id {
                        max_node_id = nid_usize;
                    }
                    raw_ids.push(nid);
                    nodes.push([x, y, z]);
                }
            }
            if !dense_one_based {
                id_map = vec![u32::MAX; max_node_id + 1];
                for (idx, &nid) in raw_ids.iter().enumerate() {
                    let idx_u32 = u32::try_from(idx).map_err(|_| "node count overflows u32".to_owned())?;
                    id_map[usize::try_from(nid).unwrap_or(0)] = idx_u32;
                }
            }
            loop {
                let s = read_line_trimmed(&mut reader, &mut line)?;
                if s == "$EndNodes" {
                    break;
                }
            }
        } else if sec == "$Elements" {
            let n_str = read_line_trimmed(&mut reader, &mut line)?;
            let n_el: usize = n_str
                .parse()
                .map_err(|e| format!("invalid element count '{n_str}': {e}"))?;

            let map_node = |raw_id: i32| -> Result<u32, String> {
                let nid = u32::try_from(raw_id).map_err(|_| format!("negative node id {raw_id}"))?;
                if dense_one_based {
                    nid.checked_sub(1)
                        .ok_or_else(|| "zero node id in 1-based Gmsh".to_owned())
                } else {
                    let pos = usize::try_from(nid).unwrap_or(usize::MAX);
                    let mapped = id_map.get(pos).copied().unwrap_or(u32::MAX);
                    if mapped == u32::MAX {
                        Err(format!("unknown node id {nid} in element"))
                    } else {
                        Ok(mapped)
                    }
                }
            };

            if is_binary {
                let mut seen = 0_usize;
                let mut hdr_bytes = [0_u8; 12];
                let mut chunk_buf: Vec<u8> = Vec::new();
                while seen < n_el {
                    read_exact_bytes(&mut reader, &mut hdr_bytes)?;
                    let etype = le_i32(&hdr_bytes[0..4]);
                    let ne = usize::try_from(le_i32(&hdr_bytes[4..8]))
                        .map_err(|_| "negative element block count".to_owned())?;
                    let ntags = usize::try_from(le_i32(&hdr_bytes[8..12]))
                        .map_err(|_| "negative tag count".to_owned())?;
                    let npe: usize = match etype {
                        1 => 2,
                        2 => 3,
                        3 | 4 => 4,
                        15 => 1,
                        other => return Err(format!("unsupported Gmsh element type {other}")),
                    };
                    let rec_bytes = (1 + ntags + npe) * 4;
                    let mut rem = ne;
                    if etype == 4 {
                        tets.reserve(ne);
                        tags.reserve(ne);
                    }
                    while rem > 0 {
                        let batch = rem.min(262_144);
                        chunk_buf.resize(batch * rec_bytes, 0);
                        read_exact_bytes(&mut reader, &mut chunk_buf)?;
                        if etype == 4 {
                            for b in 0..batch {
                                let off = b * rec_bytes;
                                let phys_tag = if ntags >= 1 {
                                    u16::try_from(le_i32(&chunk_buf[off + 4..off + 8]))
                                        .unwrap_or(0)
                                } else {
                                    0
                                };
                                let voff = off + (1 + ntags) * 4;
                                let v0 = map_node(le_i32(&chunk_buf[voff..voff + 4]))?;
                                let v1 = map_node(le_i32(&chunk_buf[voff + 4..voff + 8]))?;
                                let v2 = map_node(le_i32(&chunk_buf[voff + 8..voff + 12]))?;
                                let v3 = map_node(le_i32(&chunk_buf[voff + 12..voff + 16]))?;
                                tets.push([v0, v1, v2, v3]);
                                tags.push(phys_tag);
                            }
                        }
                        rem -= batch;
                    }
                    seen += ne;
                }
            } else {
                for _ in 0..n_el {
                    let row = read_line_trimmed(&mut reader, &mut line)?;
                    let toks: Vec<&str> = row.split_whitespace().collect();
                    if toks.len() < 4 {
                        continue;
                    }
                    let etype: i32 = toks[1].parse().unwrap_or(0);
                    if etype != 4 {
                        continue;
                    }
                    let ntags: usize = toks[2].parse().unwrap_or(0);
                    let phys_tag: u16 = if ntags >= 1 && toks.len() > 3 {
                        toks[3].parse().unwrap_or(0)
                    } else {
                        0
                    };
                    let vstart = 3 + ntags;
                    if toks.len() < vstart + 4 {
                        return Err("truncated ASCII tet element".to_owned());
                    }
                    let v0 = map_node(toks[vstart].parse().map_err(|e| format!("bad tet v0: {e}"))?)?;
                    let v1 = map_node(toks[vstart + 1].parse().map_err(|e| format!("bad tet v1: {e}"))?)?;
                    let v2 = map_node(toks[vstart + 2].parse().map_err(|e| format!("bad tet v2: {e}"))?)?;
                    let v3 = map_node(toks[vstart + 3].parse().map_err(|e| format!("bad tet v3: {e}"))?)?;
                    tets.push([v0, v1, v2, v3]);
                    tags.push(phys_tag);
                }
            }
            break;
        }
    }

    if nodes.is_empty() || tets.is_empty() {
        return Err(format!(
            "Gmsh file '{}' contained {} nodes and {} tetrahedra",
            path.display(),
            nodes.len(),
            tets.len()
        ));
    }
    Ok(TetMesh { nodes, tets, tags })
}

/// Compute exact P1 tetrahedral shape-function gradients and volume (`sigma * V * (grad_a . grad_b)`).
#[inline]
fn tet_p1_gradients_and_vol(p: [[f64; 3]; 4]) -> (f64, [[f64; 3]; 4]) {
    let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let e3 = [p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]];

    // Cross products give cofactors of E = [e1, e2, e3]
    let c1 = [
        e2[1] * e3[2] - e2[2] * e3[1],
        e2[2] * e3[0] - e2[0] * e3[2],
        e2[0] * e3[1] - e2[1] * e3[0],
    ];
    let c2 = [
        e3[1] * e1[2] - e3[2] * e1[1],
        e3[2] * e1[0] - e3[0] * e1[2],
        e3[0] * e1[1] - e3[1] * e1[0],
    ];
    let c3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];

    let det = e1[0] * c1[0] + e1[1] * c1[1] + e1[2] * c1[2];
    let vol = det.abs() / 6.0;
    if det.abs() < 1e-30 {
        return (0.0, [[0.0; 3]; 4]);
    }
    let inv_det = 1.0 / det;
    let g1 = [c1[0] * inv_det, c1[1] * inv_det, c1[2] * inv_det];
    let g2 = [c2[0] * inv_det, c2[1] * inv_det, c2[2] * inv_det];
    let g3 = [c3[0] * inv_det, c3[1] * inv_det, c3[2] * inv_det];
    let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
    (vol, [g0, g1, g2, g3])
}

/// Assemble exact P1 scalar-conductivity FEM stiffness matrix `K` in sorted CSR format.
///
/// Uses a lock-free vertex-to-tetrahedron CSR incidence graph and parallel row-slab assembly
/// so `34.66M`-tet meshes assemble in seconds within ~`2.4 GiB` RAM.
///
/// # Errors
/// Returns an error if any tetrahedron tag is missing from `sigma_by_tag` or `nnz` overflows `i32`.
#[expect(clippy::too_many_lines, reason = "two-pass lock-free parallel CSR stiffness assembly kept linear for auditability")]
pub fn assemble_p1_stiffness_csr(
    mesh: &TetMesh,
    sigma_by_tag: &BTreeMap<u16, f64>,
    n_threads: usize,
) -> Result<AssembledCsr, String> {
    let n = mesh.nodes.len();
    let n_tets = mesh.tets.len();
    if n == 0 || n_tets == 0 {
        return Err("cannot assemble stiffness matrix for empty mesh".to_owned());
    }

    // Build fast tag -> sigma lookup table
    let max_tag = mesh.tags.iter().copied().max().unwrap_or(0);
    let mut tag_sigma = vec![f64::NAN; usize::from(max_tag) + 1];
    for (&tag, &sig) in sigma_by_tag {
        if let Some(slot) = tag_sigma.get_mut(usize::from(tag)) {
            *slot = sig;
        }
    }
    for &t in &mesh.tags {
        if tag_sigma[usize::from(t)].is_nan() {
            return Err(format!("missing conductivity for physical tag {t}"));
        }
    }

    // 1. Build compact vertex -> incident tetrahedra CSR (4 * n_tets u32 entries)
    let mut v_counts = vec![0_u32; n];
    for tet in &mesh.tets {
        for &v in tet {
            v_counts[usize::try_from(v).unwrap_or(0)] += 1;
        }
    }
    let mut v_ptr = vec![0_usize; n + 1];
    for i in 0..n {
        v_ptr[i + 1] = v_ptr[i] + usize::try_from(v_counts[i]).unwrap_or(0);
    }
    let mut v_cursor = v_ptr[..n].to_vec();
    let mut v_tets = vec![0_u32; v_ptr[n]];
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let ti_u32 = u32::try_from(ti).map_err(|_| "tet count overflows u32".to_owned())?;
        for &v in tet {
            let vi = usize::try_from(v).unwrap_or(0);
            let pos = v_cursor[vi];
            v_tets[pos] = ti_u32;
            v_cursor[vi] = pos + 1;
        }
    }
    drop(v_counts);
    drop(v_cursor);

    let threads = n_threads.max(1).min(n);
    let chunk = n.div_ceil(threads);

    // 2. Parallel Pass 1: exact unique neighbor count per row -> exact `row_ptr`
    let mut row_lens = vec![0_u32; n];
    thread::scope(|s| {
        for (tid, len_slice) in row_lens.chunks_mut(chunk).enumerate() {
            let r_start = tid * chunk;
            let v_ptr_ref = &v_ptr;
            let v_tets_ref = &v_tets;
            let tets_ref = &mesh.tets;
            s.spawn(move || {
                let mut nbrs: Vec<u32> = Vec::with_capacity(64);
                for (offset, out_len) in len_slice.iter_mut().enumerate() {
                    let row = r_start + offset;
                    nbrs.clear();
                    for &ti in &v_tets_ref[v_ptr_ref[row]..v_ptr_ref[row + 1]] {
                        let tet = tets_ref[usize::try_from(ti).unwrap_or(0)];
                        nbrs.extend_from_slice(&tet);
                    }
                    nbrs.sort_unstable();
                    nbrs.dedup();
                    // Keep self-diagonal entry even for isolated nodes
                    if nbrs.is_empty() {
                        *out_len = 1;
                    } else {
                        *out_len = u32::try_from(nbrs.len()).unwrap_or(u32::MAX);
                    }
                }
            });
        }
    });

    let mut row_ptr_usize = vec![0_usize; n + 1];
    for i in 0..n {
        row_ptr_usize[i + 1] = row_ptr_usize[i] + usize::try_from(row_lens[i]).unwrap_or(0);
    }
    let nnz = row_ptr_usize[n];
    let _ = i32::try_from(nnz).map_err(|_| format!("CSR nnz={nnz} exceeds i32::MAX for AMGX"))?;
    let row_ptr: Vec<i32> = row_ptr_usize
        .iter()
        .map(|&v| i32::try_from(v).unwrap_or(i32::MAX))
        .collect();
    drop(row_lens);

    // 3. Parallel Pass 2: assemble exact sorted `col_idx` and FP64 `values` directly per slab
    let mut col_idx = vec![0_i32; nnz];
    let mut values = vec![0.0_f64; nnz];

    // Partition output slices along exact row boundaries for zero-copy disjoint mutable borrows
    let mut col_slabs: Vec<(usize, usize, &mut [i32], &mut [f64])> = Vec::with_capacity(threads);
    let mut rem_cols = col_idx.as_mut_slice();
    let mut rem_vals = values.as_mut_slice();
    for tid in 0..threads {
        let r0 = tid * chunk;
        if r0 >= n {
            break;
        }
        let r1 = (r0 + chunk).min(n);
        let slab_nnz = row_ptr_usize[r1] - row_ptr_usize[r0];
        let (c_head, c_tail) = rem_cols.split_at_mut(slab_nnz);
        let (v_head, v_tail) = rem_vals.split_at_mut(slab_nnz);
        rem_cols = c_tail;
        rem_vals = v_tail;
        col_slabs.push((r0, r1, c_head, v_head));
    }

    thread::scope(|s| {
        for (r0, r1, c_slab, v_slab) in col_slabs {
            let base_off = row_ptr_usize[r0];
            let rp_ref = &row_ptr_usize;
            let v_ptr_ref = &v_ptr;
            let v_tets_ref = &v_tets;
            let nodes_ref = &mesh.nodes;
            let tets_ref = &mesh.tets;
            let tags_ref = &mesh.tags;
            let sig_ref = &tag_sigma;
            s.spawn(move || {
                let mut nbrs: Vec<u32> = Vec::with_capacity(64);
                for row in r0..r1 {
                    let row_u32 = u32::try_from(row).unwrap_or(0);
                    let dst_a = rp_ref[row] - base_off;
                    let dst_b = rp_ref[row + 1] - base_off;
                    let row_cols = &mut c_slab[dst_a..dst_b];
                    let row_vals = &mut v_slab[dst_a..dst_b];

                    let inc = &v_tets_ref[v_ptr_ref[row]..v_ptr_ref[row + 1]];
                    if inc.is_empty() {
                        row_cols[0] = i32::try_from(row).unwrap_or(0);
                        row_vals[0] = 1.0;
                        continue;
                    }
                    nbrs.clear();
                    for &ti in inc {
                        let tet = tets_ref[usize::try_from(ti).unwrap_or(0)];
                        nbrs.extend_from_slice(&tet);
                    }
                    nbrs.sort_unstable();
                    nbrs.dedup();
                    for (k, &nb) in nbrs.iter().enumerate() {
                        row_cols[k] = i32::try_from(nb).unwrap_or(0);
                        row_vals[k] = 0.0;
                    }

                    for &ti in inc {
                        let ti_u = usize::try_from(ti).unwrap_or(0);
                        let tet = tets_ref[ti_u];
                        let sigma = sig_ref[usize::from(tags_ref[ti_u])];
                        let p = [
                            nodes_ref[usize::try_from(tet[0]).unwrap_or(0)],
                            nodes_ref[usize::try_from(tet[1]).unwrap_or(0)],
                            nodes_ref[usize::try_from(tet[2]).unwrap_or(0)],
                            nodes_ref[usize::try_from(tet[3]).unwrap_or(0)],
                        ];
                        let (vol, grads) = tet_p1_gradients_and_vol(p);
                        if vol <= 0.0 {
                            continue;
                        }
                        let local_i = if tet[0] == row_u32 {
                            0
                        } else if tet[1] == row_u32 {
                            1
                        } else if tet[2] == row_u32 {
                            2
                        } else {
                            3
                        };
                        let gi = grads[local_i];
                        let sv = sigma * vol;
                        for b in 0..4 {
                            let gb = grads[b];
                            let contrib = sv * (gi[0] * gb[0] + gi[1] * gb[1] + gi[2] * gb[2]);
                            if let Ok(pos) = nbrs.binary_search(&tet[b]) {
                                row_vals[pos] += contrib;
                            }
                        }
                    }
                }
            });
        }
    });

    Ok(AssembledCsr {
        n,
        row_ptr,
        col_idx,
        values,
    })
}

/// Select `n_elec` well-spread outer upper-scalp vertices on a tetrahedral head mesh.
///
/// Uses a fast geometric upper-cap radial extremum shell (zero boundary-face hash memory),
/// placing a Fibonacci upper hemisphere of `n_elec` sensors on the outermost scalp vertices.
pub fn select_scalp_cap_vertices(mesh: &TetMesh, n_elec: usize) -> Vec<usize> {
    let n = mesh.nodes.len();
    if n == 0 || n_elec == 0 {
        return Vec::new();
    }
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    for p in &mesh.nodes {
        cx += p[0];
        cy += p[1];
        cz += p[2];
    }
    let inv_n = 1.0 / f64::from(u32::try_from(n).unwrap_or(1));
    cx *= inv_n;
    cy *= inv_n;
    cz *= inv_n;

    // Generate `n_elec` target directions on upper hemisphere (z in [-0.15, 1.0])
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut dirs: Vec<[f64; 3]> = Vec::with_capacity(n_elec);
    let denom = f64::from(u32::try_from(n_elec).unwrap_or(1));
    for k in 0..n_elec {
        let kf = f64::from(u32::try_from(k).unwrap_or(0));
        let z = 1.0 - 1.15 * (kf + 0.5) / denom;
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * kf;
        dirs.push([r_xy * theta.cos(), r_xy * theta.sin(), z]);
    }

    // For each target direction, pick the outermost vertex inside a tight cone (dot > 0.985)
    let mut best_r = vec![-1.0_f64; n_elec];
    let mut best_v = vec![0_usize; n_elec];
    for (vi, p) in mesh.nodes.iter().enumerate() {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let dz = p[2] - cz;
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r < 1e-6 || dz < -0.25 * r {
            continue;
        }
        let ux = dx / r;
        let uy = dy / r;
        let uz = dz / r;
        for (di, d) in dirs.iter().enumerate() {
            let dot = ux * d[0] + uy * d[1] + uz * d[2];
            if dot > 0.985 && r > best_r[di] {
                best_r[di] = r;
                best_v[di] = vi;
            }
        }
    }
    best_v
}

/// Matrix-free parallel P1 tissue stiffness matvec `y = scale * K^(target_tag) * x`.
///
/// Exact to floating-point associativity against `spmv_csr_parallel` on the assembled unit tissue
/// stiffness matrix while eliminating `O(n_tissues * nnz)` CSR memory (`~11 GiB` saved on `34.66M`-tet
/// meshes). Uses at most `8` worker accumulators so transient memory remains bounded (`<= 384 MiB`).
///
/// # Panics
/// Panics if `x.len() < mesh.nodes.len()` or if an internal worker thread panics.
#[must_use]
pub fn spmv_p1_tissue_parallel(
    mesh: &TetMesh,
    target_tag: u16,
    x: &[f64],
    scale: f64,
    n_threads: usize,
) -> Vec<f64> {
    let n_nodes = mesh.nodes.len();
    let n_tets = mesh.tets.len();
    if n_nodes == 0 || n_tets == 0 || scale == 0.0 {
        return vec![0.0_f64; n_nodes];
    }
    assert!(x.len() >= n_nodes, "input vector shorter than mesh.nodes");

    let workers = n_threads.clamp(1, 8).min(n_tets);
    let chunk = n_tets.div_ceil(workers);
    let parts: Vec<Vec<f64>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk;
            if start >= n_tets {
                break;
            }
            let end = (start + chunk).min(n_tets);
            handles.push(s.spawn(move || {
                let mut acc = vec![0.0_f64; n_nodes];
                for tid in start..end {
                    if mesh.tags[tid] != target_tag {
                        continue;
                    }
                    let tv = mesh.tets[tid];
                    let v0 = usize::try_from(tv[0]).unwrap_or(0);
                    let v1 = usize::try_from(tv[1]).unwrap_or(0);
                    let v2 = usize::try_from(tv[2]).unwrap_or(0);
                    let v3 = usize::try_from(tv[3]).unwrap_or(0);
                    let (vol, grads) = tet_p1_gradients_and_vol([
                        mesh.nodes[v0],
                        mesh.nodes[v1],
                        mesh.nodes[v2],
                        mesh.nodes[v3],
                    ]);
                    if vol <= 0.0 {
                        continue;
                    }
                    let xv = [x[v0], x[v1], x[v2], x[v3]];
                    let gx = xv[0] * grads[0][0]
                        + xv[1] * grads[1][0]
                        + xv[2] * grads[2][0]
                        + xv[3] * grads[3][0];
                    let gy = xv[0] * grads[0][1]
                        + xv[1] * grads[1][1]
                        + xv[2] * grads[2][1]
                        + xv[3] * grads[3][1];
                    let gz = xv[0] * grads[0][2]
                        + xv[1] * grads[1][2]
                        + xv[2] * grads[2][2]
                        + xv[3] * grads[3][2];
                    let sv = scale * vol;
                    acc[v0] += sv * (grads[0][0] * gx + grads[0][1] * gy + grads[0][2] * gz);
                    acc[v1] += sv * (grads[1][0] * gx + grads[1][1] * gy + grads[1][2] * gz);
                    acc[v2] += sv * (grads[2][0] * gx + grads[2][1] * gy + grads[2][2] * gz);
                    acc[v3] += sv * (grads[3][0] * gx + grads[3][1] * gy + grads[3][2] * gz);
                }
                acc
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("spmv_p1_tissue worker panicked"))
            .collect()
    });

    let mut iter = parts.into_iter();
    let Some(mut out) = iter.next() else {
        return vec![0.0_f64; n_nodes];
    };
    for part in iter {
        for (dst, &val) in out.iter_mut().zip(&part) {
            *dst += val;
        }
    }
    out
}

/// Matrix-free single-pass parallel P1 Galerkin projection of ALL compartment unit stiffness
/// matrices into an orthonormal basis `V` (`r` columns of length `n_nodes`), with DOF `0` pinned
/// identically to `pin_first_dof_csr(&K_c, 0.0)`.
///
/// Computes `K_r^{(c)} = (P_0 V)^T K^{(c)} (P_0 V)` for all `tags_sorted` in ONE pass over
/// `mesh.tets`, returning a flat `[n_tags * r * r]` vector indexed as `((c_idx * r + i) * r + j)`.
/// Eliminates all `O(n_tags * nnz)` unit CSR allocations (`~11.5 GiB` saved on `34.66M`-tet meshes)
/// and uses only `O(n_tags * r^2)` (`~16 KiB`) per worker thread!
///
/// # Panics
/// Panics if any basis column is shorter than `mesh.nodes.len()` or if a worker thread panics.
#[must_use]
pub fn project_p1_all_tissues_into_basis_parallel(
    mesh: &TetMesh,
    tags_sorted: &[u16],
    basis: &[Vec<f64>],
    n_threads: usize,
) -> Vec<f64> {
    let (n_tags, r, n_nodes, n_tets) = (tags_sorted.len(), basis.len(), mesh.nodes.len(), mesh.tets.len());
    if n_tags == 0 || r == 0 || n_nodes == 0 || n_tets == 0 {
        return vec![0.0_f64; n_tags * r * r];
    }
    for (k, col) in basis.iter().enumerate() {
        assert!(col.len() >= n_nodes, "basis column {k} shorter than mesh.nodes");
    }

    let max_tag = tags_sorted.iter().copied().max().unwrap_or(0);
    let mut tag_lut = vec![usize::MAX; usize::from(max_tag) + 1];
    for (idx, &tg) in tags_sorted.iter().enumerate() {
        tag_lut[usize::from(tg)] = idx;
    }

    let workers = n_threads.clamp(1, 16).min(n_tets);
    let chunk = n_tets.div_ceil(workers);
    let lut_ref = &tag_lut;
    let parts: Vec<Vec<f64>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk;
            if start >= n_tets {
                break;
            }
            let end = (start + chunk).min(n_tets);
            handles.push(s.spawn(move || {
                let mut acc = vec![0.0_f64; n_tags * r * r];
                let (mut gx, mut gy, mut gz) = (vec![0.0_f64; r], vec![0.0_f64; r], vec![0.0_f64; r]);
                for tid in start..end {
                    let tg = usize::from(mesh.tags[tid]);
                    let c_idx = lut_ref.get(tg).copied().unwrap_or(usize::MAX);
                    if c_idx == usize::MAX {
                        continue;
                    }
                    let tv = mesh.tets[tid];
                    let vs = [
                        usize::try_from(tv[0]).unwrap_or(0),
                        usize::try_from(tv[1]).unwrap_or(0),
                        usize::try_from(tv[2]).unwrap_or(0),
                        usize::try_from(tv[3]).unwrap_or(0),
                    ];
                    let (vol, grads) = tet_p1_gradients_and_vol([
                        mesh.nodes[vs[0]],
                        mesh.nodes[vs[1]],
                        mesh.nodes[vs[2]],
                        mesh.nodes[vs[3]],
                    ]);
                    if vol <= 0.0 {
                        continue;
                    }
                    for k in 0..r {
                        let bk = &basis[k];
                        let xv = vs.map(|v| if v == 0 { 0.0 } else { bk[v] });
                        gx[k] = xv[0] * grads[0][0] + xv[1] * grads[1][0] + xv[2] * grads[2][0] + xv[3] * grads[3][0];
                        gy[k] = xv[0] * grads[0][1] + xv[1] * grads[1][1] + xv[2] * grads[2][1] + xv[3] * grads[3][1];
                        gz[k] = xv[0] * grads[0][2] + xv[1] * grads[1][2] + xv[2] * grads[2][2] + xv[3] * grads[3][2];
                    }
                    let c_off = c_idx * r * r;
                    for i in 0..r {
                        let row_off = c_off + i * r;
                        for j in i..r {
                            acc[row_off + j] += vol * (gx[i] * gx[j] + gy[i] * gy[j] + gz[i] * gz[j]);
                        }
                    }
                }
                acc
            }));
        }
        handles.into_iter().map(|h| h.join().expect("project_p1_all_tissues worker panicked")).collect()
    });

    let mut out = vec![0.0_f64; n_tags * r * r];
    for part in parts {
        for (dst, &val) in out.iter_mut().zip(&part) {
            *dst += val;
        }
    }
    for c_idx in 0..n_tags {
        let c_off = c_idx * r * r;
        for i in 0..r {
            for j in (i + 1)..r {
                out[c_off + j * r + i] = out[c_off + i * r + j];
            }
        }
    }
    out
}

/// Matrix-free parallel P1 stiffness `SpMV` `y = K_pinned(sigmas) * x` with DOF `0` pinned
/// identically to `pin_first_dof_csr(&K(sigmas), fixed_entry)`.
///
/// # Panics
/// Panics if `x.len() < mesh.nodes.len()` or if a worker thread panics.
#[must_use]
pub fn spmv_p1_pinned_parallel(
    mesh: &TetMesh,
    sigmas: &BTreeMap<u16, f64>,
    x: &[f64],
    fixed_entry: f64,
    n_threads: usize,
) -> Vec<f64> {
    let (n_nodes, n_tets) = (mesh.nodes.len(), mesh.tets.len());
    if n_nodes == 0 {
        return Vec::new();
    }
    assert!(x.len() >= n_nodes, "input vector shorter than mesh.nodes");
    if n_tets == 0 {
        let mut out = vec![0.0_f64; n_nodes];
        out[0] = fixed_entry * x[0];
        return out;
    }

    let max_tag = sigmas.keys().copied().max().unwrap_or(0);
    let mut sig_lut = vec![0.0_f64; usize::from(max_tag) + 1];
    for (&tg, &sv) in sigmas {
        sig_lut[usize::from(tg)] = sv;
    }

    let workers = n_threads.clamp(1, 8).min(n_tets);
    let chunk = n_tets.div_ceil(workers);
    let lut_ref = &sig_lut;
    let parts: Vec<Vec<f64>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk;
            if start >= n_tets {
                break;
            }
            let end = (start + chunk).min(n_tets);
            handles.push(s.spawn(move || {
                let mut acc = vec![0.0_f64; n_nodes];
                for tid in start..end {
                    let sigma = lut_ref.get(usize::from(mesh.tags[tid])).copied().unwrap_or(0.0);
                    if sigma == 0.0 {
                        continue;
                    }
                    let tv = mesh.tets[tid];
                    let vs = [
                        usize::try_from(tv[0]).unwrap_or(0),
                        usize::try_from(tv[1]).unwrap_or(0),
                        usize::try_from(tv[2]).unwrap_or(0),
                        usize::try_from(tv[3]).unwrap_or(0),
                    ];
                    let (vol, grads) = tet_p1_gradients_and_vol([
                        mesh.nodes[vs[0]],
                        mesh.nodes[vs[1]],
                        mesh.nodes[vs[2]],
                        mesh.nodes[vs[3]],
                    ]);
                    if vol <= 0.0 {
                        continue;
                    }
                    let xv = vs.map(|v| if v == 0 { 0.0 } else { x[v] });
                    let gx = xv[0] * grads[0][0] + xv[1] * grads[1][0] + xv[2] * grads[2][0] + xv[3] * grads[3][0];
                    let gy = xv[0] * grads[0][1] + xv[1] * grads[1][1] + xv[2] * grads[2][1] + xv[3] * grads[3][1];
                    let gz = xv[0] * grads[0][2] + xv[1] * grads[1][2] + xv[2] * grads[2][2] + xv[3] * grads[3][2];
                    let sv = sigma * vol;
                    for (m, &vm) in vs.iter().enumerate() {
                        if vm != 0 {
                            acc[vm] += sv * (grads[m][0] * gx + grads[m][1] * gy + grads[m][2] * gz);
                        }
                    }
                }
                acc
            }));
        }
        handles.into_iter().map(|h| h.join().expect("spmv_p1_pinned worker panicked")).collect()
    });

    let mut iter = parts.into_iter();
    let Some(mut out) = iter.next() else {
        return vec![0.0_f64; n_nodes];
    };
    for part in iter {
        for (dst, &val) in out.iter_mut().zip(&part) {
            *dst += val;
        }
    }
    out[0] = fixed_entry * x[0];
    out
}

/// Compact symmetric `3x3` conductivity tensor stored in upper-triangular order
/// `[sxx, sxy, sxz, syy, syz, szz]`.
pub type SymTensor3 = [f64; 6];

/// Orthogonal projection mode for uniaxial anisotropic conductivity tensors
/// `Sigma_T = lam_par * (d d^T) + lam_perp * (I - d d^T)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnisoMode {
    /// Parallel fiber component `P_par = d d^T` (coefficient `lam_par`).
    Parallel,
    /// Transverse isotropic-plane component `P_perp = I - d d^T` (coefficient `lam_perp`).
    Transverse,
}

/// Construct an isotropic symmetric `3x3` tensor `sigma * I_3`.
#[must_use]
pub const fn sym_tensor_isotropic(sigma: f64) -> SymTensor3 {
    [sigma, 0.0, 0.0, sigma, 0.0, sigma]
}

/// Construct a uniaxial symmetric `3x3` conductivity tensor
/// `Sigma = lam_par * (d d^T) + lam_perp * (I - d d^T)` from a fiber direction `dir`.
///
/// If `dir` has near-zero norm (`< 1e-12`), falls back to the trace-equivalent isotropic tensor
/// `((lam_par + 2 * lam_perp) / 3) * I_3`.
#[must_use]
pub fn sym_tensor_uniaxial(dir: [f64; 3], lam_par: f64, lam_perp: f64) -> SymTensor3 {
    let n2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if n2 < 1e-24 {
        let iso = (lam_par + 2.0 * lam_perp) / 3.0;
        return sym_tensor_isotropic(iso);
    }
    let inv_n = 1.0 / n2.sqrt();
    let ux = dir[0] * inv_n;
    let uy = dir[1] * inv_n;
    let uz = dir[2] * inv_n;
    let diff = lam_par - lam_perp;
    [
        lam_perp + diff * ux * ux,
        diff * ux * uy,
        diff * ux * uz,
        lam_perp + diff * uy * uy,
        diff * uy * uz,
        lam_perp + diff * uz * uz,
    ]
}

/// Verify via Sylvester's criterion that `tensor - min_eig_tol * I_3` is strictly positive definite.
#[must_use]
pub fn sym_tensor_is_spd(tensor: SymTensor3, min_eig_tol: f64) -> bool {
    let sxx = tensor[0] - min_eig_tol;
    let sxy = tensor[1];
    let sxz = tensor[2];
    let syy = tensor[3] - min_eig_tol;
    let syz = tensor[4];
    let szz = tensor[5] - min_eig_tol;
    if !(sxx.is_finite()
        && sxy.is_finite()
        && sxz.is_finite()
        && syy.is_finite()
        && syz.is_finite()
        && szz.is_finite())
    {
        return false;
    }
    let m1 = sxx;
    let m2 = sxx * syy - sxy * sxy;
    let m3 = sxx * (syy * szz - syz * syz)
        - sxy * (sxy * szz - sxz * syz)
        + sxz * (sxy * syz - sxz * syy);
    m1 > 0.0 && m2 > 0.0 && m3 > 0.0
}

/// Multiply symmetric `3x3` tensor `t = [sxx, sxy, sxz, syy, syz, szz]` by vector `g`.
#[must_use]
pub fn sym_tensor_matvec(t: SymTensor3, g: [f64; 3]) -> [f64; 3] {
    [
        t[0] * g[0] + t[1] * g[1] + t[2] * g[2],
        t[1] * g[0] + t[3] * g[1] + t[4] * g[2],
        t[2] * g[0] + t[4] * g[1] + t[5] * g[2],
    ]
}

/// Assemble the global P1 tetrahedral FEM stiffness matrix `K(S) = sum_T V_T G_T^T S_T G_T`
/// for arbitrary per-element symmetric `3x3` SPD conductivity tensors (matching
/// `EegOpenProblems.AnisotropicTensorFem.anisoStiffness`).
///
/// # Errors
/// Returns an error if `mesh` is empty, `tensors.len() != mesh.tets.len()`, any tensor fails
/// strict SPD validation, or CSR `nnz` overflows `i32`.
#[expect(clippy::too_many_lines, reason = "zero-lock two-pass parallel CSR assembly kept inline for cache efficiency")]
pub fn assemble_p1_anisotropic_stiffness_csr(
    mesh: &TetMesh,
    tensors: &[SymTensor3],
    n_threads: usize,
) -> Result<AssembledCsr, String> {
    let n = mesh.nodes.len();
    if n == 0 || mesh.tets.is_empty() {
        return Err("empty tetrahedral mesh".to_owned());
    }
    if tensors.len() != mesh.tets.len() {
        return Err(format!(
            "tensor count {} does not match tet count {}",
            tensors.len(),
            mesh.tets.len()
        ));
    }
    for (ti, &t) in tensors.iter().enumerate() {
        if !sym_tensor_is_spd(t, 0.0) {
            return Err(format!("non-SPD conductivity tensor at tet {ti}: {t:?}"));
        }
    }

    let mut v_counts = vec![0_u32; n];
    for tet in &mesh.tets {
        for &v in tet {
            v_counts[usize::try_from(v).unwrap_or(0)] += 1;
        }
    }
    let mut v_ptr = vec![0_usize; n + 1];
    for i in 0..n {
        v_ptr[i + 1] = v_ptr[i] + usize::try_from(v_counts[i]).unwrap_or(0);
    }
    let mut v_cursor = v_ptr[..n].to_vec();
    let mut v_tets = vec![0_u32; v_ptr[n]];
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let ti_u32 = u32::try_from(ti).map_err(|_| "tet count overflows u32".to_owned())?;
        for &v in tet {
            let vi = usize::try_from(v).unwrap_or(0);
            let pos = v_cursor[vi];
            v_tets[pos] = ti_u32;
            v_cursor[vi] = pos + 1;
        }
    }
    drop(v_counts);
    drop(v_cursor);

    let threads = n_threads.max(1).min(n);
    let chunk = n.div_ceil(threads);

    let mut row_lens = vec![0_u32; n];
    thread::scope(|s| {
        for (tid, len_slice) in row_lens.chunks_mut(chunk).enumerate() {
            let r_start = tid * chunk;
            let v_ptr_ref = &v_ptr;
            let v_tets_ref = &v_tets;
            let tets_ref = &mesh.tets;
            s.spawn(move || {
                let mut nbrs: Vec<u32> = Vec::with_capacity(64);
                for (offset, out_len) in len_slice.iter_mut().enumerate() {
                    let row = r_start + offset;
                    nbrs.clear();
                    for &ti in &v_tets_ref[v_ptr_ref[row]..v_ptr_ref[row + 1]] {
                        let tet = tets_ref[usize::try_from(ti).unwrap_or(0)];
                        nbrs.extend_from_slice(&tet);
                    }
                    nbrs.sort_unstable();
                    nbrs.dedup();
                    *out_len = if nbrs.is_empty() {
                        1
                    } else {
                        u32::try_from(nbrs.len()).unwrap_or(u32::MAX)
                    };
                }
            });
        }
    });

    let mut row_ptr_usize = vec![0_usize; n + 1];
    for i in 0..n {
        row_ptr_usize[i + 1] = row_ptr_usize[i] + usize::try_from(row_lens[i]).unwrap_or(0);
    }
    let nnz = row_ptr_usize[n];
    let _ = i32::try_from(nnz).map_err(|_| format!("CSR nnz={nnz} exceeds i32::MAX for AMGX"))?;
    let row_ptr: Vec<i32> = row_ptr_usize
        .iter()
        .map(|&v| i32::try_from(v).unwrap_or(i32::MAX))
        .collect();
    drop(row_lens);

    let mut col_idx = vec![0_i32; nnz];
    let mut values = vec![0.0_f64; nnz];

    let mut col_slabs: Vec<(usize, usize, &mut [i32], &mut [f64])> = Vec::with_capacity(threads);
    let mut rem_cols = col_idx.as_mut_slice();
    let mut rem_vals = values.as_mut_slice();
    for tid in 0..threads {
        let r0 = tid * chunk;
        if r0 >= n {
            break;
        }
        let r1 = (r0 + chunk).min(n);
        let slab_nnz = row_ptr_usize[r1] - row_ptr_usize[r0];
        let (c_head, c_tail) = rem_cols.split_at_mut(slab_nnz);
        let (v_head, v_tail) = rem_vals.split_at_mut(slab_nnz);
        rem_cols = c_tail;
        rem_vals = v_tail;
        col_slabs.push((r0, r1, c_head, v_head));
    }

    thread::scope(|s| {
        for (r0, r1, c_slab, v_slab) in col_slabs {
            let base_off = row_ptr_usize[r0];
            let rp_ref = &row_ptr_usize;
            let v_ptr_ref = &v_ptr;
            let v_tets_ref = &v_tets;
            let nodes_ref = &mesh.nodes;
            let tets_ref = &mesh.tets;
            s.spawn(move || {
                let mut nbrs: Vec<u32> = Vec::with_capacity(64);
                for row in r0..r1 {
                    let row_u32 = u32::try_from(row).unwrap_or(0);
                    let dst_a = rp_ref[row] - base_off;
                    let dst_b = rp_ref[row + 1] - base_off;
                    let row_cols = &mut c_slab[dst_a..dst_b];
                    let row_vals = &mut v_slab[dst_a..dst_b];

                    let inc = &v_tets_ref[v_ptr_ref[row]..v_ptr_ref[row + 1]];
                    if inc.is_empty() {
                        row_cols[0] = i32::try_from(row).unwrap_or(0);
                        row_vals[0] = 1.0;
                        continue;
                    }
                    nbrs.clear();
                    for &ti in inc {
                        let tet = tets_ref[usize::try_from(ti).unwrap_or(0)];
                        nbrs.extend_from_slice(&tet);
                    }
                    nbrs.sort_unstable();
                    nbrs.dedup();
                    for (k, &nb) in nbrs.iter().enumerate() {
                        row_cols[k] = i32::try_from(nb).unwrap_or(0);
                        row_vals[k] = 0.0;
                    }

                    for &ti in inc {
                        let ti_u = usize::try_from(ti).unwrap_or(0);
                        let tet = tets_ref[ti_u];
                        let p = [
                            nodes_ref[usize::try_from(tet[0]).unwrap_or(0)],
                            nodes_ref[usize::try_from(tet[1]).unwrap_or(0)],
                            nodes_ref[usize::try_from(tet[2]).unwrap_or(0)],
                            nodes_ref[usize::try_from(tet[3]).unwrap_or(0)],
                        ];
                        let (vol, grads) = tet_p1_gradients_and_vol(p);
                        if vol <= 0.0 {
                            continue;
                        }
                        let local_i = if tet[0] == row_u32 {
                            0
                        } else if tet[1] == row_u32 {
                            1
                        } else if tet[2] == row_u32 {
                            2
                        } else {
                            3
                        };
                        let s_gi = sym_tensor_matvec(tensors[ti_u], grads[local_i]);
                        for b in 0..4 {
                            let gb = grads[b];
                            let contrib =
                                vol * (s_gi[0] * gb[0] + s_gi[1] * gb[1] + s_gi[2] * gb[2]);
                            if let Ok(pos) = nbrs.binary_search(&tet[b]) {
                                row_vals[pos] += contrib;
                            }
                        }
                    }
                }
            });
        }
    });

    Ok(AssembledCsr {
        n,
        row_ptr,
        col_idx,
        values,
    })
}

/// Matrix-free parallel `SpMV` for uniaxial anisotropic fiber modes on compartment `target_tag`:
/// - `AnisoMode::Parallel`: `y = scale * sum_{T in tag} V_T G_T^T (d_T d_T^T) G_T x`
/// - `AnisoMode::Transverse`: `y = scale * sum_{T in tag} V_T G_T^T (I - d_T d_T^T) G_T x`
///
/// Enables zero-setup matrix-free discrete adjoints `dT/d(ln lam_par)` and `dT/d(ln lam_perp)`
/// with zero extra CSR memory.
///
/// # Panics
/// Panics if `x.len() < mesh.nodes.len()`, `fiber_dirs.len() < mesh.tets.len()`, or a worker panics.
#[must_use]
pub fn spmv_p1_anisotropic_mode_parallel(
    mesh: &TetMesh,
    target_tag: u16,
    fiber_dirs: &[[f64; 3]],
    mode: AnisoMode,
    x: &[f64],
    scale: f64,
    n_threads: usize,
) -> Vec<f64> {
    let n_nodes = mesh.nodes.len();
    let n_tets = mesh.tets.len();
    if n_nodes == 0 || n_tets == 0 || scale == 0.0 {
        return vec![0.0_f64; n_nodes];
    }
    assert!(x.len() >= n_nodes, "input vector shorter than mesh.nodes");
    assert!(fiber_dirs.len() >= n_tets, "fiber_dirs shorter than mesh.tets");

    let workers = n_threads.clamp(1, 8).min(n_tets);
    let chunk = n_tets.div_ceil(workers);
    let parts: Vec<Vec<f64>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk;
            if start >= n_tets {
                break;
            }
            let end = (start + chunk).min(n_tets);
            handles.push(s.spawn(move || {
                let mut acc = vec![0.0_f64; n_nodes];
                for (tid, &d) in fiber_dirs.iter().enumerate().take(end).skip(start) {
                    if mesh.tags[tid] != target_tag {
                        continue;
                    }
                    let tv = mesh.tets[tid];
                    let vs = [
                        usize::try_from(tv[0]).unwrap_or(0),
                        usize::try_from(tv[1]).unwrap_or(0),
                        usize::try_from(tv[2]).unwrap_or(0),
                        usize::try_from(tv[3]).unwrap_or(0),
                    ];
                    let (vol, grads) = tet_p1_gradients_and_vol([
                        mesh.nodes[vs[0]],
                        mesh.nodes[vs[1]],
                        mesh.nodes[vs[2]],
                        mesh.nodes[vs[3]],
                    ]);
                    if vol <= 0.0 {
                        continue;
                    }
                    let xv = [x[vs[0]], x[vs[1]], x[vs[2]], x[vs[3]]];
                    let g = [
                        xv[0] * grads[0][0] + xv[1] * grads[1][0] + xv[2] * grads[2][0] + xv[3] * grads[3][0],
                        xv[0] * grads[0][1] + xv[1] * grads[1][1] + xv[2] * grads[2][1] + xv[3] * grads[3][1],
                        xv[0] * grads[0][2] + xv[1] * grads[1][2] + xv[2] * grads[2][2] + xv[3] * grads[3][2],
                    ];
                    let n2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let sg = if n2 < 1e-24 {
                        match mode {
                            AnisoMode::Parallel => [g[0] / 3.0, g[1] / 3.0, g[2] / 3.0],
                            AnisoMode::Transverse => [g[0] * (2.0 / 3.0), g[1] * (2.0 / 3.0), g[2] * (2.0 / 3.0)],
                        }
                    } else {
                        let inv_n = 1.0 / n2.sqrt();
                        let u = [d[0] * inv_n, d[1] * inv_n, d[2] * inv_n];
                        let proj = u[0] * g[0] + u[1] * g[1] + u[2] * g[2];
                        match mode {
                            AnisoMode::Parallel => [proj * u[0], proj * u[1], proj * u[2]],
                            AnisoMode::Transverse => [
                                g[0] - proj * u[0],
                                g[1] - proj * u[1],
                                g[2] - proj * u[2],
                            ],
                        }
                    };
                    let sv = scale * vol;
                    for (m, &vm) in vs.iter().enumerate() {
                        acc[vm] += sv * (grads[m][0] * sg[0] + grads[m][1] * sg[1] + grads[m][2] * sg[2]);
                    }
                }
                acc
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("spmv_p1_anisotropic_mode worker panicked"))
            .collect()
    });

    let mut iter = parts.into_iter();
    let Some(mut out) = iter.next() else {
        return vec![0.0_f64; n_nodes];
    };
    for part in iter {
        for (dst, &val) in out.iter_mut().zip(&part) {
            *dst += val;
        }
    }
    out
}

/// Matrix-free single-pass Galerkin projection `(P_0 V)^T K_aniso^{(mode)} (P_0 V)` for uniaxial
/// anisotropic mode `Parallel` or `Transverse` on `target_tag`, matching
/// `EegOpenProblems.AnisotropicTensorFem.aniso_affine_pod_projection`.
///
/// # Panics
/// Panics if any basis column is shorter than `mesh.nodes.len()`, `fiber_dirs.len() < mesh.tets.len()`,
/// or a worker thread panics.
#[must_use]
pub fn project_p1_anisotropic_mode_into_basis_parallel(
    mesh: &TetMesh,
    target_tag: u16,
    fiber_dirs: &[[f64; 3]],
    mode: AnisoMode,
    basis: &[Vec<f64>],
    n_threads: usize,
) -> Vec<f64> {
    let (r, n_nodes, n_tets) = (basis.len(), mesh.nodes.len(), mesh.tets.len());
    if r == 0 || n_nodes == 0 || n_tets == 0 {
        return vec![0.0_f64; r * r];
    }
    for (k, col) in basis.iter().enumerate() {
        assert!(col.len() >= n_nodes, "basis column {k} shorter than mesh.nodes");
    }
    assert!(fiber_dirs.len() >= n_tets, "fiber_dirs shorter than mesh.tets");

    let workers = n_threads.clamp(1, 16).min(n_tets);
    let chunk = n_tets.div_ceil(workers);
    let parts: Vec<Vec<f64>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk;
            if start >= n_tets {
                break;
            }
            let end = (start + chunk).min(n_tets);
            handles.push(s.spawn(move || {
                let mut acc = vec![0.0_f64; r * r];
                let (mut gx, mut gy, mut gz) = (vec![0.0_f64; r], vec![0.0_f64; r], vec![0.0_f64; r]);
                for (tid, &d) in fiber_dirs.iter().enumerate().take(end).skip(start) {
                    if mesh.tags[tid] != target_tag {
                        continue;
                    }
                    let tv = mesh.tets[tid];
                    let vs = [
                        usize::try_from(tv[0]).unwrap_or(0),
                        usize::try_from(tv[1]).unwrap_or(0),
                        usize::try_from(tv[2]).unwrap_or(0),
                        usize::try_from(tv[3]).unwrap_or(0),
                    ];
                    let (vol, grads) = tet_p1_gradients_and_vol([
                        mesh.nodes[vs[0]],
                        mesh.nodes[vs[1]],
                        mesh.nodes[vs[2]],
                        mesh.nodes[vs[3]],
                    ]);
                    if vol <= 0.0 {
                        continue;
                    }
                    let n2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let has_dir = n2 >= 1e-24;
                    let u = if has_dir {
                        let inv_n = 1.0 / n2.sqrt();
                        [d[0] * inv_n, d[1] * inv_n, d[2] * inv_n]
                    } else {
                        [0.0; 3]
                    };
                    for k in 0..r {
                        let bk = &basis[k];
                        let xv = vs.map(|v| if v == 0 { 0.0 } else { bk[v] });
                        gx[k] = xv[0] * grads[0][0] + xv[1] * grads[1][0] + xv[2] * grads[2][0] + xv[3] * grads[3][0];
                        gy[k] = xv[0] * grads[0][1] + xv[1] * grads[1][1] + xv[2] * grads[2][1] + xv[3] * grads[3][1];
                        gz[k] = xv[0] * grads[0][2] + xv[1] * grads[1][2] + xv[2] * grads[2][2] + xv[3] * grads[3][2];
                    }
                    for i in 0..r {
                        let gi = [gx[i], gy[i], gz[i]];
                        let sgi = if has_dir {
                            let pi = u[0] * gi[0] + u[1] * gi[1] + u[2] * gi[2];
                            match mode {
                                AnisoMode::Parallel => [pi * u[0], pi * u[1], pi * u[2]],
                                AnisoMode::Transverse => [gi[0] - pi * u[0], gi[1] - pi * u[1], gi[2] - pi * u[2]],
                            }
                        } else {
                            match mode {
                                AnisoMode::Parallel => [gi[0] / 3.0, gi[1] / 3.0, gi[2] / 3.0],
                                AnisoMode::Transverse => [gi[0] * (2.0 / 3.0), gi[1] * (2.0 / 3.0), gi[2] * (2.0 / 3.0)],
                            }
                        };
                        let row_off = i * r;
                        for j in i..r {
                            acc[row_off + j] += vol * (sgi[0] * gx[j] + sgi[1] * gy[j] + sgi[2] * gz[j]);
                        }
                    }
                }
                acc
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("project_p1_anisotropic_mode worker panicked"))
            .collect()
    });

    let mut out = vec![0.0_f64; r * r];
    for part in parts {
        for (dst, &val) in out.iter_mut().zip(&part) {
            *dst += val;
        }
    }
    for i in 0..r {
        for j in (i + 1)..r {
            out[j * r + i] = out[i * r + j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{pin_first_dof_csr, spmv_csr_parallel};
    use crate::pod_rom::project_csr_into_basis;

    #[test]
    fn unit_tetrahedron_stiffness_matches_exact_analytical_formula() {
        // Right tetrahedron at origin with vertices (0,0,0), (1,0,0), (0,1,0), (0,0,1), sigma = 2.0
        // Volume = 1/6; grad phi_1 = (1,0,0), grad phi_2 = (0,1,0), grad phi_3 = (0,0,1), grad phi_0 = (-1,-1,-1).
        // K_00 = 2 * (1/6) * 3 = 1.0; K_11 = K_22 = K_33 = 1/3; K_0k = -1/3; K_jk (j!=k, j,k>=1) = 0.
        let mesh = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            tets: vec![[0, 1, 2, 3]],
            tags: vec![1],
        };
        let mut sig = BTreeMap::new();
        sig.insert(1, 2.0);
        let csr = assemble_p1_stiffness_csr(&mesh, &sig, 2).expect("assemble unit tet");
        assert_eq!(csr.n, 4);

        // Dense reconstruct and check symmetry + zero row sums + exact entries
        let mut dense = [[0.0_f64; 4]; 4];
        for (r, row) in dense.iter_mut().enumerate() {
            let a = usize::try_from(csr.row_ptr[r]).expect("non-neg");
            let b = usize::try_from(csr.row_ptr[r + 1]).expect("non-neg");
            for idx in a..b {
                let c = usize::try_from(csr.col_idx[idx]).expect("non-neg");
                row[c] = csr.values[idx];
            }
        }
        assert!((dense[0][0] - 1.0).abs() < 1e-15);
        for (k, row) in dense.iter().enumerate().skip(1) {
            assert!((row[k] - (1.0 / 3.0)).abs() < 1e-15);
            assert!((dense[0][k] + (1.0 / 3.0)).abs() < 1e-15);
            assert!((row[0] + (1.0 / 3.0)).abs() < 1e-15);
        }
        // Every row sum of a Neumann Laplacian stiffness matrix must vanish identically
        for row in dense {
            let sum: f64 = row.iter().sum();
            assert!(sum.abs() < 1e-15, "row sum must be 0, got {sum}");
        }
    }

    #[test]
    fn matrix_free_tissue_spmv_matches_csr_stiffness_to_machine_precision() {
        let mesh = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.2, 0.1, 0.0],
                [0.0, 1.1, 0.2],
                [0.1, 0.0, 1.3],
                [1.1, 1.2, 1.0],
            ],
            tets: vec![[0, 1, 2, 3], [1, 2, 3, 4]],
            tags: vec![1, 2],
        };
        let x = [0.7, -1.3, 2.1, -0.4, 1.5];
        for target in [1_u16, 2_u16] {
            let mut sig = BTreeMap::new();
            sig.insert(1, if target == 1 { 1.0 } else { 0.0 });
            sig.insert(2, if target == 2 { 1.0 } else { 0.0 });
            let csr = assemble_p1_stiffness_csr(&mesh, &sig, 2).expect("assemble");
            let y_csr = spmv_csr_parallel(&csr.row_ptr, &csr.col_idx, &csr.values, &x, -0.33)
                .expect("csr spmv");
            let y_mf = spmv_p1_tissue_parallel(&mesh, target, &x, -0.33, 2);
            for (a, b) in y_csr.iter().zip(&y_mf) {
                assert!(
                    (a - b).abs() < 1e-14,
                    "tag {target} mismatch: csr={a}, mf={b}"
                );
            }
        }
    }

    #[test]
    fn matrix_free_pod_projection_and_pinned_spmv_match_csr_to_machine_precision() {
        let mesh = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.2, 0.1, 0.0],
                [0.0, 1.1, 0.2],
                [0.1, 0.0, 1.3],
                [1.1, 1.2, 1.0],
            ],
            tets: vec![[0, 1, 2, 3], [1, 2, 3, 4]],
            tags: vec![1, 2],
        };
        let basis = vec![
            vec![0.0, 0.5, -0.5, 0.5, 0.5],
            vec![0.0, 0.5, 0.5, -0.5, 0.5],
            vec![0.25, -0.5, 0.5, 0.5, 0.5], // adversarial non-zero DOF 0 entry!
        ];
        let tags = [1_u16, 2_u16];
        let mf_all = project_p1_all_tissues_into_basis_parallel(&mesh, &tags, &basis, 2);
        let r = basis.len();
        for (c_idx, &tg) in tags.iter().enumerate() {
            let mut unit_sig = BTreeMap::new();
            unit_sig.insert(1, if tg == 1 { 1.0 } else { 0.0 });
            unit_sig.insert(2, if tg == 2 { 1.0 } else { 0.0 });
            let csr = assemble_p1_stiffness_csr(&mesh, &unit_sig, 2).expect("assemble");
            let pinned = pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 0.0)
                .expect("pin");
            let kr_csr = project_csr_into_basis(&csr.row_ptr, &csr.col_idx, &pinned, &basis)
                .expect("csr proj");
            let kr_mf = &mf_all[c_idx * r * r..(c_idx + 1) * r * r];
            for (a, b) in kr_csr.iter().zip(kr_mf) {
                assert!(
                    (a - b).abs() < 1e-13,
                    "tag {tg} POD projection mismatch: csr={a}, mf={b}"
                );
            }
        }

        // Also test spmv_p1_pinned_parallel against CSR + pin_first_dof_csr(..., 1.0)
        let mut sig = BTreeMap::new();
        sig.insert(1, 0.33);
        sig.insert(2, 0.008);
        let x = [0.7, -1.3, 2.1, -0.4, 1.5];
        let csr = assemble_p1_stiffness_csr(&mesh, &sig, 2).expect("assemble");
        let pinned = pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 1.0)
            .expect("pin");
        let y_csr = spmv_csr_parallel(&csr.row_ptr, &csr.col_idx, &pinned, &x, 1.0)
            .expect("csr spmv");
        let y_mf = spmv_p1_pinned_parallel(&mesh, &sig, &x, 1.0, 2);
        for (a, b) in y_csr.iter().zip(&y_mf) {
            assert!(
                (a - b).abs() < 1e-13,
                "pinned spmv mismatch: csr={a}, mf={b}"
            );
        }
    }

    #[test]
    fn anisotropic_spd_stiffness_matches_isotropic_coercivity_affine_and_pod() {
        let mesh = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.2, 0.1, 0.0],
                [0.0, 1.1, 0.2],
                [0.1, 0.0, 1.3],
                [1.1, 1.2, 1.0],
            ],
            tets: vec![[0, 1, 2, 3], [1, 2, 3, 4]],
            tags: vec![1, 2],
        };
        // 1. Isotropic parity < 1e-15
        let mut iso_map = BTreeMap::new();
        iso_map.insert(1_u16, 0.33);
        iso_map.insert(2_u16, 0.14);
        let csr_iso = assemble_p1_stiffness_csr(&mesh, &iso_map, 2).expect("iso");
        let tensors_iso = vec![sym_tensor_isotropic(0.33), sym_tensor_isotropic(0.14)];
        let csr_aniso_iso =
            assemble_p1_anisotropic_stiffness_csr(&mesh, &tensors_iso, 2).expect("aniso iso");
        assert_eq!(csr_iso.row_ptr, csr_aniso_iso.row_ptr);
        assert_eq!(csr_iso.col_idx, csr_aniso_iso.col_idx);
        for (a, b) in csr_iso.values.iter().zip(&csr_aniso_iso.values) {
            assert!((a - b).abs() < 1e-15, "isotropic parity mismatch: {a} vs {b}");
        }

        // 2. Non-axis-aligned 10:1 uniaxial SPD tensor on tag 2 (WM) + isotropic tag 1 (GM)
        let lam_par = 0.65;
        let lam_perp = 0.065;
        let fiber_dirs = vec![[1.0, 0.0, 0.0], [0.3, -0.7, 0.65]];
        let tensors = vec![
            sym_tensor_isotropic(0.33),
            sym_tensor_uniaxial(fiber_dirs[1], lam_par, lam_perp),
        ];
        assert!(sym_tensor_is_spd(tensors[1], 0.06));
        assert!(!sym_tensor_is_spd([1.0, 2.0, 0.0, 1.0, 0.0, 1.0], 0.0)); // indefinite rejected
        let csr_aniso = assemble_p1_anisotropic_stiffness_csr(&mesh, &tensors, 2).expect("aniso");

        // Verify symmetry, zero row sums, and Lean-4 spectral equivalence bounds
        let mut dense = [[0.0_f64; 5]; 5];
        for (r, row) in dense.iter_mut().enumerate() {
            let a = usize::try_from(csr_aniso.row_ptr[r]).expect("rp");
            let b = usize::try_from(csr_aniso.row_ptr[r + 1]).expect("rp");
            for idx in a..b {
                let c = usize::try_from(csr_aniso.col_idx[idx]).expect("ci");
                row[c] = csr_aniso.values[idx];
            }
        }
        for (r, row) in dense.iter().enumerate() {
            let row_sum: f64 = row.iter().sum();
            assert!(row_sum.abs() < 1e-14, "row {r} sum={row_sum}");
            for (c, &val) in row.iter().enumerate() {
                assert!((val - dense[c][r]).abs() < 1e-14, "asymmetry at ({r},{c})");
            }
        }

        // Coercivity & upper bound vs unit isotropic stiffness K_unit
        let mut unit_map = BTreeMap::new();
        unit_map.insert(1_u16, 1.0);
        unit_map.insert(2_u16, 1.0);
        let csr_unit = assemble_p1_stiffness_csr(&mesh, &unit_map, 2).expect("unit");
        let x = [0.0, -1.3, 2.1, -0.4, 1.5];
        let y_aniso =
            spmv_csr_parallel(&csr_aniso.row_ptr, &csr_aniso.col_idx, &csr_aniso.values, &x, 1.0)
                .expect("spmv aniso");
        let y_unit =
            spmv_csr_parallel(&csr_unit.row_ptr, &csr_unit.col_idx, &csr_unit.values, &x, 1.0)
                .expect("spmv unit");
        let e_aniso: f64 = x.iter().zip(&y_aniso).map(|(a, b)| a * b).sum();
        let e_unit: f64 = x.iter().zip(&y_unit).map(|(a, b)| a * b).sum();
        assert!(e_aniso >= lam_perp * e_unit - 1e-12);
        assert!(e_aniso <= lam_par * e_unit + 1e-12);

        // 3. Exact affine matrix-free decomposition: K(aniso) x = 0.33 K_1 x + lam_par K_2^par x + lam_perp K_2^perp x
        let y_gm = spmv_p1_tissue_parallel(&mesh, 1, &x, 0.33, 2);
        let y_par = spmv_p1_anisotropic_mode_parallel(&mesh, 2, &fiber_dirs, AnisoMode::Parallel, &x, lam_par, 2);
        let y_perp = spmv_p1_anisotropic_mode_parallel(&mesh, 2, &fiber_dirs, AnisoMode::Transverse, &x, lam_perp, 2);
        for i in 0..5 {
            let sum = y_gm[i] + y_par[i] + y_perp[i];
            assert!((sum - y_aniso[i]).abs() < 1e-14, "affine spmv mismatch at {i}: {sum} vs {}", y_aniso[i]);
        }

        // 4. Exact affine POD-Galerkin projection matching CSR projection < 1e-13
        let basis = vec![
            vec![0.0, 0.5, -0.5, 0.5, 0.5],
            vec![0.0, 0.5, 0.5, -0.5, 0.5],
        ];
        let pinned_aniso = pin_first_dof_csr(&csr_aniso.row_ptr, &csr_aniso.col_idx, &csr_aniso.values, 0.0).expect("pin");
        let kr_csr = project_csr_into_basis(&csr_aniso.row_ptr, &csr_aniso.col_idx, &pinned_aniso, &basis).expect("proj");
        let kr_gm = project_p1_all_tissues_into_basis_parallel(&mesh, &[1_u16], &basis, 2);
        let kr_par = project_p1_anisotropic_mode_into_basis_parallel(&mesh, 2, &fiber_dirs, AnisoMode::Parallel, &basis, 2);
        let kr_perp = project_p1_anisotropic_mode_into_basis_parallel(&mesh, 2, &fiber_dirs, AnisoMode::Transverse, &basis, 2);
        for k in 0..4 {
            let comb = 0.33 * kr_gm[k] + lam_par * kr_par[k] + lam_perp * kr_perp[k];
            assert!((comb - kr_csr[k]).abs() < 1e-13, "aniso POD mismatch at {k}: {comb} vs {}", kr_csr[k]);
        }
    }
}
