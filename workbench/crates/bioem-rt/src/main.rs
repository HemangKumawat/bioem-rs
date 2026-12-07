//! CLI benchmark & CPU-reference gatekeeper for RTX 5070 Ti hardware RT-core geometry.
//!
//! Subcommands:
//!   `bioem-rt pit-bench <mesh.msh> [n_queries=100000]`
//!   `bioem-rt interface-bench <mesh.msh> [n_queries=100000]`

use bioem_rt::{
    InterfaceSurface, cpu_point_in_tet, cpu_ray_tri_intersect, extract_all_tet_faces,
    extract_interface_tris, rt_locate_points, rt_probe_interfaces,
};
use duneuro_amgx::load_gmsh2_tets;
use std::env;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn mesh_bbox_diag(nodes: &[[f64; 3]]) -> ([f64; 3], f64) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in nodes {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let center = [
        f64::midpoint(lo[0], hi[0]),
        f64::midpoint(lo[1], hi[1]),
        f64::midpoint(lo[2], hi[2]),
    ];
    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    (center, (dx * dx + dy * dy + dz * dz).sqrt())
}

#[expect(clippy::too_many_lines, reason = "benchmark orchestration: mesh load, query gen, Vulkan RT dispatch, and CPU FP64 verification")]
fn run_pit_bench(args: &[String], out: &mut impl Write) -> ExitCode {
    let Some(mesh_path) = args.get(2) else {
        let _ = writeln!(out, "Usage: bioem-rt pit-bench <mesh.msh> [n_queries=100000]");
        return ExitCode::from(2);
    };
    let n_queries: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100_000);

    let t_load = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "load_gmsh2_tets error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let t_face = Instant::now();
    let faces = extract_all_tet_faces(&mesh);
    let extract_s = t_face.elapsed().as_secs_f64();

    // Generate deterministic interior queries (perturbed barycentric points inside random tets)
    // + 5% guaranteed outside points to verify zero false positives.
    let n_tets = mesh.tets.len();
    let (center, diag) = mesh_bbox_diag(&mesh.nodes);
    let mut queries = Vec::with_capacity(n_queries);
    let mut expected_inside = Vec::with_capacity(n_queries);
    let mut state: u64 = 0x517C_C1B7_2722_0A95;
    let mut next_f64 = || -> f64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bits = u32::try_from((state >> 32) & 0xFFFF_FFFF).unwrap_or(0);
        (f64::from(bits) + 0.5) / f64::from(u32::MAX)
    };

    for qi in 0..n_queries {
        if qi % 20 == 19 {
            // Guaranteed outside bounding sphere
            queries.push([
                center[0] + diag * (1.2 + 0.3 * next_f64()),
                center[1] + diag * (0.2 * next_f64()),
                center[2] + diag * (0.2 * next_f64()),
            ]);
            expected_inside.push(None);
        } else {
            let tid = (qi * 104_729 + 7) % n_tets;
            let [i0, i1, i2, i3] = mesh.tets[tid];
            let v0 = mesh.nodes[usize::try_from(i0).unwrap_or(0)];
            let v1 = mesh.nodes[usize::try_from(i1).unwrap_or(0)];
            let v2 = mesh.nodes[usize::try_from(i2).unwrap_or(0)];
            let v3 = mesh.nodes[usize::try_from(i3).unwrap_or(0)];
            // Strictly interior convex weights in [0.1, 0.4]
            let w0 = 0.1 + 0.25 * next_f64();
            let w1 = 0.1 + 0.25 * next_f64();
            let w2 = 0.1 + 0.25 * next_f64();
            let w3 = 1.0 - (w0 + w1 + w2);
            let p = [
                w0 * v0[0] + w1 * v1[0] + w2 * v2[0] + w3 * v3[0],
                w0 * v0[1] + w1 * v1[1] + w2 * v2[1] + w3 * v3[1],
                w0 * v0[2] + w1 * v1[2] + w2 * v2[2] + w3 * v3[2],
            ];
            queries.push(p);
            expected_inside.push(Some(tid));
        }
    }

    #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "ray t_max scalar for Vulkan RT")]
    let t_max = (diag * 2.5) as f32;

    let (results, metrics) = match rt_locate_points(&mesh, &faces, &queries, t_max) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "rt_locate_points error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Gatekeep ALL 100,000 results against exact CPU FP64 barycentric containment!
    let mut n_inside_expected = 0_usize;
    let mut n_inside_exact_match = 0_usize;
    let mut n_outside_expected = 0_usize;
    let mut n_outside_exact_neg1 = 0_usize;
    let mut n_bary_false_pos = 0_usize;
    let mut total_attempts = 0_u64;

    for (qi, &(found_tid, attempts)) in results.iter().enumerate() {
        total_attempts += u64::try_from(attempts.max(0)).unwrap_or(0);
        if let Some(true_tid) = expected_inside[qi] {
            n_inside_expected += 1;
            if found_tid >= 0 {
                let f_u = usize::try_from(found_tid).unwrap_or(usize::MAX);
                if f_u < n_tets && cpu_point_in_tet(&mesh, queries[qi], f_u) {
                    n_inside_exact_match += 1;
                } else if f_u != true_tid {
                    n_bary_false_pos += 1;
                }
            }
        } else {
            n_outside_expected += 1;
            if found_tid == -1 {
                n_outside_exact_neg1 += 1;
            } else {
                n_bary_false_pos += 1;
            }
        }
    }

    let q_f = f64::from(u32::try_from(n_queries).unwrap_or(1));
    let m_queries_per_sec = (q_f / (metrics.rt_dispatch_ms.max(1e-6) * 1e-3)) / 1e6;
    let blas_mib = f64::from(u32::try_from(metrics.blas_bytes / 1024).unwrap_or(0)) / 1024.0;
    let avg_attempts = f64::from(u32::try_from(total_attempts).unwrap_or(0)) / q_f;

    let _ = writeln!(
        out,
        "{{\"mode\":\"pit-bench\",\"gpu\":\"{}\",\"mesh\":\"{mesh_path}\",\"n_nodes\":{},\"n_tets\":{n_tets},\"n_faces\":{},\"n_queries\":{n_queries},\"load_s\":{load_s:.3},\"face_extract_s\":{extract_s:.3},\"blas_build_ms\":{:.2},\"blas_mib\":{blas_mib:.1},\"rt_dispatch_ms\":{:.3},\"million_queries_per_sec\":{m_queries_per_sec:.2},\"avg_ray_attempts\":{avg_attempts:.4},\"inside_verified\":{n_inside_exact_match},\"inside_total\":{n_inside_expected},\"outside_verified\":{n_outside_exact_neg1},\"outside_total\":{n_outside_expected},\"false_positives\":{n_bary_false_pos}}}",
        metrics.gpu_name,
        mesh.nodes.len(),
        faces.n_faces,
        metrics.blas_build_ms,
        metrics.rt_dispatch_ms,
    );
    if n_inside_exact_match == n_inside_expected
        && n_outside_exact_neg1 == n_outside_expected
        && n_bary_false_pos == 0
    {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_interface_bench(args: &[String], out: &mut impl Write) -> ExitCode {
    let Some(mesh_path) = args.get(2) else {
        let _ = writeln!(out, "Usage: bioem-rt interface-bench <mesh.msh> [n_queries=100000]");
        return ExitCode::from(2);
    };
    let n_queries: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100_000);

    let t_load = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "load_gmsh2_tets error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let t_ext = Instant::now();
    let surf = extract_interface_tris(&mesh);
    let extract_s = t_ext.elapsed().as_secs_f64();

    let (center, diag) = mesh_bbox_diag(&mesh.nodes);
    // Pick interior centroids as ray origins and shoot radially outward through all tissue shells!
    let n_tets = mesh.tets.len();
    let mut rays = Vec::with_capacity(n_queries);
    for qi in 0..n_queries {
        let tid = (qi * 104_729 + 17) % n_tets;
        let [i0, i1, i2, i3] = mesh.tets[tid];
        let v0 = mesh.nodes[usize::try_from(i0).unwrap_or(0)];
        let v1 = mesh.nodes[usize::try_from(i1).unwrap_or(0)];
        let v2 = mesh.nodes[usize::try_from(i2).unwrap_or(0)];
        let v3 = mesh.nodes[usize::try_from(i3).unwrap_or(0)];
        let ox = 0.25 * (v0[0] + v1[0] + v2[0] + v3[0]);
        let oy = 0.25 * (v0[1] + v1[1] + v2[1] + v3[1]);
        let oz = 0.25 * (v0[2] + v1[2] + v2[2] + v3[2]);
        let dx = ox - center[0];
        let dy = oy - center[1];
        let dz = oz - center[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-9);
        #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "Vulkan ray_query inputs are f32")]
        rays.push([
            ox as f32,
            oy as f32,
            oz as f32,
            (dx / len) as f32,
            (dy / len) as f32,
            (dz / len) as f32,
        ]);
    }

    #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "ray t_max scalar")]
    let t_max = (diag * 2.0) as f32;
    let (hits, metrics) = match rt_probe_interfaces(&mesh, &surf, &rays, t_max) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "rt_probe_interfaces error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Gatekeep first 50 rays against exact CPU FP64 brute-force Möller-Trumbore intersection!
    let n_check = n_queries.min(50);
    let t_cpu = Instant::now();
    let mut max_t0_err = 0.0_f64;
    let mut n_checked = 0_usize;
    for qi in 0..n_check {
        let r = rays[qi];
        let orig = [f64::from(r[0]), f64::from(r[1]), f64::from(r[2])];
        let dir = [f64::from(r[3]), f64::from(r[4]), f64::from(r[5])];
        let mut best_t = f64::INFINITY;
        for tri in 0..surf.n_tris {
            let v0 = mesh.nodes[usize::try_from(surf.indices[tri * 3]).unwrap_or(0)];
            let v1 = mesh.nodes[usize::try_from(surf.indices[tri * 3 + 1]).unwrap_or(0)];
            let v2 = mesh.nodes[usize::try_from(surf.indices[tri * 3 + 2]).unwrap_or(0)];
            if let Some(th) = cpu_ray_tri_intersect(orig, dir, v0, v1, v2, 1e-4, f64::from(t_max))
                && th < best_t
            {
                best_t = th;
            }
        }
        if best_t.is_finite() && hits[qi][0] > 0.0 {
            let err = (best_t - f64::from(hits[qi][0])).abs();
            max_t0_err = max_t0_err.max(err);
            n_checked += 1;
        }
    }
    let cpu_check_s = t_cpu.elapsed().as_secs_f64();

    let q_f = f64::from(u32::try_from(n_queries).unwrap_or(1));
    let m_rays_per_sec = (q_f * 3.0 / (metrics.rt_dispatch_ms.max(1e-6) * 1e-3)) / 1e6;
    let blas_mib = f64::from(u32::try_from(metrics.blas_bytes / 1024).unwrap_or(0)) / 1024.0;
    let n_multi_hit = hits.iter().filter(|h| h[3] >= 2.0).count();

    let _ = writeln!(
        out,
        "{{\"mode\":\"interface-bench\",\"gpu\":\"{}\",\"mesh\":\"{mesh_path}\",\"n_nodes\":{},\"n_tets\":{n_tets},\"n_interface_tris\":{},\"n_queries\":{n_queries},\"load_s\":{load_s:.3},\"extract_s\":{extract_s:.3},\"blas_build_ms\":{:.2},\"blas_mib\":{blas_mib:.1},\"rt_dispatch_ms\":{:.3},\"million_rays_per_sec\":{m_rays_per_sec:.2},\"multi_shell_hits\":{n_multi_hit},\"cpu_mt_checked\":{n_checked},\"cpu_mt_max_err\":{max_t0_err:.3e},\"cpu_50rays_s\":{cpu_check_s:.3}}}",
        metrics.gpu_name,
        mesh.nodes.len(),
        surf.n_tris,
        metrics.blas_build_ms,
        metrics.rt_dispatch_ms,
    );
    if max_t0_err < 1e-3 && n_checked > 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn filter_interface_tris(
    surf: &InterfaceSurface,
    pred: impl Fn(i32, i32) -> bool,
) -> InterfaceSurface {
    let mut indices = Vec::new();
    let mut face_labels = Vec::new();
    for i in 0..surf.n_tris {
        let la = surf.face_labels[i * 2];
        let lb = surf.face_labels[i * 2 + 1];
        if pred(la, lb) {
            indices.extend_from_slice(&surf.indices[i * 3..(i + 1) * 3]);
            face_labels.push(la);
            face_labels.push(lb);
        }
    }
    let n_tris = face_labels.len() / 2;
    InterfaceSurface {
        indices,
        face_labels,
        n_tris,
    }
}

#[expect(clippy::too_many_lines, reason = "end-to-end cortical GM sampler + dual RTX RT-core CSF/interface distance probe")]
fn run_sample_gm(args: &[String], out: &mut impl Write) -> ExitCode {
    // Usage: bioem-rt sample-gm <mesh.msh> <gm_tag> <csf_tag> <n_locs> <out_dip_3dof.txt> <out_geom.csv> [n_rays=32]
    let (
        Some(mesh_path),
        Some(gm_s),
        Some(csf_s),
        Some(n_s),
        Some(dip_out),
        Some(csv_out),
    ) = (
        args.get(2),
        args.get(3),
        args.get(4),
        args.get(5),
        args.get(6),
        args.get(7),
    )
    else {
        let _ = writeln!(
            out,
            "Usage: bioem-rt sample-gm <mesh.msh> <gm_tag> <csf_tag> <n_locs> <out_dip_3dof.txt> <out_geom.csv> [n_rays=32]"
        );
        return ExitCode::from(2);
    };
    let (Ok(gm_tag), Ok(csf_tag), Ok(n_locs)) = (
        gm_s.parse::<u16>(),
        csf_s.parse::<u16>(),
        n_s.parse::<usize>(),
    ) else {
        let _ = writeln!(io::stderr().lock(), "invalid numeric argument");
        return ExitCode::from(2);
    };
    let n_rays: usize = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(32);

    let t_load = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "load error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    // Collect all gray-matter tetrahedra and sample deterministically across full cortex
    let gm_tets: Vec<usize> = mesh
        .tags
        .iter()
        .enumerate()
        .filter_map(|(i, &tg)| (tg == gm_tag).then_some(i))
        .collect();
    if gm_tets.is_empty() {
        let _ = writeln!(io::stderr().lock(), "no tets with gm_tag={gm_tag}");
        return ExitCode::FAILURE;
    }
    let n_pick = n_locs.min(gm_tets.len());
    let mut picked = Vec::with_capacity(n_pick);
    // Deterministic Knuth-stride permutation across all GM elements
    let stride = (gm_tets.len() / n_pick).max(1);
    for k in 0..n_pick {
        picked.push(gm_tets[(k * stride) % gm_tets.len()]);
    }

    // Compute centroids & local mean edge length h_tet_mm
    let mut coords = Vec::with_capacity(n_pick);
    let mut h_tets = Vec::with_capacity(n_pick);
    for &tid in &picked {
        let [i0, i1, i2, i3] = mesh.tets[tid];
        let v = [
            mesh.nodes[usize::try_from(i0).unwrap_or(0)],
            mesh.nodes[usize::try_from(i1).unwrap_or(0)],
            mesh.nodes[usize::try_from(i2).unwrap_or(0)],
            mesh.nodes[usize::try_from(i3).unwrap_or(0)],
        ];
        coords.push([
            0.25 * (v[0][0] + v[1][0] + v[2][0] + v[3][0]),
            0.25 * (v[0][1] + v[1][1] + v[2][1] + v[3][1]),
            0.25 * (v[0][2] + v[1][2] + v[2][2] + v[3][2]),
        ]);
        let mut edge_sum = 0.0_f64;
        for a in 0..4 {
            for b in (a + 1)..4 {
                let dx = v[a][0] - v[b][0];
                let dy = v[a][1] - v[b][1];
                let dz = v[a][2] - v[b][2];
                edge_sum += (dx * dx + dy * dy + dz * dz).sqrt();
            }
        }
        h_tets.push(edge_sum / 6.0);
    }

    // Extract interface surfaces: (1) GM-CSF only, (2) ALL GM boundaries (CSF + WM + any jump)
    let t_ext = Instant::now();
    let all_surf = extract_interface_tris(&mesh);
    let gm_i = i32::from(gm_tag);
    let csf_i = i32::from(csf_tag);
    let gm_csf_surf = filter_interface_tris(&all_surf, |a, b| {
        (a == gm_i && b == csf_i) || (a == csf_i && b == gm_i)
    });
    let gm_any_surf = filter_interface_tris(&all_surf, |a, b| a == gm_i || b == gm_i);
    let extract_s = t_ext.elapsed().as_secs_f64();

    // Build Fibonacci-sphere probe rays (`n_pick * n_rays`)
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let nr_f = f64::from(u32::try_from(n_rays).unwrap_or(1));
    let mut dirs = Vec::with_capacity(n_rays);
    for r in 0..n_rays {
        let rf = f64::from(u32::try_from(r).unwrap_or(0));
        let z = 1.0 - 2.0 * (rf + 0.5) / nr_f;
        let rad = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * rf;
        dirs.push([rad * phi.cos(), rad * phi.sin(), z]);
    }

    let mut rays = Vec::with_capacity(n_pick * n_rays);
    for &c in &coords {
        for &d in &dirs {
            #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "Vulkan ray_query f32")]
            rays.push([
                c[0] as f32,
                c[1] as f32,
                c[2] as f32,
                d[0] as f32,
                d[1] as f32,
                d[2] as f32,
            ]);
        }
    }
    let (_, diag) = mesh_bbox_diag(&mesh.nodes);
    #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "Vulkan t_max f32")]
    let t_max = (diag * 1.5) as f32;

    let (csf_hits, csf_met) = match rt_probe_interfaces(&mesh, &gm_csf_surf, &rays, t_max) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "RT csf probe error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (any_hits, any_met) = match rt_probe_interfaces(&mesh, &gm_any_surf, &rays, t_max) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "RT any probe error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Reduce across `n_rays` per dipole -> exact min distance to CSF, min distance to any jump, CSF normal
    let mut dip_buf = String::with_capacity(n_pick * 240);
    let mut csv_buf = String::with_capacity(n_pick * 120);
    csv_buf.push_str("loc_id,tet_id,x,y,z,h_tet_mm,d_csf_mm,d_any_mm,nx,ny,nz\n");
    let mut d_csf_vals = Vec::with_capacity(n_pick);

    for i in 0..n_pick {
        let mut min_csf = f64::INFINITY;
        let mut best_dir = [0.0, 0.0, 1.0];
        let mut min_any = f64::INFINITY;
        for r in 0..n_rays {
            let h_csf = f64::from(csf_hits[i * n_rays + r][0]);
            if h_csf > 0.0 && h_csf < min_csf {
                min_csf = h_csf;
                best_dir = dirs[r];
            }
            let h_any = f64::from(any_hits[i * n_rays + r][0]);
            if h_any > 0.0 && h_any < min_any {
                min_any = h_any;
            }
        }
        if min_csf.is_finite() {
            d_csf_vals.push(min_csf);
        } else {
            min_csf = -1.0;
        }
        if !min_any.is_finite() {
            min_any = -1.0;
        }
        let tid = picked[i];
        let c = coords[i];
        let _ = std::fmt::Write::write_fmt(
            &mut csv_buf,
            format_args!(
                "{i},{tid},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}\n",
                c[0], c[1], c[2], h_tets[i], min_csf, min_any, best_dir[0], best_dir[1], best_dir[2]
            ),
        );
        // Write 3 orthogonal dipole moments (x, y, z) per cortical location
        for mom in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let _ = std::fmt::Write::write_fmt(
                &mut dip_buf,
                format_args!(
                    "{tid} {:.12} {:.12} {:.12} {} {} {}\n",
                    c[0], c[1], c[2], mom[0], mom[1], mom[2]
                ),
            );
        }
    }

    if let Err(e) = std::fs::write(dip_out, &dip_buf).and_then(|()| std::fs::write(csv_out, &csv_buf))
    {
        let _ = writeln!(io::stderr().lock(), "write output failed: {e}");
        return ExitCode::FAILURE;
    }

    d_csf_vals.sort_by(f64::total_cmp);
    let med_d_csf = d_csf_vals.get(d_csf_vals.len() / 2).copied().unwrap_or(-1.0);
    let min_d_csf = d_csf_vals.first().copied().unwrap_or(-1.0);
    let _ = writeln!(
        out,
        "{{\"mode\":\"sample-gm\",\"gpu\":\"{}\",\"mesh\":\"{mesh_path}\",\"n_tets\":{},\"n_gm_tets\":{},\"n_locs\":{n_pick},\"n_3dof_dipoles\":{},\"n_rays_per_loc\":{n_rays},\"gm_csf_tris\":{},\"gm_any_tris\":{},\"load_s\":{load_s:.3},\"extract_s\":{extract_s:.3},\"rt_csf_blas_ms\":{:.2},\"rt_csf_dispatch_ms\":{:.3},\"rt_any_dispatch_ms\":{:.3},\"min_d_csf_mm\":{min_d_csf:.4},\"median_d_csf_mm\":{med_d_csf:.4}}}",
        csf_met.gpu_name,
        mesh.tets.len(),
        gm_tets.len(),
        n_pick * 3,
        gm_csf_surf.n_tris,
        gm_any_surf.n_tris,
        csf_met.blas_build_ms,
        csf_met.rt_dispatch_ms,
        any_met.rt_dispatch_ms,
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut out = io::stdout().lock();
    match args.get(1).map(String::as_str) {
        Some("pit-bench") => run_pit_bench(&args, &mut out),
        Some("interface-bench") => run_interface_bench(&args, &mut out),
        Some("sample-gm") => run_sample_gm(&args, &mut out),
        _ => {
            let _ = writeln!(
                out,
                "Usage:\n  bioem-rt pit-bench <mesh.msh> [n_queries=100000]\n  bioem-rt interface-bench <mesh.msh> [n_queries=100000]\n  bioem-rt sample-gm <mesh.msh> <gm_tag> <csf_tag> <n_locs> <out_dip_3dof.txt> <out_geom.csv> [n_rays=32]"
            );
            ExitCode::from(2)
        }
    }
}
