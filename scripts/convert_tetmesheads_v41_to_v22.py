#!/usr/bin/env python3
"""Stream-convert TetMesHeads Gmsh v4.1 ASCII (meters) meshes into compact Gmsh v2.2 binary (mm)
meshes compatible with `duneuro-amgx`, and compute anatomical morphometry (tissue volumes,
upper-cap skull thickness, compacta/spongiosa ratio, and `.msh.opt` quality metrics).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import time
from pathlib import Path

import numpy as np


TISSUE_NAMES = {
    1: "wm",
    2: "gm",
    3: "csf",
    5: "scalp",
    6: "eyes",
    7: "compacta",
    8: "spongiosa",
    9: "blood",
    10: "muscle",
}


def parse_msh_opt_quality(opt_path: Path) -> dict:
    if not opt_path.exists():
        return {}
    txt = opt_path.read_text(encoding="utf-8", errors="ignore")
    out: dict = {}
    for key, pat in [
        ("avg_min_sicn", r"average minSICN:\s*([0-9.eE+-]+)"),
        ("pct_sicn_lt_0p2", r"minSICN < 0\.2:\s*([0-9.eE+-]+)\s*%"),
        ("avg_min_sige", r"average minSIGE:\s*([0-9.eE+-]+)"),
        ("avg_gamma", r"average gamma:\s*([0-9.eE+-]+)"),
    ]:
        m = re.search(pat, txt)
        if m:
            out[key] = float(m.group(1))
    m_t1 = re.search(r"-\s*(\S+T1\.nii\.gz)", txt)
    if m_t1:
        out["ixi_t1"] = m_t1.group(1)
    return out


def parse_gmsh41_ascii_to_mm(msh_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream Gmsh v4.1 ASCII mesh (meters) -> (nodes_mm [N,3], tets [M,4] 0-based, phys_tags [M])."""
    vol_entity_to_phys: dict[int, int] = {}
    nodes: np.ndarray | None = None
    id_to_idx: np.ndarray | None = None
    tets_chunks: list[np.ndarray] = []
    tags_chunks: list[np.ndarray] = []

    with msh_path.open("r", encoding="ascii", errors="ignore") as f:
        while True:
            ln = f.readline()
            if not ln:
                break
            sec = ln.strip()
            if sec == "$Entities":
                hdr = list(map(int, f.readline().split()))
                n_pts, n_curv, n_surf, n_vol = hdr[0], hdr[1], hdr[2], hdr[3]
                for _ in range(n_pts + n_curv + n_surf):
                    f.readline()
                for _ in range(n_vol):
                    parts = f.readline().split()
                    ent_tag = int(parts[0])
                    n_phys = int(parts[7])
                    phys_tag = int(parts[8]) if n_phys >= 1 else ent_tag
                    vol_entity_to_phys[ent_tag] = phys_tag
                while f.readline().strip() != "$EndEntities":
                    pass
            elif sec == "$Nodes":
                n_blk, n_nodes, _min_id, max_id = map(int, f.readline().split())
                nodes = np.empty((n_nodes, 3), dtype=np.float64)
                id_to_idx = np.full(max_id + 1, -1, dtype=np.int32)
                cursor = 0
                for _ in range(n_blk):
                    _, _, _, nb = map(int, f.readline().split())
                    ids = np.fromiter((int(f.readline()) for _ in range(nb)), dtype=np.int32, count=nb)
                    coords = np.empty((nb, 3), dtype=np.float64)
                    for i in range(nb):
                        p = f.readline().split()
                        coords[i, 0] = float(p[0])
                        coords[i, 1] = float(p[1])
                        coords[i, 2] = float(p[2])
                    id_to_idx[ids] = np.arange(cursor, cursor + nb, dtype=np.int32)
                    nodes[cursor : cursor + nb] = coords * 1000.0  # meters -> mm
                    cursor += nb
                while f.readline().strip() != "$EndNodes":
                    pass
            elif sec == "$Elements":
                assert id_to_idx is not None
                n_blk, _n_el, _min_e, _max_e = map(int, f.readline().split())
                for _ in range(n_blk):
                    ent_dim, ent_tag, etype, nb = map(int, f.readline().split())
                    if ent_dim == 3 and etype == 4:
                        phys = vol_entity_to_phys.get(ent_tag, ent_tag)
                        blk = np.empty((nb, 4), dtype=np.int32)
                        for i in range(nb):
                            p = f.readline().split()
                            blk[i, 0] = int(p[1])
                            blk[i, 1] = int(p[2])
                            blk[i, 2] = int(p[3])
                            blk[i, 3] = int(p[4])
                        tets_chunks.append(id_to_idx[blk])
                        tags_chunks.append(np.full(nb, phys, dtype=np.int32))
                    else:
                        for _ in range(nb):
                            f.readline()
                while f.readline().strip() != "$EndElements":
                    pass
    assert nodes is not None and len(tets_chunks) > 0
    tets = np.vstack(tets_chunks)
    tags = np.concatenate(tags_chunks)
    return nodes, tets, tags


def write_gmsh22_binary(out_path: Path, nodes: np.ndarray, tets: np.ndarray, tags: np.ndarray) -> None:
    n_nodes = len(nodes)
    n_tets = len(tets)
    with out_path.open("wb") as f:
        f.write(b"$MeshFormat\n2.2 1 8\n")
        f.write(struct.pack("<i", 1))
        f.write(b"\n$EndMeshFormat\n")
        f.write(f"$Nodes\n{n_nodes}\n".encode("ascii"))
        ndt = np.dtype([("id", "<i4"), ("xyz", "<f8", (3,))])
        narr = np.empty(n_nodes, dtype=ndt)
        narr["id"] = np.arange(1, n_nodes + 1, dtype=np.int32)
        narr["xyz"] = nodes
        f.write(narr.tobytes())
        f.write(b"\n$EndNodes\n")
        f.write(f"$Elements\n{n_tets}\n".encode("ascii"))
        f.write(struct.pack("<iii", 4, n_tets, 2))
        tdt = np.dtype([("id", "<i4"), ("t1", "<i4"), ("t2", "<i4"), ("v", "<i4", (4,))])
        tarr = np.empty(n_tets, dtype=tdt)
        tarr["id"] = np.arange(1, n_tets + 1, dtype=np.int32)
        tarr["t1"] = tags.astype(np.int32)
        tarr["t2"] = tags.astype(np.int32)
        tarr["v"] = tets.astype(np.int32) + 1
        f.write(tarr.tobytes())
        f.write(b"\n$EndElements\n")


def compute_morphometry(nodes: np.ndarray, tets: np.ndarray, tags: np.ndarray) -> dict:
    """Compute tissue volumes (cm^3), upper-cap head radius, and skull thickness along 128 upper rays."""
    v0 = nodes[tets[:, 0]]
    v1 = nodes[tets[:, 1]]
    v2 = nodes[tets[:, 2]]
    v3 = nodes[tets[:, 3]]
    dets = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
    n_neg = int(np.sum(dets < 0))
    vols_mm3 = np.abs(dets) / 6.0

    tissue_vols_cm3 = {}
    for t in sorted(int(x) for x in np.unique(tags)):
        name = TISSUE_NAMES.get(t, f"tag_{t}")
        tissue_vols_cm3[name] = round(float(vols_mm3[tags == t].sum() / 1000.0), 2)

    # Upper-cap radial skull thickness estimate along 128 Fibonacci upper-hemisphere rays
    z_cut = np.percentile(nodes[:, 2], 30.0)
    center = nodes[nodes[:, 2] >= z_cut].mean(axis=0)
    skull_mask = np.isin(tags, [7, 8])
    skull_cent = nodes[tets[skull_mask]].mean(axis=1)
    rel_sk = skull_cent - center[None, :]
    r_sk = np.linalg.norm(rel_sk, axis=1)
    u_sk = rel_sk / np.maximum(r_sk[:, None], 1e-12)

    scalp_mask = tags == 5
    scalp_cent = nodes[tets[scalp_mask][::4]].mean(axis=1)
    rel_sc = scalp_cent - center[None, :]
    r_sc = np.linalg.norm(rel_sc, axis=1)
    u_sc = rel_sc / np.maximum(r_sc[:, None], 1e-12)

    golden = np.pi * (3.0 - np.sqrt(5.0))
    thick_mm = []
    scalp_r_mm = []
    for i in range(128):
        zu = 0.15 + 0.84 * (i + 0.5) / 128.0
        rxy = np.sqrt(max(0.0, 1.0 - zu * zu))
        th = golden * i
        r_hat = np.array([np.cos(th) * rxy, np.sin(th) * rxy, zu])
        cone_sk = r_sk[u_sk @ r_hat > 0.992]
        if len(cone_sk) >= 10:
            thick_mm.append(float(np.percentile(cone_sk, 98.0) - np.percentile(cone_sk, 2.0)))
        cone_sc = r_sc[u_sc @ r_hat > 0.990]
        if len(cone_sc) >= 5:
            scalp_r_mm.append(float(np.percentile(cone_sc, 98.0)))

    comp_cm3 = tissue_vols_cm3.get("compacta", 0.0)
    spong_cm3 = tissue_vols_cm3.get("spongiosa", 0.0)
    return {
        "n_nodes": int(len(nodes)),
        "n_tets": int(len(tets)),
        "n_flipped_orient": n_neg,
        "bbox_min_mm": [round(float(x), 2) for x in nodes.min(axis=0)],
        "bbox_max_mm": [round(float(x), 2) for x in nodes.max(axis=0)],
        "upper_scalp_radius_median_mm": round(float(np.median(scalp_r_mm)), 2) if scalp_r_mm else None,
        "skull_thickness_median_mm": round(float(np.median(thick_mm)), 2) if thick_mm else None,
        "skull_thickness_iqr_mm": [
            round(float(np.percentile(thick_mm, 25)), 2),
            round(float(np.percentile(thick_mm, 75)), 2),
        ] if thick_mm else None,
        "spongiosa_volume_fraction_of_skull": round(spong_cm3 / max(comp_cm3 + spong_cm3, 1e-9), 4),
        "tissue_volumes_cm3": tissue_vols_cm3,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_msh", type=Path)
    ap.add_argument("output_v22_msh", type=Path)
    ap.add_argument("--meta-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    nodes, tets, tags = parse_gmsh41_ascii_to_mm(args.input_msh)
    # Enforce strictly positive tet orientation before writing v2.2 binary
    v0 = nodes[tets[:, 0]]
    v1 = nodes[tets[:, 1]]
    v2 = nodes[tets[:, 2]]
    v3 = nodes[tets[:, 3]]
    dets = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
    neg = dets < 0
    if np.any(neg):
        tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()

    morph = compute_morphometry(nodes, tets, tags)
    morph["n_flipped_orient"] = int(np.sum(neg))
    morph["quality"] = parse_msh_opt_quality(args.input_msh.with_suffix(".msh.opt"))
    write_gmsh22_binary(args.output_v22_msh, nodes, tets, tags)
    morph["convert_s"] = round(time.perf_counter() - t0, 2)
    morph["output_mb"] = round(args.output_v22_msh.stat().st_size / 1e6, 2)
    if args.meta_json is not None:
        args.meta_json.write_text(json.dumps(morph, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(morph))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
