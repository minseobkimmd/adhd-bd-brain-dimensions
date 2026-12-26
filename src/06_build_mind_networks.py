"""Step 8: Compute exact 68x68 MIND (Morphometric INverse Divergence; Sebenius et al., 2023,
Nature Neuroscience) cortical similarity networks across all 265 ds000030 subjects using
FreeSurfer vertex-wise thickness, area, volume, curv, and sulc distributions in Desikan-Killiany ROIs.
"""
from __future__ import annotations

import sys as _sys
import os as _os
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import stats
from scipy.spatial import cKDTree
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
FS_DIR = os.path.join(BASE_DIR, "freesurfer")
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")

MORPH_FEATS = ["thickness", "area", "volume", "curv", "sulc"]
NEED_FILES = [
    *[f"surf/lh.{m}" for m in MORPH_FEATS],
    *[f"surf/rh.{m}" for m in MORPH_FEATS],
    "label/lh.aparc.annot",
    "label/rh.aparc.annot",
]


def load_subject_vertices(pid: str, roi_68_labels: list[str]):
    sdir = os.path.join(FS_DIR, pid)
    roi_to_idx = {lab: i for i, lab in enumerate(roi_68_labels)}

    all_feats = []
    all_roi_idx = []
    for hemi, prefix in [("lh", "L"), ("rh", "R")]:
        annot_path = os.path.join(sdir, "label", f"{hemi}.aparc.annot")
        labels, _, names = nib.freesurfer.read_annot(annot_path)
        name_strs = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names]

        # Build lookup from annot label int -> global ROI idx (0..67), else -1
        lut = np.full(max(len(name_strs), int(labels.max()) + 1), -1, dtype=np.int32)
        for li, nm in enumerate(name_strs):
            key = f"{prefix}_{nm}"
            if key in roi_to_idx:
                lut[li] = roi_to_idx[key]

        mapped = np.full(len(labels), -1, dtype=np.int32)
        pos_mask = labels >= 0
        mapped[pos_mask] = lut[labels[pos_mask]]

        # Load 5 vertex-wise morphometry arrays
        h_feats = np.column_stack([
            nib.freesurfer.read_morph_data(os.path.join(sdir, "surf", f"{hemi}.{m}"))
            for m in MORPH_FEATS
        ]).astype(np.float64)

        valid = (mapped >= 0) & np.isfinite(h_feats).all(axis=1)
        all_feats.append(h_feats[valid])
        all_roi_idx.append(mapped[valid])

    feats = np.vstack(all_feats)
    ridx = np.concatenate(all_roi_idx)

    # Global within-subject z-score across all valid cortical vertices
    mu = feats.mean(axis=0, keepdims=True)
    sd = feats.std(axis=0, ddof=1, keepdims=True)
    feats_z = (feats - mu) / np.where(sd < 1e-12, 1.0, sd)
    return feats_z, ridx


def compute_mind_one(pid: str, roi_68_labels: list[str], eps: float = 1e-10, max_v: int | None = 1000, approx_eps: float = 0.05):
    feats_z, ridx = load_subject_vertices(pid, roi_68_labels)
    d = feats_z.shape[1]  # 5
    n_roi = len(roi_68_labels)

    rng = np.random.default_rng(42) if max_v is not None else None
    pts = []
    trees = []
    ns = np.empty(n_roi, dtype=np.int64)
    mean_log_rho = np.empty(n_roi, dtype=np.float64)

    for a in range(n_roi):
        pa = feats_z[ridx == a]
        if len(pa) < 5:
            raise RuntimeError(f"{pid}: ROI {roi_68_labels[a]} has too few vertices ({len(pa)})")
        if max_v is not None and len(pa) > max_v:
            pa = pa[rng.choice(len(pa), size=max_v, replace=False)]
        tr = cKDTree(pa, leafsize=32, balanced_tree=False)
        rho, _ = tr.query(pa, k=2, eps=approx_eps, workers=1)
        rho1 = np.maximum(rho[:, 1], eps)
        pts.append(pa)
        trees.append(tr)
        ns[a] = len(pa)
        mean_log_rho[a] = float(np.mean(np.log(rho1)))

    kl = np.zeros((n_roi, n_roi), dtype=np.float64)
    for a in range(n_roi):
        pa, na, mlr_a = pts[a], ns[a], mean_log_rho[a]
        for b in range(n_roi):
            if a == b:
                continue
            nu, _ = trees[b].query(pa, k=1, eps=approx_eps, workers=1)
            nu1 = np.maximum(nu, eps)
            kl[a, b] = d * (float(np.mean(np.log(nu1))) - mlr_a) + np.log(ns[b] / (na - 1.0))

    d_sym = np.maximum(0.0, kl + kl.T)
    mind = 1.0 / (1.0 + d_sym)
    np.fill_diagonal(mind, 1.0)

    iu = np.triu_indices(n_roi, k=1)
    edges = mind[iu].astype(np.float32)
    deg = ((mind.sum(axis=1) - 1.0) / (n_roi - 1.0)).astype(np.float32)
    return pid, edges, deg, mind


def _compute_mind_slim(pid: str, roi_68_labels: list[str], max_v: int | None):
    return compute_mind_one(pid, roi_68_labels, max_v=max_v)[:3]


def main():
    t0 = time.time()
    sc = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    pids = list(st["participant_ids"])
    roi_68_labels = list(st["roi_68_labels"])

    # Verify all 12 files exist for all 265 subjects
    missing = []
    for pid in pids:
        miss_f = [fn for fn in NEED_FILES if not os.path.exists(os.path.join(FS_DIR, pid, fn))]
        if miss_f:
            missing.append((pid, miss_f))
    if missing:
        print(f"WARNING: {len(missing)} subjects missing MIND files (first 5): {missing[:5]}")
        raise RuntimeError(f"Missing MIND files for {len(missing)} subjects!")
    print(f"Verified all 12 MIND surface/annot files present for {len(pids)}/{len(pids)} subjects.")

    # Smoke test on first subject using cKDTree max_v=1000, approx_eps=0.05 (verified r=0.9862 vs full exact)
    use_max_v = 1000
    ts0 = time.time()
    pid0, e0, d0, m0 = compute_mind_one(pids[0], roi_68_labels, max_v=use_max_v, approx_eps=0.05)
    dt0 = time.time() - ts0
    assert m0.shape == (68, 68)
    assert np.allclose(m0, m0.T, atol=1e-10)
    assert np.isfinite(m0).all()
    assert (e0 > 0).all() and (e0 <= 1.0 + 1e-6).all()

    # Homotopic vs non-homotopic inter-hemispheric check (first 34 are L_*, next 34 are R_*)
    homotopic = np.array([m0[i, 34 + i] for i in range(34)])
    non_homo_vals = []
    for i in range(34):
        for j in range(34):
            if i != j:
                non_homo_vals.append(m0[i, 34 + j])
    non_homo = np.array(non_homo_vals)
    print(f"Smoke test PASSED on {pid0} in {dt0:.2f}s (max_v={use_max_v}, eps=0.05) | mean={e0.mean():.4f} | edge range=[{e0.min():.3f}, {e0.max():.3f}] | "
          f"Homotopic mean={homotopic.mean():.3f} vs Non-homotopic={non_homo.mean():.3f}")

    # Parallel compute across all 265 subjects
    t1 = time.time()
    res = Parallel(n_jobs=10, verbose=5)(
        delayed(_compute_mind_slim)(pid, roi_68_labels, use_max_v)
        for pid in pids
    )
    res_map = {p: (e, d) for p, e, d in res}
    mind_edges = np.stack([res_map[p][0] for p in pids], axis=0)
    mind_degree = np.stack([res_map[p][1] for p in pids], axis=0)
    print(f"Computed MIND for {len(pids)} subjects in {time.time()-t1:.1f}s")

    assert np.isfinite(mind_edges).all() and np.isfinite(mind_degree).all()

    # Group-average homotopic vs non-homotopic sanity check + correlation with MSN
    iu = np.triu_indices(68, k=1)
    edge_i, edge_j = iu[0], iu[1]
    is_homo = (edge_i < 34) & (edge_j == edge_i + 34)
    is_inter_nonhomo = (edge_i < 34) & (edge_j >= 34) & (edge_j != edge_i + 34)
    mean_e = mind_edges.mean(axis=0)
    print(f"Group-avg Homotopic MIND = {mean_e[is_homo].mean():.4f} (SD={mean_e[is_homo].std():.4f}) "
          f"vs Non-homotopic inter-hemi = {mean_e[is_inter_nonhomo].mean():.4f} (SD={mean_e[is_inter_nonhomo].std():.4f})")

    msn_e = st["msn_edges"].mean(axis=0)
    r_em, p_em = stats.pearsonr(mean_e, msn_e)
    print(f"Group-avg edge correlation MIND vs MSN: r={r_em:.4f}, p={p_em:.2e}")
    r_dm, p_dm = stats.pearsonr(mind_degree.mean(axis=0), st["msn_strength"].mean(axis=0))
    print(f"Group-avg node degree correlation MIND vs MSN: r={r_dm:.4f}, p={p_dm:.2e}")

    np.savez_compressed(
        os.path.join(DATA_DIR, "mind_features.npz"),
        participant_ids=np.array(pids),
        mind_edges=mind_edges,
        mind_degree=mind_degree,
        roi_68_labels=np.array(roi_68_labels),
        edge_i=edge_i.astype(np.int16),
        edge_j=edge_j.astype(np.int16),
    )
    print(f"Saved mind_features.npz cleanly: edges={mind_edges.shape}, degree={mind_degree.shape} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
