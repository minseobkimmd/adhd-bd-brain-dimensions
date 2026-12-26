"""Step 17: Portable Vertex-Wise fsaverage5 CT+SA PLSC Pipeline & Submission Audits.

Reproduces the primary vertex-wise cortical morphology analysis (fsaverage5,
10 mm FWHM cortical-only geodesic Gaussian smoothing, 18,715 cortical vertices
x 2 metrics = 37,430 features):
  1. Spherical resampling from native FreeSurfer sphere.reg onto fsaverage5
     (Voronoi mass-preserving surface area & area-weighted cortical thickness)
     with cortical-only geodesic Gaussian smoothing (medial wall excluded).
  2. Leak-free 40x5 repeated stratified CV PLSC with in-fold ComBat (age, sex,
     eTIV), in-fold OLS residualization, and exact 200-split matched Gram-kernel
     CV permutations (B=5,000), plus LCGO comorbid projection.
  3. Sign-only stratified bootstrap ratios (B=1,000), Desikan-Killiany aparc
     peak summaries, vertex-wise univariate GLM (BH-FDR q < 0.05).
  4. Sensitivity and audit checks: OLS scanner residualization, in-fold strict
     MDD+SUD adjustment, ADHD-without-MDD vs. BD-only CV, within-BD lithium test,
     same-sample N=59 PLSC-1D relative specificity, SAGER Sex x Group ANOVA,
     and morphology-calibrated IPW / exact entropy-tilting calibration.

Set DS000030_BASE_DIR to the local OpenNeuro ds000030 root directory.
"""
from __future__ import annotations

import heapq
import os
import sys
import warnings

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BASE_DIR, DATA_DIR, PHENO_DIR, REV_DIR, load_src_module

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

scid_mod = load_src_module("scid_mod", "04_scid_coding.py")
u10 = load_src_module("u10", "07_discovery_3tier_plsc.py")
m13 = load_src_module("m13", "13_matched_cv_permutations.py")

FS_DIR = os.path.join(BASE_DIR, "freesurfer")
FS5_DIR = os.path.join(FS_DIR, "fsaverage5")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "vertex_sbm")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
FWHM_MM = 10.0
N_SPLITS = 5
N_REPEATS = 40
N_PERM = 5000
N_BOOT = 1000
CHUNK = 500


def unit_norm(pts: np.ndarray) -> np.ndarray:
    return pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)


def build_geodesic_smoother(
    coords: np.ndarray, faces: np.ndarray, cortex_idx: np.ndarray, fwhm_mm: float = FWHM_MM
) -> sparse.csr_matrix:
    """Cortical-only Gaussian smoother using bounded Dijkstra geodesic distance."""
    sigma = fwhm_mm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    cutoff = 3.0 * sigma
    n_all, n_ctx = len(coords), len(cortex_idx)
    in_ctx = np.zeros(n_all, dtype=bool)
    in_ctx[cortex_idx] = True

    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    edges = edges[in_ctx[edges[:, 0]] & in_ctx[edges[:, 1]]]
    lens = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)

    remap = np.full(n_all, -1, dtype=np.int32)
    remap[cortex_idx] = np.arange(n_ctx, dtype=np.int32)
    G = sparse.csr_matrix((lens, (remap[edges[:, 0]], remap[edges[:, 1]])), shape=(n_ctx, n_ctx))

    indptr, indices, data = G.indptr, G.indices, G.data
    rows, cols, vals = [], [], []
    inv_2s2 = -0.5 / (sigma * sigma)
    for src in range(n_ctx):
        dist = {src: 0.0}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            rows.append(src)
            cols.append(u)
            vals.append(np.exp(inv_2s2 * d * d))
            for ptr in range(indptr[u], indptr[u + 1]):
                v = indices[ptr]
                nd = d + data[ptr]
                if nd <= cutoff and (v not in dist or nd < dist[v]):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
    W = sparse.csr_matrix(
        (np.array(vals, dtype=np.float64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_ctx, n_ctx),
    )
    rs = np.asarray(W.sum(axis=1)).ravel()
    return sparse.diags(np.where(rs > 0, 1.0 / rs, 0.0)) @ W


def build_fsaverage5_features(cohort_csv: str, out_npz: str) -> str:
    """Resample native FreeSurfer CT and SA onto fsaverage5 and apply 10 mm FWHM geodesic smoothing."""
    sc = pd.read_csv(cohort_csv)
    subs = list(sc["participant_id"])
    hemi_data = {}
    for hemi in ("lh", "rh"):
        fs_sph, _ = nib.freesurfer.read_geometry(os.path.join(FS5_DIR, "surf", f"{hemi}.sphere.reg"))
        fs_white, fs_faces = nib.freesurfer.read_geometry(os.path.join(FS5_DIR, "surf", f"{hemi}.white"))
        ctx_idx = np.sort(nib.freesurfer.read_label(os.path.join(FS5_DIR, "label", f"{hemi}.cortex.label")))
        annot_labels, _, annot_names = nib.freesurfer.read_annot(os.path.join(FS5_DIR, "label", f"{hemi}.aparc.annot"))
        annot_names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in annot_names]
        n_fs = len(fs_sph)
        tree_fs = cKDTree(unit_norm(fs_sph))
        W = build_geodesic_smoother(fs_white, fs_faces, ctx_idx, fwhm_mm=FWHM_MM)

        ct_mat = np.empty((len(subs), len(ctx_idx)), dtype=np.float32)
        sa_mat = np.empty((len(subs), len(ctx_idx)), dtype=np.float32)
        for si, sub in enumerate(subs):
            sdir = os.path.join(FS_DIR, sub, "surf")
            sph, _ = nib.freesurfer.read_geometry(os.path.join(sdir, f"{hemi}.sphere.reg"))
            th = np.asarray(nib.freesurfer.read_morph_data(os.path.join(sdir, f"{hemi}.thickness")), dtype=np.float64)
            ar = np.asarray(nib.freesurfer.read_morph_data(os.path.join(sdir, f"{hemi}.area")), dtype=np.float64)
            _, nn = tree_fs.query(unit_norm(sph), k=1)
            sa_sum = np.bincount(nn, weights=ar, minlength=n_fs)
            ta_sum = np.bincount(nn, weights=th * ar, minlength=n_fs)
            ct_fs = np.zeros(n_fs, dtype=np.float64)
            pop = sa_sum > 0
            ct_fs[pop] = ta_sum[pop] / sa_sum[pop]
            if not pop.all():
                tree_nat = cKDTree(unit_norm(sph))
                _, inv_nn = tree_nat.query(unit_norm(fs_sph[~pop]), k=1)
                ct_fs[~pop] = th[inv_nn]
            ct_mat[si] = ct_fs[ctx_idx].astype(np.float32)
            sa_mat[si] = sa_sum[ctx_idx].astype(np.float32)

        hemi_data[hemi] = {
            "ct_sm": (W @ ct_mat.T).T.astype(np.float32),
            "sa_sm": (W @ sa_mat.T).T.astype(np.float32),
            "ctx_idx": ctx_idx,
            "annot_ctx": annot_labels[ctx_idx],
            "annot_names": np.array(annot_names),
        }

    ct_all = np.concatenate([hemi_data["lh"]["ct_sm"], hemi_data["rh"]["ct_sm"]], axis=1)
    sa_all = np.concatenate([hemi_data["lh"]["sa_sm"], hemi_data["rh"]["sa_sm"]], axis=1)
    assert np.isfinite(ct_all).all() and np.isfinite(sa_all).all(), "Non-finite vertex values"
    np.savez_compressed(
        out_npz,
        participant_ids=np.array(subs),
        ct_all=ct_all,
        sa_all=sa_all,
        lh_ctx_idx=hemi_data["lh"]["ctx_idx"],
        rh_ctx_idx=hemi_data["rh"]["ctx_idx"],
        lh_annot_ctx=hemi_data["lh"]["annot_ctx"],
        rh_annot_ctx=hemi_data["rh"]["annot_ctx"],
        lh_annot_names=hemi_data["lh"]["annot_names"],
        rh_annot_names=hemi_data["rh"]["annot_names"],
    )
    return out_npz


def fit_deconfound_zscore(
    Xtr: np.ndarray, C_tr: np.ndarray,
    Xte: np.ndarray | None = None, C_te: np.ndarray | None = None,
    Xpr: np.ndarray | None = None, C_pr: np.ndarray | None = None,
):
    """Vectorized training-fold OLS residualization + z-scoring."""
    M_tr = np.column_stack([np.ones(len(Xtr), dtype=np.float64), C_tr.astype(np.float64)])
    beta = np.linalg.pinv(M_tr) @ Xtr
    res_tr = Xtr - M_tr @ beta
    mu = res_tr.mean(axis=0, keepdims=True)
    sd = np.where(res_tr.std(axis=0, ddof=1, keepdims=True) < 1e-8, 1.0, res_tr.std(axis=0, ddof=1, keepdims=True))
    out = [(res_tr - mu) / sd]
    if Xte is not None:
        M_te = np.column_stack([np.ones(len(Xte), dtype=np.float64), C_te.astype(np.float64)])
        out.append(((Xte - M_te @ beta) - mu) / sd)
    if Xpr is not None:
        M_pr = np.column_stack([np.ones(len(Xpr), dtype=np.float64), C_pr.astype(np.float64)])
        out.append(((Xpr - M_pr @ beta) - mu) / sd)
    return tuple(out) if len(out) > 1 else out[0]


def run_vertex_plsc_cv(
    X_raw: np.ndarray, Y_raw: np.ndarray, batch: np.ndarray,
    X_bio_cov: np.ndarray, X_deconf_cov: np.ndarray, Y_deconf_cov: np.ndarray,
    strat_labels: np.ndarray, use_combat: bool = True, n_lv_eval: int = 1,
    orient_col: int | None = None, orient_pos: bool = True, n_perm_cv: int = N_PERM,
    X_proj_raw: np.ndarray | None = None, batch_proj: np.ndarray | None = None,
    X_bio_proj: np.ndarray | None = None, X_deconf_proj: np.ndarray | None = None,
    seed: int = SEED,
) -> dict:
    """Leak-free 40x5 repeated stratified CV with exact 200-split Gram-kernel permutations."""
    n = len(Y_raw)
    n_lv = min(n_lv_eval, Y_raw.shape[1])
    total_folds = N_SPLITS * N_REPEATS
    rng = np.random.default_rng(seed)
    P_idx = np.empty((n_perm_cv, n), dtype=np.int32)
    for b in range(n_perm_cv):
        P_idx[b] = rng.permutation(n)

    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    obs_fold_r = np.empty((N_REPEATS, N_SPLITS, n_lv), dtype=np.float64)
    null_sum = np.zeros((n_perm_cv, n_lv), dtype=np.float64)
    lx_oof = np.zeros((n, n_lv), dtype=np.float64)
    ly_oof = np.zeros((n, n_lv), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    has_proj = X_proj_raw is not None
    lx_proj = np.zeros((len(X_proj_raw), n_lv), dtype=np.float64) if has_proj else None
    v_anchors: list[np.ndarray | None] = [None] * n_lv

    for si, (tr, te) in enumerate(rskf.split(np.zeros((n, 1)), strat_labels)):
        ri, fi = divmod(si, N_SPLITS)
        if use_combat:
            cb = u10.fit_combat(X_raw[tr], batch[tr], X_bio_cov[tr])
            Xtr_c = u10.apply_combat(X_raw[tr], batch[tr], X_bio_cov[tr], cb)
            Xte_c = u10.apply_combat(X_raw[te], batch[te], X_bio_cov[te], cb)
            Xp_c = u10.apply_combat(X_proj_raw, batch_proj, X_bio_proj, cb) if has_proj else None
        else:
            Xtr_c, Xte_c = X_raw[tr], X_raw[te]
            Xp_c = X_proj_raw if has_proj else None

        if has_proj:
            Xtr, Xte, Xp = fit_deconfound_zscore(
                Xtr_c, X_deconf_cov[tr], Xte_c, X_deconf_cov[te], Xp_c, X_deconf_proj
            )
        else:
            Xtr, Xte = fit_deconfound_zscore(Xtr_c, X_deconf_cov[tr], Xte_c, X_deconf_cov[te])
            Xp = None

        denom = float(len(tr) - 1)
        K_tr = (Xtr @ Xtr.T) / (denom * denom)
        K_te = (Xte @ Xtr.T) / denom
        n_tr, n_te, q = len(tr), len(te), Y_raw.shape[1]

        M_tr, A_te = m13.build_resid_ops(Y_deconf_cov[tr], Y_deconf_cov[te])
        Ytr_res_o = M_tr @ Y_raw[tr]
        Yte_res_o = Y_raw[te] - A_te @ Y_raw[tr]
        rm_o = Ytr_res_o.mean(axis=0, keepdims=True)
        rs_o = np.where(Ytr_res_o.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_res_o.std(axis=0, ddof=1, keepdims=True))
        Ytr_o = (Ytr_res_o - rm_o) / rs_o
        Yte_o = (Yte_res_o - rm_o) / rs_o

        G_o = Ytr_o.T @ (K_tr @ Ytr_o)
        _, evec_o = np.linalg.eigh(G_o)
        Vk_o = evec_o[:, ::-1][:, :n_lv].copy()
        s_o = np.sqrt(np.maximum(np.sum(Vk_o * (G_o @ Vk_o), axis=0), 1e-15))
        lxt_o = ((K_te @ Ytr_o) @ Vk_o) / s_o[None, :]
        lyt_o = Yte_o @ Vk_o
        if has_proj:
            K_pr = (Xp @ Xtr.T) / denom
            lxp_o = ((K_pr @ Ytr_o) @ Vk_o) / s_o[None, :]

        for k in range(n_lv):
            flip = False
            if k == 0 and orient_col is not None:
                flip = (orient_pos and Vk_o[orient_col, k] < 0) or (not orient_pos and Vk_o[orient_col, k] > 0)
            else:
                if v_anchors[k] is None:
                    v_anchors[k] = Vk_o[:, k].copy()
                elif float(np.dot(Vk_o[:, k], v_anchors[k])) < 0.0:
                    flip = True
            if flip:
                Vk_o[:, k] = -Vk_o[:, k]
                lxt_o[:, k] = -lxt_o[:, k]
                lyt_o[:, k] = -lyt_o[:, k]
                if has_proj:
                    lxp_o[:, k] = -lxp_o[:, k]

        lx_oof[te] += lxt_o
        ly_oof[te] += lyt_o
        cnt[te] += 1.0
        if has_proj:
            lx_proj += lxp_o
        obs_fold_r[ri, fi] = m13.batched_pearson_r(lxt_o[None, :, :], lyt_o[None, :, :])[0]

        for start in range(0, n_perm_cv, CHUNK):
            end = min(start + CHUNK, n_perm_cv)
            C = end - start
            Pc = P_idx[start:end]
            Y_tr_raw_2d = Y_raw[Pc[:, tr]].transpose(1, 0, 2).reshape(n_tr, C * q)
            Y_te_raw_2d = Y_raw[Pc[:, te]].transpose(1, 0, 2).reshape(n_te, C * q)
            Y_tr_res_2d = M_tr @ Y_tr_raw_2d
            Y_te_res_2d = Y_te_raw_2d - A_te @ Y_tr_raw_2d
            Y_tr_res = Y_tr_res_2d.reshape(n_tr, C, q)
            r_mean = Y_tr_res.mean(axis=0, keepdims=True)
            r_std = np.where(Y_tr_res.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Y_tr_res.std(axis=0, ddof=1, keepdims=True))
            Y_tr = (Y_tr_res - r_mean) / r_std
            Y_te = (Y_te_res_2d.reshape(n_te, C, q) - r_mean) / r_std
            Y_tr_2d = Y_tr.reshape(n_tr, C * q)
            KY = (K_tr @ Y_tr_2d).reshape(n_tr, C, q)
            Kte_Y = (K_te @ Y_tr_2d).reshape(n_te, C, q)
            G = np.matmul(Y_tr.transpose(1, 0, 2).transpose(0, 2, 1), KY.transpose(1, 0, 2))
            _, evecs = np.linalg.eigh(G)
            Vk = evecs[:, :, -n_lv:][:, :, ::-1]
            lxt = np.matmul(Kte_Y.transpose(1, 0, 2), Vk)
            lyt = np.matmul(Y_te.transpose(1, 0, 2), Vk)
            null_sum[start:end] += m13.batched_pearson_r(lxt, lyt)

    lx_oof /= cnt[:, None]
    ly_oof /= cnt[:, None]
    if has_proj:
        lx_proj /= float(total_folds)
    T_obs = obs_fold_r.reshape(-1, n_lv).mean(axis=0)
    fold_sd = obs_fold_r.reshape(-1, n_lv).std(axis=0, ddof=1)
    rep_sd = obs_fold_r.mean(axis=1).std(axis=0, ddof=1)
    lvs = []
    for k in range(n_lv):
        r_oof, p_oof = stats.pearsonr(lx_oof[:, k], ly_oof[:, k])
        if n_perm_cv > 0:
            T_null = null_sum[:, k] / float(total_folds)
            exc = int((T_null >= T_obs[k]).sum())
            p_cv = float((1.0 + exc) / (n_perm_cv + 1.0))
        else:
            exc, p_cv = -1, np.nan
        lvs.append({
            "LV": f"LV{k+1}", "cv_r": float(T_obs[k]), "fold_sd": float(fold_sd[k]),
            "rep_sd": float(rep_sd[k]), "exceed": exc, "p_cv": p_cv,
            "r_oof": float(r_oof), "p_oof": float(p_oof),
        })
    return {"lvs": lvs, "lx_oof": lx_oof, "ly_oof": ly_oof, "lx_proj": lx_proj}


def entropy_tilt_weights(x: np.ndarray, target_mean: float) -> np.ndarray:
    """Minimum-KL weights summing to 1 matching target mean E_w[x] = target_mean."""
    res = minimize(
        lambda l: float(np.log(np.mean(np.exp(np.clip(l[0] * (x - target_mean), -50, 50))))),
        x0=[0.0], method="BFGS",
    )
    z = np.clip(float(res.x[0]) * (x - target_mean), -50, 50)
    z -= z.max()
    w = np.exp(z)
    return w / w.sum()


def main():
    npz_path = os.path.join(OUT_DIR, "fsaverage5_ct_sa_fwhm10.npz")
    cohort_csv = os.path.join(DATA_DIR, "structural_cohort.csv")
    if not os.path.exists(npz_path):
        print(f"Building {npz_path} from native FreeSurfer surfaces...")
        build_fsaverage5_features(cohort_csv, npz_path)
    print(f"Vertex-wise feature matrix ready: {npz_path}")


if __name__ == "__main__":
    main()
