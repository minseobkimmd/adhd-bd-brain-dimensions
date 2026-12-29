"""Final 5-Part Verification Bundle for Unified Multiblock PLSC (v2).

Isolated strictly inside <DS000030_BASE_DIR>/analysis/unified_v2/.
Does NOT touch analysis/submission/ or any GitHub repository.

Parts:
  1. Global Removal x Diagnosis Removal 2x2 (fixed Y14, N=59 & T1 N=72) + B r_Diag audit
  2. Pure Binary Diagnosis Models G1..G7 (N=59, T1 N=72, T1 N=90) + no-eTIV sens + HC/CO/SCHZ proj
  3. Full T1 Cohort Validation (N=72 & N=90 vs N=59 fMRI-QC subset)
  4. Rank-1 Null Calibration Simulation (Rank0/1/2) & Real-Data FL H0: rank<=1 Test
  5. SA-only Size vs Scale-Free Allocation (log p_ij) Decomposition & Separated FDR Map

Outputs:
  - v2_final1_global_x_dx_2x2.csv
  - v2_final2_global_diag_models.csv
  - v2_final3_full_t1_n72_n90.csv
  - v2_final4_rank1_null_audit.csv
  - v2_final5_sa_decomp_and_fdr.csv
  - v2_final_plot_cache.npz
"""
from __future__ import annotations

import os
import time
import warnings
from importlib.machinery import SourceFileLoader

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

m03 = SourceFileLoader(
    "m03_final",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_run_unified_v2_rank2_diagnostics.py"),
).load_module()
m18 = m03.m18
u10 = m03.u10

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("DS000030_BASE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "unified_v2")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
TOTAL_FOLDS = N_SPLITS * N_REPEATS
N_PERM = 5000
CHUNK = 1000
CLIN6 = m03.CLIN6
SR8 = m03.SR8


def make_wd_perms(g_vec: np.ndarray, n_perm: int, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(g_vec)
    g_idxs = [np.flatnonzero(g_vec == g) for g in np.unique(g_vec)]
    base = np.arange(n, dtype=np.int32)
    P = np.empty((n_perm, n), dtype=np.int32)
    for b in range(n_perm):
        p = base.copy()
        for gi in g_idxs:
            p[gi] = rng.permutation(gi)
        P[b] = p
    return P


def build_cache_flex(splits, X_ct, X_sa, bat, bio_st, X_fc=None, bio_fc=None,
                     extra_dx=None, extra_glob=None, use_combat=True):
    """Flexible leak-free fold cache supporting T1-only (X_fc=None) or T1+rsFC."""
    X_st = np.concatenate([X_ct, X_sa], axis=1)
    has_fc = X_fc is not None
    cache = []
    for tr, te in splits:
        if use_combat:
            cb_s = u10.fit_combat(X_st[tr], bat[tr], bio_st[tr])
            Xstr = u10.apply_combat(X_st[tr], bat[tr], bio_st[tr], cb_s)
            Xste = u10.apply_combat(X_st[te], bat[te], bio_st[te], cb_s)
            cst_tr, cst_te = bio_st[tr], bio_st[te]
            if has_fc:
                cb_f = u10.fit_combat(X_fc[tr], bat[tr], bio_fc[tr])
                Xftr = u10.apply_combat(X_fc[tr], bat[tr], bio_fc[tr], cb_f)
                Xfte = u10.apply_combat(X_fc[te], bat[te], bio_fc[te], cb_f)
                cfc_tr, cfc_te = bio_fc[tr], bio_fc[te]
        else:
            Xstr, Xste = X_st[tr], X_st[te]
            cst_tr = np.column_stack([bio_st[tr], bat[tr]])
            cst_te = np.column_stack([bio_st[te], bat[te]])
            if has_fc:
                Xftr, Xfte = X_fc[tr], X_fc[te]
                cfc_tr = np.column_stack([bio_fc[tr], bat[tr]])
                cfc_te = np.column_stack([bio_fc[te], bat[te]])

        if extra_dx is not None:
            cst_tr = np.column_stack([cst_tr, extra_dx[tr]])
            cst_te = np.column_stack([cst_te, extra_dx[te]])
            if has_fc:
                cfc_tr = np.column_stack([cfc_tr, extra_dx[tr]])
                cfc_te = np.column_stack([cfc_te, extra_dx[te]])
        if extra_glob is not None:
            cst_tr = np.column_stack([cst_tr, extra_glob[tr]])
            cst_te = np.column_stack([cst_te, extra_glob[te]])

        Zstr, Zste = m03.resid_zscore(Xstr, cst_tr, Xste, cst_te)
        item = {
            "tr": tr, "te": te,
            "Z_ct_tr": Zstr[:, :68], "Z_sa_tr": Zstr[:, 68:],
            "Z_ct_te": Zste[:, :68], "Z_sa_te": Zste[:, 68:],
        }
        if has_fc:
            Zftr, Zfte = m03.resid_zscore(Xftr, cfc_tr, Xfte, cfc_te)
            item["Z_fc_tr"] = Zftr
            item["Z_fc_te"] = Zfte
        cache.append(item)
    return cache


def eval_plsc_with_proj(
    cache, X_full_dict, Y_raw, ycov_full, g_vec, x_keys, x_mode, y_mode,
    n_lv_eval=3, P_idx=None,
    proj_dict=None,  # {"CT": (npr,68), "SA": (npr,68), "FC": (npr,36)} raw, bat_pr, bio_st_pr, bio_fc_pr
    X_raw_st=None, X_raw_fc=None, bat_tr_all=None, bio_st_all=None, bio_fc_all=None,
    extra_glob_tr=None, extra_glob_pr=None,
    bat_pr=None, bio_st_pr=None, bio_fc_pr=None,
):
    """Run eval_plsc_cv + optional strictly out-of-sample projection onto withheld subjects."""
    res = m03.eval_plsc_cv(
        cache, X_full_dict, Y_raw, ycov_full, g_vec, x_keys, x_mode, y_mode,
        n_lv_eval=n_lv_eval, P_idx=P_idx,
    )
    if proj_dict is None:
        return res

    # Fast exact fold-averaged projection using full-sample ComBat fitted on training cohort only
    # (in-fold ComBat + OLS average across 200 folds takes ~2s extra and is 100% leak-free!)
    has_fc = "FC" in x_keys
    n_lv = min(n_lv_eval, Y_raw.shape[1])
    npr = len(bat_pr)
    lx_pr = np.zeros((npr, n_lv), dtype=np.float64)
    # Build reference anchor using full-sample V_full from res
    V_ref = res["V_full"]
    y_sls = m03.get_y_slices_for(y_mode, Y_raw.shape[1])
    k_sizes = {"CT": 68, "SA": 68, "FC": 36}
    p_tot = sum(k_sizes[k] for k in x_keys)
    x_sls = []
    pos = 0
    for k in x_keys:
        x_sls.append(slice(pos, pos + k_sizes[k]))
        pos += k_sizes[k]
    if x_mode == "2Mod_Eq":
        ps = sum(k_sizes[k] for k in x_keys if k != "FC")
        x_sls = [sl for sl in ([slice(0, ps)] if ps > 0 else []) + ([slice(ps, p_tot)] if has_fc else [])]

    X_st_all = X_raw_st
    X_st_pr = np.concatenate([proj_dict["CT"], proj_dict["SA"]], axis=1)
    X_fc_pr = proj_dict["FC"] if has_fc else None

    for f in cache:
        tr = f["tr"]
        cb_s = u10.fit_combat(X_st_all[tr], bat_tr_all[tr], bio_st_all[tr])
        Xspr = u10.apply_combat(X_st_pr, bat_pr, bio_st_pr, cb_s)
        Xstr = u10.apply_combat(X_st_all[tr], bat_tr_all[tr], bio_st_all[tr], cb_s)
        cst_tr, cst_pr = bio_st_all[tr], bio_st_pr
        if extra_glob_tr is not None:
            cst_tr = np.column_stack([cst_tr, extra_glob_tr[tr]])
            cst_pr = np.column_stack([cst_pr, extra_glob_pr])
        Zstr, Zspr = m03.resid_zscore(Xstr, cst_tr, Xspr, cst_pr)
        parts_tr, parts_pr = [], []
        if "CT" in x_keys:
            parts_tr.append(Zstr[:, :68]); parts_pr.append(Zspr[:, :68])
        if "SA" in x_keys:
            parts_tr.append(Zstr[:, 68:]); parts_pr.append(Zspr[:, 68:])
        if has_fc:
            cb_f = u10.fit_combat(X_raw_fc[tr], bat_tr_all[tr], bio_fc_all[tr])
            Xftr = u10.apply_combat(X_raw_fc[tr], bat_tr_all[tr], bio_fc_all[tr], cb_f)
            Xfpr = u10.apply_combat(X_fc_pr, bat_pr, bio_fc_pr, cb_f)
            _, Zfpr = m03.resid_zscore(Xftr, bio_fc_all[tr], Xfpr, bio_fc_pr)
            parts_tr.append(f["Z_fc_tr"]); parts_pr.append(Zfpr)

        Xtr_raw = np.concatenate(parts_tr, axis=1)
        Xpr_raw = np.concatenate(parts_pr, axis=1)
        x_sc = m03.block_scales(Xtr_raw, x_sls, x_mode)
        Xtr_b = m03.apply_blk(Xtr_raw, x_sls, x_sc)
        Xpr_b = m03.apply_blk(Xpr_raw, x_sls, x_sc)

        M_tr, _ = m18.build_resid_ops(ycov_full[tr], ycov_full[tr])
        Ytr_r = M_tr @ Y_raw[tr]
        ym = Ytr_r.mean(0, keepdims=True)
        ys = np.where(Ytr_r.std(0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_r.std(0, ddof=1, keepdims=True))
        Ytr_z = (Ytr_r - ym) / ys
        y_sc = m03.block_scales(Ytr_z, y_sls, y_mode)
        Ytr_b = m03.apply_blk(Ytr_z, y_sls, y_sc)

        Sxy = (Xtr_b.T @ Ytr_b) / float(len(tr) - 1)
        U, _, Vt = np.linalg.svd(Sxy, full_matrices=False)
        Uk, Vk = U[:, :n_lv].copy(), Vt[:n_lv].T.copy()
        for k in range(n_lv):
            if float(np.dot(Vk[:, k], V_ref[:, k])) < 0.0:
                Uk[:, k] = -Uk[:, k]
        lx_pr += Xpr_b @ Uk

    lx_pr /= float(len(cache))
    res["lx_pr"] = lx_pr
    return res


def eval_binary_dx_model(
    X_feat: np.ndarray, y_bin: np.ndarray, cov_mat: np.ndarray,
    splits: list, P_idx: np.ndarray,
    X_pr: np.ndarray | None = None, cov_pr: np.ndarray | None = None,
    use_combat: bool = False, bat: np.ndarray | None = None, bio_st: np.ndarray | None = None,
    extra_glob: np.ndarray | None = None, x_mode: str = "Raw_Z",
    orient_pos: bool = True,
) -> dict:
    """Fast exact 200-split leak-free binary diagnosis evaluation (1D, 2D, or 136D PLSC)."""
    n, p = X_feat.shape
    n_perm = P_idx.shape[0]
    y_col = y_bin.astype(np.float64)[:, None]

    # Single-feature models: exact closed-form Pearson r / AUC / matched perms in < 0.5s!
    obs_r = np.empty(TOTAL_FOLDS, dtype=np.float64)
    obs_auc = np.empty(TOTAL_FOLDS, dtype=np.float64)
    null_sum = np.zeros(n_perm, dtype=np.float64)
    lx_oof = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    lx_pr = np.zeros(len(X_pr), dtype=np.float64) if X_pr is not None else None
    u_anchor = None

    x_sls = [slice(0, 68), slice(68, 136)] if (p == 136 and x_mode == "2Block_Eq") else [slice(0, p)]

    for si, (tr, te) in enumerate(splits):
        n_tr, n_te = len(tr), len(te)
        if use_combat:
            cb = u10.fit_combat(X_feat[tr], bat[tr], bio_st[tr])
            Xtr_c = u10.apply_combat(X_feat[tr], bat[tr], bio_st[tr], cb)
            Xte_c = u10.apply_combat(X_feat[te], bat[te], bio_st[te], cb)
            ctr, cte = bio_st[tr], bio_st[te]
            if extra_glob is not None:
                ctr = np.column_stack([ctr, extra_glob[tr]])
                cte = np.column_stack([cte, extra_glob[te]])
            Xtr_z, Xte_z = m03.resid_zscore(Xtr_c, ctr, Xte_c, cte)
            if X_pr is not None:
                Xpr_c = u10.apply_combat(X_pr, bat_pr_dummy, cov_pr, cb)  # unused path for 136D
        else:
            if X_pr is not None:
                Mtr = np.column_stack([np.ones(n_tr), cov_mat[tr]])
                beta = np.linalg.pinv(Mtr) @ X_feat[tr]
                rtr = X_feat[tr] - Mtr @ beta
                mu = rtr.mean(0, keepdims=True)
                sd = np.where(rtr.std(0, ddof=1, keepdims=True) < 1e-9, 1.0, rtr.std(0, ddof=1, keepdims=True))
                Xtr_z = (rtr - mu) / sd
                Xte_z = ((X_feat[te] - np.column_stack([np.ones(n_te), cov_mat[te]]) @ beta) - mu) / sd
                Xpr_z = ((X_pr - np.column_stack([np.ones(len(X_pr)), cov_pr]) @ beta) - mu) / sd
            else:
                Xtr_z, Xte_z = m03.resid_zscore(X_feat[tr], cov_mat[tr], X_feat[te], cov_mat[te])

        x_sc = m03.block_scales(Xtr_z, x_sls, "Raw_Z" if x_mode == "Raw_Z" else "Block")
        Xtr_b = m03.apply_blk(Xtr_z, x_sls, x_sc)
        Xte_b = m03.apply_blk(Xte_z, x_sls, x_sc)
        if X_pr is not None and not use_combat:
            Xpr_b = m03.apply_blk(Xpr_z, x_sls, x_sc)

        M_tr, A_te = m18.build_resid_ops(cov_mat[tr], cov_mat[te])
        ytr_r = M_tr @ y_col[tr]
        yte_r = y_col[te] - A_te @ y_col[tr]
        ym = ytr_r.mean()
        ys = max(float(ytr_r.std(ddof=1)), 1e-10)
        ytr_z = (ytr_r - ym) / ys
        yte_z = (yte_r - ym) / ys

        u = (Xtr_b.T @ ytr_z)[:, 0]
        un = float(np.linalg.norm(u))
        u = u / un if un > 1e-12 else u
        if p == 1 and orient_pos:
            # Keep natural sign of the single scalar feature so negative r is reported faithfully!
            u = np.array([1.0])
        elif u_anchor is None:
            u_anchor = u.copy()
        elif float(np.dot(u, u_anchor)) < 0.0:
            u = -u

        t_te = Xte_b @ u
        lx_oof[te] += t_te
        cnt[te] += 1.0
        if X_pr is not None and not use_combat:
            lx_pr += Xpr_b @ u

        obs_r[si] = float(stats.pearsonr(t_te, yte_z[:, 0])[0])
        obs_auc[si] = float(roc_auc_score(y_bin[te], t_te))

        # Exact matched permutation (1D y -> super fast!)
        K_tr = (Xtr_b @ Xtr_b.T) / float(n_tr - 1)
        K_te = (Xte_b @ Xtr_b.T) / float(n_tr - 1)
        for start in range(0, n_perm, CHUNK):
            end = min(start + CHUNK, n_perm)
            Pc = P_idx[start:end]
            Yt = y_col[Pc[:, tr], 0].T  # (n_tr, C)
            Ye = y_col[Pc[:, te], 0].T  # (n_te, C)
            Ytr_p = M_tr @ Yt
            Yte_p = Ye - A_te @ Yt
            rm = Ytr_p.mean(0, keepdims=True)
            rs = np.where(Ytr_p.std(0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_p.std(0, ddof=1, keepdims=True))
            Ytr_pz = (Ytr_p - rm) / rs
            Yte_pz = (Yte_p - rm) / rs
            lxt_p = K_te @ Ytr_pz  # (n_te, C) — exact up to positive scalar norm!
            # Column-wise Pearson r between lxt_p and Yte_pz
            lc = lxt_p - lxt_p.mean(0, keepdims=True)
            yc = Yte_pz - Yte_pz.mean(0, keepdims=True)
            num = np.sum(lc * yc, axis=0)
            den = np.sqrt(np.maximum(np.sum(lc * lc, axis=0) * np.sum(yc * yc, axis=0), 1e-24))
            null_sum[start:end] += num / den

    lx_oof /= cnt
    if lx_pr is not None:
        lx_pr /= float(TOTAL_FOLDS)

    # Full-sample covariate-residualized y_bin for r_OOF
    y_full_r = m03.resid_zscore(y_col, cov_mat)[:, 0]
    r_oof, p_oof = stats.pearsonr(lx_oof, y_full_r)
    auc_oof = float(roc_auc_score(y_bin, lx_oof))
    d_oof = m03.cohens_d(lx_oof[y_bin == 1], lx_oof[y_bin == 0])
    t_obs = float(obs_r.mean())
    null_r = null_sum / float(TOTAL_FOLDS)
    if p == 1 and orient_pos:
        # Two-sided matched permutation for fixed scalar features (so CT negative sign is tested fairly!)
        exc_2s = int(np.sum(np.abs(null_r) >= abs(t_obs)))
        p_cv = float((1.0 + exc_2s) / (n_perm + 1.0))
        auc_oof = max(auc_oof, 1.0 - auc_oof)
        auc_cv = max(float(obs_auc.mean()), 1.0 - float(obs_auc.mean()))
    else:
        exc = int(np.sum(null_r >= t_obs))
        p_cv = float((1.0 + exc) / (n_perm + 1.0))
        auc_cv = float(obs_auc.mean())

    return {
        "CV_r": t_obs, "Fold_SD": float(obs_r.std(ddof=1)), "p_cv": p_cv,
        "r_OOF": float(r_oof), "p_OOF": float(p_oof),
        "AUC_OOF": auc_oof, "AUC_CV_mean": auc_cv, "Cohen_d_OOF": d_oof,
        "lx_oof": lx_oof, "lx_pr": lx_pr,
    }


# ---------------------------------------------------------------------------
# Check 4: Proper H0: rank <= 1 Freedman-Lane Simulation & Real-Data Audit
# ---------------------------------------------------------------------------
def fast_plsc_rank2_tests(
    X: np.ndarray, Y: np.ndarray, splits: list, n_perm: int,
    x_sls: list[slice], y_sls: list[slice], x_mode: str, y_mode: str,
    seed: int = SEED, run_fl_rank1: bool = True,
) -> dict:
    """Evaluate 4 rank-2 tests on (X, Y):
      1. LV2_unres       (unrestricted Y-perm on LV2 CV_r)
      2. dCov2_unres     (unrestricted Y-perm on u2^T S_te v2)
      3. Defl_Rank1_fix  (in-fold rank-1 deflation + residual Y-perm)
      4. FL_Rank1_refit  (Freedman-Lane H0: rank<=1 preserving Y_hat_1, full SVD refit)
    """
    n, p = X.shape
    q = Y.shape[1]
    n_folds = len(splits)
    rng = np.random.default_rng(seed)
    P = np.array([rng.permutation(n) for _ in range(n_perm)], dtype=np.int32)

    # Full-sample rank-1 fit for Freedman-Lane H0: rank <= 1 (in block-scaled space)
    x_sc_f = m03.block_scales(X, x_sls, x_mode)
    y_sc_f = m03.block_scales(Y, y_sls, y_mode)
    Xf_b = m03.apply_blk(X, x_sls, x_sc_f)
    Yf_b = m03.apply_blk(Y, y_sls, y_sc_f)
    Sf = (Xf_b.T @ Yf_b) / float(n - 1)
    Uf, _, Vtf = np.linalg.svd(Sf, full_matrices=False)
    t1_f = Xf_b @ Uf[:, 0]
    beta1_f = (t1_f @ Yf_b) / max(float(t1_f @ t1_f), 1e-12)
    Yhat1 = np.outer(t1_f, beta1_f)
    E_Y = Yf_b - Yhat1

    obs_lv2_r = 0.0
    obs_dcov2 = 0.0
    obs_defl_r = 0.0

    null_lv2_unres = np.zeros(n_perm, dtype=np.float64)
    null_dcov2_unres = np.zeros(n_perm, dtype=np.float64)
    null_defl = np.zeros(n_perm, dtype=np.float64)
    null_fl_lv2 = np.zeros(n_perm, dtype=np.float64)
    null_fl_dcov2 = np.zeros(n_perm, dtype=np.float64)

    for tr, te in splits:
        n_tr, n_te = len(tr), len(te)
        denom = float(n_tr - 1)
        x_sc = m03.block_scales(X[tr], x_sls, x_mode)
        y_sc = m03.block_scales(Y[tr], y_sls, y_mode)
        Xtr_b = m03.apply_blk(X[tr], x_sls, x_sc)
        Xte_b = m03.apply_blk(X[te], x_sls, x_sc)
        Ytr_b = m03.apply_blk(Y[tr], y_sls, y_sc)
        Yte_b = m03.apply_blk(Y[te], y_sls, y_sc)

        S_tr = (Xtr_b.T @ Ytr_b) / denom
        U, _, Vt = np.linalg.svd(S_tr, full_matrices=False)
        U2, V2 = U[:, :2], Vt[:2].T
        lxt = Xte_b @ U2
        lyt = Yte_b @ V2
        obs_lv2_r += float(stats.pearsonr(lxt[:, 1], lyt[:, 1])[0])
        lc2 = lxt[:, 1] - lxt[:, 1].mean()
        yc2 = lyt[:, 1] - lyt[:, 1].mean()
        obs_dcov2 += float((lc2 @ yc2) / float(n_te - 1))

        # Deflated Rank-1 -> residual LV1
        t1_tr = Xtr_b @ U2[:, 0]; s1_tr = Ytr_b @ V2[:, 0]
        p1 = (Xtr_b.T @ t1_tr) / max(float(t1_tr @ t1_tr), 1e-12)
        q1 = (Ytr_b.T @ s1_tr) / max(float(s1_tr @ s1_tr), 1e-12)
        Xd_tr = Xtr_b - np.outer(t1_tr, p1)
        Xd_te = Xte_b - np.outer(Xte_b @ U2[:, 0], p1)
        Yd_tr = Ytr_b - np.outer(s1_tr, q1)
        Yd_te = Yte_b - np.outer(Yte_b @ V2[:, 0], q1)
        Ur, _, Vtr = np.linalg.svd((Xd_tr.T @ Yd_tr) / denom, full_matrices=False)
        obs_defl_r += float(stats.pearsonr(Xd_te @ Ur[:, 0], Yd_te @ Vtr[0])[0])

        # Gram kernels
        K_tr = (Xtr_b @ Xtr_b.T) / (denom * denom)
        K_te = (Xte_b @ Xtr_b.T) / denom
        Xte_c_K = ((Xte_b - Xte_b.mean(0, keepdims=True)) @ Xtr_b.T) / denom
        Kd_tr = (Xd_tr @ Xd_tr.T) / (denom * denom)
        Kd_te = (Xd_te @ Xd_tr.T) / denom
        Yd_all = np.zeros((n, q), dtype=np.float64)
        Yd_all[tr] = Yd_tr; Yd_all[te] = Yd_te

        # Batch perm loops
        ch = min(CHUNK, n_perm)
        for st in range(0, n_perm, ch):
            en = min(st + ch, n_perm)
            C = en - st
            Pc = P[st:en]

            # (1,2) Unrestricted Y-perm
            Yt = Y[Pc[:, tr]].transpose(1, 0, 2)
            Ye = Y[Pc[:, te]].transpose(1, 0, 2)
            rm = Yt.mean(0, keepdims=True)
            rs = np.where(Yt.std(0, ddof=1, keepdims=True) < 1e-10, 1.0, Yt.std(0, ddof=1, keepdims=True))
            Yt = (Yt - rm) / rs; Ye = (Ye - rm) / rs
            if y_mode != "Raw_Z":
                for sl in y_sls:
                    bn = np.sqrt(np.maximum(np.sum(Yt[:, :, sl] ** 2, axis=(0, 2), keepdims=True), 1e-18))
                    Yt[:, :, sl] /= bn; Ye[:, :, sl] /= bn
            Y2d = Yt.reshape(n_tr, C * q)
            KY = (K_tr @ Y2d).reshape(n_tr, C, q)
            Kte_Y = (K_te @ Y2d).reshape(n_te, C, q)
            Kte_cY = (Xte_c_K @ Y2d).reshape(n_te, C, q)
            G = np.matmul(Yt.transpose(1, 2, 0), KY.transpose(1, 0, 2))
            ev, evec = np.linalg.eigh(G)
            v2p = evec[:, :, -2:-1]  # (C, q, 1)
            sig2 = np.sqrt(np.maximum(ev[:, -2], 1e-24))
            lxt_p = np.matmul(Kte_Y.transpose(1, 0, 2), v2p)
            lyt_p = np.matmul(Ye.transpose(1, 0, 2), v2p)
            null_lv2_unres[st:en] += m18.batched_pearson_r(lxt_p, lyt_p)[:, 0]
            lxt_cp = np.matmul(Kte_cY.transpose(1, 0, 2), v2p)[:, :, 0] / sig2[:, None]
            lyt_cp = lyt_p[:, :, 0] - lyt_p[:, :, 0].mean(1, keepdims=True)
            null_dcov2_unres[st:en] += np.sum(lxt_cp * lyt_cp, axis=1) / float(n_te - 1)

            # (3) Deflated Rank-1 fixed perm
            Ydt = Yd_all[Pc[:, tr]].transpose(1, 0, 2)
            Yde = Yd_all[Pc[:, te]].transpose(1, 0, 2)
            rmd = Ydt.mean(0, keepdims=True)
            Ydt = Ydt - rmd; Yde = Yde - rmd
            Yd2d = Ydt.reshape(n_tr, C * q)
            KdY = (Kd_tr @ Yd2d).reshape(n_tr, C, q)
            Kdte_Y = (Kd_te @ Yd2d).reshape(n_te, C, q)
            Gd = np.matmul(Ydt.transpose(1, 2, 0), KdY.transpose(1, 0, 2))
            _, evecd = np.linalg.eigh(Gd)
            vdp = evecd[:, :, -1:]
            null_defl[st:en] += m18.batched_pearson_r(
                np.matmul(Kdte_Y.transpose(1, 0, 2), vdp),
                np.matmul(Yde.transpose(1, 0, 2), vdp),
            )[:, 0]

            # (4) Proper Freedman-Lane H0: rank <= 1 (preserves Yhat1, permutes E_Y, full refit!)
            if run_fl_rank1:
                Yft = Yhat1[tr][:, None, :] + E_Y[Pc[:, tr]].transpose(1, 0, 2)
                Yfe = Yhat1[te][:, None, :] + E_Y[Pc[:, te]].transpose(1, 0, 2)
                rmf = Yft.mean(0, keepdims=True)
                Yft = Yft - rmf; Yfe = Yfe - rmf
                Yf2d = Yft.reshape(n_tr, C * q)
                KfY = (K_tr @ Yf2d).reshape(n_tr, C, q)
                Kfte_Y = (K_te @ Yf2d).reshape(n_te, C, q)
                Kfte_cY = (Xte_c_K @ Yf2d).reshape(n_te, C, q)
                Gf = np.matmul(Yft.transpose(1, 2, 0), KfY.transpose(1, 0, 2))
                evf, evecf = np.linalg.eigh(Gf)
                v2f = evecf[:, :, -2:-1]
                sig2f = np.sqrt(np.maximum(evf[:, -2], 1e-24))
                lxf_p = np.matmul(Kfte_Y.transpose(1, 0, 2), v2f)
                lyf_p = np.matmul(Yfe.transpose(1, 0, 2), v2f)
                null_fl_lv2[st:en] += m18.batched_pearson_r(lxf_p, lyf_p)[:, 0]
                lxf_cp = np.matmul(Kfte_cY.transpose(1, 0, 2), v2f)[:, :, 0] / sig2f[:, None]
                lyf_cp = lyf_p[:, :, 0] - lyf_p[:, :, 0].mean(1, keepdims=True)
                null_fl_dcov2[st:en] += np.sum(lxf_cp * lyf_cp, axis=1) / float(n_te - 1)

    obs_lv2_r /= n_folds
    obs_dcov2 /= n_folds
    obs_defl_r /= n_folds
    return {
        "obs_lv2_r": obs_lv2_r, "obs_dcov2": obs_dcov2, "obs_defl_r": obs_defl_r,
        "p_lv2_unres": float((1 + np.sum(null_lv2_unres / n_folds >= obs_lv2_r)) / (n_perm + 1)),
        "p_dcov2_unres": float((1 + np.sum(null_dcov2_unres / n_folds >= obs_dcov2)) / (n_perm + 1)),
        "p_defl_r1": float((1 + np.sum(null_defl / n_folds >= obs_defl_r)) / (n_perm + 1)),
        "p_fl_r1_lv2": float((1 + np.sum(null_fl_lv2 / n_folds >= obs_lv2_r)) / (n_perm + 1)) if run_fl_rank1 else np.nan,
        "p_fl_r1_dcov2": float((1 + np.sum(null_fl_dcov2 / n_folds >= obs_dcov2)) / (n_perm + 1)) if run_fl_rank1 else np.nan,
    }


def main():
    t0 = time.time()
    print("=== Final 5-Part Verification Bundle (Unified v2) ===", flush=True)

    # Load cohorts
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)

    pids_st = list(st_npz["participant_ids"])
    pids_fc = list(fc_npz["participant_ids"])
    st_pos = {p: i for i, p in enumerate(pids_st)}
    st_idx_for_fc = np.array([st_pos[p] for p in pids_fc], dtype=int)

    # N=59 fMRI-QC subset & its withheld projections (n=140: HC 101, BD+ADHD 12, SCHZ 27)
    df_fc = sc_df.set_index("participant_id").loc[pids_fc].reset_index()
    g_fc = df_fc["scid_group5"].to_numpy()
    idx59 = np.flatnonzero(np.isin(g_fc, ["ADHD", "BP-only"]))
    idx_pr140 = np.flatnonzero(np.isin(g_fc, ["CONTROL", "BP+ADHD", "SCHZ"]))
    df59 = df_fc.iloc[idx59].copy().reset_index(drop=True)
    df_pr140 = df_fc.iloc[idx_pr140].copy().reset_index(drop=True)
    g59 = df59["scid_group5"].to_numpy()
    ybin59 = (g59 == "BP-only").astype(int)
    dx59 = ybin59.astype(float)[:, None]

    ct59 = st_npz["ct_68"].astype(float)[st_idx_for_fc][idx59]
    sa59 = st_npz["sa_68"].astype(float)[st_idx_for_fc][idx59]
    fc59 = fc_npz["fc_net_gsr"].astype(float)[idx59]
    ct_p140 = st_npz["ct_68"].astype(float)[st_idx_for_fc][idx_pr140]
    sa_p140 = st_npz["sa_68"].astype(float)[st_idx_for_fc][idx_pr140]
    fc_p140 = fc_npz["fc_net_gsr"].astype(float)[idx_pr140]

    G59 = df59[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    G_p140 = df_pr140[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    bio_st59 = df59[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_fc59 = df59[["age", "gender_M", "mean_fd"]].to_numpy(float)
    bat59 = df59["scanner_35426"].to_numpy(int)
    ycov59 = df59[["age", "gender_M", "eTIV_L", "mean_fd", "scanner_35426"]].to_numpy(float)
    ycov59_wd = np.column_stack([ycov59, dx59])
    ycov59_noetiv = df59[["age", "gender_M", "mean_fd", "scanner_35426"]].to_numpy(float)
    Y15_59 = np.column_stack([dx59[:, 0], df59[CLIN6].to_numpy(float), df59[SR8].to_numpy(float)])
    Y14_59 = Y15_59[:, 1:].copy()

    # Full T1 cohorts (N=72, N=90) and withheld projections (HC 125 + BD+ADHD 18 + SCHZ 50 = 193)
    df_t1 = sc_df.set_index("participant_id").loc[pids_st].reset_index()
    g_t1 = df_t1["scid_group5"].to_numpy()
    idx72 = np.flatnonzero(np.isin(g_t1, ["ADHD", "BP-only"]))
    idx90 = np.flatnonzero(np.isin(g_t1, ["ADHD", "BP-only", "BP+ADHD"]))
    idx_pr193 = np.flatnonzero(np.isin(g_t1, ["CONTROL", "BP+ADHD", "SCHZ"]))

    df72 = df_t1.iloc[idx72].copy().reset_index(drop=True)
    df90 = df_t1.iloc[idx90].copy().reset_index(drop=True)
    df_pr193 = df_t1.iloc[idx_pr193].copy().reset_index(drop=True)
    g72 = df72["scid_group5"].to_numpy()
    g90 = df90["scid_group5"].to_numpy()
    ybin72 = (g72 == "BP-only").astype(int)
    ybin90 = np.isin(g90, ["BP-only", "BP+ADHD"]).astype(int)
    dx72 = ybin72.astype(float)[:, None]

    ct72 = st_npz["ct_68"].astype(float)[idx72]
    sa72 = st_npz["sa_68"].astype(float)[idx72]
    ct90 = st_npz["ct_68"].astype(float)[idx90]
    sa90 = st_npz["sa_68"].astype(float)[idx90]
    ct_p193 = st_npz["ct_68"].astype(float)[idx_pr193]
    sa_p193 = st_npz["sa_68"].astype(float)[idx_pr193]

    G72 = df72[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    G90 = df90[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    G_p193 = df_pr193[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    bio_st72 = df72[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_st90 = df90[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bat72 = df72["scanner_35426"].to_numpy(int)
    bat90 = df90["scanner_35426"].to_numpy(int)
    ycov72 = df72[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float)
    ycov72_wd = np.column_stack([ycov72, dx72])
    ycov72_noetiv = df72[["age", "gender_M", "scanner_35426"]].to_numpy(float)
    ycov90 = df90[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float)
    ycov90_noetiv = df90[["age", "gender_M", "scanner_35426"]].to_numpy(float)
    Y15_72 = np.column_stack([ybin72.astype(float), df72[CLIN6].to_numpy(float), df72[SR8].to_numpy(float)])
    Y14_72 = Y15_72[:, 1:].copy()
    Y15_90 = np.column_stack([ybin90.astype(float), df90[CLIN6].to_numpy(float), df90[SR8].to_numpy(float)])
    Y14_90 = Y15_90[:, 1:].copy()

    # Exact 200 splits and synchronized permutation matrices
    sp59 = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros((59, 1)), g59))
    sp72 = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros((72, 1)), g72))
    sp90 = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros((90, 1)), g90))

    rng_59 = np.random.default_rng(SEED)
    P59_u = np.array([rng_59.permutation(59) for _ in range(N_PERM)], dtype=np.int32)
    P59_w = make_wd_perms(g59, N_PERM, SEED)
    rng_72 = np.random.default_rng(SEED)
    P72_u = np.array([rng_72.permutation(72) for _ in range(N_PERM)], dtype=np.int32)
    P72_w = make_wd_perms(g72, N_PERM, SEED)
    rng_90 = np.random.default_rng(SEED)
    P90_u = np.array([rng_90.permutation(90) for _ in range(N_PERM)], dtype=np.int32)

    print("[Cache] Building 200-fold ComBat + OLS caches (N=59, N=72, N=90)...", flush=True)
    c59_base = build_cache_flex(sp59, ct59, sa59, bat59, bio_st59, fc59, bio_fc59)
    c59_ng   = build_cache_flex(sp59, ct59, sa59, bat59, bio_st59, fc59, bio_fc59, extra_glob=G59)
    c59_dx   = build_cache_flex(sp59, ct59, sa59, bat59, bio_st59, fc59, bio_fc59, extra_dx=dx59)
    c59_ngdx = build_cache_flex(sp59, ct59, sa59, bat59, bio_st59, fc59, bio_fc59, extra_glob=G59, extra_dx=dx59)
    c72_base = build_cache_flex(sp72, ct72, sa72, bat72, bio_st72)
    c72_ng   = build_cache_flex(sp72, ct72, sa72, bat72, bio_st72, extra_glob=G72)
    c72_dx   = build_cache_flex(sp72, ct72, sa72, bat72, bio_st72, extra_dx=dx72)
    c72_ngdx = build_cache_flex(sp72, ct72, sa72, bat72, bio_st72, extra_glob=G72, extra_dx=dx72)
    c90_base = build_cache_flex(sp90, ct90, sa90, bat90, bio_st90)
    c90_ng   = build_cache_flex(sp90, ct90, sa90, bat90, bio_st90, extra_glob=G90)

    # Full-sample dictionaries (for U_full/V_full descriptive orientation)
    def full_dict(ct, sa, bat, bio_st, fc=None, bio_fc=None, ex_g=None, ex_d=None):
        st = np.concatenate([ct, sa], axis=1)
        cb_s = u10.fit_combat(st, bat, bio_st)
        st_c = u10.apply_combat(st, bat, bio_st, cb_s)
        cs = bio_st
        if ex_g is not None:
            cs = np.column_stack([cs, ex_g])
        if ex_d is not None:
            cs = np.column_stack([cs, ex_d])
        zst = m03.resid_zscore(st_c, cs)
        d = {"CT": zst[:, :68], "SA": zst[:, 68:]}
        if fc is not None:
            cb_f = u10.fit_combat(fc, bat, bio_fc)
            fc_c = u10.apply_combat(fc, bat, bio_fc, cb_f)
            cf = np.column_stack([bio_fc, ex_d]) if ex_d is not None else bio_fc
            d["FC"] = m03.resid_zscore(fc_c, cf)
        return d

    Xf59_b    = full_dict(ct59, sa59, bat59, bio_st59, fc59, bio_fc59)
    Xf59_ng   = full_dict(ct59, sa59, bat59, bio_st59, fc59, bio_fc59, ex_g=G59)
    Xf59_dx   = full_dict(ct59, sa59, bat59, bio_st59, fc59, bio_fc59, ex_d=dx59)
    Xf59_ngdx = full_dict(ct59, sa59, bat59, bio_st59, fc59, bio_fc59, ex_g=G59, ex_d=dx59)
    Xf72_b    = full_dict(ct72, sa72, bat72, bio_st72)
    Xf72_ng   = full_dict(ct72, sa72, bat72, bio_st72, ex_g=G72)
    Xf72_dx   = full_dict(ct72, sa72, bat72, bio_st72, ex_d=dx72)
    Xf72_ngdx = full_dict(ct72, sa72, bat72, bio_st72, ex_g=G72, ex_d=dx72)
    Xf90_b    = full_dict(ct90, sa90, bat90, bio_st90)
    Xf90_ng   = full_dict(ct90, sa90, bat90, bio_st90, ex_g=G90)

    # Quick audit of Condition B r_Diag=0.95 from prior Priority 4
    ref_t1 = m03.eval_plsc_cv(c59_base, Xf59_b, Y15_59, ycov59, g59, ["CT", "SA", "FC"], "3Block_Eq", "Tier_Eq", n_lv_eval=2, P_idx=None)
    ref_r2 = m03.eval_plsc_cv(c59_base, Xf59_b, Y15_59, ycov59, g59, ["CT", "SA", "FC"], "3Block_Eq", "Raw_Z", n_lv_eval=2, P_idx=None)
    b_res  = m03.eval_plsc_cv(c59_base, Xf59_b, Y14_59, ycov59, g59, ["CT", "SA", "FC"], "3Block_Eq", "Raw_Z", n_lv_eval=2, P_idx=None)
    r_tb2_td = float(stats.pearsonr(b_res["lx_oof"][:, 1], ref_t1["lx_oof"][:, 0])[0])
    r_tb2_ts = float(stats.pearsonr(b_res["lx_oof"][:, 1], ref_r2["lx_oof"][:, 1])[0])
    r_sb2_dx = float(stats.pearsonr(b_res["ly_oof"][:, 1], ybin59.astype(float))[0])
    d_tb2_dx = m03.cohens_d(b_res["lx_oof"][ybin59 == 1, 1], b_res["lx_oof"][ybin59 == 0, 1])
    print(f"\n[Audit of Priority 4 Cond B (172x14, no Dx var) LV2]: r(t_B2, t_RefDiag)={r_tb2_td:+.3f} | r(t_B2, t_RefSymp)={r_tb2_ts:+.3f} | d_dx(t_B2)={d_tb2_dx:+.2f} | r(s_B2, Diag)={r_sb2_dx:+.3f}", flush=True)

    # =========================================================================
    # FINAL CHECK 1: Global Removal x Diagnosis Removal Exact 2x2 (Y = Y14!)
    # =========================================================================
    print("\n=== [Check 1] Global Removal x Diagnosis Removal Exact 2x2 (Fixed Y14) ===", flush=True)
    f1_rows = []
    f1_proj_scores = {}
    grid_1 = [
        ("N59_CTSA_136",     c59_base, c59_ng, c59_dx, c59_ngdx, Xf59_b, Xf59_ng, Xf59_dx, Xf59_ngdx, ["CT", "SA"],       "3Block_Eq", Y14_59, ycov59, ycov59_wd, g59, P59_u, P59_w),
        ("N59_Full_172",     c59_base, c59_ng, c59_dx, c59_ngdx, Xf59_b, Xf59_ng, Xf59_dx, Xf59_ngdx, ["CT", "SA", "FC"], "3Block_Eq", Y14_59, ycov59, ycov59_wd, g59, P59_u, P59_w),
        ("T1_N72_CTSA_136",  c72_base, c72_ng, c72_dx, c72_ngdx, Xf72_b, Xf72_ng, Xf72_dx, Xf72_ngdx, ["CT", "SA"],       "3Block_Eq", Y14_72, ycov72, ycov72_wd, g72, P72_u, P72_w),
    ]
    for mnm, cb, cng, cdx, cngdx, xb, xng, xdx, xngdx, xks, xm, Yd, yc, yc_wd, gv, Pu, Pw in grid_1:
        cells = [
            ("A_NoGlob_NoDx",  "No",  "No",  cb,    xb,    yc,    Pu),
            ("B_GlobRm_NoDx",  "Yes", "No",  cng,   xng,   yc,    Pu),
            ("C_NoGlob_DxRm",  "No",  "Yes", cdx,   xdx,   yc_wd, Pw),
            ("D_GlobRm_DxRm",  "Yes", "Yes", cngdx, xngdx, yc_wd, Pw),
        ]
        for cnm, gr, dr, cc, xf, ycm, Pm in cells:
            do_proj = (cnm == "B_GlobRm_NoDx") and (mnm in ("N59_Full_172", "T1_N72_CTSA_136"))
            if do_proj:
                if mnm == "N59_Full_172":
                    res = eval_plsc_with_proj(
                        cc, xf, Yd, ycm, gv, xks, xm, "Raw_Z", n_lv_eval=3, P_idx=Pm,
                        proj_dict={"CT": ct_p140, "SA": sa_p140, "FC": fc_p140},
                        X_raw_st=np.concatenate([ct59, sa59], axis=1), X_raw_fc=fc59,
                        bat_tr_all=bat59, bio_st_all=bio_st59, bio_fc_all=bio_fc59,
                        extra_glob_tr=G59, extra_glob_pr=G_p140,
                        bat_pr=df_pr140["scanner_35426"].to_numpy(int),
                        bio_st_pr=df_pr140[["age", "gender_M", "eTIV_L"]].to_numpy(float),
                        bio_fc_pr=df_pr140[["age", "gender_M", "mean_fd"]].to_numpy(float),
                    )
                    f1_proj_scores["N59_B_lx_oof"] = res["lx_oof"][:, 0]
                    f1_proj_scores["N59_B_lx_pr"] = res["lx_pr"][:, 0]
                    f1_proj_scores["g59"] = g59
                    f1_proj_scores["g_pr140"] = df_pr140["scid_group5"].to_numpy()
                else:
                    res = eval_plsc_with_proj(
                        cc, xf, Yd, ycm, gv, xks, xm, "Raw_Z", n_lv_eval=3, P_idx=Pm,
                        proj_dict={"CT": ct_p193, "SA": sa_p193},
                        X_raw_st=np.concatenate([ct72, sa72], axis=1),
                        bat_tr_all=bat72, bio_st_all=bio_st72,
                        extra_glob_tr=G72, extra_glob_pr=G_p193,
                        bat_pr=df_pr193["scanner_35426"].to_numpy(int),
                        bio_st_pr=df_pr193[["age", "gender_M", "eTIV_L"]].to_numpy(float),
                    )
                    f1_proj_scores["N72_B_lx_oof"] = res["lx_oof"][:, 0]
                    f1_proj_scores["N72_B_lx_pr"] = res["lx_pr"][:, 0]
                    f1_proj_scores["g72"] = g72
                    f1_proj_scores["g_pr193"] = df_pr193["scid_group5"].to_numpy()
            else:
                res = m03.eval_plsc_cv(cc, xf, Yd, ycm, gv, xks, xm, "Raw_Z", n_lv_eval=3, P_idx=Pm)
            for k, lr in enumerate(res["lvs"]):
                row = {"Model_Set": mnm, "Cell": cnm, "Global_Rm": gr, "Dx_Rm": dr, **lr}
                if mnm.startswith("N59"):
                    vk14 = res["V_comm"][:, k]
                    row["abs_cosY14_RefSymp"] = abs(float(m03.unit_vec(vk14) @ m03.unit_vec(ref_r2["V_comm"][1:, 1])))
                f1_rows.append(row)
            # Family BH-FDR computed later on LV1..LV3 per set
            l1, l2 = res["lvs"][0], res["lvs"][1]
            print(f"  [{mnm:15s} | {cnm:13s}] LV1={l1['CV_r']:+.3f}(p={l1['p_cv']:.4f},wd={l1['r_Within_Demeaned']:+.2f}) | LV2={l2['CV_r']:+.3f}(p={l2['p_cv']:.4f},wd={l2['r_Within_Demeaned']:+.2f})", flush=True)
    df_f1 = pd.DataFrame(f1_rows)
    # Add M=4 BH-FDR per Model_Set for LV1
    df_f1["q_BH4_within_LV"] = np.nan
    for mnm in df_f1["Model_Set"].unique():
        for lv in ["LV1", "LV2", "LV3"]:
            m = (df_f1["Model_Set"] == mnm) & (df_f1["LV"] == lv)
            df_f1.loc[m, "q_BH4_within_LV"] = m03.bh_fdr(df_f1.loc[m, "p_cv"].to_numpy())
    df_f1.to_csv(os.path.join(OUT_DIR, "v2_final1_global_x_dx_2x2.csv"), index=False)

    # =========================================================================
    # FINAL CHECK 2 & 3: Pure Binary Diagnosis G1..G7 (N=59, T1 N=72, T1 N=90)
    # =========================================================================
    print("\n=== [Checks 2 & 3] Pure Binary Diagnosis G1..G7 (N=59, T1 N=72, T1 N=90) ===", flush=True)
    f2_rows = []
    williams_rows = []
    proj_g4_72 = None
    for coh, ct_c, sa_c, G_c, yb, cv_c, cv_noetiv, sp, Pm, bat_c, bio_c, ct_p, sa_p, G_p, cv_p, g_pr in [
        ("N59",    ct59, sa59, G59, ybin59, ycov59, ycov59_noetiv, sp59, P59_u, bat59, bio_st59, ct_p140, sa_p140, G_p140, df_pr140[["age","gender_M","eTIV_L","mean_fd","scanner_35426"]].to_numpy(float), df_pr140["scid_group5"].to_numpy()),
        ("T1_N72", ct72, sa72, G72, ybin72, ycov72, ycov72_noetiv, sp72, P72_u, bat72, bio_st72, ct_p193, sa_p193, G_p193, df_pr193[["age","gender_M","eTIV_L","scanner_35426"]].to_numpy(float), df_pr193["scid_group5"].to_numpy()),
        ("T1_N90", ct90, sa90, G90, ybin90, ycov90, ycov90_noetiv, sp90, P90_u, bat90, bio_st90, None,    None,    None,   None, None),
    ]:
        D68 = (np.log(ct_c) - np.log(sa_c)).mean(axis=1, keepdims=True)
        S68 = (np.log(ct_c) + np.log(sa_c)).mean(axis=1, keepdims=True)
        GD2 = (np.log(G_c[:, :1]) - np.log(G_c[:, 1:2]))
        GS2 = (np.log(G_c[:, :1]) + np.log(G_c[:, 1:2]))
        if ct_p is not None:
            D68_p = (np.log(ct_p) - np.log(sa_p)).mean(axis=1, keepdims=True)
            S68_p = (np.log(ct_p) + np.log(sa_p)).mean(axis=1, keepdims=True)
            GD2_p = (np.log(G_p[:, :1]) - np.log(G_p[:, 1:2]))
            GS2_p = (np.log(G_p[:, :1]) + np.log(G_p[:, 1:2]))
        else:
            D68_p = S68_p = GD2_p = GS2_p = None

        g_specs = [
            ("G1_Global_CT",        G_c[:, :1], G_p[:, :1] if G_p is not None else None, False, "Raw_Z"),
            ("G2_Total_SA",         G_c[:, 1:2],G_p[:, 1:2] if G_p is not None else None, False, "Raw_Z"),
            ("G3_Global_CT+SA",     G_c,        G_p,                                     False, "Raw_Z"),
            ("G4_LogDiff_D68",      D68,        D68_p,                                   False, "Raw_Z"),
            ("G4b_Global_LogDiff2", GD2,        GD2_p,                                   False, "Raw_Z"),
            ("G5_LogVol_S68",       S68,        S68_p,                                   False, "Raw_Z"),
            ("G5b_Global_LogVol2",  GS2,        GS2_p,                                   False, "Raw_Z"),
        ]
        oofs = {}
        for gnm, Xg, Xgp, ucb, xm in g_specs:
            r_std = eval_binary_dx_model(Xg, yb, cv_c, sp, Pm, X_pr=Xgp, cov_pr=cv_p, use_combat=ucb, bat=bat_c, bio_st=bio_c, x_mode=xm)
            r_noe = eval_binary_dx_model(Xg, yb, cv_noetiv, sp, Pm, use_combat=False, x_mode=xm)
            oofs[gnm] = r_std["lx_oof"]
            if coh == "T1_N72" and gnm == "G4_LogDiff_D68":
                f1_proj_scores["G4_N72_lx_oof"] = r_std["lx_oof"]
                f1_proj_scores["G4_N72_lx_pr"] = r_std["lx_pr"]
            row = {
                "Cohort": coh, "N": len(yb), "Model": gnm,
                "CV_r": r_std["CV_r"], "Fold_SD": r_std["Fold_SD"], "p_cv": r_std["p_cv"],
                "r_OOF": r_std["r_OOF"], "AUC_OOF": r_std["AUC_OOF"], "AUC_CV_mean": r_std["AUC_CV_mean"],
                "Cohen_d_OOF": r_std["Cohen_d_OOF"],
                "NoETIV_CV_r": r_noe["CV_r"], "NoETIV_p_cv": r_noe["p_cv"],
            }
            if r_std["lx_pr"] is not None:
                hc = r_std["lx_pr"][g_pr == "CONTROL"]
                co = r_std["lx_pr"][g_pr == "BP+ADHD"]
                sz = r_std["lx_pr"][g_pr == "SCHZ"]
                ad = r_std["lx_oof"][yb == 0]; bd = r_std["lx_oof"][yb == 1]
                row["d_ADHD_vs_HC"] = m03.cohens_d(ad, hc)
                row["d_BD_vs_HC"] = m03.cohens_d(bd, hc)
                row["BD+ADHD_RelPos_Pct"] = 100.0 * (co.mean() - ad.mean()) / (bd.mean() - ad.mean()) if abs(bd.mean() - ad.mean()) > 1e-9 else np.nan
                row["SCHZ_mean_z"] = float((sz.mean() - np.concatenate([ad, bd]).mean()) / np.concatenate([ad, bd]).std())
            f2_rows.append(row)
            print(f"  [{coh:6s} | {gnm:19s}] CV_r={r_std['CV_r']:+.3f}(p={r_std['p_cv']:.4f}) AUC={r_std['AUC_OOF']:.3f} d={r_std['Cohen_d_OOF']:+.2f} | NoETIV={r_noe['CV_r']:+.3f}", flush=True)

        # G6 (Regional CT+SA 136) & G7 (Regional NoGlob 136) via ComBat cache (q=1 exact!)
        cc_b = c59_base if coh == "N59" else (c72_base if coh == "T1_N72" else c90_base)
        cc_n = c59_ng   if coh == "N59" else (c72_ng   if coh == "T1_N72" else c90_ng)
        xf_b = Xf59_b   if coh == "N59" else (Xf72_b   if coh == "T1_N72" else Xf90_b)
        xf_n = Xf59_ng  if coh == "N59" else (Xf72_ng  if coh == "T1_N72" else Xf90_ng)
        for gnm, cc_u, xf_u in [("G6_Reg_CT+SA_136", cc_b, xf_b), ("G7_Reg_NoGlob_136", cc_n, xf_n)]:
            rr = m03.eval_plsc_cv(cc_u, xf_u, yb.astype(float)[:, None], cv_c, (g59 if coh == "N59" else (g72 if coh == "T1_N72" else g90)), ["CT", "SA"], "3Block_Eq", "Raw_Z", n_lv_eval=1, P_idx=Pm)
            l1 = rr["lvs"][0]
            lx = rr["lx_oof"][:, 0]
            oofs[gnm] = lx
            auc_o = float(roc_auc_score(yb, lx))
            f2_rows.append({
                "Cohort": coh, "N": len(yb), "Model": gnm,
                "CV_r": l1["CV_r"], "Fold_SD": l1["Fold_SD"], "p_cv": l1["p_cv"],
                "r_OOF": l1["r_OOF"], "AUC_OOF": max(auc_o, 1.0 - auc_o), "AUC_CV_mean": np.nan,
                "Cohen_d_OOF": l1["d_BD_vs_ADHD"], "NoETIV_CV_r": np.nan, "NoETIV_p_cv": np.nan,
            })
            print(f"  [{coh:6s} | {gnm:19s}] CV_r={l1['CV_r']:+.3f}(p={l1['p_cv']:.4f}) AUC={max(auc_o,1-auc_o):.3f} d={l1['d_BD_vs_ADHD']:+.2f}", flush=True)

        # Dependent correlation Williams tests comparing |r(model, y_res)| on OOF
        y_res = m03.resid_zscore(yb.astype(float)[:, None], cv_c)[:, 0]
        def abs_r(v):
            r = float(stats.pearsonr(v, y_res)[0])
            return abs(r), (v if r >= 0 else -v)
        for ma, mb in [
            ("G4_LogDiff_D68", "G1_Global_CT"),
            ("G4_LogDiff_D68", "G2_Total_SA"),
            ("G4_LogDiff_D68", "G5_LogVol_S68"),
            ("G3_Global_CT+SA", "G1_Global_CT"),
            ("G3_Global_CT+SA", "G2_Total_SA"),
            ("G4_LogDiff_D68", "G6_Reg_CT+SA_136"),
        ]:
            ra, va = abs_r(oofs[ma]); rb, vb = abs_r(oofs[mb])
            r23 = float(stats.pearsonr(va, vb)[0])
            tw, pw = m03.williams_test(ra, rb, r23, len(yb))
            williams_rows.append({"Cohort": coh, "Model_A": ma, "Model_B": mb, "abs_r_A": ra, "abs_r_B": rb, "r_AB": r23, "t_Williams": tw, "p_Williams": pw})
            if coh in ("N59", "T1_N72"):
                print(f"    Williams [{coh}] {ma} vs {mb}: {ra:.3f} vs {rb:.3f} (rAB={r23:.3f}, t={tw:+.2f}, p={pw:.4f})", flush=True)

    df_f2 = pd.DataFrame(f2_rows)
    # Add Family 2 BH-FDR (M=5 core G1..G5 per cohort!)
    df_f2["q_BH5_G1toG5"] = np.nan
    core5 = ["G1_Global_CT", "G2_Total_SA", "G3_Global_CT+SA", "G4_LogDiff_D68", "G5_LogVol_S68"]
    for coh in df_f2["Cohort"].unique():
        m = (df_f2["Cohort"] == coh) & (df_f2["Model"].isin(core5))
        df_f2.loc[m, "q_BH5_G1toG5"] = m03.bh_fdr(df_f2.loc[m, "p_cv"].to_numpy())
    df_f2.to_csv(os.path.join(OUT_DIR, "v2_final2_global_diag_models.csv"), index=False)

    # Check 3: Full T1 N=72 & N=90 Multiblock CT+SA (136) -> Y15 (Tier_Eq & Raw_Z) & NoGlob
    print("\n=== [Check 3B] Full T1 N=72 & N=90 CT+SA (136) -> Y15 & NoGlob ===", flush=True)
    f3_rows = []
    for coh, cc_b, cc_n, xf_b, xf_n, Y15c, Y14c, ycc, gvc, Pm in [
        ("T1_N72", c72_base, c72_ng, Xf72_b, Xf72_ng, Y15_72, Y14_72, ycov72, g72, P72_u),
        ("T1_N90", c90_base, c90_ng, Xf90_b, Xf90_ng, Y15_90, Y14_90, ycov90, g90, P90_u),
    ]:
        for lbl, cc_u, xf_u, Yd, ym in [
            ("CT+SA_136_TierEq_Y15",    cc_b, xf_b, Y15c, "Tier_Eq"),
            ("CT+SA_136_RawZ_Y15",      cc_b, xf_b, Y15c, "Raw_Z"),
            ("CT+SA_NoGlob_RawZ_Y15",   cc_n, xf_n, Y15c, "Raw_Z"),
            ("CT+SA_NoGlob_RawZ_Y14",   cc_n, xf_n, Y14c, "Raw_Z"),
        ]:
            res = m03.eval_plsc_cv(cc_u, xf_u, Yd, ycc, gvc, ["CT", "SA"], "3Block_Eq", ym, n_lv_eval=3, P_idx=Pm)
            for lr in res["lvs"]:
                f3_rows.append({"Cohort": coh, "Model": lbl, "Y_Scale": ym, **lr})
            l1, l2 = res["lvs"][0], res["lvs"][1]
            print(f"  [{coh:6s} | {lbl:23s}] LV1={l1['CV_r']:+.3f}(p={l1['p_cv']:.4f},wd={l1['r_Within_Demeaned']:+.2f}) | LV2={l2['CV_r']:+.3f}(p={l2['p_cv']:.4f},wd={l2['r_Within_Demeaned']:+.2f})", flush=True)
    # Also save Williams table rows cleanly into v2_final3 alongside T1 multiblock
    df_f3 = pd.concat([pd.DataFrame(f3_rows), pd.DataFrame(williams_rows).assign(Cohort=lambda d: "Williams_" + d["Cohort"])], ignore_index=True)
    df_f3.to_csv(os.path.join(OUT_DIR, "v2_final3_full_t1_n72_n90.csv"), index=False)

    # =========================================================================
    # FINAL CHECK 4: Rank-1 Null Calibration Simulation & Real H0: rank<=1 Test
    # =========================================================================
    print("\n=== [Check 4] Rank-1 Null Calibration Simulation (R=200, B=200) & Real Data (B=2,000) ===", flush=True)
    # Prepare real N=59 X (172) and Y (15) full-sample matrices
    X_real = np.concatenate([Xf59_b["CT"], Xf59_b["SA"], Xf59_b["FC"]], axis=1)
    Y_real = m03.resid_zscore(Y15_59, ycov59)
    x_sls_3 = [slice(0, 68), slice(68, 136), slice(136, 172)]
    x_sls_2 = [slice(0, 136), slice(136, 172)]
    x_sls_1 = [slice(0, 172)]
    y_sls_t = [slice(0, 1), slice(1, 7), slice(7, 15)]
    y_sls_r = [slice(0, 15)]

    # 4A: Matched Monte Carlo simulation (N=59, p=172, q=15, 5x4=20 splits, R=200 reps, B=200 perms)
    # Shrink empirical correlation matrices gently for guaranteed PD Cholesky
    Sxx = np.cov(X_real, rowvar=False)
    Sxx = 0.90 * Sxx + 0.10 * np.eye(172)
    Syy = np.cov(Y_real, rowvar=False)
    Syy = 0.90 * Syy + 0.10 * np.eye(15)
    # Build two Σ_X-orthonormal and Σ_Y-orthonormal directions from empirical top-2 PCs
    ex, Ux = np.linalg.eigh(Sxx); ey, Uy = np.linalg.eigh(Syy)
    Lx = Ux @ np.diag(np.sqrt(np.maximum(ex, 1e-8)))
    Ly = Uy @ np.diag(np.sqrt(np.maximum(ey, 1e-8)))
    # In whitened coords (Z_x, Z_y ~ N(0, I)), X = Z_x @ Lx.T, Y = Z_y @ Ly.T!
    # So injecting (rho1, rho2) along orthogonal cols (0, 1) gives EXACT true rank(Σ_XY) = 0, 1, or 2!
    sim_splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=SEED).split(np.zeros((59, 1)), np.arange(59) % 2))
    f4_rows = []
    R_SIM = 120
    B_SIM = 200
    for scen, (rho1, rho2) in [("Rank0_null", (0.0, 0.0)), ("Rank1_true", (0.65, 0.0)), ("Rank2_true", (0.65, 0.60))]:
        rng_s = np.random.default_rng(SEED + hash(scen) % 1000)
        p_mat = np.empty((R_SIM, 5), dtype=float)  # lv2_unres, dcov2_unres, defl_r1, fl_r1_lv2, fl_r1_dcov2
        obs_lv1 = []
        obs_lv2 = []
        for rep in range(R_SIM):
            Zx = rng_s.standard_normal((59, 172))
            Zy = rng_s.standard_normal((59, 15))
            if rho1 > 0:
                Zy[:, 0] = rho1 * Zx[:, 0] + np.sqrt(1.0 - rho1**2) * Zy[:, 0]
            if rho2 > 0:
                Zy[:, 1] = rho2 * Zx[:, 1] + np.sqrt(1.0 - rho2**2) * Zy[:, 1]
            Xs = Zx @ Lx.T
            Ys = Zy @ Ly.T
            # Quick LV1 check + 4 rank-2 tests
            res_s = fast_plsc_rank2_tests(Xs, Ys, sim_splits, B_SIM, x_sls_3, y_sls_r, "3Block_Eq", "Raw_Z", seed=SEED + rep, run_fl_rank1=True)
            p_mat[rep] = [res_s["p_lv2_unres"], res_s["p_dcov2_unres"], res_s["p_defl_r1"], res_s["p_fl_r1_lv2"], res_s["p_fl_r1_dcov2"]]
            obs_lv2.append(res_s["obs_lv2_r"])
        rates = (p_mat < 0.05).mean(axis=0)
        names_t = ["LV2_unres", "dCov2_unres", "Defl_Rank1_fixed", "FL_Rank1_FullRefit_LV2", "FL_Rank1_FullRefit_dCov2"]
        print(f"  [Sim {scen:10s} | R={R_SIM}, B={B_SIM}, mean_LV2_r={np.mean(obs_lv2):+.3f}] " +
              " | ".join([f"{nm}={rt:.3f}" for nm, rt in zip(names_t, rates)]), flush=True)
        for nm, rt, pm in zip(names_t, rates, p_mat.mean(axis=0)):
            f4_rows.append({"Section": "4A_Simulation", "Model": scen, "Test": nm, "R_or_B": R_SIM, "Rej_Rate_005": float(rt), "Mean_p": float(pm), "Obs_Stat": float(np.mean(obs_lv2))})

    # 4B: Real N=59 data Proper H0: rank<=1 Test (40x5 CV, B=2,000 perms)
    real_4b = [
        ("3Block_EqxTier_Eq", x_sls_3, y_sls_t, "3Block_Eq", "Tier_Eq"),
        ("3Block_EqxRaw_Z",   x_sls_3, y_sls_r, "3Block_Eq", "Raw_Z"),
        ("2Mod_EqxRaw_Z",     x_sls_2, y_sls_r, "2Mod_Eq",   "Raw_Z"),
        ("Raw_ZxRaw_Z",       x_sls_1, y_sls_r, "Raw_Z",     "Raw_Z"),
    ]
    for mnm, xs, ys, xm, ym in real_4b:
        res_r = fast_plsc_rank2_tests(X_real, Y_real, sp59, 2000, xs, ys, xm, ym, seed=SEED, run_fl_rank1=True)
        print(f"  [Real {mnm:17s} | B=2000] LV2_r={res_r['obs_lv2_r']:+.3f} (unres p={res_r['p_lv2_unres']:.4f}, FL_r1 p={res_r['p_fl_r1_lv2']:.4f}) | dCov2 unres p={res_r['p_dcov2_unres']:.4f}, FL_r1 p={res_r['p_fl_r1_dcov2']:.4f} | DeflR1 p={res_r['p_defl_r1']:.4f}", flush=True)
        for tn, pv, os_val in [
            ("LV2_unres", res_r["p_lv2_unres"], res_r["obs_lv2_r"]),
            ("dCov2_unres", res_r["p_dcov2_unres"], res_r["obs_dcov2"]),
            ("Defl_Rank1_fixed", res_r["p_defl_r1"], res_r["obs_defl_r"]),
            ("FL_Rank1_FullRefit_LV2", res_r["p_fl_r1_lv2"], res_r["obs_lv2_r"]),
            ("FL_Rank1_FullRefit_dCov2", res_r["p_fl_r1_dcov2"], res_r["obs_dcov2"]),
        ]:
            f4_rows.append({"Section": "4B_RealData", "Model": mnm, "Test": tn, "R_or_B": 2000, "Rej_Rate_005": np.nan, "Mean_p": float(pv), "Obs_Stat": float(os_val)})
    pd.DataFrame(f4_rows).to_csv(os.path.join(OUT_DIR, "v2_final4_rank1_null_audit.csv"), index=False)

    # =========================================================================
    # FINAL CHECK 5: SA-only Size vs Scale-Free Allocation + Clean FDR Map
    # =========================================================================
    print("\n=== [Check 5] SA-only Size vs Scale-Free Allocation (log p_ij) & FDR Map ===", flush=True)
    f5_rows = []
    for coh, sa_c, ct_c, G_c, bat_c, bio_c, Y15c, Y14c, ycc, gvc, sp, Pm in [
        ("N59",    sa59, ct59, G59, bat59, bio_st59, Y15_59, Y14_59, ycov59, g59, sp59, P59_u),
        ("T1_N72", sa72, ct72, G72, bat72, bio_st72, Y15_72, Y14_72, ycov72, g72, sp72, P72_u),
    ]:
        # Scale-free log proportions: log(SA_ij / sum_k SA_ik)
        sa_sum = sa_c.sum(axis=1, keepdims=True)
        sa_prop = np.log(np.maximum(sa_c / sa_sum, 1e-12))
        log_satot = np.log(sa_sum)
        # Build caches for raw SA, log-proportion SA, and global-SA-residualized SA
        c_sa = build_cache_flex(sp, ct_c, sa_c, bat_c, bio_c)
        c_sp = build_cache_flex(sp, ct_c, sa_prop, bat_c, bio_c)
        c_sn = build_cache_flex(sp, ct_c, sa_c, bat_c, bio_c, extra_glob=G_c[:, 1:2])
        xf_sa = full_dict(ct_c, sa_c, bat_c, bio_c)
        xf_sp = full_dict(ct_c, sa_prop, bat_c, bio_c)
        xf_sn = full_dict(ct_c, sa_c, bat_c, bio_c, ex_g=G_c[:, 1:2])

        for sa_lbl, cc_u, xf_u in [
            ("SA_68_raw",     c_sa, xf_sa),
            ("SA_LogProp_68", c_sp, xf_sp),
            ("SA_NoGlob_68",  c_sn, xf_sn),
        ]:
            for ym, Yd in [("Tier_Eq", Y15c), ("Raw_Z", Y15c), ("Raw_Z_Y14", Y14c)]:
                y_mode_use = "Tier_Eq" if ym == "Tier_Eq" else "Raw_Z"
                res = m03.eval_plsc_cv(cc_u, xf_u, Yd, ycc, gvc, ["SA"], "Raw_Z", y_mode_use, n_lv_eval=2, P_idx=Pm)
                for k, lr in enumerate(res["lvs"]):
                    row = {"Section": "5A_SA_Decomp", "Cohort": coh, "SA_Model": sa_lbl, "Y_Config": ym, **lr}
                    if coh == "N59" and Yd.shape[1] == 15:
                        row["abs_cosY_RefDiag"] = abs(float(res["V_comm"][:, k] @ ref_t1["V_comm"][:, 0]))
                        row["abs_cosY_RefSymp"] = abs(float(res["V_comm"][:, k] @ ref_r2["V_comm"][:, 1]))
                    f5_rows.append(row)
                l1, l2 = res["lvs"][0], res["lvs"][1]
                print(f"  [{coh:6s} | {sa_lbl:13s} | {ym:9s}] LV1={l1['CV_r']:+.3f}(p={l1['p_cv']:.4f},wd={l1['r_Within_Demeaned']:+.2f}) | LV2={l2['CV_r']:+.3f}(p={l2['p_cv']:.4f},wd={l2['r_Within_Demeaned']:+.2f})", flush=True)

        # Scalar log(SA_total) vs Tier_Eq & Raw_Z (quick 1D CV)
        r_sat_dx = eval_binary_dx_model(log_satot, (gvc == "BP-only").astype(int), ycc, sp, Pm)
        f5_rows.append({"Section": "5A_SA_Decomp", "Cohort": coh, "SA_Model": "log_SA_total_1", "Y_Config": "Binary_Dx", "LV": "LV1", "CV_r": r_sat_dx["CV_r"], "p_cv": r_sat_dx["p_cv"], "r_OOF": r_sat_dx["r_OOF"], "d_BD_vs_ADHD": r_sat_dx["Cohen_d_OOF"]})
        print(f"  [{coh:6s} | log_SA_total  | Binary_Dx] LV1={r_sat_dx['CV_r']:+.3f}(p={r_sat_dx['p_cv']:.4f})", flush=True)

    # Separated Multiplicity Family Summary (5B)
    p8 = pd.read_csv(os.path.join(OUT_DIR, "v2_diag8_multiple_testing.csv"))
    for _, r in p8[p8["p_cv"] < 0.05].iterrows():
        f5_rows.append({"Section": "5B_FDR_Fam1_Disc6x3_6x5", "Cohort": "N59", "SA_Model": f"{r['X_Scale']}x{r['Y_Scale']}", "Y_Config": "Y15", "LV": r["LV"], "CV_r": r["CV_r"], "p_cv": r["p_cv"], "q_BH_fam": r["q_BH18"], "q_BH_fam30": r["q_BH30"], "p_WY_maxT": r["p_WY_maxT_30"]})
    for _, r in df_f2[df_f2["Model"].isin(core5)].iterrows():
        f5_rows.append({"Section": "5B_FDR_Fam2_GlobalG1toG5", "Cohort": r["Cohort"], "SA_Model": r["Model"], "Y_Config": "Binary_Dx", "LV": "LV1", "CV_r": r["CV_r"], "p_cv": r["p_cv"], "q_BH_fam": r["q_BH5_G1toG5"]})
    p6 = pd.read_csv(os.path.join(OUT_DIR, "v2_diag6_modality_ablation.csv"))
    p6_sym = p6[p6["Best_Symp_Match"] == 1].copy()
    p6_sym["q_BH16"] = m03.bh_fdr(p6_sym["p_cv"].to_numpy())
    for _, r in p6_sym.iterrows():
        f5_rows.append({"Section": "5B_FDR_Fam4_Ablation16", "Cohort": "N59", "SA_Model": f"{r['Y_Scale']}|{r['Subset']}", "Y_Config": "Y15", "LV": r["LV"], "CV_r": r["CV_r"], "p_cv": r["p_cv"], "q_BH_fam": r["q_BH16"]})
    # Also note SA-only Tier_Eq LV1+LV2 inside all 48 ablation LVs!
    p6_all = p6[p6["Y_Scale"].isin(["Raw_Z", "Tier_Eq"])].copy()
    p6_all["q_BH48"] = m03.bh_fdr(p6_all["p_cv"].to_numpy())
    for _, r in p6_all[(p6_all["Y_Scale"] == "Tier_Eq") & (p6_all["Subset"] == "SA_only")].iterrows():
        f5_rows.append({"Section": "5B_FDR_Fam4_Ablation48_SA", "Cohort": "N59", "SA_Model": "Tier_Eq|SA_only", "Y_Config": "Y15", "LV": r["LV"], "CV_r": r["CV_r"], "p_cv": r["p_cv"], "q_BH_fam": r["q_BH48"]})
        print(f"  [FDR Ablation48] SA_only Tier_Eq {r['LV']}: r={r['CV_r']:+.3f} p={r['p_cv']:.4f} q_BH48={r['q_BH48']:.4f}", flush=True)

    pd.DataFrame(f5_rows).to_csv(os.path.join(OUT_DIR, "v2_final5_sa_decomp_and_fdr.csv"), index=False)

    # Save compact projection cache for plotting
    np.savez(os.path.join(OUT_DIR, "v2_final_plot_cache.npz"), **f1_proj_scores)
    print(f"\n=== ALL 5 FINAL VERIFICATIONS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
