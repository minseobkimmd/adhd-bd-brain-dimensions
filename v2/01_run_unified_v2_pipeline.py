"""Unified Multiblock PLSC Pipeline (LA5c ADHD & BD Brief v2 — Isolated Output).

Runs all 5 sequential stages strictly leak-free (40x5 repeated stratified CV,
in-fold ComBat + OLS residualization + z-scoring + block scaling, matched
200-split Gram-kernel permutations B=5,000):

  X (172): 68 Desikan-Killiany CT + 68 SA + 36 Schaefer/AAL network rsFC (GSR)
  Y (15) : 1 Diagnosis (BD-only=1, ADHD-only=0) + 6 Clinician + 8 Self-Report

  Primary discovery cohort: N=59 (34 ADHD-only + 25 BD-only).
  Withheld out-of-sample projections: BD+ADHD (n=12), HC (n=101), SCHZ (n=27).
  Complementary HC-inclusive check: N=160 (101 HC + 34 ADHD-only + 25 BD-only),
    X (172) x Y (10: [SCID_ADHD, SCID_BD, SR8]).

Saves under <DS000030_BASE_DIR>/analysis/unified_v2/:
  - v2_step1_discovery.csv
  - v2_step1_hc_inclusive.csv
  - v2_step2_decomposition.csv
  - v2_step2_loadings.csv
  - v2_step3_validation.csv
  - v2_step4_commonality.csv
  - v2_step5_comorbidity.csv
  - v2_oof_and_proj_scores.npz
"""
from __future__ import annotations

import os
import time
import warnings
from importlib.machinery import SourceFileLoader

import numpy as np
import pandas as pd
from scipy import stats

m18 = SourceFileLoader("m18_v2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "13_matched_cv_permutations.py")).load_module()
u10 = m18.u10
scid_mod = m18.scid_mod
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("DS000030_BASE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
REV_DIR = os.path.join(BASE_DIR, "analysis", "revised")
VX_DIR = os.path.join(BASE_DIR, "analysis", "vertex_sbm")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "unified_v2")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
N_PERM = 5000
CHUNK = 500

CLIN6 = ["adult_attention", "adult_hyperactivity", "ymrs_score", "hamd_17", "bprs_mania", "bprs_depanx"]
SR8 = ["asrs_score", "bipollarii_mood", "bipollarii_energy", "chaphypo_total", "bis_2attimp", "bis_2motimp", "bis_2npimp", "hopkins_globalseverity"]
Y15_NAMES = ["Diag_BD_vs_ADHD"] + CLIN6 + SR8


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / max(1, len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 1e-12 else 0.0


def cohens_d_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> tuple[float, float, float, float]:
    d_obs = cohens_d(a, b)
    _, p_val = stats.ttest_ind(a, b, equal_var=False)
    rng = np.random.default_rng(seed)
    bs = [cohens_d(rng.choice(a, len(a), True), rng.choice(b, len(b), True)) for _ in range(n_boot)]
    return d_obs, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p_val)


def partial_corr(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    M = np.column_stack([np.ones(len(x)), cov])
    pm = np.linalg.pinv(M)
    rx = x - M @ (pm @ x)
    ry = y - M @ (pm @ y)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def resid_zscore(Xtr: np.ndarray, Ctr: np.ndarray, Xte=None, Cte=None, Xpr=None, Cpr=None):
    Mtr = np.column_stack([np.ones(len(Xtr)), Ctr])
    beta = np.linalg.pinv(Mtr) @ Xtr
    rtr = Xtr - Mtr @ beta
    mu = rtr.mean(axis=0, keepdims=True)
    sd = np.where(rtr.std(axis=0, ddof=1, keepdims=True) < 1e-9, 1.0, rtr.std(axis=0, ddof=1, keepdims=True))
    out = [(rtr - mu) / sd]
    if Xte is not None:
        out.append(((Xte - np.column_stack([np.ones(len(Xte)), Cte]) @ beta) - mu) / sd)
    if Xpr is not None:
        out.append(((Xpr - np.column_stack([np.ones(len(Xpr)), Cpr]) @ beta) - mu) / sd)
    return tuple(out) if len(out) > 1 else out[0]


def apply_block_scaling(mat: np.ndarray, block_slices: list[slice], mode: str, scales: np.ndarray | None = None):
    """Scales each block by training-fold Frobenius norm (unit norm per block) or keeps Raw_Z."""
    if mode == "Raw_Z":
        sc = np.ones(len(block_slices)) if scales is None else scales
        return mat.copy(), sc
    out = mat.copy()
    if scales is None:
        scales = np.array([max(float(np.linalg.norm(mat[:, sl], ord="fro")), 1e-9) for sl in block_slices])
    for sl, s in zip(block_slices, scales):
        out[:, sl] /= s
    return out, scales


def get_x_slices(x_mode: str) -> list[slice]:
    if x_mode == "3Block_Eq":
        return [slice(0, 68), slice(68, 136), slice(136, 172)]
    if x_mode == "2Mod_Eq":
        return [slice(0, 136), slice(136, 172)]
    return [slice(0, 172)]


def get_y_slices(y_mode: str, n_diag: int = 1) -> list[slice]:
    if y_mode == "Tier_Eq":
        if n_diag == 1:
            return [slice(0, 1), slice(1, 7), slice(7, 15)]
        return [slice(0, 2), slice(2, 10)]  # HC-inclusive: [SCID_ADHD, SCID_BD] + SR8
    return [slice(0, n_diag + 6 + 8 if n_diag == 1 else n_diag + 8)]


def combat_x_fold(X_ct_sa_tr, X_fc_tr, bat_tr, bio_st_tr, bio_fc_tr,
                  X_ct_sa_te=None, X_fc_te=None, bat_te=None, bio_st_te=None, bio_fc_te=None,
                  X_ct_sa_pr=None, X_fc_pr=None, bat_pr=None, bio_st_pr=None, bio_fc_pr=None):
    """Apply modality-specific ComBat (eTIV for CT/SA, mean FD for rsFC) strictly inside fold."""
    cb_s = u10.fit_combat(X_ct_sa_tr, bat_tr, bio_st_tr)
    cb_f = u10.fit_combat(X_fc_tr, bat_tr, bio_fc_tr)
    Xtr_s = u10.apply_combat(X_ct_sa_tr, bat_tr, bio_st_tr, cb_s)
    Xtr_f = u10.apply_combat(X_fc_tr, bat_tr, bio_fc_tr, cb_f)
    res = [(Xtr_s, Xtr_f)]
    if X_ct_sa_te is not None:
        res.append((u10.apply_combat(X_ct_sa_te, bat_te, bio_st_te, cb_s),
                    u10.apply_combat(X_fc_te, bat_te, bio_fc_te, cb_f)))
    if X_ct_sa_pr is not None:
        res.append((u10.apply_combat(X_ct_sa_pr, bat_pr, bio_st_pr, cb_s),
                    u10.apply_combat(X_fc_pr, bat_pr, bio_fc_pr, cb_f)))
    return tuple(res) if len(res) > 1 else res[0]


def run_multiblock_cv(
    X_st_tr_all, X_fc_tr_all, Y_all,
    bat_all, bio_st_all, bio_fc_all, ycov_all,
    strat_all, x_mode: str, y_mode: str, n_diag: int = 1,
    n_lv_eval: int = 5, n_perm: int = N_PERM,
    use_combat: bool = True,
    perm_mode: str = "raw",  # "raw" or "fl_resid"
    perm_within_groups: np.ndarray | None = None,
    X_st_pr=None, X_fc_pr=None, bat_pr=None, bio_st_pr=None, bio_fc_pr=None,
    extra_dx_cov_tr=None, extra_dx_cov_pr=None,
    seed: int = SEED,
) -> dict:
    """Leak-free 40x5 repeated stratified CV multiblock PLSC with matched Gram-kernel perms."""
    n = len(Y_all)
    q = Y_all.shape[1]
    n_lv = min(n_lv_eval, q)
    total_folds = N_SPLITS * N_REPEATS
    x_sls = get_x_slices(x_mode)
    y_sls = get_y_slices(y_mode, n_diag=n_diag)

    # Full-sample residualizer only for Freedman-Lane perm_mode check
    if perm_mode == "fl_resid":
        Mf = np.column_stack([np.ones(n), ycov_all])
        Yf_hat = Mf @ (np.linalg.pinv(Mf) @ Y_all)
        Yf_res = Y_all - Yf_hat

    rng = np.random.default_rng(seed)
    P_idx = np.empty((n_perm, n), dtype=np.int32)
    if perm_within_groups is None:
        for b in range(n_perm):
            P_idx[b] = rng.permutation(n)
    else:
        g_idxs = [np.flatnonzero(perm_within_groups == g) for g in np.unique(perm_within_groups)]
        base = np.arange(n, dtype=np.int32)
        for b in range(n_perm):
            pidx = base.copy()
            for gi in g_idxs:
                pidx[gi] = rng.permutation(gi)
            P_idx[b] = pidx

    has_pr = X_st_pr is not None
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    obs_fold_r = np.empty((N_REPEATS, N_SPLITS, n_lv), dtype=np.float64)
    null_sum = np.zeros((n_perm, n_lv), dtype=np.float64)
    lx_oof = np.zeros((n, n_lv), dtype=np.float64)
    ly_oof = np.zeros((n, n_lv), dtype=np.float64)
    # Modality partial OOF scores (CT, SA, rsFC)
    lx_ct_oof = np.zeros((n, n_lv), dtype=np.float64)
    lx_sa_oof = np.zeros((n, n_lv), dtype=np.float64)
    lx_fc_oof = np.zeros((n, n_lv), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    if has_pr:
        npr = len(X_st_pr)
        lx_pr = np.zeros((npr, n_lv), dtype=np.float64)
        lx_ct_pr = np.zeros((npr, n_lv), dtype=np.float64)
        lx_sa_pr = np.zeros((npr, n_lv), dtype=np.float64)
        lx_fc_pr = np.zeros((npr, n_lv), dtype=np.float64)
    v_anchors: list[np.ndarray | None] = [None] * n_lv
    u_sum = np.zeros((172, n_lv), dtype=np.float64)
    v_sum = np.zeros((q, n_lv), dtype=np.float64)

    for si, (tr, te) in enumerate(rskf.split(np.zeros((n, 1)), strat_all)):
        ri, fi = divmod(si, N_SPLITS)
        if use_combat:
            if has_pr:
                (Xstr, Xftr), (Xste, Xfte), (Xspr, Xfpr) = combat_x_fold(
                    X_st_tr_all[tr], X_fc_tr_all[tr], bat_all[tr], bio_st_all[tr], bio_fc_all[tr],
                    X_st_tr_all[te], X_fc_tr_all[te], bat_all[te], bio_st_all[te], bio_fc_all[te],
                    X_st_pr, X_fc_pr, bat_pr, bio_st_pr, bio_fc_pr,
                )
            else:
                (Xstr, Xftr), (Xste, Xfte) = combat_x_fold(
                    X_st_tr_all[tr], X_fc_tr_all[tr], bat_all[tr], bio_st_all[tr], bio_fc_all[tr],
                    X_st_tr_all[te], X_fc_tr_all[te], bat_all[te], bio_st_all[te], bio_fc_all[te],
                )
            cst_tr, cst_te = bio_st_all[tr], bio_st_all[te]
            cfc_tr, cfc_te = bio_fc_all[tr], bio_fc_all[te]
            cst_pr = bio_st_pr if has_pr else None
            cfc_pr = bio_fc_pr if has_pr else None
        else:
            Xstr, Xftr, Xste, Xfte = X_st_tr_all[tr], X_fc_tr_all[tr], X_st_tr_all[te], X_fc_tr_all[te]
            Xspr, Xfpr = (X_st_pr, X_fc_pr) if has_pr else (None, None)
            cst_tr = np.column_stack([bio_st_all[tr], bat_all[tr]])
            cst_te = np.column_stack([bio_st_all[te], bat_all[te]])
            cfc_tr = np.column_stack([bio_fc_all[tr], bat_all[tr]])
            cfc_te = np.column_stack([bio_fc_all[te], bat_all[te]])
            cst_pr = np.column_stack([bio_st_pr, bat_pr]) if has_pr else None
            cfc_pr = np.column_stack([bio_fc_pr, bat_pr]) if has_pr else None

        if extra_dx_cov_tr is not None:
            cst_tr = np.column_stack([cst_tr, extra_dx_cov_tr[tr]])
            cst_te = np.column_stack([cst_te, extra_dx_cov_tr[te]])
            cfc_tr = np.column_stack([cfc_tr, extra_dx_cov_tr[tr]])
            cfc_te = np.column_stack([cfc_te, extra_dx_cov_tr[te]])
            if has_pr:
                cst_pr = np.column_stack([cst_pr, extra_dx_cov_pr])
                cfc_pr = np.column_stack([cfc_pr, extra_dx_cov_pr])

        if has_pr:
            Zstr, Zste, Zspr = resid_zscore(Xstr, cst_tr, Xste, cst_te, Xspr, cst_pr)
            Zftr, Zfte, Zfpr = resid_zscore(Xftr, cfc_tr, Xfte, cfc_te, Xfpr, cfc_pr)
            Xpr_cat = np.concatenate([Zspr, Zfpr], axis=1)
        else:
            Zstr, Zste = resid_zscore(Xstr, cst_tr, Xste, cst_te)
            Zftr, Zfte = resid_zscore(Xftr, cfc_tr, Xfte, cfc_te)

        Xtr_b, x_sc = apply_block_scaling(np.concatenate([Zstr, Zftr], axis=1), x_sls, x_mode)
        Xte_b, _ = apply_block_scaling(np.concatenate([Zste, Zfte], axis=1), x_sls, x_mode, scales=x_sc)
        if has_pr:
            Xpr_b, _ = apply_block_scaling(Xpr_cat, x_sls, x_mode, scales=x_sc)

        M_tr, A_te = m18.build_resid_ops(ycov_all[tr], ycov_all[te])
        Ytr_r = M_tr @ Y_all[tr]
        Yte_r = Y_all[te] - A_te @ Y_all[tr]
        ym = Ytr_r.mean(axis=0, keepdims=True)
        ys = np.where(Ytr_r.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_r.std(axis=0, ddof=1, keepdims=True))
        Ytr_b, y_sc = apply_block_scaling((Ytr_r - ym) / ys, y_sls, y_mode)
        Yte_b, _ = apply_block_scaling((Yte_r - ym) / ys, y_sls, y_mode, scales=y_sc)

        denom = float(len(tr) - 1)
        Sxy = (Xtr_b.T @ Ytr_b) / denom
        U, _, Vt = np.linalg.svd(Sxy, full_matrices=False)
        Uk = U[:, :n_lv].copy()
        Vk = Vt[:n_lv].T.copy()

        # Fold-0 anchor alignment per LV
        for k in range(n_lv):
            if v_anchors[k] is None:
                v_anchors[k] = Vk[:, k].copy()
            elif float(np.dot(Vk[:, k], v_anchors[k])) < 0.0:
                Vk[:, k] = -Vk[:, k]
                Uk[:, k] = -Uk[:, k]

        u_sum += Uk
        v_sum += Vk
        lxt = Xte_b @ Uk
        lyt = Yte_b @ Vk
        lx_oof[te] += lxt
        ly_oof[te] += lyt
        lx_ct_oof[te] += Xte_b[:, :68] @ Uk[:68]
        lx_sa_oof[te] += Xte_b[:, 68:136] @ Uk[68:136]
        lx_fc_oof[te] += Xte_b[:, 136:] @ Uk[136:]
        cnt[te] += 1.0
        if has_pr:
            lx_pr += Xpr_b @ Uk
            lx_ct_pr += Xpr_b[:, :68] @ Uk[:68]
            lx_sa_pr += Xpr_b[:, 68:136] @ Uk[68:136]
            lx_fc_pr += Xpr_b[:, 136:] @ Uk[136:]
        obs_fold_r[ri, fi] = m18.batched_pearson_r(lxt[None, :, :], lyt[None, :, :])[0]

        if n_perm > 0:
            K_tr = (Xtr_b @ Xtr_b.T) / (denom * denom)
            K_te = (Xte_b @ Xtr_b.T) / denom
            n_tr, n_te = len(tr), len(te)
            # Precompute per-column block multiplier for Y inside perm loop
            y_blk_mult = np.ones(q, dtype=np.float64)
            if y_mode != "Raw_Z":
                for sl, s in zip(y_sls, y_sc):
                    y_blk_mult[sl] = 1.0 / s
            for start in range(0, n_perm, CHUNK):
                end = min(start + CHUNK, n_perm)
                C = end - start
                Pc = P_idx[start:end]
                if perm_mode == "raw":
                    Y_tr_raw_2d = Y_all[Pc[:, tr]].transpose(1, 0, 2).reshape(n_tr, C * q)
                    Y_te_raw_2d = Y_all[Pc[:, te]].transpose(1, 0, 2).reshape(n_te, C * q)
                else:
                    Y_tr_raw_2d = (Yf_hat[tr][:, None, :] + Yf_res[Pc[:, tr]].transpose(1, 0, 2)).reshape(n_tr, C * q)
                    Y_te_raw_2d = (Yf_hat[te][:, None, :] + Yf_res[Pc[:, te]].transpose(1, 0, 2)).reshape(n_te, C * q)
                Y_tr_res = (M_tr @ Y_tr_raw_2d).reshape(n_tr, C, q)
                Y_te_res = (Y_te_raw_2d - A_te @ Y_tr_raw_2d).reshape(n_te, C, q)
                rm = Y_tr_res.mean(axis=0, keepdims=True)
                rs = np.where(Y_tr_res.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Y_tr_res.std(axis=0, ddof=1, keepdims=True))
                Yt_z = ((Y_tr_res - rm) / rs)
                Ye_z = ((Y_te_res - rm) / rs)
                if y_mode != "Raw_Z":
                    # Exact training-fold Frobenius norm scaling per permutation block!
                    for sl in y_sls:
                        bn = np.sqrt(np.maximum(np.sum(Yt_z[:, :, sl] ** 2, axis=(0, 2), keepdims=True), 1e-18))
                        Yt_z[:, :, sl] /= bn
                        Ye_z[:, :, sl] /= bn
                Y_tr_2d = Yt_z.reshape(n_tr, C * q)
                KY = (K_tr @ Y_tr_2d).reshape(n_tr, C, q)
                Kte_Y = (K_te @ Y_tr_2d).reshape(n_te, C, q)
                G = np.matmul(Yt_z.transpose(1, 0, 2).transpose(0, 2, 1), KY.transpose(1, 0, 2))
                _, evecs = np.linalg.eigh(G)
                Vkp = evecs[:, :, -n_lv:][:, :, ::-1]
                lxt_p = np.matmul(Kte_Y.transpose(1, 0, 2), Vkp)
                lyt_p = np.matmul(Ye_z.transpose(1, 0, 2), Vkp)
                null_sum[start:end] += m18.batched_pearson_r(lxt_p, lyt_p)

    lx_oof /= cnt[:, None]
    ly_oof /= cnt[:, None]
    lx_ct_oof /= cnt[:, None]
    lx_sa_oof /= cnt[:, None]
    lx_fc_oof /= cnt[:, None]
    u_mean = u_sum / float(total_folds)
    v_mean = v_sum / float(total_folds)
    if has_pr:
        lx_pr /= float(total_folds)
        lx_ct_pr /= float(total_folds)
        lx_sa_pr /= float(total_folds)
        lx_fc_pr /= float(total_folds)

    # Full-sample SVD strictly for descriptive Cov% (aligned to v_mean)
    if use_combat:
        Xfs, Xff = combat_x_fold(X_st_tr_all, X_fc_tr_all, bat_all, bio_st_all, bio_fc_all)
        cs, cf = bio_st_all, bio_fc_all
    else:
        Xfs, Xff = X_st_tr_all, X_fc_tr_all
        cs, cf = np.column_stack([bio_st_all, bat_all]), np.column_stack([bio_fc_all, bat_all])
    if extra_dx_cov_tr is not None:
        cs = np.column_stack([cs, extra_dx_cov_tr])
        cf = np.column_stack([cf, extra_dx_cov_tr])
    Xfull_b, _ = apply_block_scaling(np.concatenate([resid_zscore(Xfs, cs), resid_zscore(Xff, cf)], axis=1), x_sls, x_mode)
    Yfull_b, _ = apply_block_scaling(resid_zscore(Y_all, ycov_all), y_sls, y_mode)
    Sfull = (Xfull_b.T @ Yfull_b) / float(n - 1)
    Uf, sf, Vtf = np.linalg.svd(Sfull, full_matrices=False)
    cov_pct = 100.0 * (sf ** 2) / np.sum(sf ** 2)
    Ufull, Vfull = Uf[:, :n_lv].copy(), Vtf[:n_lv].T.copy()
    for k in range(n_lv):
        if float(np.dot(Vfull[:, k], v_mean[:, k])) < 0:
            Ufull[:, k], Vfull[:, k] = -Ufull[:, k], -Vfull[:, k]

    T_obs = obs_fold_r.reshape(-1, n_lv).mean(axis=0)
    fold_sd = obs_fold_r.reshape(-1, n_lv).std(axis=0, ddof=1)
    rep_sd = obs_fold_r.mean(axis=1).std(axis=0, ddof=1)
    frac_pos = (obs_fold_r.reshape(-1, n_lv) > 0).mean(axis=0)
    lvs = []
    for k in range(n_lv):
        r_oof, p_oof = stats.pearsonr(lx_oof[:, k], ly_oof[:, k])
        if n_perm > 0:
            T_null = null_sum[:, k] / float(total_folds)
            exc = int((T_null >= T_obs[k]).sum())
            p_cv = float((1.0 + exc) / (n_perm + 1.0))
        else:
            exc, p_cv = -1, np.nan
        lvs.append({
            "LV": f"LV{k+1}", "Cov_Pct": float(cov_pct[k]), "sigma": float(sf[k]),
            "CV_r": float(T_obs[k]), "Fold_SD": float(fold_sd[k]), "Repeat_SD": float(rep_sd[k]),
            "Frac_Pos": float(frac_pos[k]), "Exceed": exc, "p_cv": p_cv,
            "r_OOF": float(r_oof), "p_OOF": float(p_oof),
        })
    return {
        "lvs": lvs, "lx_oof": lx_oof, "ly_oof": ly_oof,
        "lx_ct_oof": lx_ct_oof, "lx_sa_oof": lx_sa_oof, "lx_fc_oof": lx_fc_oof,
        "lx_pr": lx_pr if has_pr else None,
        "lx_ct_pr": lx_ct_pr if has_pr else None,
        "lx_sa_pr": lx_sa_pr if has_pr else None,
        "lx_fc_pr": lx_fc_pr if has_pr else None,
        "U_full": Ufull, "V_full": Vfull, "U_mean": u_mean, "V_mean": v_mean,
        "Xfull_b": Xfull_b, "Yfull_b": Yfull_b, "Sfull": Sfull, "sf": sf,
    }


def main():
    t0 = time.time()
    print("=== Unified Multiblock PLSC Pipeline (X: 172 x Y: 15) ===", flush=True)

    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    vx_lcgo = pd.read_csv(os.path.join(VX_DIR, "vertex_sbm_lcgo_scores_n265.csv"))
    p1_coords = pd.read_csv(os.path.join(REV_DIR, "p1_lcgo_2d_coords_n172.csv"))

    pids_st = list(st_npz["participant_ids"])
    pids_fc = list(fc_npz["participant_ids"])
    st_pos = {p: i for i, p in enumerate(pids_st)}
    st_idx_for_fc = np.array([st_pos[p] for p in pids_fc], dtype=int)

    df = sc_df.set_index("participant_id").loc[pids_fc].reset_index()
    df = df.merge(vx_lcgo[["participant_id", "Vertex_LCGO_Diff_z"]], on="participant_id", how="left")
    df = df.merge(p1_coords[["participant_id", "LCGO_Morph_Diff_z", "LCGO_MIND_Diff_z", "LCGO_rsFC_Clin8_Act_z"]], on="participant_id", how="left")
    # Strict MDD + SUD
    scid_raw = pd.read_csv(os.path.join(BASE_DIR, "phenotype", "scid.tsv"), sep="\t")
    dxc = [f"scid_dx{i}" for i in range(1, 9)]
    scid_raw["strict_mdd"] = scid_raw.apply(lambda r: int(any(str(r.get(c, "")).startswith(("296.2", "296.3")) for c in dxc)), axis=1)
    df = df.merge(scid_raw[["participant_id", "strict_mdd"]], on="participant_id", how="left")

    X_ct = st_npz["ct_68"].astype(np.float64)[st_idx_for_fc]
    X_sa = st_npz["sa_68"].astype(np.float64)[st_idx_for_fc]
    X_st136 = np.concatenate([X_ct, X_sa], axis=1)
    X_fc36 = fc_npz["fc_net_gsr"].astype(np.float64)
    X_fc36_nogsr = fc_npz["fc_net_nogsr"].astype(np.float64)
    X_fc36_rc = X_fc36_nogsr - X_fc36_nogsr.mean(axis=1, keepdims=True)

    # DK-68 log-volume (S) and log-contrast (D) summary indices for Step 3 biological characterization
    bio_st = df[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_fc = df[["age", "gender_M", "mean_fd"]].to_numpy(float)
    bat = df["scanner_35426"].to_numpy(int)
    ycov = df[["age", "gender_M", "eTIV_L", "mean_fd", "scanner_35426"]].to_numpy(float)

    g5 = df["scid_group5"].to_numpy()
    idx59 = np.flatnonzero(np.isin(g5, ["ADHD", "BP-only"]))
    idx_pr140 = np.flatnonzero(np.isin(g5, ["BP+ADHD", "CONTROL", "SCHZ"]))
    idx_hc160 = np.flatnonzero(np.isin(g5, ["CONTROL", "ADHD", "BP-only"]))
    idx_pr39 = np.flatnonzero(np.isin(g5, ["BP+ADHD", "SCHZ"]))

    Y15 = np.column_stack([
        (g5 == "BP-only").astype(float),
        df[CLIN6].to_numpy(float),
        df[SR8].to_numpy(float),
    ])
    # HC-inclusive Y10: [SCID_ADHD, SCID_BD, SR8]
    scid_m = scid_mod.build_scid_matrices(df)
    Y10 = np.column_stack([
        scid_m[["SCID_ADHD", "SCID_Bipolar_I"]].to_numpy(float),
        df[SR8].to_numpy(float),
    ])

    # =========================================================================
    # STAGE 1: DISCOVERY (N=59, 6 Block-Weighting Specs, LV1-LV5, B=5,000)
    # =========================================================================
    print("\n=== [Stage 1] Discovery on N=59 (ADHD-only 34 + BD-only 25), X(172) x Y(15) ===", flush=True)
    disc_rows = []
    models_59 = {}
    spec_grid = [
        ("3Block_Eq", "Tier_Eq"),
        ("2Mod_Eq", "Tier_Eq"),
        ("3Block_Eq", "Raw_Z"),
        ("2Mod_Eq", "Raw_Z"),
        ("Raw_Z", "Tier_Eq"),
        ("Raw_Z", "Raw_Z"),
    ]
    for xm, ym in spec_grid:
        ts = time.time()
        res = run_multiblock_cv(
            X_st136[idx59], X_fc36[idx59], Y15[idx59],
            bat[idx59], bio_st[idx59], bio_fc[idx59], ycov[idx59],
            g5[idx59], xm, ym, n_diag=1, n_lv_eval=5, n_perm=N_PERM,
            X_st_pr=X_st136[idx_pr140], X_fc_pr=X_fc36[idx_pr140],
            bat_pr=bat[idx_pr140], bio_st_pr=bio_st[idx_pr140], bio_fc_pr=bio_fc[idx_pr140],
        )
        models_59[(xm, ym)] = res
        print(f"  [{xm:9s} x {ym:7s}] ({time.time()-ts:.1f}s)", flush=True)
        for lr in res["lvs"]:
            fl = " ***" if lr["p_cv"] < 0.005 else (" *" if lr["p_cv"] < 0.05 else "")
            print(f"    {lr['LV']}: Cov={lr['Cov_Pct']:5.1f}% | CV r={lr['CV_r']:+.3f} ± {lr['Fold_SD']:.3f} | p_cv={lr['p_cv']:.5f}{fl} | OOF={lr['r_OOF']:+.3f}", flush=True)
            disc_rows.append({"X_Scale": xm, "Y_Scale": ym, "N": 59, **lr})

    # Freedman-Lane exchangeability check on primary balanced spec (3Block_Eq x Tier_Eq & 2Mod_Eq x Tier_Eq)
    for xm, ym in [("3Block_Eq", "Tier_Eq"), ("2Mod_Eq", "Tier_Eq")]:
        r_fl = run_multiblock_cv(
            X_st136[idx59], X_fc36[idx59], Y15[idx59],
            bat[idx59], bio_st[idx59], bio_fc[idx59], ycov[idx59],
            g5[idx59], xm, ym, n_diag=1, n_lv_eval=3, n_perm=N_PERM, perm_mode="fl_resid",
        )
        print(f"  [FL-Resid Check {xm} x {ym}]: " + " | ".join([f"{l['LV']}: p={l['p_cv']:.4f}" for l in r_fl["lvs"]]), flush=True)
        for l in r_fl["lvs"]:
            disc_rows.append({"X_Scale": f"{xm}_FL", "Y_Scale": ym, "N": 59, **l})

    # Bootstrap singular value separation & swap check (B=1,000) for primary balanced spec
    print("\n  [Bootstrap LV1-LV3 Separation & Order-Swap Audit, B=1,000]", flush=True)
    for xm, ym in [("3Block_Eq", "Tier_Eq"), ("2Mod_Eq", "Tier_Eq"), ("3Block_Eq", "Raw_Z"), ("Raw_Z", "Raw_Z")]:
        mm = models_59[(xm, ym)]
        Xf, Yf, V0, sf = mm["Xfull_b"], mm["Yfull_b"], mm["V_full"], mm["sf"]
        rng_b = np.random.default_rng(SEED)
        g59 = g5[idx59]
        gidxs = [np.flatnonzero(g59 == g) for g in np.unique(g59)]
        swaps = np.zeros(3, dtype=int)
        for b in range(1000):
            bi = np.concatenate([rng_b.choice(gi, len(gi), True) for gi in gidxs])
            Sb = (Xf[bi].T @ Yf[bi]) / float(len(bi) - 1)
            _, _, Vtb = np.linalg.svd(Sb, full_matrices=False)
            Vb = Vtb[:3].T
            for k in range(3):
                c = np.abs(Vb[:, k] @ V0[:, :3])
                if int(np.argmax(c)) != k:
                    swaps[k] += 1
        print(f"    {xm:9s} x {ym:7s}: s1/s2={sf[0]/sf[1]:.2f}, s2/s3={sf[1]/sf[2]:.2f} | swaps LV1/2/3={swaps[0]}/{swaps[1]}/{swaps[2]} (of 1000)", flush=True)
    pd.DataFrame(disc_rows).to_csv(os.path.join(OUT_DIR, "v2_step1_discovery.csv"), index=False)

    # Complementary HC-Inclusive Discovery (N=160: HC 101 + ADHD 34 + BD-only 25)
    print("\n=== [Stage 1B] Complementary HC-Inclusive Discovery (N=160), X(172) x Y(10) ===", flush=True)
    hc_rows = []
    hc_models = {}
    for xm, ym in [("3Block_Eq", "Tier_Eq"), ("2Mod_Eq", "Tier_Eq"), ("3Block_Eq", "Raw_Z"), ("Raw_Z", "Raw_Z")]:
        res_h = run_multiblock_cv(
            X_st136[idx_hc160], X_fc36[idx_hc160], Y10[idx_hc160],
            bat[idx_hc160], bio_st[idx_hc160], bio_fc[idx_hc160], ycov[idx_hc160],
            g5[idx_hc160], xm, ym, n_diag=2, n_lv_eval=4, n_perm=N_PERM,
            X_st_pr=X_st136[idx_pr39], X_fc_pr=X_fc36[idx_pr39],
            bat_pr=bat[idx_pr39], bio_st_pr=bio_st[idx_pr39], bio_fc_pr=bio_fc[idx_pr39],
        )
        hc_models[(xm, ym)] = res_h
        print(f"  [HC-incl {xm:9s} x {ym:7s}]", flush=True)
        for lr in res_h["lvs"]:
            fl = " ***" if lr["p_cv"] < 0.005 else (" *" if lr["p_cv"] < 0.05 else "")
            print(f"    {lr['LV']}: Cov={lr['Cov_Pct']:5.1f}% | CV r={lr['CV_r']:+.3f} ± {lr['Fold_SD']:.3f} | p_cv={lr['p_cv']:.5f}{fl} | OOF={lr['r_OOF']:+.3f}", flush=True)
            hc_rows.append({"X_Scale": xm, "Y_Scale": ym, "N": 160, **lr})
    pd.DataFrame(hc_rows).to_csv(os.path.join(OUT_DIR, "v2_step1_hc_inclusive.csv"), index=False)

    # =========================================================================
    # STAGE 2: DECOMPOSITION (Hold each LV1-LV3 fixed across 4 key specs)
    # =========================================================================
    print("\n=== [Stage 2] Decomposition (Modality, Tier, Between- vs Within-Diagnosis) ===", flush=True)
    df59 = df.iloc[idx59].copy().reset_index(drop=True)
    g59 = df59["scid_group5"].to_numpy()
    m_ad = g59 == "ADHD"
    m_bd = g59 == "BP-only"
    decomp_rows = []
    load_rows = []

    key_specs = [("3Block_Eq", "Tier_Eq"), ("2Mod_Eq", "Tier_Eq"), ("3Block_Eq", "Raw_Z"), ("Raw_Z", "Raw_Z")]
    for xm, ym in key_specs:
        mm = models_59[(xm, ym)]
        U, V = mm["U_full"], mm["V_full"]
        lx, ly = mm["lx_oof"], mm["ly_oof"]
        lct, lsa, lfc = mm["lx_ct_oof"], mm["lx_sa_oof"], mm["lx_fc_oof"]
        # Orient each LV so BD-only >= ADHD-only on Brain_OOF (consistent readable sign!)
        for k in range(3):
            if lx[m_bd, k].mean() < lx[m_ad, k].mean():
                U[:, k], V[:, k] = -U[:, k], -V[:, k]
                lx[:, k], ly[:, k] = -lx[:, k], -ly[:, k]
                lct[:, k], lsa[:, k], lfc[:, k] = -lct[:, k], -lsa[:, k], -lfc[:, k]
                mm["lx_pr"][:, k] = -mm["lx_pr"][:, k]
                mm["lx_ct_pr"][:, k] = -mm["lx_ct_pr"][:, k]
                mm["lx_sa_pr"][:, k] = -mm["lx_sa_pr"][:, k]
                mm["lx_fc_pr"][:, k] = -mm["lx_fc_pr"][:, k]
                mm["U_mean"][:, k], mm["V_mean"][:, k] = -mm["U_mean"][:, k], -mm["V_mean"][:, k]

            u_ct_pct = 100.0 * float(np.sum(U[:68, k] ** 2))
            u_sa_pct = 100.0 * float(np.sum(U[68:136, k] ** 2))
            u_fc_pct = 100.0 * float(np.sum(U[136:, k] ** 2))
            v_dg_pct = 100.0 * float(np.sum(V[0:1, k] ** 2))
            v_c6_pct = 100.0 * float(np.sum(V[1:7, k] ** 2))
            v_sr_pct = 100.0 * float(np.sum(V[7:15, k] ** 2))

            d_brain, _, _, p_brain = cohens_d_ci(lx[m_bd, k], lx[m_ad, k])
            d_pheno, _, _, p_pheno = cohens_d_ci(ly[m_bd, k], ly[m_ad, k])

            # Within-diagnosis demeaned OOF correlation + stratified perm (5,000)
            lx_dm, ly_dm = lx[:, k].copy(), ly[:, k].copy()
            lx_dm[m_ad] -= lx_dm[m_ad].mean(); lx_dm[m_bd] -= lx_dm[m_bd].mean()
            ly_dm[m_ad] -= ly_dm[m_ad].mean(); ly_dm[m_bd] -= ly_dm[m_bd].mean()
            r_wd, p_wd_par = stats.pearsonr(lx_dm, ly_dm)
            r_ad, p_ad = stats.pearsonr(lx[m_ad, k], ly[m_ad, k])
            r_bd, p_bd = stats.pearsonr(lx[m_bd, k], ly[m_bd, k])
            # Exact OOF covariance decomposition: within vs between
            cov_tot = float(np.sum((lx[:, k] - lx[:, k].mean()) * (ly[:, k] - ly[:, k].mean())))
            cov_wd = float(np.sum(lx_dm * ly_dm))
            wd_cov_pct = 100.0 * cov_wd / cov_tot if abs(cov_tot) > 1e-12 else np.nan
            # Partial correlations with total Brain_OOF
            r_ct_tot = float(stats.pearsonr(lct[:, k], lx[:, k])[0])
            r_sa_tot = float(stats.pearsonr(lsa[:, k], lx[:, k])[0])
            r_fc_tot = float(stats.pearsonr(lfc[:, k], lx[:, k])[0])

            # Loadings of all 15 Y variables with Brain_OOF (and demeaned within-dx)
            for j, ynm in enumerate(Y15_NAMES):
                yv = Y15[idx59, j]
                ry, py = stats.pearsonr(lx[:, k], yv)
                load_rows.append({"X_Scale": xm, "Y_Scale": ym, "LV": f"LV{k+1}", "Y_Var": ynm, "V_weight": float(V[j, k]), "r_Brain_OOF": float(ry), "p_Brain_OOF": float(py)})

            decomp_rows.append({
                "X_Scale": xm, "Y_Scale": ym, "LV": f"LV{k+1}",
                "CV_r": mm["lvs"][k]["CV_r"], "p_cv": mm["lvs"][k]["p_cv"], "Cov_Pct": mm["lvs"][k]["Cov_Pct"],
                "u_CT_pct": u_ct_pct, "u_SA_pct": u_sa_pct, "u_rsFC_pct": u_fc_pct,
                "v_Diag_pct": v_dg_pct, "v_Clin6_pct": v_c6_pct, "v_SR8_pct": v_sr_pct,
                "r_CT_part": r_ct_tot, "r_SA_part": r_sa_tot, "r_rsFC_part": r_fc_tot,
                "d_BD_vs_ADHD_Brain": d_brain, "p_BD_vs_ADHD_Brain": p_brain,
                "d_BD_vs_ADHD_Pheno": d_pheno, "p_BD_vs_ADHD_Pheno": p_pheno,
                "Within_Cov_Share_Pct": wd_cov_pct,
                "r_Within_Demeaned": float(r_wd), "p_Within_Demeaned": float(p_wd_par),
                "r_Within_ADHD": float(r_ad), "p_Within_ADHD": float(p_ad),
                "r_Within_BD": float(r_bd), "p_Within_BD": float(p_bd),
            })
            print(f"  [{xm:9s} x {ym:7s}] LV{k+1} (p={mm['lvs'][k]['p_cv']:.4f}) | X: CT={u_ct_pct:4.1f}% SA={u_sa_pct:4.1f}% FC={u_fc_pct:4.1f}% | Y: Dg={v_dg_pct:4.1f}% C6={v_c6_pct:4.1f}% SR={v_sr_pct:4.1f}% | d_dx={d_brain:+.2f} | wd_r={r_wd:+.3f}(AD={r_ad:+.2f},BD={r_bd:+.2f})", flush=True)

    pd.DataFrame(decomp_rows).to_csv(os.path.join(OUT_DIR, "v2_step2_decomposition.csv"), index=False)
    pd.DataFrame(load_rows).to_csv(os.path.join(OUT_DIR, "v2_step2_loadings.csv"), index=False)

    # =========================================================================
    # STAGE 3: VALIDATION (Independent Retraining & Biological Characterization)
    # =========================================================================
    print("\n=== [Stage 3] Validation Retraining & Biological Characterization (N=59) ===", flush=True)
    val_rows = []
    dx_cov59 = (g59 == "BP-only").astype(float)[:, None]
    ycov_wd59 = np.column_stack([ycov[idx59], dx_cov59])

    # 3A: Diagnosis-only retrained model (172 x 1)
    v_diag = run_multiblock_cv(
        X_st136[idx59], X_fc36[idx59], Y15[idx59, :1],
        bat[idx59], bio_st[idx59], bio_fc[idx59], ycov[idx59],
        g59, "3Block_Eq", "Raw_Z", n_diag=1, n_lv_eval=1, n_perm=N_PERM,
    )
    print(f"  Val_DiagOnly (172 x 1)           : CV r={v_diag['lvs'][0]['CV_r']:+.3f} (p={v_diag['lvs'][0]['p_cv']:.5f}) | OOF={v_diag['lvs'][0]['r_OOF']:+.3f}", flush=True)
    val_rows.append({"Block": "Retrain", "Model": "Val_DiagOnly_3Block", "LV": "LV1", "CV_r": v_diag["lvs"][0]["CV_r"], "p_cv": v_diag["lvs"][0]["p_cv"], "r_OOF": v_diag["lvs"][0]["r_OOF"], "Note": ""})

    # 3B: Within-diagnosis symptom-only retrained model (172 x 14, dx residualized from BOTH X and Y!)
    v_wd14 = run_multiblock_cv(
        X_st136[idx59], X_fc36[idx59], Y15[idx59, 1:],
        bat[idx59], bio_st[idx59], bio_fc[idx59], ycov_wd59,
        g59, "3Block_Eq", "Raw_Z", n_diag=1, n_lv_eval=3, n_perm=N_PERM,
        perm_within_groups=g59, extra_dx_cov_tr=dx_cov59,
    )
    for l in v_wd14["lvs"]:
        print(f"  Val_WithinDx_Sym14 (172 x 14) {l['LV']}: CV r={l['CV_r']:+.3f} (p={l['p_cv']:.5f}) | OOF={l['r_OOF']:+.3f}", flush=True)
        val_rows.append({"Block": "Retrain", "Model": "Val_WithinDx_Sym14_3Block", "LV": l["LV"], "CV_r": l["CV_r"], "p_cv": l["p_cv"], "r_OOF": l["r_OOF"], "Note": ""})

    # 3C: Modality-separated validation (Struct-only 136 x 15, Func-only 36 x 15) + Row-centered No-GSR
    v_struct = run_multiblock_cv(
        X_st136[idx59], np.zeros_like(X_fc36[idx59]), Y15[idx59],
        bat[idx59], bio_st[idx59], bio_fc[idx59], ycov[idx59],
        g59, "2Mod_Eq", "Tier_Eq", n_diag=1, n_lv_eval=3, n_perm=N_PERM,
    )
    v_func = run_multiblock_cv(
        np.zeros_like(X_st136[idx59]), X_fc36[idx59], Y15[idx59],
        bat[idx59], bio_st[idx59], bio_fc[idx59], ycov[idx59],
        g59, "2Mod_Eq", "Tier_Eq", n_diag=1, n_lv_eval=3, n_perm=N_PERM,
    )
    v_rc = run_multiblock_cv(
        X_st136[idx59], X_fc36_rc[idx59], Y15[idx59],
        bat[idx59], bio_st[idx59], bio_fc[idx59], ycov[idx59],
        g59, "3Block_Eq", "Tier_Eq", n_diag=1, n_lv_eval=3, n_perm=N_PERM,
    )
    v_ols = run_multiblock_cv(
        X_st136[idx59], X_fc36[idx59], Y15[idx59],
        bat[idx59], bio_st[idx59], bio_fc[idx59], ycov[idx59],
        g59, "3Block_Eq", "Tier_Eq", n_diag=1, n_lv_eval=3, n_perm=N_PERM, use_combat=False,
    )
    for mnm, md in [("Val_StructOnly_136x15", v_struct), ("Val_FuncOnly_36x15", v_func), ("Sens_RowCentNoGSR_3Blk", v_rc), ("Sens_OLS_3Blk", v_ols)]:
        for l in md["lvs"]:
            print(f"  {mnm:24s} {l['LV']}: CV r={l['CV_r']:+.3f} (p={l['p_cv']:.5f})", flush=True)
            val_rows.append({"Block": "Retrain_Sens", "Model": mnm, "LV": l["LV"], "CV_r": l["CV_r"], "p_cv": l["p_cv"], "r_OOF": l["r_OOF"], "Note": ""})

    # Compute exact correlations & cosines linking primary 3Block_Eq x Tier_Eq LV1-LV3 to validation & bio indices
    # Bio indices on N=59 (covariate-residualized)
    gct_r = resid_zscore(df59[["global_mean_ct"]].to_numpy(float), ycov[idx59])[:, 0]
    gsa_r = resid_zscore(df59[["global_tot_sa"]].to_numpy(float), ycov[idx59])[:, 0]
    lct = np.log(X_ct[idx59]); lsa = np.log(X_sa[idx59])
    dk_S_mean = resid_zscore((lct + lsa).mean(axis=1, keepdims=True), ycov[idx59])[:, 0]
    dk_D_mean = resid_zscore((lct - lsa).mean(axis=1, keepdims=True), ycov[idx59])[:, 0]
    vx_s = df59["Vertex_LCGO_Diff_z"].to_numpy(float)
    md_s = df59["LCGO_MIND_Diff_z"].to_numpy(float)
    fc_act_s = df59["LCGO_rsFC_Clin8_Act_z"].to_numpy(float)
    med_cols = ["med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "med_stimulant", "med_lithium"]
    med_cov = df59[med_cols].to_numpy(float)
    mdd_cov = df59[["strict_mdd", "scid_sud_lifetime"]].to_numpy(float)
    unmed_m = df59["med_any_psychotropic"].to_numpy() == 0

    for xm, ym in [("3Block_Eq", "Tier_Eq"), ("2Mod_Eq", "Tier_Eq"), ("Raw_Z", "Raw_Z")]:
        mm = models_59[(xm, ym)]
        for k in range(3):
            lxk, lyk = mm["lx_oof"][:, k], mm["ly_oof"][:, k]
            uk = mm["U_full"][:, k]
            cos_dg = abs(float(uk @ v_diag["U_full"][:, 0]))
            cos_wd1 = abs(float(uk @ v_wd14["U_full"][:, 0]))
            cos_wd2 = abs(float(uk @ v_wd14["U_full"][:, 1]))
            r_med, p_med = partial_corr(lxk, lyk, med_cov)
            r_mdd, p_mdd = partial_corr(lxk, lyk, mdd_cov)
            r_unm, p_unm = stats.pearsonr(lxk[unmed_m], lyk[unmed_m])
            bio_corrs = {
                "Global_CT": float(stats.pearsonr(lxk, gct_r)[0]),
                "Global_SA": float(stats.pearsonr(lxk, gsa_r)[0]),
                "DK_LogVol_S": float(stats.pearsonr(lxk, dk_S_mean)[0]),
                "DK_LogDiff_D": float(stats.pearsonr(lxk, dk_D_mean)[0]),
                "Vertex_LCGO": float(stats.pearsonr(lxk, vx_s)[0]),
                "MIND_LCGO": float(stats.pearsonr(lxk, md_s)[0]),
                "rsFC_Act_LCGO": float(stats.pearsonr(lxk, fc_act_s)[0]),
                "cos_DiagOnly": cos_dg,
                "cos_WithinDx_LV1": cos_wd1,
                "cos_WithinDx_LV2": cos_wd2,
                "MedLi_partial_r": r_med,
                "MDD_SUD_partial_r": r_mdd,
                "Unmed_n38_r": float(r_unm),
            }
            print(f"  Bio/Val [{xm:9s} x {ym:7s}] LV{k+1}: gCT={bio_corrs['Global_CT']:+.2f} gSA={bio_corrs['Global_SA']:+.2f} Vx={bio_corrs['Vertex_LCGO']:+.2f} D={bio_corrs['DK_LogDiff_D']:+.2f} S={bio_corrs['DK_LogVol_S']:+.2f} MIND={bio_corrs['MIND_LCGO']:+.2f} ActFC={bio_corrs['rsFC_Act_LCGO']:+.2f} | cosDg={cos_dg:.2f} cosWD1={cos_wd1:.2f} cosWD2={cos_wd2:.2f} | Med={r_med:+.2f} MDD={r_mdd:+.2f} Unm={r_unm:+.2f}", flush=True)
            for bnm, bval in bio_corrs.items():
                val_rows.append({"Block": "Bio_Link", "Model": f"{xm}_x_{ym}", "LV": f"LV{k+1}", "CV_r": bval, "p_cv": np.nan, "r_OOF": np.nan, "Note": bnm})
    pd.DataFrame(val_rows).to_csv(os.path.join(OUT_DIR, "v2_step3_validation.csv"), index=False)

    # =========================================================================
    # STAGE 4: COMMONALITY (HC-Referenced Shared Deviation vs Divergence)
    # =========================================================================
    print("\n=== [Stage 4] Commonality (HC n=101 Reference) ===", flush=True)
    pr_g = g5[idx_pr140]
    comm_rows = []
    for xm, ym in key_specs:
        mm = models_59[(xm, ym)]
        for k in range(3):
            for mod_lbl, tr_arr, pr_arr in [
                ("Total_Brain", mm["lx_oof"][:, k], mm["lx_pr"][:, k]),
                ("CT_part", mm["lx_ct_oof"][:, k], mm["lx_ct_pr"][:, k]),
                ("SA_part", mm["lx_sa_oof"][:, k], mm["lx_sa_pr"][:, k]),
                ("rsFC_part", mm["lx_fc_oof"][:, k], mm["lx_fc_pr"][:, k]),
            ]:
                all_sc = np.concatenate([tr_arr, pr_arr])
                mu, sd = all_sc.mean(), all_sc.std()
                ad = (tr_arr[m_ad] - mu) / sd
                bd = (tr_arr[m_bd] - mu) / sd
                hc = (pr_arr[pr_g == "CONTROL"] - mu) / sd
                d_ad, lo_ad, hi_ad, p_ad = cohens_d_ci(ad, hc)
                d_bd, lo_bd, hi_bd, p_bd = cohens_d_ci(bd, hc)
                # Classify objectively
                sig_ad, sig_bd = p_ad < 0.05, p_bd < 0.05
                if sig_ad and sig_bd:
                    cls = "Shared_SameSign" if (d_ad * d_bd > 0) else "Opposite_Divergence"
                elif sig_ad:
                    cls = "ADHD_Specific"
                elif sig_bd:
                    cls = "BD_Specific"
                else:
                    cls = "Neither_Sig_vs_HC"
                comm_rows.append({
                    "X_Scale": xm, "Y_Scale": ym, "LV": f"LV{k+1}", "Component": mod_lbl,
                    "HC_mean": float(hc.mean()), "ADHD_mean": float(ad.mean()), "BD_mean": float(bd.mean()),
                    "d_ADHD_vs_HC": d_ad, "CI_lo_AD": lo_ad, "CI_hi_AD": hi_ad, "p_ADHD_vs_HC": p_ad,
                    "d_BD_vs_HC": d_bd, "CI_lo_BD": lo_bd, "CI_hi_BD": hi_bd, "p_BD_vs_HC": p_bd,
                    "Pattern": cls,
                })
                if xm == "3Block_Eq" and ym == "Tier_Eq" and mod_lbl == "Total_Brain":
                    print(f"  [3Block x Tier_Eq] LV{k+1} {mod_lbl:11s}: ADHD-HC d={d_ad:+.2f}(p={p_ad:.4f}) | BD-HC d={d_bd:+.2f}(p={p_bd:.4f}) -> {cls}", flush=True)
    pd.DataFrame(comm_rows).to_csv(os.path.join(OUT_DIR, "v2_step4_commonality.csv"), index=False)

    # =========================================================================
    # STAGE 5: COMORBIDITY (Withheld BD+ADHD n=12 + SCHZ n=27 Benchmark)
    # =========================================================================
    print("\n=== [Stage 5] Comorbid Positioning (Withheld BD+ADHD n=12 & SCHZ n=27) ===", flush=True)
    pr_st = df.iloc[idx_pr140]["scid_adhd_status"].to_numpy()
    com_rows = []
    # Prepare covariate matrix on N=172 (HC+ADHD+BD-only+BD+ADHD) for 2x2 Freedman-Lane
    id172_mask = np.isin(g5, ["CONTROL", "ADHD", "BP-only", "BP+ADHD"])
    df172 = df[id172_mask].copy().reset_index(drop=True)
    A172 = df172["scid_group5"].isin(["ADHD", "BP+ADHD"]).to_numpy(float)
    B172 = df172["scid_group5"].isin(["BP-only", "BP+ADHD"]).to_numpy(float)
    C172 = df172[["age", "gender_M", "scanner_35426", "eTIV_L", "mean_fd"]].to_numpy(float)
    Xf172 = np.column_stack([np.ones(len(df172)), A172, B172, A172 * B172, C172])
    Xr172 = np.column_stack([np.ones(len(df172)), A172, B172, C172])
    Q172, _ = np.linalg.qr(Xr172)
    pinv_f172 = np.linalg.pinv(Xf172)

    for xm, ym in key_specs:
        mm = models_59[(xm, ym)]
        for k in range(3):
            tr_sc = mm["lx_oof"][:, k]
            pr_sc = mm["lx_pr"][:, k]
            all_sc = np.concatenate([tr_sc, pr_sc])
            mu, sd = all_sc.mean(), all_sc.std()
            s_ad = (tr_sc[m_ad] - mu) / sd
            s_bd = (tr_sc[m_bd] - mu) / sd
            s_co = (pr_sc[pr_g == "BP+ADHD"] - mu) / sd
            s_hc = (pr_sc[pr_g == "CONTROL"] - mu) / sd
            s_sz = (pr_sc[pr_g == "SCHZ"] - mu) / sd
            co_cur = (pr_sc[(pr_g == "BP+ADHD") & (pr_st == "Current")] - mu) / sd
            co_pst = (pr_sc[(pr_g == "BP+ADHD") & (pr_st == "Past")] - mu) / sd

            rel = 100.0 * (s_co.mean() - s_ad.mean()) / (s_bd.mean() - s_ad.mean()) if abs(s_bd.mean() - s_ad.mean()) > 1e-6 else np.nan
            rng_c = np.random.default_rng(SEED)
            bs_rp = []
            for _ in range(2000):
                den = rng_c.choice(s_bd, len(s_bd), True).mean() - rng_c.choice(s_ad, len(s_ad), True).mean()
                if abs(den) > 1e-4:
                    bs_rp.append(100.0 * (rng_c.choice(s_co, len(s_co), True).mean() - rng_c.choice(s_ad, len(s_ad), True).mean()) / den)
            rp_lo, rp_hi = float(np.percentile(bs_rp, 2.5)), float(np.percentile(bs_rp, 97.5))

            # Midpoint contrast C = mu(BD+ADHD) - 0.5*(mu(ADHD)+mu(BD))
            c_obs = float(s_co.mean() - 0.5 * (s_ad.mean() + s_bd.mean()))
            se_c = float(np.sqrt(s_co.var(ddof=1) / len(s_co) + 0.25 * s_ad.var(ddof=1) / len(s_ad) + 0.25 * s_bd.var(ddof=1) / len(s_bd)))
            t_c = c_obs / se_c
            pool = np.concatenate([s_co, s_ad, s_bd])
            nc, na, nb = len(s_co), len(s_ad), len(s_bd)
            nperm_c = np.empty(5000)
            for b in range(5000):
                pp = rng_c.permutation(pool)
                nperm_c[b] = pp[:nc].mean() - 0.5 * (pp[nc:nc+na].mean() + pp[nc+na:].mean())
            p_c_perm = float((1 + np.sum(np.abs(nperm_c) >= abs(c_obs))) / 5001)
            d_co_hc, _, _, p_co_hc = cohens_d_ci(s_co, s_hc)
            d_co_ad, _, _, p_co_ad = cohens_d_ci(s_co, s_ad)
            d_co_bd, _, _, p_co_bd = cohens_d_ci(s_co, s_bd)

            # Map back to N=172 order for FL 2x2 interaction
            smap = dict(zip(df59["participant_id"], (tr_sc - mu) / sd))
            smap.update(zip(df.iloc[idx_pr140]["participant_id"], (pr_sc - mu) / sd))
            y172 = df172["participant_id"].map(smap).to_numpy(float)
            y172 = (y172 - y172.mean()) / y172.std(ddof=0)
            res_fl = y172 - Q172 @ (Q172.T @ y172)
            yhat_fl = y172 - res_fl
            b_ab = float((pinv_f172 @ y172)[3])
            nb_ab = np.array([(pinv_f172 @ (yhat_fl + res_fl[rng_c.permutation(len(y172))]))[3] for _ in range(5000)])
            p_fl = float((1 + np.sum(np.abs(nb_ab) >= abs(b_ab))) / 5001)

            com_rows.append({
                "X_Scale": xm, "Y_Scale": ym, "LV": f"LV{k+1}",
                "HC_mean": float(s_hc.mean()), "ADHD_mean": float(s_ad.mean()),
                "BD_mean": float(s_bd.mean()), "BD+ADHD_mean": float(s_co.mean()),
                "BD+ADHD_Current": float(co_cur.mean()), "BD+ADHD_Past": float(co_pst.mean()),
                "SCHZ_mean": float(s_sz.mean()),
                "RelPos_Pct": float(rel), "RelPos_CI_lo": rp_lo, "RelPos_CI_hi": rp_hi,
                "d_CO_vs_HC": d_co_hc, "p_CO_vs_HC": p_co_hc,
                "d_CO_vs_ADHD": d_co_ad, "p_CO_vs_ADHD": p_co_ad,
                "d_CO_vs_BD": d_co_bd, "p_CO_vs_BD": p_co_bd,
                "Contrast_C": c_obs, "SE_C": se_c, "t_C": t_c, "p_C_perm": p_c_perm,
                "FL_beta_AB": b_ab, "FL_p_AB": p_fl,
            })
            if xm == "3Block_Eq" and ym == "Tier_Eq":
                print(f"  [3Block x Tier_Eq] LV{k+1}: HC={s_hc.mean():+.2f}, AD={s_ad.mean():+.2f}, BD={s_bd.mean():+.2f}, CO={s_co.mean():+.2f}(Cur={co_cur.mean():+.2f}/Pst={co_pst.mean():+.2f}), SZ={s_sz.mean():+.2f} | rel={rel:.1f}%[{rp_lo:.0f},{rp_hi:.0f}] | C={c_obs:+.2f}(p={p_c_perm:.3f}) | βAB={b_ab:+.2f}(p={p_fl:.3f})", flush=True)
    pd.DataFrame(com_rows).to_csv(os.path.join(OUT_DIR, "v2_step5_comorbidity.csv"), index=False)

    # Save primary spec scores for plotting
    p_mm = models_59[("3Block_Eq", "Tier_Eq")]
    h_mm = hc_models[("3Block_Eq", "Tier_Eq")]
    np.savez_compressed(
        os.path.join(OUT_DIR, "v2_oof_and_proj_scores.npz"),
        pids_59=df59["participant_id"].to_numpy(), g5_59=g59,
        pids_pr140=df.iloc[idx_pr140]["participant_id"].to_numpy(), g5_pr140=pr_g, status_pr140=pr_st,
        lx_oof=p_mm["lx_oof"], ly_oof=p_mm["ly_oof"], lx_pr=p_mm["lx_pr"],
        pids_hc160=df.iloc[idx_hc160]["participant_id"].to_numpy(), g5_hc160=g5[idx_hc160],
        hc_lx_oof=h_mm["lx_oof"], hc_ly_oof=h_mm["ly_oof"], hc_lx_pr=h_mm["lx_pr"],
    )
    print(f"\nALL 5 STAGES OF UNIFIED V2 PIPELINE COMPLETE in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
