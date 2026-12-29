"""8-Priority Rank-2 & Latent-Space Diagnostic Suite for Unified Multiblock PLSC (v2).

Isolated strictly inside <DS000030_BASE_DIR>/analysis/unified_v2/.
Does NOT touch analysis/submission/ or any GitHub repository.

Outputs:
  - v2_diag1_agreement_matrices.csv
  - v2_diag2_rank2_subspace.csv
  - v2_diag3_rank1_vs_rank2.csv
  - v2_diag4_dx_removal_steps.csv
  - v2_diag5_alpha_sweep.csv
  - v2_diag6_modality_ablation.csv
  - v2_diag7_global_vs_regional.csv
  - v2_diag8_multiple_testing.csv
  - v2_diag_oof_cache.npz
"""
from __future__ import annotations

import os
import time
import warnings
from importlib.machinery import SourceFileLoader

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold

m18 = SourceFileLoader(
    "m18_v2",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "13_matched_cv_permutations.py"),
).load_module()
u10 = m18.u10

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
N_BOOT = 1000
CHUNK = 1000

CLIN6 = ["adult_attention", "adult_hyperactivity", "ymrs_score", "hamd_17", "bprs_mania", "bprs_depanx"]
SR8 = ["asrs_score", "bipollarii_mood", "bipollarii_energy", "chaphypo_total",
       "bis_2attimp", "bis_2motimp", "bis_2npimp", "hopkins_globalseverity"]
Y15_NAMES = ["Diag_BD_vs_ADHD"] + CLIN6 + SR8
SEV_IDX_15 = [Y15_NAMES.index(c) for c in ["hamd_17", "hopkins_globalseverity", "bipollarii_mood", "ymrs_score"]]
SEV_IDX_14 = [i - 1 for i in SEV_IDX_15]
YMRS_15, HAMD_15 = Y15_NAMES.index("ymrs_score"), Y15_NAMES.index("hamd_17")


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------
def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / max(1, len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 1e-12 else 0.0


def resid_zscore(Xtr: np.ndarray, Ctr: np.ndarray, Xte=None, Cte=None):
    Mtr = np.column_stack([np.ones(len(Xtr)), Ctr])
    beta = np.linalg.pinv(Mtr) @ Xtr
    rtr = Xtr - Mtr @ beta
    mu = rtr.mean(axis=0, keepdims=True)
    sd = np.where(rtr.std(axis=0, ddof=1, keepdims=True) < 1e-9, 1.0, rtr.std(axis=0, ddof=1, keepdims=True))
    out = [(rtr - mu) / sd]
    if Xte is not None:
        out.append(((Xte - np.column_stack([np.ones(len(Xte)), Cte]) @ beta) - mu) / sd)
    return tuple(out) if len(out) > 1 else out[0]


def combat_x_fold(X_st_tr, X_fc_tr, bat_tr, bio_st_tr, bio_fc_tr,
                  X_st_te=None, X_fc_te=None, bat_te=None, bio_st_te=None, bio_fc_te=None):
    cb_s = u10.fit_combat(X_st_tr, bat_tr, bio_st_tr)
    cb_f = u10.fit_combat(X_fc_tr, bat_tr, bio_fc_tr)
    tr_s = u10.apply_combat(X_st_tr, bat_tr, bio_st_tr, cb_s)
    tr_f = u10.apply_combat(X_fc_tr, bat_tr, bio_fc_tr, cb_f)
    if X_st_te is not None:
        te_s = u10.apply_combat(X_st_te, bat_te, bio_st_te, cb_s)
        te_f = u10.apply_combat(X_fc_te, bat_te, bio_fc_te, cb_f)
        return (tr_s, tr_f), (te_s, te_f)
    return tr_s, tr_f


def block_scales(mat: np.ndarray, slices: list[slice], mode: str) -> np.ndarray:
    if mode == "Raw_Z":
        return np.ones(len(slices), dtype=np.float64)
    return np.array([max(float(np.linalg.norm(mat[:, sl], ord="fro")), 1e-9) for sl in slices], dtype=np.float64)


def apply_blk(mat: np.ndarray, slices: list[slice], scales: np.ndarray) -> np.ndarray:
    out = mat.copy()
    for sl, s in zip(slices, scales):
        out[:, sl] /= s
    return out


def col_weights_from_blk(p: int, slices: list[slice], scales: np.ndarray) -> np.ndarray:
    w = np.ones(p, dtype=np.float64)
    for sl, s in zip(slices, scales):
        w[sl] = 1.0 / s
    return w


def get_x_slices_for(x_mode: str, p_ct: int, p_sa: int, p_fc: int) -> list[slice]:
    p = p_ct + p_sa + p_fc
    if x_mode == "3Block_Eq":
        sls = []
        pos = 0
        for sz in (p_ct, p_sa, p_fc):
            if sz > 0:
                sls.append(slice(pos, pos + sz))
                pos += sz
        return sls
    if x_mode == "2Mod_Eq":
        sls = []
        if p_ct + p_sa > 0:
            sls.append(slice(0, p_ct + p_sa))
        if p_fc > 0:
            sls.append(slice(p_ct + p_sa, p))
        return sls
    return [slice(0, p)]


def get_y_slices_for(y_mode: str, q: int) -> list[slice]:
    if y_mode == "Tier_Eq" and q == 15:
        return [slice(0, 1), slice(1, 7), slice(7, 15)]
    if y_mode == "2Tier_Sym" and q == 14:
        return [slice(0, 6), slice(6, 14)]
    return [slice(0, q)]


def subspace_metrics(A: np.ndarray, B: np.ndarray) -> tuple[float, float, float, float, float]:
    """Orthonormalize columns of A, B (p x 2) and return (c1, c2, theta1_deg, theta2_deg, sim)."""
    Qa, _ = np.linalg.qr(A, mode="reduced")
    Qb, _ = np.linalg.qr(B, mode="reduced")
    c = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    c = np.clip(c, 0.0, 1.0)
    c1, c2 = float(c[0]), float(c[1])
    t1 = float(np.degrees(np.arccos(c1)))
    t2 = float(np.degrees(np.arccos(c2)))
    sim = float(0.5 * (c1 * c1 + c2 * c2))
    return c1, c2, t1, t2, sim


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v.copy()


def orient_lv_sign(U: np.ndarray, V: np.ndarray, lx: np.ndarray, ly: np.ndarray,
                   m_ad: np.ndarray, m_bd: np.ndarray, has_diag_col0: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Consistent sign orientation across all diagnostics:
    LV1: BD-only >= ADHD-only on Brain_OOF.
    LV2: mean weight on severity markers [HAM-D, Hopkins, Bip-II Mood, YMRS] >= 0.
    LV3: (YMRS - HAM-D) weight >= 0.
    """
    U, V, lx, ly = U.copy(), V.copy(), lx.copy(), ly.copy()
    n_lv = U.shape[1]
    sev_idx = SEV_IDX_15 if V.shape[0] == 15 else (SEV_IDX_14 if V.shape[0] == 14 else [])
    ym_i = YMRS_15 if V.shape[0] == 15 else (YMRS_15 - 1 if V.shape[0] == 14 else -1)
    hm_i = HAMD_15 if V.shape[0] == 15 else (HAMD_15 - 1 if V.shape[0] == 14 else -1)

    for k in range(n_lv):
        flip = False
        if k == 0:
            flip = float(lx[m_bd, 0].mean()) < float(lx[m_ad, 0].mean())
        elif k == 1 and len(sev_idx) > 0:
            flip = float(V[sev_idx, 1].mean()) < 0.0
        elif k == 2 and ym_i >= 0 and hm_i >= 0:
            flip = float(V[ym_i, 2] - V[hm_i, 2]) < 0.0
        else:
            flip = float(V[np.argmax(np.abs(V[:, k])), k]) < 0.0
        if flip:
            U[:, k] = -U[:, k]
            V[:, k] = -V[:, k]
            lx[:, k] = -lx[:, k]
            ly[:, k] = -ly[:, k]
    return U, V, lx, ly


def williams_test(r12: float, r13: float, r23: float, n: int) -> tuple[float, float]:
    """Steiger/Williams two-sided test comparing dependent correlations r12 vs r13."""
    if n <= 3:
        return np.nan, np.nan
    detR = 1.0 - r12**2 - r13**2 - r23**2 + 2.0 * r12 * r13 * r23
    r_bar = 0.5 * (r12 + r13)
    num = (r12 - r13) * np.sqrt((n - 1) * (1.0 + r23))
    den_in = 2.0 * ((n - 1) / (n - 3)) * detR + (r_bar**2) * ((1.0 - r23) ** 3)
    if den_in <= 1e-12:
        return np.nan, np.nan
    t = num / np.sqrt(den_in)
    p = 2.0 * stats.t.sf(abs(t), df=n - 3)
    return float(t), float(p)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        idx = order[i]
        val = min(prev, p[idx] * m / (i + 1))
        q[idx] = val
        prev = val
    return q


def westfall_young_fwer(obs_T: np.ndarray, null_T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact synchronized Westfall-Young max-T and min-P FWER p-values.
    obs_T: (M,), null_T: (B, M).
    """
    B, M = null_T.shape
    # max-T
    max_null = null_T.max(axis=1)  # (B,)
    p_maxT = np.array([(1.0 + np.sum(max_null >= t)) / (B + 1.0) for t in obs_T])
    # min-P via descending rank within each column
    p_null_mat = np.empty_like(null_T)
    p_obs = np.empty(M, dtype=float)
    for j in range(M):
        col = null_T[:, j]
        # p_null[b, j] = (1 + #{b' != b: col[b'] >= col[b]}) / (B)  (using inclusive rank / (B+1))
        order = np.argsort(-col)
        ranks = np.empty(B, dtype=np.float64)
        ranks[order] = np.arange(1, B + 1, dtype=np.float64)
        # handle ties conservatively (assign min rank = largest p-value to ties)
        # exact tie check
        sorted_c = col[order]
        if np.any(np.diff(sorted_c) == 0):
            # assign max count >= value
            hi = B - np.searchsorted(sorted_c[::-1], sorted_c, side="left")
            ranks[order] = hi.astype(np.float64)
        p_null_mat[:, j] = ranks / (B + 1.0)
        p_obs[j] = (1.0 + np.sum(col >= obs_T[j])) / (B + 1.0)
    min_p_null = p_null_mat.min(axis=1)
    p_minP = np.array([(1.0 + np.sum(min_p_null <= po)) / (B + 1.0) for po in p_obs])
    return p_maxT, p_minP


# ---------------------------------------------------------------------------
# Cached-fold PLSC evaluator (exact parity with 01_run_unified_v2_pipeline.py)
# ---------------------------------------------------------------------------
def build_fold_cache(splits, X_st, X_fc, Y_all, bat, bio_st, bio_fc, ycov,
                     extra_dx_x=None, extra_glob_st=None, G_raw=None):
    cache = []
    for tr, te in splits:
        (Xstr, Xftr), (Xste, Xfte) = combat_x_fold(
            X_st[tr], X_fc[tr], bat[tr], bio_st[tr], bio_fc[tr],
            X_st[te], X_fc[te], bat[te], bio_st[te], bio_fc[te],
        )
        cst_tr, cst_te = bio_st[tr], bio_st[te]
        cfc_tr, cfc_te = bio_fc[tr], bio_fc[te]
        if extra_dx_x is not None:
            cst_tr = np.column_stack([cst_tr, extra_dx_x[tr]])
            cst_te = np.column_stack([cst_te, extra_dx_x[te]])
            cfc_tr = np.column_stack([cfc_tr, extra_dx_x[tr]])
            cfc_te = np.column_stack([cfc_te, extra_dx_x[te]])
        if extra_glob_st is not None:
            cst_tr = np.column_stack([cst_tr, extra_glob_st[tr]])
            cst_te = np.column_stack([cst_te, extra_glob_st[te]])
        Zstr, Zste = resid_zscore(Xstr, cst_tr, Xste, cst_te)
        Zftr, Zfte = resid_zscore(Xftr, cfc_tr, Xfte, cfc_te)
        M_tr, A_te = m18.build_resid_ops(ycov[tr], ycov[te])
        item = {
            "tr": tr, "te": te,
            "Z_ct_tr": Zstr[:, :68], "Z_sa_tr": Zstr[:, 68:], "Z_fc_tr": Zftr,
            "Z_ct_te": Zste[:, :68], "Z_sa_te": Zste[:, 68:], "Z_fc_te": Zfte,
            "M_tr": M_tr, "A_te": A_te,
        }
        if G_raw is not None:
            Gtr, Gte = resid_zscore(G_raw[tr], bio_st[tr], G_raw[te], bio_st[te])
            item["Z_g_tr"] = Gtr
            item["Z_g_te"] = Gte
        cache.append(item)
    return cache


def eval_plsc_cv(
    cache: list[dict],
    X_full_dict: dict,  # {"CT": (n,68), "SA": (n,68), "FC": (n,36), "G": (n,2)}
    Y_raw: np.ndarray,
    ycov_full: np.ndarray,
    g59: np.ndarray,
    x_keys: list[str],   # e.g. ["CT", "SA", "FC"]
    x_mode: str,
    y_mode: str,
    n_lv_eval: int = 5,
    P_idx: np.ndarray | None = None,
    y_col_mult: np.ndarray | None = None,
    save_fold_uv: bool = False,
    compute_cov_perm: bool = False,
    return_null: bool = False,
) -> dict:
    """Fast exact multiblock PLSC CV using cached folds and synchronized perms."""
    n, q = Y_raw.shape
    n_lv = min(n_lv_eval, q)
    m_ad = g59 == "ADHD"
    m_bd = g59 == "BP-only"
    n_perm = 0 if P_idx is None else P_idx.shape[0]

    # Map keys to cache names and slice sizes
    kmap = {"CT": ("Z_ct_tr", "Z_ct_te", 68), "SA": ("Z_sa_tr", "Z_sa_te", 68),
            "FC": ("Z_fc_tr", "Z_fc_te", 36), "G": ("Z_g_tr", "Z_g_te", 2),
            "G_CT": ("Z_gct_tr", "Z_gct_te", 1), "G_SA": ("Z_gsa_tr", "Z_gsa_te", 1)}
    sizes = [kmap[k][2] for k in x_keys]
    p_tot = sum(sizes)
    if x_mode == "3Block_Eq":
        x_sls = []
        pos = 0
        for sz in sizes:
            x_sls.append(slice(pos, pos + sz))
            pos += sz
    elif x_mode == "2Mod_Eq":
        pos_s = sum(kmap[k][2] for k in x_keys if k != "FC")
        x_sls = [sl for sl in ([slice(0, pos_s)] if pos_s > 0 else []) + ([slice(pos_s, p_tot)] if "FC" in x_keys else [])]
    else:
        x_sls = [slice(0, p_tot)]

    y_sls = get_y_slices_for(y_mode, q)
    use_blk_y = (y_mode != "Raw_Z") and (y_col_mult is None)

    obs_fold_r = np.empty((N_REPEATS, N_SPLITS, n_lv), dtype=np.float64)
    obs_fold_cov = np.empty((TOTAL_FOLDS, n_lv), dtype=np.float64)
    obs_fold_F2 = np.empty(TOTAL_FOLDS, dtype=np.float64)
    obs_fold_F1 = np.empty(TOTAL_FOLDS, dtype=np.float64)
    null_sum = np.zeros((n_perm, n_lv), dtype=np.float64) if n_perm > 0 else None
    null_cov_sum = np.zeros((n_perm, n_lv), dtype=np.float64) if (n_perm > 0 and compute_cov_perm) else None

    lx_oof = np.zeros((n, n_lv), dtype=np.float64)
    ly_oof = np.zeros((n, n_lv), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)

    U_folds = np.empty((TOTAL_FOLDS, p_tot, n_lv), dtype=np.float64) if save_fold_uv else None
    V_folds = np.empty((TOTAL_FOLDS, q, n_lv), dtype=np.float64) if save_fold_uv else None
    wx_folds = np.empty((TOTAL_FOLDS, p_tot), dtype=np.float64) if save_fold_uv else None
    wy_folds = np.empty((TOTAL_FOLDS, q), dtype=np.float64) if save_fold_uv else None

    v_anchors = [None] * n_lv

    for si, f in enumerate(cache):
        ri, fi = divmod(si, N_SPLITS)
        tr, te = f["tr"], f["te"]
        n_tr, n_te = len(tr), len(te)
        denom = float(n_tr - 1)

        Xtr_raw = np.concatenate([f[kmap[k][0]] for k in x_keys], axis=1)
        Xte_raw = np.concatenate([f[kmap[k][1]] for k in x_keys], axis=1)
        x_sc = block_scales(Xtr_raw, x_sls, x_mode)
        Xtr_b = apply_blk(Xtr_raw, x_sls, x_sc)
        Xte_b = apply_blk(Xte_raw, x_sls, x_sc)

        M_tr, A_te = m18.build_resid_ops(ycov_full[tr], ycov_full[te])
        Ytr_r = M_tr @ Y_raw[tr]
        Yte_r = Y_raw[te] - A_te @ Y_raw[tr]
        ym = Ytr_r.mean(axis=0, keepdims=True)
        ys = np.where(Ytr_r.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_r.std(axis=0, ddof=1, keepdims=True))
        Ytr_z = (Ytr_r - ym) / ys
        Yte_z = (Yte_r - ym) / ys
        if y_col_mult is not None:
            Ytr_b = Ytr_z * y_col_mult[None, :]
            Yte_b = Yte_z * y_col_mult[None, :]
            y_sc = None
        else:
            y_sc = block_scales(Ytr_z, y_sls, y_mode)
            Ytr_b = apply_blk(Ytr_z, y_sls, y_sc)
            Yte_b = apply_blk(Yte_z, y_sls, y_sc)

        Sxy = (Xtr_b.T @ Ytr_b) / denom
        U, _, Vt = np.linalg.svd(Sxy, full_matrices=False)
        Uk = U[:, :n_lv].copy()
        Vk = Vt[:n_lv].T.copy()

        for k in range(n_lv):
            if v_anchors[k] is None:
                v_anchors[k] = Vk[:, k].copy()
            elif float(np.dot(Vk[:, k], v_anchors[k])) < 0.0:
                Vk[:, k] = -Vk[:, k]
                Uk[:, k] = -Uk[:, k]

        if save_fold_uv:
            U_folds[si] = Uk
            V_folds[si] = Vk
            wx_folds[si] = col_weights_from_blk(p_tot, x_sls, x_sc)
            wy_folds[si] = y_col_mult.copy() if y_col_mult is not None else col_weights_from_blk(q, y_sls, y_sc)

        lxt = Xte_b @ Uk
        lyt = Yte_b @ Vk
        lx_oof[te] += lxt
        ly_oof[te] += lyt
        cnt[te] += 1.0
        obs_fold_r[ri, fi] = m18.batched_pearson_r(lxt[None, :, :], lyt[None, :, :])[0]

        # Test cross-covariance matrix (using centered test scores so exact covariance)
        S_te = ((Xte_b - Xte_b.mean(0, keepdims=True)).T @ (Yte_b - Yte_b.mean(0, keepdims=True))) / float(n_te - 1)
        M_te = Uk.T @ S_te @ Vk  # (n_lv, n_lv)
        obs_fold_cov[si] = np.diag(M_te)
        obs_fold_F1[si] = float(M_te[0, 0] ** 2)
        obs_fold_F2[si] = float(np.sum(M_te[:2, :2] ** 2)) if n_lv >= 2 else obs_fold_F1[si]

        if n_perm > 0:
            K_tr = (Xtr_b @ Xtr_b.T) / (denom * denom)
            K_te = (Xte_b @ Xtr_b.T) / denom
            if compute_cov_perm:
                Xte_c_K = ((Xte_b - Xte_b.mean(0, keepdims=True)) @ Xtr_b.T) / denom  # (n_te, n_tr)
            for start in range(0, n_perm, CHUNK):
                end = min(start + CHUNK, n_perm)
                C = end - start
                Pc = P_idx[start:end]
                Y_tr_raw_2d = Y_raw[Pc[:, tr]].transpose(1, 0, 2).reshape(n_tr, C * q)
                Y_te_raw_2d = Y_raw[Pc[:, te]].transpose(1, 0, 2).reshape(n_te, C * q)
                Y_tr_res = (M_tr @ Y_tr_raw_2d).reshape(n_tr, C, q)
                Y_te_res = (Y_te_raw_2d - A_te @ Y_tr_raw_2d).reshape(n_te, C, q)
                rm = Y_tr_res.mean(axis=0, keepdims=True)
                rs = np.where(Y_tr_res.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Y_tr_res.std(axis=0, ddof=1, keepdims=True))
                Yt_z = (Y_tr_res - rm) / rs
                Ye_z = (Y_te_res - rm) / rs
                if y_col_mult is not None:
                    Yt_z *= y_col_mult[None, None, :]
                    Ye_z *= y_col_mult[None, None, :]
                elif use_blk_y:
                    for sl in y_sls:
                        bn = np.sqrt(np.maximum(np.sum(Yt_z[:, :, sl] ** 2, axis=(0, 2), keepdims=True), 1e-18))
                        Yt_z[:, :, sl] /= bn
                        Ye_z[:, :, sl] /= bn
                Y_tr_2d = Yt_z.reshape(n_tr, C * q)
                KY = (K_tr @ Y_tr_2d).reshape(n_tr, C, q)
                Kte_Y = (K_te @ Y_tr_2d).reshape(n_te, C, q)
                G = np.matmul(Yt_z.transpose(1, 2, 0), KY.transpose(1, 0, 2))
                evals, evecs = np.linalg.eigh(G)
                evals_k = np.maximum(evals[:, -n_lv:][:, ::-1], 1e-24)  # (C, n_lv)
                Vkp = evecs[:, :, -n_lv:][:, :, ::-1]  # (C, q, n_lv)
                lxt_p = np.matmul(Kte_Y.transpose(1, 0, 2), Vkp)  # (C, n_te, n_lv)
                lyt_p = np.matmul(Ye_z.transpose(1, 0, 2), Vkp)
                null_sum[start:end] += m18.batched_pearson_r(lxt_p, lyt_p)
                if compute_cov_perm:
                    # Exact unit-norm u_k^T S_te v_k = cov(lxt_p / sqrt(eval), lyt_p)
                    sig_k = np.sqrt(evals_k)  # (C, n_lv)
                    Kte_cY = (Xte_c_K @ Y_tr_2d).reshape(n_te, C, q)
                    lxt_cp = np.matmul(Kte_cY.transpose(1, 0, 2), Vkp) / sig_k[:, None, :]
                    lyt_cp = lyt_p - lyt_p.mean(axis=1, keepdims=True)
                    null_cov_sum[start:end] += np.sum(lxt_cp * lyt_cp, axis=1) / float(n_te - 1)

    lx_oof /= cnt[:, None]
    ly_oof /= cnt[:, None]

    # Full-sample SVD for descriptive Cov%, U_full, V_full, and common-coordinate weights
    Xfull_raw = np.concatenate([X_full_dict[k] for k in x_keys], axis=1)
    x_sc_f = block_scales(Xfull_raw, x_sls, x_mode)
    Xfull_b = apply_blk(Xfull_raw, x_sls, x_sc_f)
    wx_f = col_weights_from_blk(p_tot, x_sls, x_sc_f)

    Yfull_z = resid_zscore(Y_raw, ycov_full)
    if y_col_mult is not None:
        Yfull_b = Yfull_z * y_col_mult[None, :]
        wy_f = y_col_mult.copy()
    else:
        y_sc_f = block_scales(Yfull_z, y_sls, y_mode)
        Yfull_b = apply_blk(Yfull_z, y_sls, y_sc_f)
        wy_f = col_weights_from_blk(q, y_sls, y_sc_f)

    Sfull = (Xfull_b.T @ Yfull_b) / float(n - 1)
    Uf, sf, Vtf = np.linalg.svd(Sfull, full_matrices=False)
    cov_pct = 100.0 * (sf ** 2) / np.sum(sf ** 2)
    Ufull, Vfull = Uf[:, :n_lv].copy(), Vtf[:n_lv].T.copy()
    # Align Ufull/Vfull to OOF mean sign before consistent clinical orientation
    for k in range(n_lv):
        if float(np.dot(Vfull[:, k], v_anchors[k])) < 0:
            Ufull[:, k], Vfull[:, k] = -Ufull[:, k], -Vfull[:, k]
    # Note: lx_oof/ly_oof are oriented consistently using orient_lv_sign
    Ufull, Vfull, lx_oof, ly_oof = orient_lv_sign(Ufull, Vfull, lx_oof, ly_oof, m_ad, m_bd, q == 15)

    # Common-coordinate unit weights (transform from block-scaled back to raw z-scored X_z / Y_z)
    U_comm = np.column_stack([unit_vec(wx_f * Ufull[:, k]) for k in range(n_lv)])
    V_comm = np.column_stack([unit_vec(wy_f * Vfull[:, k]) for k in range(n_lv)])

    T_obs = obs_fold_r.reshape(-1, n_lv).mean(axis=0)
    fold_sd = obs_fold_r.reshape(-1, n_lv).std(axis=0, ddof=1)
    rep_sd = obs_fold_r.mean(axis=1).std(axis=0, ddof=1)
    frac_pos = (obs_fold_r.reshape(-1, n_lv) > 0).mean(axis=0)
    cov_obs = obs_fold_cov.mean(axis=0)
    null_cv_r = (null_sum / float(TOTAL_FOLDS)) if n_perm > 0 else None
    null_cov = (null_cov_sum / float(TOTAL_FOLDS)) if (n_perm > 0 and compute_cov_perm) else None

    lvs = []
    for k in range(n_lv):
        r_oof, p_oof = stats.pearsonr(lx_oof[:, k], ly_oof[:, k])
        d_dx = cohens_d(lx_oof[m_bd, k], lx_oof[m_ad, k])
        lx_dm, ly_dm = lx_oof[:, k].copy(), ly_oof[:, k].copy()
        lx_dm[m_ad] -= lx_dm[m_ad].mean(); lx_dm[m_bd] -= lx_dm[m_bd].mean()
        ly_dm[m_ad] -= ly_dm[m_ad].mean(); ly_dm[m_bd] -= ly_dm[m_bd].mean()
        r_wd, p_wd = stats.pearsonr(lx_dm, ly_dm)
        r_ad, _ = stats.pearsonr(lx_oof[m_ad, k], ly_oof[m_ad, k])
        r_bd, _ = stats.pearsonr(lx_oof[m_bd, k], ly_oof[m_bd, k])
        cov_tot = float(np.sum((lx_oof[:, k] - lx_oof[:, k].mean()) * (ly_oof[:, k] - ly_oof[:, k].mean())))
        cov_wd = float(np.sum(lx_dm * ly_dm))
        wd_pct = 100.0 * cov_wd / cov_tot if abs(cov_tot) > 1e-12 else np.nan
        if n_perm > 0:
            exc = int(np.sum(null_cv_r[:, k] >= T_obs[k]))
            p_cv = float((1.0 + exc) / (n_perm + 1.0))
        else:
            exc, p_cv = -1, np.nan
        p_cov = float((1.0 + np.sum(null_cov[:, k] >= cov_obs[k])) / (n_perm + 1.0)) if null_cov is not None else np.nan
        lvs.append({
            "LV": f"LV{k+1}", "Cov_Pct": float(cov_pct[k]), "sigma": float(sf[k]),
            "CV_r": float(T_obs[k]), "Fold_SD": float(fold_sd[k]), "Repeat_SD": float(rep_sd[k]),
            "Frac_Pos": float(frac_pos[k]), "Exceed": exc, "p_cv": p_cv,
            "r_OOF": float(r_oof), "p_OOF": float(p_oof),
            "Cov_te": float(cov_obs[k]), "p_cov_te": p_cov,
            "d_BD_vs_ADHD": d_dx, "Within_Cov_Share_Pct": wd_pct,
            "r_Within_Demeaned": float(r_wd), "p_Within_Demeaned": float(p_wd),
            "r_Within_ADHD": float(r_ad), "r_Within_BD": float(r_bd),
        })

    out = {
        "lvs": lvs, "lx_oof": lx_oof, "ly_oof": ly_oof,
        "obs_rep_r": obs_fold_r.mean(axis=1),  # (40, n_lv)
        "obs_fold_F1": float(obs_fold_F1.mean()),
        "obs_fold_F2": float(obs_fold_F2.mean()),
        "obs_fold_dF2": float((obs_fold_F2 - obs_fold_F1).mean()),
        "obs_fold_cov2_sum": float(obs_fold_cov[:, :2].sum(axis=1).mean()) if n_lv >= 2 else float(cov_obs[0]),
        "U_full": Ufull, "V_full": Vfull,
        "U_comm": U_comm, "V_comm": V_comm,
        "wx_f": wx_f, "wy_f": wy_f,
        "Xfull_b": Xfull_b, "Yfull_b": Yfull_b, "sf": sf,
    }
    if n_perm > 0 and compute_cov_perm and n_lv >= 2:
        cov2_null = null_cov[:, 0] + null_cov[:, 1]
        out["p_cov2_sum"] = float((1.0 + np.sum(cov2_null >= out["obs_fold_cov2_sum"])) / (n_perm + 1.0))
    else:
        out["p_cov2_sum"] = np.nan
    if return_null:
        out["null_cv_r"] = null_cv_r
    if save_fold_uv:
        out["U_folds"] = U_folds
        out["V_folds"] = V_folds
        out["wx_folds"] = wx_folds
        out["wy_folds"] = wy_folds
    return out


# ---------------------------------------------------------------------------
# Bootstrap Rank-2 subspace & swap audit
# ---------------------------------------------------------------------------
def bootstrap_rank2_audit(Xfull_b: np.ndarray, Yfull_b: np.ndarray, U0: np.ndarray, V0: np.ndarray,
                          sf: np.ndarray, g59: np.ndarray, n_boot: int = N_BOOT, n_null: int = 500, seed: int = SEED) -> dict:
    n = len(g59)
    rng = np.random.default_rng(seed)
    gidxs = [np.flatnonzero(g59 == g) for g in np.unique(g59)]

    swaps1 = swaps2 = 0
    c1x_list, c2x_list, c1y_list, c2y_list = [], [], [], []
    sim_x, sim_y, t1x, t2x, t1y, t2y = [], [], [], [], [], []

    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(gi, len(gi), True) for gi in gidxs])
        Sb = (Xfull_b[bi].T @ Yfull_b[bi]) / float(n - 1)
        Ub, _, Vtb = np.linalg.svd(Sb, full_matrices=False)
        U2, V2 = Ub[:, :2], Vtb[:2].T
        # swap check vs 3 reference LVs
        if U0.shape[1] >= 3 and V0.shape[1] >= 3:
            if int(np.argmax(np.abs(V2[:, 0] @ V0[:, :3]))) != 0:
                swaps1 += 1
            if int(np.argmax(np.abs(V2[:, 1] @ V0[:, :3]))) != 1:
                swaps2 += 1
        c1x_list.append(abs(float(U2[:, 0] @ U0[:, 0])))
        c2x_list.append(abs(float(U2[:, 1] @ U0[:, 1])))
        c1y_list.append(abs(float(V2[:, 0] @ V0[:, 0])))
        c2y_list.append(abs(float(V2[:, 1] @ V0[:, 1])))
        _, _, th1x, th2x, sx = subspace_metrics(U2, U0[:, :2])
        _, _, th1y, th2y, sy = subspace_metrics(V2, V0[:, :2])
        sim_x.append(sx); sim_y.append(sy)
        t1x.append(th1x); t2x.append(th2x); t1y.append(th1y); t2y.append(th2y)

    # Empirical permutation null baseline for rank-2 similarity
    sim_x_null, sim_y_null = [], []
    for _ in range(n_null):
        pi = rng.permutation(n)
        Sp = (Xfull_b.T @ Yfull_b[pi]) / float(n - 1)
        Up, _, Vtp = np.linalg.svd(Sp, full_matrices=False)
        sim_x_null.append(subspace_metrics(Up[:, :2], U0[:, :2])[4])
        sim_y_null.append(subspace_metrics(Vtp[:2].T, V0[:, :2])[4])

    return {
        "s1_s2": float(sf[0] / sf[1]) if len(sf) > 1 else np.nan,
        "s2_s3": float(sf[1] / sf[2]) if len(sf) > 2 else np.nan,
        "swap_LV1_pct": 100.0 * swaps1 / n_boot,
        "swap_LV2_pct": 100.0 * swaps2 / n_boot,
        "boot_cos_LV1_X": float(np.mean(c1x_list)),
        "boot_cos_LV2_X": float(np.mean(c2x_list)),
        "boot_cos_LV1_Y": float(np.mean(c1y_list)),
        "boot_cos_LV2_Y": float(np.mean(c2y_list)),
        "Sim_X_mean": float(np.mean(sim_x)),
        "Sim_X_med": float(np.median(sim_x)),
        "Sim_X_p05": float(np.percentile(sim_x, 5)),
        "Sim_X_p95": float(np.percentile(sim_x, 95)),
        "theta1_X_mean": float(np.mean(t1x)),
        "theta2_X_mean": float(np.mean(t2x)),
        "Sim_Y_mean": float(np.mean(sim_y)),
        "Sim_Y_med": float(np.median(sim_y)),
        "Sim_Y_p05": float(np.percentile(sim_y, 5)),
        "Sim_Y_p95": float(np.percentile(sim_y, 95)),
        "theta1_Y_mean": float(np.mean(t1y)),
        "theta2_Y_mean": float(np.mean(t2y)),
        "Sim_X_null_mean": float(np.mean(sim_x_null)),
        "Sim_Y_null_mean": float(np.mean(sim_y_null)),
    }


# ---------------------------------------------------------------------------
# Priority 3: Strictly in-fold Rank-1 Deflated Residual LV1 Test
# ---------------------------------------------------------------------------
def eval_deflated_lv1_cv(
    cache: list[dict],
    Y_raw: np.ndarray,
    x_mode: str,
    y_mode: str,
    P_idx: np.ndarray,
    deflate_mode: str = "rank1",  # "rank1" or "diag_only"
) -> dict:
    """In-fold deflate rank-1 (or Diagnosis-only) direction from BOTH X and Y,
    then fit PLSC LV1 on the deflated residual with matched Gram-kernel perms.
    """
    n, q = Y_raw.shape
    n_perm = P_idx.shape[0]
    x_sls = get_x_slices_for(x_mode, 68, 68, 36)
    y_sls = get_y_slices_for(y_mode, q)

    obs_r = np.empty(TOTAL_FOLDS, dtype=np.float64)
    null_sum = np.zeros(n_perm, dtype=np.float64)
    lx_oof = np.zeros(n, dtype=np.float64)
    ly_oof = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    v_anchor = None

    for si, f in enumerate(cache):
        tr, te = f["tr"], f["te"]
        n_tr, n_te = len(tr), len(te)
        denom = float(n_tr - 1)

        Xtr_raw = np.concatenate([f["Z_ct_tr"], f["Z_sa_tr"], f["Z_fc_tr"]], axis=1)
        Xte_raw = np.concatenate([f["Z_ct_te"], f["Z_sa_te"], f["Z_fc_te"]], axis=1)
        x_sc = block_scales(Xtr_raw, x_sls, x_mode)
        Xtr_b = apply_blk(Xtr_raw, x_sls, x_sc)
        Xte_b = apply_blk(Xte_raw, x_sls, x_sc)

        M_tr, A_te = f["M_tr"], f["A_te"]
        Ytr_r = M_tr @ Y_raw[tr]
        Yte_r = Y_raw[te] - A_te @ Y_raw[tr]
        ym = Ytr_r.mean(axis=0, keepdims=True)
        ys = np.where(Ytr_r.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_r.std(axis=0, ddof=1, keepdims=True))
        Ytr_z = (Ytr_r - ym) / ys
        Yte_z = (Yte_r - ym) / ys
        y_sc = block_scales(Ytr_z, y_sls, y_mode)
        Ytr_b = apply_blk(Ytr_z, y_sls, y_sc)
        Yte_b = apply_blk(Yte_z, y_sls, y_sc)

        if deflate_mode == "rank1":
            S1 = (Xtr_b.T @ Ytr_b) / denom
            U1, _, Vt1 = np.linalg.svd(S1, full_matrices=False)
            u1, v1 = U1[:, 0], Vt1[0]
            t1_tr = Xtr_b @ u1
            s1_tr = Ytr_b @ v1
            p1 = (Xtr_b.T @ t1_tr) / max(float(t1_tr @ t1_tr), 1e-12)
            q1 = (Ytr_b.T @ s1_tr) / max(float(s1_tr @ s1_tr), 1e-12)
            Xd_tr = Xtr_b - np.outer(t1_tr, p1)
            Yd_tr = Ytr_b - np.outer(s1_tr, q1)
            Xd_te = Xte_b - np.outer(Xte_b @ u1, p1)
            Yd_te = Yte_b - np.outer(Yte_b @ v1, q1)
        else:  # deflate Diagnosis-only axis out of X and Y_sym14
            d_tr = Ytr_z[:, :1]  # Diagnosis column (z-scored)
            d_te = Yte_z[:, :1]
            Sd = (Xtr_b.T @ d_tr) / denom
            ud = unit_vec(Sd[:, 0])
            td_tr = Xtr_b @ ud
            pd1 = (Xtr_b.T @ td_tr) / max(float(td_tr @ td_tr), 1e-12)
            Xd_tr = Xtr_b - np.outer(td_tr, pd1)
            Xd_te = Xte_b - np.outer(Xte_b @ ud, pd1)
            # Regress diagnosis out of the 14 symptom columns using training-fold OLS
            Ysym_tr = Ytr_z[:, 1:]
            Ysym_te = Yte_z[:, 1:]
            bd = np.linalg.pinv(d_tr) @ Ysym_tr
            Yd_tr = Ysym_tr - d_tr @ bd
            Yd_te = Ysym_te - d_te @ bd

        # Fit LV1 on deflated matrices
        Sd_res = (Xd_tr.T @ Yd_tr) / denom
        Ur, _, Vtr = np.linalg.svd(Sd_res, full_matrices=False)
        ur, vr = Ur[:, 0].copy(), Vtr[0].copy()
        if v_anchor is None:
            v_anchor = vr.copy()
        elif float(np.dot(vr, v_anchor)) < 0.0:
            ur, vr = -ur, -vr

        lxt = Xd_te @ ur
        lyt = Yd_te @ vr
        lx_oof[te] += lxt
        ly_oof[te] += lyt
        cnt[te] += 1.0
        obs_r[si] = float(stats.pearsonr(lxt, lyt)[0])

        # Exact matched Gram-kernel perm on the deflated residual matrices
        # Permute Yd across training+test combined (note: deflated Y is centered)
        Yd_all = np.zeros((n, Yd_tr.shape[1]), dtype=np.float64)
        Yd_all[tr] = Yd_tr
        Yd_all[te] = Yd_te
        K_tr = (Xd_tr @ Xd_tr.T) / (denom * denom)
        K_te = (Xd_te @ Xd_tr.T) / denom
        qd = Yd_tr.shape[1]
        for start in range(0, n_perm, CHUNK):
            end = min(start + CHUNK, n_perm)
            C = end - start
            Pc = P_idx[start:end]
            Yt = Yd_all[Pc[:, tr]].transpose(1, 0, 2)  # (n_tr, C, qd)
            Ye = Yd_all[Pc[:, te]].transpose(1, 0, 2)
            # center inside each perm training fold
            rm = Yt.mean(axis=0, keepdims=True)
            Yt = Yt - rm
            Ye = Ye - rm
            Y_tr_2d = Yt.reshape(n_tr, C * qd)
            KY = (K_tr @ Y_tr_2d).reshape(n_tr, C, qd)
            Kte_Y = (K_te @ Y_tr_2d).reshape(n_te, C, qd)
            G = np.matmul(Yt.transpose(1, 2, 0), KY.transpose(1, 0, 2))
            _, evecs = np.linalg.eigh(G)
            vp = evecs[:, :, -1:]  # (C, qd, 1)
            lxt_p = np.matmul(Kte_Y.transpose(1, 0, 2), vp)
            lyt_p = np.matmul(Ye.transpose(1, 0, 2), vp)
            null_sum[start:end] += m18.batched_pearson_r(lxt_p, lyt_p)[:, 0]

    lx_oof /= cnt
    ly_oof /= cnt
    r_oof, p_oof = stats.pearsonr(lx_oof, ly_oof)
    t_obs = float(obs_r.mean())
    null_r = null_sum / float(TOTAL_FOLDS)
    exc = int(np.sum(null_r >= t_obs))
    p_cv = float((1.0 + exc) / (n_perm + 1.0))
    return {
        "Deflate_Mode": deflate_mode,
        "CV_r_deflated": t_obs,
        "Fold_SD_deflated": float(obs_r.std(ddof=1)),
        "Exceed": exc,
        "p_cv_deflated": p_cv,
        "r_OOF_deflated": float(r_oof),
        "p_OOF_deflated": float(p_oof),
    }


def main():
    t0 = time.time()
    print("=== Unified v2: 8-Priority Rank-2 & Latent-Space Diagnostic Suite ===", flush=True)

    # Load exact baseline data (same merge as 01_run_unified_v2_pipeline.py)
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    pids_st = list(st_npz["participant_ids"])
    pids_fc = list(fc_npz["participant_ids"])
    st_pos = {p: i for i, p in enumerate(pids_st)}
    st_idx_for_fc = np.array([st_pos[p] for p in pids_fc], dtype=int)

    df = sc_df.set_index("participant_id").loc[pids_fc].reset_index()
    g5 = df["scid_group5"].to_numpy()
    idx59 = np.flatnonzero(np.isin(g5, ["ADHD", "BP-only"]))
    df59 = df.iloc[idx59].copy().reset_index(drop=True)
    g59 = df59["scid_group5"].to_numpy()
    m_ad, m_bd = (g59 == "ADHD"), (g59 == "BP-only")

    X_ct = st_npz["ct_68"].astype(np.float64)[st_idx_for_fc][idx59]
    X_sa = st_npz["sa_68"].astype(np.float64)[st_idx_for_fc][idx59]
    X_st136 = np.concatenate([X_ct, X_sa], axis=1)
    X_fc36 = fc_npz["fc_net_gsr"].astype(np.float64)[idx59]
    G_raw = df59[["global_mean_ct", "global_tot_sa"]].to_numpy(np.float64)

    bio_st = df59[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_fc = df59[["age", "gender_M", "mean_fd"]].to_numpy(float)
    bat = df59["scanner_35426"].to_numpy(int)
    ycov = df59[["age", "gender_M", "eTIV_L", "mean_fd", "scanner_35426"]].to_numpy(float)
    dx_cov59 = m_bd.astype(float)[:, None]
    ycov_wd = np.column_stack([ycov, dx_cov59])

    Y15 = np.column_stack([
        m_bd.astype(float),
        df59[CLIN6].to_numpy(float),
        df59[SR8].to_numpy(float),
    ])
    Y14 = Y15[:, 1:].copy()

    # Exact 200 splits
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(rskf.split(np.zeros((len(Y15), 1)), g59))

    # Synchronized permutation index matrices (shared across ALL 6 specs for exact WY FWER!)
    rng_p = np.random.default_rng(SEED)
    P_idx_unres = np.array([rng_p.permutation(len(Y15)) for _ in range(N_PERM)], dtype=np.int32)
    rng_w = np.random.default_rng(SEED)
    g_idxs = [np.flatnonzero(g59 == g) for g in np.unique(g59)]
    P_idx_wd = np.empty((N_PERM, len(Y15)), dtype=np.int32)
    base_idx = np.arange(len(Y15), dtype=np.int32)
    for b in range(N_PERM):
        p = base_idx.copy()
        for gi in g_idxs:
            p[gi] = rng_w.permutation(gi)
        P_idx_wd[b] = p

    # Build fold caches
    tc = time.time()
    print("[Cache] Precomputing 200-fold ComBat + OLS caches (base, dxX, noglob)...", flush=True)
    cache_base = build_fold_cache(splits, X_st136, X_fc36, Y15, bat, bio_st, bio_fc, ycov, G_raw=G_raw)
    for f in cache_base:
        f["Z_gct_tr"] = f["Z_g_tr"][:, :1]
        f["Z_gct_te"] = f["Z_g_te"][:, :1]
        f["Z_gsa_tr"] = f["Z_g_tr"][:, 1:2]
        f["Z_gsa_te"] = f["Z_g_te"][:, 1:2]
    cache_dxX = build_fold_cache(splits, X_st136, X_fc36, Y15, bat, bio_st, bio_fc, ycov, extra_dx_x=dx_cov59)
    cache_noglob = build_fold_cache(splits, X_st136, X_fc36, Y15, bat, bio_st, bio_fc, ycov, extra_glob_st=G_raw)
    print(f"[Cache] Done in {time.time() - tc:.1f}s.", flush=True)

    # Full-sample ComBat + residualized z-scored feature dictionaries
    Xfs, Xff = combat_x_fold(X_st136, X_fc36, bat, bio_st, bio_fc)
    Zfs = resid_zscore(Xfs, bio_st)
    Zff = resid_zscore(Xff, bio_fc)
    Zg = resid_zscore(G_raw, bio_st)
    X_full_base = {"CT": Zfs[:, :68], "SA": Zfs[:, 68:], "FC": Zff, "G": Zg, "G_CT": Zg[:, :1], "G_SA": Zg[:, 1:2]}

    Zfs_dx = resid_zscore(Xfs, np.column_stack([bio_st, dx_cov59]))
    Zff_dx = resid_zscore(Xff, np.column_stack([bio_fc, dx_cov59]))
    X_full_dxX = {"CT": Zfs_dx[:, :68], "SA": Zfs_dx[:, 68:], "FC": Zff_dx}

    Zfs_ng = resid_zscore(Xfs, np.column_stack([bio_st, G_raw]))
    X_full_ng = {"CT": Zfs_ng[:, :68], "SA": Zfs_ng[:, 68:], "FC": Zff}

    # =========================================================================
    # PRIORITY 1 + BASELINE FOR 2, 3, 8: Run all 6 specs with synchronized perms
    # =========================================================================
    print("\n=== [Priority 1/2/3/8] Running 6 core specs (B=5,000 synced perms) ===", flush=True)
    spec_grid = [
        ("3Block_Eq", "Tier_Eq"),
        ("2Mod_Eq",   "Tier_Eq"),
        ("Raw_Z",     "Tier_Eq"),
        ("3Block_Eq", "Raw_Z"),
        ("2Mod_Eq",   "Raw_Z"),
        ("Raw_Z",     "Raw_Z"),
    ]
    baseline_df = pd.read_csv(os.path.join(OUT_DIR, "v2_step1_discovery.csv"))
    models = {}
    null_cols = []
    null_meta = []
    max_parity_diff = 0.0

    for xm, ym in spec_grid:
        ts = time.time()
        res = eval_plsc_cv(
            cache_base, X_full_base, Y15, ycov, g59,
            ["CT", "SA", "FC"], xm, ym, n_lv_eval=5,
            P_idx=P_idx_unres, save_fold_uv=True,
            compute_cov_perm=True, return_null=True,
        )
        models[(xm, ym)] = res
        # Verify exact parity vs v2_step1_discovery.csv
        for k, lr in enumerate(res["lvs"]):
            b_row = baseline_df[(baseline_df["X_Scale"] == xm) & (baseline_df["Y_Scale"] == ym) & (baseline_df["LV"] == lr["LV"])]
            diff_r = abs(lr["CV_r"] - float(b_row["CV_r"].iloc[0]))
            max_parity_diff = max(max_parity_diff, diff_r)
            null_cols.append(res["null_cv_r"][:, k])
            null_meta.append({"X_Scale": xm, "Y_Scale": ym, **lr})
        print(f"  [{xm:9s} x {ym:7s}] ({time.time()-ts:.1f}s) | LV1={res['lvs'][0]['CV_r']:+.4f}(p={res['lvs'][0]['p_cv']:.4f}) LV2={res['lvs'][1]['CV_r']:+.4f}(p={res['lvs'][1]['p_cv']:.4f}) LV3={res['lvs'][2]['CV_r']:+.4f}(p={res['lvs'][2]['p_cv']:.4f})", flush=True)

    print(f"  [Parity Check vs v2_step1_discovery.csv] max |ΔCV_r| = {max_parity_diff:.2e}", flush=True)
    if max_parity_diff > 1e-3:
        raise RuntimeError(f"Parity check FAILED: max |ΔCV_r| = {max_parity_diff:.4e} > 1e-3")

    # Priority 1: Full 18 x 18 agreement matrix (6 specs x LV1-LV3)
    comp_list = [(xm, ym, k) for xm, ym in spec_grid for k in range(3)]
    agree_rows = []
    for i, (xa, ya, ka) in enumerate(comp_list):
        ma = models[(xa, ya)]
        ta, sa = ma["lx_oof"][:, ka], ma["ly_oof"][:, ka]
        ta_dm, sa_dm = ta.copy(), sa.copy()
        ta_dm[m_ad] -= ta_dm[m_ad].mean(); ta_dm[m_bd] -= ta_dm[m_bd].mean()
        ua, va = ma["U_comm"][:, ka], ma["V_comm"][:, ka]
        for j, (xb, yb, kb) in enumerate(comp_list):
            if j < i:
                continue
            mb = models[(xb, yb)]
            tb, sb = mb["lx_oof"][:, kb], mb["ly_oof"][:, kb]
            tb_dm = tb.copy()
            tb_dm[m_ad] -= tb_dm[m_ad].mean(); tb_dm[m_bd] -= tb_dm[m_bd].mean()
            ub, vb = mb["U_comm"][:, kb], mb["V_comm"][:, kb]
            agree_rows.append({
                "Model_A": f"{xa}x{ya}", "LV_A": f"LV{ka+1}",
                "Model_B": f"{xb}x{yb}", "LV_B": f"LV{kb+1}",
                "r_Brain_OOF": float(stats.pearsonr(ta, tb)[0]),
                "r_Pheno_OOF": float(stats.pearsonr(sa, sb)[0]),
                "r_Brain_WithinDx": float(stats.pearsonr(ta_dm, tb_dm)[0]),
                "cos_X_comm": float(ua @ ub),
                "abs_cos_X_comm": abs(float(ua @ ub)),
                "cos_Y_comm": float(va @ vb),
                "abs_cos_Y_comm": abs(float(va @ vb)),
            })
    df_p1 = pd.DataFrame(agree_rows)
    df_p1.to_csv(os.path.join(OUT_DIR, "v2_diag1_agreement_matrices.csv"), index=False)

    print("\n  [Focal 4x4: 3Block_Eq Tier LV1/2 vs Raw LV1/2 — r_Brain_OOF | r_WithinDx | |cos_X|]", flush=True)
    focal4 = [("3Block_Eq", "Tier_Eq", 0), ("3Block_Eq", "Tier_Eq", 1), ("3Block_Eq", "Raw_Z", 0), ("3Block_Eq", "Raw_Z", 1)]
    for ia in focal4:
        line_r, line_w, line_cx = [], [], []
        for ib in focal4:
            ta, tb = models[(ia[0], ia[1])]["lx_oof"][:, ia[2]], models[(ib[0], ib[1])]["lx_oof"][:, ib[2]]
            tad, tbd = ta.copy(), tb.copy()
            tad[m_ad] -= tad[m_ad].mean(); tad[m_bd] -= tad[m_bd].mean()
            tbd[m_ad] -= tbd[m_ad].mean(); tbd[m_bd] -= tbd[m_bd].mean()
            cx = abs(float(models[(ia[0], ia[1])]["U_comm"][:, ia[2]] @ models[(ib[0], ib[1])]["U_comm"][:, ib[2]]))
            line_r.append(f"{stats.pearsonr(ta, tb)[0]:+.3f}")
            line_w.append(f"{stats.pearsonr(tad, tbd)[0]:+.3f}")
            line_cx.append(f"{cx:.3f}")
        print(f"    {ia[1]:7s} LV{ia[2]+1}: OOF=[{' '.join(line_r)}]  WD=[{' '.join(line_w)}]  |cosX|=[{' '.join(line_cx)}]", flush=True)

    # Save reference directions for Priorities 4-7
    ref_diag_m = models[("3Block_Eq", "Tier_Eq")]
    ref_symp_m = models[("3Block_Eq", "Raw_Z")]
    ref_diag_u = ref_diag_m["U_comm"][:, 0]
    ref_diag_v = ref_diag_m["V_comm"][:, 0]
    ref_diag_t = ref_diag_m["lx_oof"][:, 0]
    ref_symp_u = ref_symp_m["U_comm"][:, 1]
    ref_symp_v = ref_symp_m["V_comm"][:, 1]
    ref_symp_t = ref_symp_m["lx_oof"][:, 1]

    # =========================================================================
    # PRIORITY 2: Rank-2 Subspace Principal Angles & Bootstrap/Fold Stability
    # =========================================================================
    print("\n=== [Priority 2] Rank-2 Subspace Agreement, Bootstrap & Fold Stability ===", flush=True)
    p2_rows = []
    # 2A: Between-scaling pairs (15 pairs)
    for i in range(len(spec_grid)):
        for j in range(i + 1, len(spec_grid)):
            xa, ya = spec_grid[i]
            xb, yb = spec_grid[j]
            ma, mb = models[(xa, ya)], models[(xb, yb)]
            UXa = ma["wx_f"][:, None] * ma["U_full"][:, :2]
            UXb = mb["wx_f"][:, None] * mb["U_full"][:, :2]
            VYa = ma["wy_f"][:, None] * ma["V_full"][:, :2]
            VYb = mb["wy_f"][:, None] * mb["V_full"][:, :2]
            Ta = ma["lx_oof"][:, :2] - ma["lx_oof"][:, :2].mean(0, keepdims=True)
            Tb = mb["lx_oof"][:, :2] - mb["lx_oof"][:, :2].mean(0, keepdims=True)
            _, _, t1x, t2x, sx = subspace_metrics(UXa, UXb)
            _, _, t1y, t2y, sy = subspace_metrics(VYa, VYb)
            _, _, t1t, t2t, st = subspace_metrics(Ta, Tb)
            p2_rows.append({
                "Section": "2A_BetweenSpec", "Model_A": f"{xa}x{ya}", "Model_B": f"{xb}x{yb}",
                "Sim_X": sx, "theta1_X_deg": t1x, "theta2_X_deg": t2x,
                "Sim_Y": sy, "theta1_Y_deg": t1y, "theta2_Y_deg": t2y,
                "Sim_OOF_T": st, "theta1_T_deg": t1t, "theta2_T_deg": t2t,
            })
            if (xa, ya) == ("3Block_Eq", "Tier_Eq") and (xb, yb) == ("3Block_Eq", "Raw_Z"):
                print(f"  [2A Tier_Eq vs Raw_Z (3Block)]: Sim_X={sx:.3f} (θ={t1x:.1f}°/{t2x:.1f}°) | Sim_Y={sy:.3f} (θ={t1y:.1f}°/{t2y:.1f}°) | Sim_T={st:.3f} (θ={t1t:.1f}°/{t2t:.1f}°)", flush=True)

    # 2B: Stratified Bootstrap (B=1,000) & 2C: CV 200-fold stability
    for xm, ym in spec_grid:
        mm = models[(xm, ym)]
        ba = bootstrap_rank2_audit(mm["Xfull_b"], mm["Yfull_b"], mm["U_full"], mm["V_full"], mm["sf"], g59, n_boot=N_BOOT, n_null=500, seed=SEED)
        # 2C: Fold-wise stability vs full-sample
        fx_sim, fy_sim, c1x, c2x, c1y, c2y = [], [], [], [], [], []
        for si in range(TOTAL_FOLDS):
            Uf_s, Vf_s = mm["U_folds"][si, :, :2], mm["V_folds"][si, :, :2]
            fx_sim.append(subspace_metrics(Uf_s, mm["U_full"][:, :2])[4])
            fy_sim.append(subspace_metrics(Vf_s, mm["V_full"][:, :2])[4])
            c1x.append(abs(float(Uf_s[:, 0] @ mm["U_full"][:, 0])))
            c2x.append(abs(float(Uf_s[:, 1] @ mm["U_full"][:, 1])))
            c1y.append(abs(float(Vf_s[:, 0] @ mm["V_full"][:, 0])))
            c2y.append(abs(float(Vf_s[:, 1] @ mm["V_full"][:, 1])))
        row = {
            "Section": "2B_2C_Stability", "Model_A": f"{xm}x{ym}", "Model_B": "Full_vs_Boot/Fold",
            **ba,
            "fold_Sim_X_mean": float(np.mean(fx_sim)), "fold_Sim_Y_mean": float(np.mean(fy_sim)),
            "fold_cos_LV1_X": float(np.mean(c1x)), "fold_cos_LV2_X": float(np.mean(c2x)),
            "fold_cos_LV1_Y": float(np.mean(c1y)), "fold_cos_LV2_Y": float(np.mean(c2y)),
        }
        p2_rows.append(row)
        print(f"  [2B {xm:9s}x{ym:7s}] s1/s2={ba['s1_s2']:.2f} swap1/2={ba['swap_LV1_pct']:.1f}%/{ba['swap_LV2_pct']:.1f}% | boot SimX={ba['Sim_X_mean']:.3f} (null={ba['Sim_X_null_mean']:.3f}) SimY={ba['Sim_Y_mean']:.3f} (null={ba['Sim_Y_null_mean']:.3f}) | cosLV1/2_X={ba['boot_cos_LV1_X']:.2f}/{ba['boot_cos_LV2_X']:.2f} | foldSimX={row['fold_Sim_X_mean']:.3f}", flush=True)

    pd.DataFrame(p2_rows).to_csv(os.path.join(OUT_DIR, "v2_diag2_rank2_subspace.csv"), index=False)

    # =========================================================================
    # PRIORITY 3: Rank-1 vs Rank-2 Incremental OOS Generalization + Deflation
    # =========================================================================
    print("\n=== [Priority 3] Rank-1 vs Rank-2 Incremental Covariance & In-Fold Deflation ===", flush=True)
    p3_rows = []
    for xm, ym in spec_grid:
        mm = models[(xm, ym)]
        l1, l2 = mm["lvs"][0], mm["lvs"][1]
        d_r1 = eval_deflated_lv1_cv(cache_base, Y15, xm, ym, P_idx_unres, deflate_mode="rank1")
        d_dg = eval_deflated_lv1_cv(cache_base, Y15, xm, ym, P_idx_unres, deflate_mode="diag_only")
        row = {
            "Model": f"{xm}x{ym}",
            "LV1_CV_r": l1["CV_r"], "LV1_p_cv": l1["p_cv"],
            "LV2_CV_r": l2["CV_r"], "LV2_p_cv": l2["p_cv"],
            "Cov1_te": l1["Cov_te"], "p_cov1_te": l1["p_cov_te"],
            "dCov2_te": l2["Cov_te"], "p_dcov2_te": l2["p_cov_te"],
            "Cov2_sum_te": mm["obs_fold_cov2_sum"], "p_cov2_sum": mm["p_cov2_sum"],
            "F1_te": mm["obs_fold_F1"], "F2_te": mm["obs_fold_F2"], "dF2_te": mm["obs_fold_dF2"],
            "Defl_Rank1_CV_r": d_r1["CV_r_deflated"], "Defl_Rank1_p_cv": d_r1["p_cv_deflated"], "Defl_Rank1_OOF_r": d_r1["r_OOF_deflated"],
            "Defl_Diag_CV_r": d_dg["CV_r_deflated"], "Defl_Diag_p_cv": d_dg["p_cv_deflated"], "Defl_Diag_OOF_r": d_dg["r_OOF_deflated"],
        }
        p3_rows.append(row)
        print(f"  [{xm:9s}x{ym:7s}] Cov1={l1['Cov_te']:.3e}(p={l1['p_cov_te']:.4f}) dCov2={l2['Cov_te']:.3e}(p={l2['p_cov_te']:.4f}) Cov2sum={mm['obs_fold_cov2_sum']:.3e}(p={mm['p_cov2_sum']:.4f}) | DeflR1={d_r1['CV_r_deflated']:+.3f}(p={d_r1['p_cv_deflated']:.4f}) DeflDiag={d_dg['CV_r_deflated']:+.3f}(p={d_dg['p_cv_deflated']:.4f})", flush=True)
    pd.DataFrame(p3_rows).to_csv(os.path.join(OUT_DIR, "v2_diag3_rank1_vs_rank2.csv"), index=False)

    # =========================================================================
    # PRIORITY 4: 4-Step Diagnosis Removal Decomposition (A -> B -> C -> D)
    # =========================================================================
    print("\n=== [Priority 4] Stepwise Diagnosis Removal Decomposition (X = 3Block_Eq) ===", flush=True)
    dx_steps = [
        ("A1_Unified_RawZ_172x15",   cache_base,  X_full_base, Y15, ycov,    "Raw_Z",     P_idx_unres, "No",  "Incl", "No"),
        ("A2_Unified_TierEq_172x15", cache_base,  X_full_base, Y15, ycov,    "Tier_Eq",   P_idx_unres, "No",  "Incl", "No"),
        ("B_SympOnly_RawZ_172x14",   cache_base,  X_full_base, Y14, ycov,    "Raw_Z",     P_idx_unres, "No",  "Excl", "No"),
        ("C_SympWD_Y_RawZ_172x14",   cache_base,  X_full_base, Y14, ycov_wd, "Raw_Z",     P_idx_wd,    "No",  "Excl", "Yes"),
        ("C_alt_SympWD_X_RawZ",      cache_dxX,   X_full_dxX,  Y14, ycov,    "Raw_Z",     P_idx_wd,    "Yes", "Excl", "No"),
        ("D_FullWD_XY_RawZ_172x14",  cache_dxX,   X_full_dxX,  Y14, ycov_wd, "Raw_Z",     P_idx_wd,    "Yes", "Excl", "Yes"),
        ("B2_SympOnly_2Tier_172x14", cache_base,  X_full_base, Y14, ycov,    "2Tier_Sym", P_idx_unres, "No",  "Excl", "No"),
        ("C2_SympWD_Y_2Tier_172x14", cache_base,  X_full_base, Y14, ycov_wd, "2Tier_Sym", P_idx_wd,    "No",  "Excl", "Yes"),
        ("D2_FullWD_XY_2Tier_172x14",cache_dxX,   X_full_dxX,  Y14, ycov_wd, "2Tier_Sym", P_idx_wd,    "Yes", "Excl", "Yes"),
    ]
    p4_rows = []
    for name, cc, Xfd, Yd, ycd, ym_s, Pi, rx, dy, ry in dx_steps:
        res = eval_plsc_cv(cc, Xfd, Yd, ycd, g59, ["CT", "SA", "FC"], "3Block_Eq", ym_s, n_lv_eval=3, P_idx=Pi)
        ba = bootstrap_rank2_audit(res["Xfull_b"], res["Yfull_b"], res["U_full"], res["V_full"], res["sf"], g59, n_boot=N_BOOT, n_null=300, seed=SEED)
        for k, lr in enumerate(res["lvs"]):
            uk = res["U_comm"][:, k]
            tk = res["lx_oof"][:, k]
            vk14 = res["V_comm"][1:, k] if res["V_comm"].shape[0] == 15 else res["V_comm"][:, k]
            r_ref_d = abs(float(stats.pearsonr(tk, ref_diag_t)[0]))
            r_ref_s = abs(float(stats.pearsonr(tk, ref_symp_t)[0]))
            cx_d = abs(float(uk @ ref_diag_u))
            cx_s = abs(float(uk @ ref_symp_u))
            cy_s = abs(float(unit_vec(vk14) @ unit_vec(ref_symp_v[1:])))
            p4_rows.append({
                "Condition": name, "Resid_X": rx, "Diag_in_Y": dy, "Resid_Y": ry, "Y_Scale": ym_s,
                **lr,
                "s1_s2": ba["s1_s2"], "swap_LV1_pct": ba["swap_LV1_pct"], "swap_LV2_pct": ba["swap_LV2_pct"],
                "boot_Sim_X": ba["Sim_X_mean"], "boot_Sim_Y": ba["Sim_Y_mean"],
                "r_abs_RefDiag_OOF": r_ref_d, "r_abs_RefSymp_OOF": r_ref_s,
                "abs_cosX_RefDiag": cx_d, "abs_cosX_RefSymp": cx_s, "abs_cosY14_RefSymp": cy_s,
            })
        best_s = max(res["lvs"], key=lambda d: abs(float(stats.pearsonr(res["lx_oof"][:, int(d["LV"][2:]) - 1], ref_symp_t)[0])))
        bi = int(best_s["LV"][2:]) - 1
        print(f"  [{name:25s}] LV1={res['lvs'][0]['CV_r']:+.3f}(p={res['lvs'][0]['p_cv']:.4f}) LV2={res['lvs'][1]['CV_r']:+.3f}(p={res['lvs'][1]['p_cv']:.4f}) | s1/s2={ba['s1_s2']:.2f} swap1/2={ba['swap_LV1_pct']:.0f}/{ba['swap_LV2_pct']:.0f}% | bestSym={best_s['LV']}(rOOF={stats.pearsonr(res['lx_oof'][:,bi], ref_symp_t)[0]:+.2f}, cosX={abs(float(res['U_comm'][:,bi]@ref_symp_u)):.2f})", flush=True)
    pd.DataFrame(p4_rows).to_csv(os.path.join(OUT_DIR, "v2_diag4_dx_removal_steps.csv"), index=False)

    # =========================================================================
    # PRIORITY 5: Continuous Diagnosis Weighting Alpha Sweep
    # =========================================================================
    print("\n=== [Priority 5] Continuous Diagnosis Weight Sweep (alpha: 0 -> 1, X=3Block_Eq) ===", flush=True)
    alphas = [0.0, 0.03, 1.0/15.0, 0.10, 0.15, 0.20, 0.25, 1.0/3.0, 0.40, 0.50, 0.65, 0.80, 1.0]
    key_alphas = {0.0, 1.0/15.0, 0.15, 0.25, 1.0/3.0, 0.50, 1.0}
    alpha_models = {}
    for a in alphas:
        n_p = N_PERM if a in key_alphas else 1000
        Pi = P_idx_unres[:n_p]
        if a == 0.0:
            Ym, w_y, n_lv_a = Y14, np.full(14, 1.0 / np.sqrt(14.0)), 3
        elif a == 1.0:
            Ym, w_y, n_lv_a = Y15[:, :1], np.array([1.0]), 1
        else:
            Ym = Y15
            w_y = np.concatenate([[np.sqrt(a)], np.full(14, np.sqrt((1.0 - a) / 14.0))])
            n_lv_a = 3
        res_a = eval_plsc_cv(
            cache_base, X_full_base, Ym, ycov, g59,
            ["CT", "SA", "FC"], "3Block_Eq", "Raw_Z",
            n_lv_eval=n_lv_a, P_idx=Pi, y_col_mult=w_y, compute_cov_perm=(n_lv_a >= 2),
        )
        alpha_models[a] = res_a

    # References inside alpha sweep: alpha=1 (Diag), alpha=1/15 LV2 (Symp), alpha=1/3 Rank-2
    u_a1 = alpha_models[1.0]["U_comm"][:, 0]
    u_a15_2 = alpha_models[1.0/15.0]["U_comm"][:, 1]
    UX_a13 = alpha_models[1.0/3.0]["wx_f"][:, None] * alpha_models[1.0/3.0]["U_full"][:, :2]
    UX_a15 = alpha_models[1.0/15.0]["wx_f"][:, None] * alpha_models[1.0/15.0]["U_full"][:, :2]

    p5_rows = []
    for a in alphas:
        ma = alpha_models[a]
        if len(ma["lvs"]) >= 2:
            ba = bootstrap_rank2_audit(ma["Xfull_b"], ma["Yfull_b"], ma["U_full"], ma["V_full"], ma["sf"], g59, n_boot=N_BOOT, n_null=200, seed=SEED)
            UX_cur = ma["wx_f"][:, None] * ma["U_full"][:, :2]
            sim_a13 = subspace_metrics(UX_cur, UX_a13)[4]
            sim_a15 = subspace_metrics(UX_cur, UX_a15)[4]
        else:
            ba = {"s1_s2": np.nan, "swap_LV1_pct": 0.0, "swap_LV2_pct": np.nan, "Sim_X_mean": np.nan, "Sim_Y_mean": np.nan}
            sim_a13 = sim_a15 = np.nan
        for k, lr in enumerate(ma["lvs"]):
            uk = ma["U_comm"][:, k]
            p5_rows.append({
                "alpha": a, "n_perm": N_PERM if a in key_alphas else 1000,
                **lr,
                "s1_s2": ba["s1_s2"], "swap_LV1_pct": ba["swap_LV1_pct"], "swap_LV2_pct": ba["swap_LV2_pct"],
                "boot_Sim_X": ba["Sim_X_mean"], "boot_Sim_Y": ba["Sim_Y_mean"],
                "abs_cosX_Diag_a1": abs(float(uk @ u_a1)),
                "abs_cosX_Symp_a15_LV2": abs(float(uk @ u_a15_2)),
                "Rank2_SimX_vs_a13": sim_a13, "Rank2_SimX_vs_a15": sim_a15,
                "Cov2_sum_te": ma["obs_fold_cov2_sum"] if len(ma["lvs"]) >= 2 else np.nan,
                "p_cov2_sum": ma["p_cov2_sum"],
            })
        lv1, lv2 = ma["lvs"][0], (ma["lvs"][1] if len(ma["lvs"]) >= 2 else None)
        s_lv2 = f"LV2={lv2['CV_r']:+.3f}(p={lv2['p_cv']:.4f},cS={abs(float(ma['U_comm'][:,1]@u_a15_2)):.2f})" if lv2 else "LV2=—"
        print(f"  α={a:5.3f}: LV1={lv1['CV_r']:+.3f}(p={lv1['p_cv']:.4f},cD={abs(float(ma['U_comm'][:,0]@u_a1)):.2f}) | {s_lv2} | SimX(1/3)={sim_a13:.3f} SimX(1/15)={sim_a15:.3f} swap1/2={ba['swap_LV1_pct']:.0f}/{ba['swap_LV2_pct'] if not np.isnan(ba['swap_LV2_pct']) else -1:.0f}%", flush=True)
    pd.DataFrame(p5_rows).to_csv(os.path.join(OUT_DIR, "v2_diag5_alpha_sweep.csv"), index=False)

    # =========================================================================
    # PRIORITY 6: Modality Ablation (do NOT lock LV index!)
    # =========================================================================
    print("\n=== [Priority 6] Modality Ablation (Raw_Z & Tier_Eq, best-matching LV) ===", flush=True)
    abl_specs = [
        ("CT_only",         ["CT"],             "Raw_Z"),
        ("SA_only",         ["SA"],             "Raw_Z"),
        ("rsFC_only",       ["FC"],             "Raw_Z"),
        ("CT+SA_2Blk",      ["CT", "SA"],       "3Block_Eq"),
        ("CT+SA_RawZ",      ["CT", "SA"],       "Raw_Z"),
        ("CT+rsFC_2Blk",    ["CT", "FC"],       "3Block_Eq"),
        ("SA+rsFC_2Blk",    ["SA", "FC"],       "3Block_Eq"),
        ("Full_CT+SA+rsFC", ["CT", "SA", "FC"], "3Block_Eq"),
    ]
    p6_rows = []
    best_symp_rep_r = {}
    for ym_s in ["Raw_Z", "Tier_Eq"]:
        for nm, xks, xm_s in abl_specs:
            res = eval_plsc_cv(cache_base, X_full_base, Y15, ycov, g59, xks, xm_s, ym_s, n_lv_eval=3, P_idx=P_idx_unres)
            # Match by |cos_Y_comm| against Ref_Symp and Ref_Diag (no LV lock!)
            cys = [abs(float(res["V_comm"][:, k] @ ref_symp_v)) for k in range(3)]
            cyd = [abs(float(res["V_comm"][:, k] @ ref_diag_v)) for k in range(3)]
            rts = [abs(float(stats.pearsonr(res["lx_oof"][:, k], ref_symp_t)[0])) for k in range(3)]
            rtd = [abs(float(stats.pearsonr(res["lx_oof"][:, k], ref_diag_t)[0])) for k in range(3)]
            bi_s, bi_d = int(np.argmax(cys)), int(np.argmax(cyd))
            if ym_s == "Raw_Z" and nm in ("CT+SA_2Blk", "Full_CT+SA+rsFC"):
                best_symp_rep_r[nm] = (res["obs_rep_r"][:, bi_s], res["lx_oof"][:, bi_s], res["ly_oof"][:, bi_s], res["lvs"][bi_s]["r_OOF"])
            for k, lr in enumerate(res["lvs"]):
                p6_rows.append({
                    "Y_Scale": ym_s, "Subset": nm, "X_Mode": xm_s,
                    **lr,
                    "abs_cosY_RefSymp": cys[k], "r_abs_RefSymp_OOF": rts[k], "Best_Symp_Match": int(k == bi_s),
                    "abs_cosY_RefDiag": cyd[k], "r_abs_RefDiag_OOF": rtd[k], "Best_Diag_Match": int(k == bi_d),
                })
            ls, ld = res["lvs"][bi_s], res["lvs"][bi_d]
            print(f"  [{ym_s:7s} | {nm:15s}] BestSym={ls['LV']}: r={ls['CV_r']:+.3f}(p={ls['p_cv']:.4f},cY={cys[bi_s]:.2f},wd={ls['r_Within_Demeaned']:+.2f}) | BestDiag={ld['LV']}: r={ld['CV_r']:+.3f}(p={ld['p_cv']:.4f},cY={cyd[bi_d]:.2f})", flush=True)

    # Compare Full vs CT+SA on best-matching Raw_Z symptom LV (paired 40 repeats + Williams test)
    rep_full, tx_full, ty_full, r_full_oof = best_symp_rep_r["Full_CT+SA+rsFC"]
    rep_ctsa, tx_ctsa, ty_ctsa, r_ctsa_oof = best_symp_rep_r["CT+SA_2Blk"]
    t_rep, p_rep = stats.ttest_rel(rep_full, rep_ctsa)
    # Williams test comparing r(tx_full, ty_full) vs r(tx_ctsa, ty_full) — common Y target ty_full!
    r12 = float(stats.pearsonr(tx_full, ty_full)[0])
    r13 = float(stats.pearsonr(tx_ctsa, ty_full)[0])
    r23 = float(stats.pearsonr(tx_full, tx_ctsa)[0])
    tw, pw = williams_test(r12, r13, r23, len(Y15))
    print(f"  [Full vs CT+SA on Raw_Z Symp] ΔCV_r(40rep)={rep_full.mean()-rep_ctsa.mean():+.4f} (t={t_rep:+.2f}, p={p_rep:.4f}) | Williams r_Full={r12:+.3f} vs r_CTSA={r13:+.3f} (r_x12={r23:.3f}, t={tw:+.2f}, p={pw:.4f})", flush=True)
    p6_rows.append({
        "Y_Scale": "Test_Full_vs_CTSA", "Subset": "Full_minus_CTSA_Symp", "X_Mode": "Paired",
        "LV": "BestSym", "CV_r": float(rep_full.mean() - rep_ctsa.mean()), "p_cv": float(p_rep),
        "r_OOF": float(r12 - r13), "p_OOF": float(pw), "r_Within_Demeaned": r23,
    })
    pd.DataFrame(p6_rows).to_csv(os.path.join(OUT_DIR, "v2_diag6_modality_ablation.csv"), index=False)

    # =========================================================================
    # PRIORITY 7: Global CT+SA Only vs Global-Residualized Regional
    # =========================================================================
    print("\n=== [Priority 7] Global CT+SA Only vs Global-Residualized Regional ===", flush=True)
    glob_specs = [
        ("Global_CT_SA_Only_2",       cache_base,   X_full_base, ["G"],                 "Raw_Z"),
        ("Global_2_plus_rsFC_3Blk",   cache_base,   X_full_base, ["G_CT", "G_SA", "FC"],"3Block_Eq"),
        ("Global_2_plus_rsFC_2Mod",   cache_base,   X_full_base, ["G", "FC"],           "2Mod_Eq"),
        ("Regional_CT_SA_NoGlob_136", cache_noglob, X_full_ng,   ["CT", "SA"],          "3Block_Eq"),
        ("Full_172_NoGlob_3Blk",      cache_noglob, X_full_ng,   ["CT", "SA", "FC"],    "3Block_Eq"),
    ]
    p7_rows = []
    for ym_s in ["Tier_Eq", "Raw_Z"]:
        for nm, cc, Xfd, xks, xm_s in glob_specs:
            n_lv_g = 2 if xks == ["G"] else 3
            res = eval_plsc_cv(cc, Xfd, Y15, ycov, g59, xks, xm_s, ym_s, n_lv_eval=n_lv_g, P_idx=P_idx_unres)
            for k, lr in enumerate(res["lvs"]):
                tk = res["lx_oof"][:, k]
                p7_rows.append({
                    "Y_Scale": ym_s, "Model": nm, "X_Mode": xm_s, **lr,
                    "r_abs_RefDiag_OOF": abs(float(stats.pearsonr(tk, ref_diag_t)[0])),
                    "r_abs_RefSymp_OOF": abs(float(stats.pearsonr(tk, ref_symp_t)[0])),
                    "abs_cosY_RefDiag": abs(float(res["V_comm"][:, k] @ ref_diag_v)),
                    "abs_cosY_RefSymp": abs(float(res["V_comm"][:, k] @ ref_symp_v)),
                })
            lv_str = " | ".join([f"{l['LV']}:r={l['CV_r']:+.3f}(p={l['p_cv']:.4f},wd={l['r_Within_Demeaned']:+.2f})" for l in res["lvs"]])
            print(f"  [{ym_s:7s} | {nm:25s}] {lv_str}", flush=True)
    pd.DataFrame(p7_rows).to_csv(os.path.join(OUT_DIR, "v2_diag7_global_vs_regional.csv"), index=False)

    # =========================================================================
    # PRIORITY 8: Synchronized Multiple-Testing Correction (6 x 5 = 30 grid)
    # =========================================================================
    print("\n=== [Priority 8] Synchronized Multiple Testing (6x5=30 & 6x3=18) ===", flush=True)
    null_mat_30 = np.column_stack(null_cols)  # (5000, 30)
    obs_T_30 = np.array([m["CV_r"] for m in null_meta], dtype=float)
    p_cv_30 = np.array([m["p_cv"] for m in null_meta], dtype=float)
    q_BH30 = bh_fdr(p_cv_30)
    p_maxT_30, p_minP_30 = westfall_young_fwer(obs_T_30, null_mat_30)

    idx_18 = [i for i, m in enumerate(null_meta) if m["LV"] in ("LV1", "LV2", "LV3")]
    q_BH18_sub = bh_fdr(p_cv_30[idx_18])
    p_maxT_18_sub, p_minP_18_sub = westfall_young_fwer(obs_T_30[idx_18], null_mat_30[:, idx_18])
    map_18 = {idx_18[pos]: pos for pos in range(len(idx_18))}

    p8_rows = []
    for i, m in enumerate(null_meta):
        pos18 = map_18.get(i, None)
        row = {
            **m,
            "q_BH30": float(q_BH30[i]),
            "p_WY_maxT_30": float(p_maxT_30[i]),
            "p_WY_minP_30": float(p_minP_30[i]),
            "q_BH18": float(q_BH18_sub[pos18]) if pos18 is not None else np.nan,
            "p_WY_maxT_18": float(p_maxT_18_sub[pos18]) if pos18 is not None else np.nan,
            "p_WY_minP_18": float(p_minP_18_sub[pos18]) if pos18 is not None else np.nan,
        }
        p8_rows.append(row)
        if m["p_cv"] < 0.05:
            print(f"  {m['X_Scale']:9s} x {m['Y_Scale']:7s} {m['LV']}: CV_r={m['CV_r']:+.3f} p={m['p_cv']:.4f} | q_BH30={row['q_BH30']:.4f} maxT30={row['p_WY_maxT_30']:.4f} minP30={row['p_WY_minP_30']:.4f} | q_BH18={row['q_BH18']:.4f}", flush=True)
    pd.DataFrame(p8_rows).to_csv(os.path.join(OUT_DIR, "v2_diag8_multiple_testing.csv"), index=False)

    # Save compact OOF cache for plotting
    np.savez(
        os.path.join(OUT_DIR, "v2_diag_oof_cache.npz"),
        g59=g59,
        tier_lx=models[("3Block_Eq", "Tier_Eq")]["lx_oof"][:, :3],
        tier_ly=models[("3Block_Eq", "Tier_Eq")]["ly_oof"][:, :3],
        raw_lx=models[("3Block_Eq", "Raw_Z")]["lx_oof"][:, :3],
        raw_ly=models[("3Block_Eq", "Raw_Z")]["ly_oof"][:, :3],
        max_parity_diff=max_parity_diff,
    )
    print(f"\n=== ALL 8 DIAGNOSTICS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
