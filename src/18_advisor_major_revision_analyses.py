"""Step 6: Advisor Major Revision Analyses (BP:CNNI).

Implements all advisor-requested quantitative checks:
  1. Global vs. Regional Cortical Morphology (M0 Global CT+SA, M1 Full Vertex CT+SA,
     M2 Global-Adjusted Vertex CT+SA) on Diag_AB_N90 & LCGO_AB_N72 (40x5 CV, B=5,000).
     Plus LV1-LV2 singular value separation & bootstrap order-swap frequency (B=1,000).
  2. Same-Resolution Log-Volume Cancellation Proof:
     - DK-68 cortical-only (no subcortical): S=log(CT)+log(SA), D=log(CT)-log(SA),
       [S,D], [log(CT),log(SA)], [CT,SA] on identical 40x5 splits (B=5,000).
     - Exact regional regression beta_logV = beta_logCT + beta_logSA across 68 regions.
     - fsaverage5 vertex-scale confirmation (S_v vs D_v) & opposite-sign vertex %.
  3. Leave-One-Diagnosis-Out (LODO) Functional Connectivity Transfer (rsFC_Net36):
     Primary excluding BD+ADHD (n=12); secondary including BD+ADHD; B=5,000 full-refit
     within-diagnosis permutations + SCHZ bootstrap weight stability (B=1,000).
  4. Expanded Discovery Catalog BH-FDR (125 parcel/network + 11 vertex = 136 LVs)
     & Freedman-Lane covariate-residual permutation exchangeability check (B=5,000).
  5. Comorbid Relative Position 3-step decomposition, fixed-score (B=2,000) &
     full-refit (B=200) bootstrap 95% CIs, and direct post hoc contrast
     C = mu(BD+ADHD) - 0.5*(mu(ADHD) + mu(BD)) on rsFC & Vertex Morphology.

Saves under <DS000030_BASE_DIR>/analysis/vertex_sbm/:
  - advisor_major_revision_results.csv
  - advisor_dk68_cancellation.csv
  - advisor_lodo_transfer.csv
"""
from __future__ import annotations

import os
import sys
import time
import warnings

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BASE_DIR, DATA_DIR, REV_DIR, SUB_DIR, load_src_module

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold
from statsmodels.stats.multitest import multipletests

scid_mod = load_src_module("scid_mod", "04_scid_coding.py")
m13 = load_src_module("m13", "13_matched_cv_permutations.py")
v17 = load_src_module("v17", "17_vertex_sbm_pipeline.py")
u10 = load_src_module("u10", "07_discovery_3tier_plsc.py")


class _CompatV3:
    scid_mod = scid_mod
    m18 = m13
    AB2 = ["SCID_ADHD", "SCID_Bipolar_I"]
    CLIN8 = u10.CLIN8_COLS
    fast_fit_deconfound_zscore = staticmethod(v17.fit_deconfound_zscore)

    @staticmethod
    def fast_combat_fit_apply(Xtr, btr, biotr, Xte=None, bte=None, biote=None):
        cb = u10.fit_combat(Xtr, btr, biotr)
        out = [u10.apply_combat(Xtr, btr, biotr, cb)]
        if Xte is not None:
            out.append(u10.apply_combat(Xte, bte, biote, cb))
        return tuple(out) if len(out) > 1 else out[0]


v3 = _CompatV3()

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(BASE_DIR, "analysis", "vertex_sbm")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
N_PERM = 5000
CHUNK = 500


def run_plsc_cv_custom(
    X_raw: np.ndarray,
    Y_raw: np.ndarray,
    batch: np.ndarray,
    X_bio_cov: np.ndarray,
    X_deconf_cov: np.ndarray,
    Y_deconf_cov: np.ndarray,
    strat_labels: np.ndarray,
    use_combat: bool = True,
    ct_split_idx: int | None = None,
    global_ct: np.ndarray | None = None,
    global_sa: np.ndarray | None = None,
    global_mode: str = "none",  # "none", "per_metric", "both"
    orient_col: int | None = 0,
    orient_pos: bool = True,
    n_perm_cv: int = N_PERM,
    perm_mode: str = "raw",  # "raw" or "fl_resid"
    perm_within_groups: np.ndarray | None = None,
    seed: int = SEED,
) -> dict:
    """Matched 200-split (40x5) CV PLSC returning fold-level & repeat-level r."""
    n = len(Y_raw)
    total_folds = N_SPLITS * N_REPEATS
    rng = np.random.default_rng(seed)
    P_idx = np.empty((n_perm_cv, n), dtype=np.int32)
    if perm_within_groups is None:
        for b in range(n_perm_cv):
            P_idx[b] = rng.permutation(n)
    else:
        g_idxs = [np.flatnonzero(perm_within_groups == g) for g in np.unique(perm_within_groups)]
        base = np.arange(n, dtype=np.int32)
        for b in range(n_perm_cv):
            pidx = base.copy()
            for gi in g_idxs:
                pidx[gi] = rng.permutation(gi)
            P_idx[b] = pidx

    # Precompute full-sample residualized Y for Freedman-Lane residual-permutation sensitivity
    if perm_mode == "fl_resid":
        M_full = np.column_stack([np.ones(n), Y_deconf_cov])
        beta_full = np.linalg.pinv(M_full) @ Y_raw
        Y_yhat_full = M_full @ beta_full
        Y_res_full = Y_raw - Y_yhat_full

    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    obs_fold_r = np.empty((N_REPEATS, N_SPLITS), dtype=np.float64)
    null_sum = np.zeros(n_perm_cv, dtype=np.float64)
    lx_oof = np.zeros(n, dtype=np.float64)
    ly_oof = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    v_anchor = None

    for si, (tr, te) in enumerate(rskf.split(np.zeros((n, 1)), strat_labels)):
        ri, fi = divmod(si, N_SPLITS)
        if use_combat:
            Xtr_c, Xte_c = v3.fast_combat_fit_apply(
                X_raw[tr], batch[tr], X_bio_cov[tr], X_raw[te], batch[te], X_bio_cov[te]
            )
        else:
            Xtr_c, Xte_c = X_raw[tr], X_raw[te]

        if global_mode == "none":
            Xtr, Xte = v3.fast_fit_deconfound_zscore(Xtr_c, X_deconf_cov[tr], Xte_c, X_deconf_cov[te])
        elif global_mode == "per_metric":
            assert ct_split_idx is not None and global_ct is not None and global_sa is not None
            C_ct_tr = np.column_stack([X_deconf_cov[tr], global_ct[tr]])
            C_ct_te = np.column_stack([X_deconf_cov[te], global_ct[te]])
            C_sa_tr = np.column_stack([X_deconf_cov[tr], global_sa[tr]])
            C_sa_te = np.column_stack([X_deconf_cov[te], global_sa[te]])
            Xtr_ct, Xte_ct = v3.fast_fit_deconfound_zscore(Xtr_c[:, :ct_split_idx], C_ct_tr, Xte_c[:, :ct_split_idx], C_ct_te)
            Xtr_sa, Xte_sa = v3.fast_fit_deconfound_zscore(Xtr_c[:, ct_split_idx:], C_sa_tr, Xte_c[:, ct_split_idx:], C_sa_te)
            Xtr = np.concatenate([Xtr_ct, Xtr_sa], axis=1)
            Xte = np.concatenate([Xte_ct, Xte_sa], axis=1)
        elif global_mode == "both":
            assert global_ct is not None and global_sa is not None
            C_tr = np.column_stack([X_deconf_cov[tr], global_ct[tr], global_sa[tr]])
            C_te = np.column_stack([X_deconf_cov[te], global_ct[te], global_sa[te]])
            Xtr, Xte = v3.fast_fit_deconfound_zscore(Xtr_c, C_tr, Xte_c, C_te)
        else:
            raise ValueError(global_mode)

        denom = float(len(tr) - 1)
        K_tr = (Xtr @ Xtr.T) / (denom * denom)
        K_te = (Xte @ Xtr.T) / denom
        n_tr, n_te, q = len(tr), len(te), Y_raw.shape[1]

        M_tr, A_te = v3.m18.build_resid_ops(Y_deconf_cov[tr], Y_deconf_cov[te])
        Ytr_res_o = M_tr @ Y_raw[tr]
        Yte_res_o = Y_raw[te] - A_te @ Y_raw[tr]
        rm_o = Ytr_res_o.mean(axis=0, keepdims=True)
        rs_o = np.where(Ytr_res_o.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_res_o.std(axis=0, ddof=1, keepdims=True))
        Ytr_o = (Ytr_res_o - rm_o) / rs_o
        Yte_o = (Yte_res_o - rm_o) / rs_o

        G_o = Ytr_o.T @ (K_tr @ Ytr_o)
        _, evec_o = np.linalg.eigh(G_o)
        v_o = evec_o[:, -1].copy()
        s_o = float(np.sqrt(max(float(v_o @ (G_o @ v_o)), 1e-15)))
        lxt_o = ((K_te @ Ytr_o) @ v_o) / s_o
        lyt_o = Yte_o @ v_o

        flip = False
        if orient_col is not None:
            flip = (orient_pos and v_o[orient_col] < 0) or (not orient_pos and v_o[orient_col] > 0)
        else:
            if v_anchor is None:
                v_anchor = v_o.copy()
            elif float(np.dot(v_o, v_anchor)) < 0.0:
                flip = True
        if flip:
            lxt_o = -lxt_o
            lyt_o = -lyt_o

        lx_oof[te] += lxt_o
        ly_oof[te] += lyt_o
        cnt[te] += 1.0
        obs_fold_r[ri, fi] = float(v3.m18.batched_pearson_r(lxt_o[None, :, None], lyt_o[None, :, None])[0, 0])

        if n_perm_cv > 0:
            for start in range(0, n_perm_cv, CHUNK):
                end = min(start + CHUNK, n_perm_cv)
                C = end - start
                Pc = P_idx[start:end]
                if perm_mode == "raw":
                    Y_tr_raw_2d = Y_raw[Pc[:, tr]].transpose(1, 0, 2).reshape(n_tr, C * q)
                    Y_te_raw_2d = Y_raw[Pc[:, te]].transpose(1, 0, 2).reshape(n_te, C * q)
                else:
                    # Freedman-Lane: permute residualized Y, add back fitted covariate effect, re-residualize inside fold
                    Y_tr_raw_2d = (Y_yhat_full[tr][:, None, :] + Y_res_full[Pc[:, tr]].transpose(1, 0, 2)).reshape(n_tr, C * q)
                    Y_te_raw_2d = (Y_yhat_full[te][:, None, :] + Y_res_full[Pc[:, te]].transpose(1, 0, 2)).reshape(n_te, C * q)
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
                Vk = evecs[:, :, -1:]
                lxt = np.matmul(Kte_Y.transpose(1, 0, 2), Vk)
                lyt = np.matmul(Y_te.transpose(1, 0, 2), Vk)
                null_sum[start:end] += v3.m18.batched_pearson_r(lxt, lyt)[:, 0]

    lx_oof /= cnt
    ly_oof /= cnt
    rep_r = obs_fold_r.mean(axis=1)
    cv_r = float(obs_fold_r.mean())
    fold_sd = float(obs_fold_r.std(ddof=1))
    rep_sd = float(rep_r.std(ddof=1))
    r_oof, p_oof = stats.pearsonr(lx_oof, ly_oof)
    if n_perm_cv > 0:
        T_null = null_sum / float(total_folds)
        exc = int((T_null >= cv_r).sum())
        p_cv = float((1.0 + exc) / (n_perm_cv + 1.0))
    else:
        exc, p_cv = -1, np.nan
    return {
        "cv_r": cv_r, "fold_sd": fold_sd, "rep_sd": rep_sd, "rep_r": rep_r,
        "exceed": exc, "p_cv": p_cv, "r_oof": float(r_oof), "p_oof": float(p_oof),
        "lx_oof": lx_oof, "ly_oof": ly_oof,
    }


def check_lv_separation_and_swap(X_raw, Y_raw, batch, bio, cov, strat, n_boot=1000, seed=SEED):
    """Kernel-trick stratified bootstrap LV1-LV2 singular value separation & order-swap audit."""
    Xc = v3.fast_combat_fit_apply(X_raw, batch, bio)
    Xz = v3.fast_fit_deconfound_zscore(Xc, bio)
    Yz = v3.fast_fit_deconfound_zscore(Y_raw, cov)
    n = len(Y_raw)
    denom = float(n - 1)
    K = (Xz @ Xz.T) / (denom * denom)
    G0 = Yz.T @ (K @ Yz)
    ev0, evec0 = np.linalg.eigh(G0)
    ev0 = np.maximum(ev0[::-1], 0.0)
    s0 = np.sqrt(ev0)
    v1_0 = evec0[:, -1].copy()
    v2_0 = evec0[:, -2].copy()
    cov1 = 100.0 * ev0[0] / ev0.sum()
    cov2 = 100.0 * ev0[1] / ev0.sum()
    ratio = float(s0[0] / max(s0[1], 1e-12))

    # Stratified bootstrap draws: check how often bootstrap LV1 aligns closer to full-sample LV2 than LV1
    rng = np.random.default_rng(seed)
    g_idxs = [np.flatnonzero(strat == g) for g in np.unique(strat)]
    swaps = 0
    boot_ratios = np.empty(n_boot)
    for b in range(n_boot):
        bi = np.concatenate([rng.choice(gi, len(gi), replace=True) for gi in g_idxs])
        Yb = Yz[bi]
        Yb = Yb - Yb.mean(axis=0, keepdims=True)
        Kb = K[np.ix_(bi, bi)]
        Gb = Yb.T @ (Kb @ Yb)
        evb, evecb = np.linalg.eigh(Gb)
        evb = np.maximum(evb[::-1], 0.0)
        vb1 = evecb[:, -1]
        boot_ratios[b] = np.sqrt(evb[0]) / max(np.sqrt(evb[1]), 1e-12)
        if abs(float(np.dot(vb1, v2_0))) > abs(float(np.dot(vb1, v1_0))):
            swaps += 1
    return {
        "sigma1": float(s0[0]), "sigma2": float(s0[1]), "sigma_ratio": ratio,
        "cov1_pct": float(cov1), "cov2_pct": float(cov2),
        "boot_swap_count": int(swaps), "boot_swap_pct": 100.0 * swaps / n_boot,
        "boot_ratio_med": float(np.median(boot_ratios)),
        "boot_ratio_p05": float(np.percentile(boot_ratios, 5)),
    }


def eval_lodo_transfer(
    name: str,
    X_all: np.ndarray, Y_all: np.ndarray, bat_all: np.ndarray,
    bio_all: np.ndarray, cov_all: np.ndarray, grp_all: np.ndarray,
    tr_idx: np.ndarray, te_idx: np.ndarray,
    orient_col: int = 2,  # BPRS mania index in CLIN8
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> dict:
    """Strict Leave-One-Diagnosis-Out (LODO) functional transfer.
    Fits harmonization, residualization (incl. dx dummies if >=2 tr groups), and PLSC LV1
    strictly on tr_idx; applies fitted parameters to te_idx; evaluates within-test-diagnosis
    demeaned correlation. Permutation null permutes Y within diagnosis in both train & test
    and refits PLSC on train each draw.
    """
    Xtr_r, Ytr_r, btr, biotr, ctr, gtr = X_all[tr_idx], Y_all[tr_idx], bat_all[tr_idx], bio_all[tr_idx], cov_all[tr_idx], grp_all[tr_idx]
    Xte_r, Yte_r, bte, biote, cte, gte = X_all[te_idx], Y_all[te_idx], bat_all[te_idx], bio_all[te_idx], cov_all[te_idx], grp_all[te_idx]

    # Harmonize X strictly on training set (handle single-scanner edge case gracefully)
    if len(np.unique(btr)) > 1:
        Xtr_c, Xte_c = v3.fast_combat_fit_apply(Xtr_r, btr, biotr, Xte_r, bte, biote)
    else:
        Xtr_c, Xte_c = Xtr_r.copy(), Xte_r.copy()

    # Include dx dummies if >=2 training groups (demeaning diagnosis inside training!)
    ug_tr = np.unique(gtr)
    if len(ug_tr) > 1:
        d_tr = np.column_stack([(gtr == g).astype(float) for g in ug_tr[1:]])
        X_dec_tr = np.column_stack([biotr, d_tr])
        Y_dec_tr = np.column_stack([ctr, d_tr])
    else:
        X_dec_tr = biotr
        Y_dec_tr = ctr

    # Residualize & z-score Xtr; apply non-dx covariate betas to Xte and demean within test dx
    Xtr_z = v3.fast_fit_deconfound_zscore(Xtr_c, X_dec_tr)
    M_tr_nc = np.column_stack([np.ones(len(Xtr_c)), biotr])
    beta_x_nc = np.linalg.pinv(M_tr_nc) @ Xtr_c
    res_xte = Xte_c - np.column_stack([np.ones(len(Xte_c)), biote]) @ beta_x_nc
    # Demean residualized Xte within each test diagnosis (removes mean shift cleanly)
    res_xte_dm = res_xte.copy()
    for g in np.unique(gte):
        gm = gte == g
        res_xte_dm[gm] -= res_xte_dm[gm].mean(axis=0, keepdims=True)
    # Scale by training SD
    res_xtr_sd = np.where(
        (Xtr_c - np.column_stack([np.ones(len(Xtr_c)), X_dec_tr]) @ (np.linalg.pinv(np.column_stack([np.ones(len(Xtr_c)), X_dec_tr])) @ Xtr_c)).std(axis=0, ddof=1, keepdims=True) < 1e-8,
        1.0,
        (Xtr_c - np.column_stack([np.ones(len(Xtr_c)), X_dec_tr]) @ (np.linalg.pinv(np.column_stack([np.ones(len(Xtr_c)), X_dec_tr])) @ Xtr_c)).std(axis=0, ddof=1, keepdims=True),
    )
    Xte_z = res_xte_dm / res_xtr_sd

    # Prepare Ytr & Yte symmetrically (test demeaned within each test diagnosis)
    def resid_dm_y(Y_in, cov_in, grp_in, tr_sd=None):
        ug = np.unique(grp_in)
        if len(ug) > 1:
            C_in = np.column_stack([np.ones(len(Y_in)), cov_in, np.column_stack([(grp_in == g).astype(float) for g in ug[1:]])])
        else:
            C_in = np.column_stack([np.ones(len(Y_in)), cov_in])
        r_out = Y_in - C_in @ (np.linalg.pinv(C_in) @ Y_in)
        for g in ug:
            gm = grp_in == g
            r_out[gm] -= r_out[gm].mean(axis=0, keepdims=True)
        if tr_sd is None:
            tr_sd = np.where(r_out.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, r_out.std(axis=0, ddof=1, keepdims=True))
            return r_out / tr_sd, tr_sd
        return r_out / tr_sd

    Ytr_z, y_sd_tr = resid_dm_y(Ytr_r, ctr, gtr)
    Yte_z = resid_dm_y(Yte_r, cte, gte, tr_sd=y_sd_tr)

    Sxy = (Xtr_z.T @ Ytr_z) / float(len(tr_idx) - 1)
    U, s, Vt = np.linalg.svd(Sxy, full_matrices=False)
    u0, v0 = U[:, 0].copy(), Vt[0].copy()
    if v0[orient_col] < 0:
        u0, v0 = -u0, -v0
    lx_te = Xte_z @ u0
    ly_te = Yte_z @ v0
    # Ensure exact within-test-group demeaning of scores
    for g in np.unique(gte):
        gm = gte == g
        lx_te[gm] -= lx_te[gm].mean()
        ly_te[gm] -= ly_te[gm].mean()
    r_obs, p_param = stats.pearsonr(lx_te, ly_te)

    # Subgroup breakdown inside test set
    sub_rs = {}
    for g in np.unique(gte):
        gm = gte == g
        if gm.sum() >= 5:
            rr, pp = stats.pearsonr(lx_te[gm], ly_te[gm])
            sub_rs[str(g)] = (int(gm.sum()), float(rr), float(pp))

    # Full-refit within-diagnosis permutation test (B=5,000)
    rng = np.random.default_rng(seed)
    tr_gidxs = [np.flatnonzero(gtr == g) for g in np.unique(gtr)]
    te_gidxs = [np.flatnonzero(gte == g) for g in np.unique(gte)]
    n_tr, n_te, p_x, q_y = len(tr_idx), len(te_idx), Xtr_z.shape[1], Ytr_z.shape[1]
    denom = float(n_tr - 1)
    # Precompute OLS residualizer for training Y & test Y (fast matrix op!)
    if len(np.unique(gtr)) > 1:
        Ctr_m = np.column_stack([np.ones(n_tr), ctr, np.column_stack([(gtr == g).astype(float) for g in np.unique(gtr)[1:]])])
    else:
        Ctr_m = np.column_stack([np.ones(n_tr), ctr])
    M_ytr = np.eye(n_tr) - Ctr_m @ np.linalg.pinv(Ctr_m)
    if len(np.unique(gte)) > 1:
        Cte_m = np.column_stack([np.ones(n_te), cte, np.column_stack([(gte == g).astype(float) for g in np.unique(gte)[1:]])])
    else:
        Cte_m = np.column_stack([np.ones(n_te), cte])
    M_yte = np.eye(n_te) - Cte_m @ np.linalg.pinv(Cte_m)

    null_refit = np.empty(n_perm, dtype=np.float64)
    null_fixed = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        ptr = np.arange(n_tr)
        for gi in tr_gidxs:
            ptr[gi] = rng.permutation(gi)
        pte = np.arange(n_te)
        for gi in te_gidxs:
            pte[gi] = rng.permutation(gi)
        # Fixed-weight test permutation
        null_fixed[b] = float(np.corrcoef(lx_te, ly_te[pte])[0, 1])
        # Full-refit transfer permutation
        Yp_tr = M_ytr @ Ytr_r[ptr]
        sd_p = np.where(Yp_tr.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Yp_tr.std(axis=0, ddof=1, keepdims=True))
        Yp_tr /= sd_p
        Yp_te = (M_yte @ Yte_r[pte]) / sd_p
        Sb = (Xtr_z.T @ Yp_tr) / denom
        Ub, _, Vtb = np.linalg.svd(Sb, full_matrices=False)
        lxb = Xte_z @ Ub[:, 0]
        lyb = Yp_te @ Vtb[0]
        # Note: flip-invariant sign is controlled by using the SAME orient_col on Vtb[0]
        # Wait: for directional one-sided test of positive transfer, orient Vtb[0] on orient_col > 0!
        if Vtb[0, orient_col] < 0:
            lxb, lyb = -lxb, -lyb
        null_refit[b] = float(np.corrcoef(lxb, lyb)[0, 1])

    p_refit_1s = float((1 + np.sum(null_refit >= r_obs)) / (n_perm + 1))
    p_refit_2s = float((1 + np.sum(np.abs(null_refit) >= abs(r_obs))) / (n_perm + 1))
    p_fixed_1s = float((1 + np.sum(null_fixed >= r_obs)) / (n_perm + 1))
    return {
        "Transfer": name, "N_train": n_tr, "N_test": n_te,
        "r_obs": float(r_obs), "p_param_2s": float(p_param),
        "p_refit_1s": p_refit_1s, "p_refit_2s": p_refit_2s,
        "p_fixed_1s": p_fixed_1s, "null_refit_sd": float(null_refit.std(ddof=1)),
        "u_train": u0, "v_train": v0, "sub_rs": sub_rs,
    }


def main():
    t0 = time.time()
    print("=== Step 6: Advisor Major Revision Analyses ===", flush=True)
    res_rows: list[dict] = []

    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    vx_npz = np.load(os.path.join(OUT_DIR, "fsaverage5_ct_sa_fwhm10.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)

    pids_v = list(vx_npz["participant_ids"])
    assert pids_v == list(st_npz["participant_ids"]), "Participant ID mismatch between vertex and DK!"
    df = sc_df.set_index("participant_id").loc[pids_v].reset_index()
    scid_m = v3.scid_mod.build_scid_matrices(df)

    X_ct = vx_npz["ct_all"].astype(np.float64)
    X_sa = vx_npz["sa_all"].astype(np.float64)
    X_vx = np.concatenate([X_ct, X_sa], axis=1)
    n_ctx = X_ct.shape[1]

    # Native global CT & Total SA
    g_ct = df["global_mean_ct"].to_numpy(float)
    g_sa = df["global_tot_sa"].to_numpy(float)
    X_glob2 = np.column_stack([g_ct, g_sa])

    bio = df[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bat = df["scanner_35426"].to_numpy(int)
    cov = np.column_stack([bio, bat.astype(float)])

    idx_ab90 = np.flatnonzero(df["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
    idx_lcgo72 = np.flatnonzero(df["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy())
    Y_ab2 = scid_m[v3.AB2].to_numpy(float)
    Y_bin = (df["scid_group5"].to_numpy() == "BP-only").astype(float)[:, None]

    # =========================================================================
    # [1] PRIORITY 1: GLOBAL vs. REGIONAL (M0, M1, M2) + LV1-LV2 BOOTSTRAP SWAP
    # =========================================================================
    print("\n=== [1] Global vs. Regional Cortical Morphology (M0, M1, M2) ===", flush=True)
    m_cache = {}
    for mname, idx, Yf, strat, ocol in [
        ("Diag_AB_N90", idx_ab90, Y_ab2, df["diagnosis"].to_numpy(), 1),
        ("LCGO_AB_N72", idx_lcgo72, Y_bin, df["scid_group5"].to_numpy(), 0),
    ]:
        specs = [
            ("M0_Global2_ComBat", X_glob2[idx], True, "none", None),
            ("M0_Global2_OLS", X_glob2[idx], False, "none", None),
            ("M1_Vertex_Full", X_vx[idx], True, "none", None),
            ("M2_Vertex_GlobalAdj_PerMetric", X_vx[idx], True, "per_metric", n_ctx),
            ("M2_Vertex_GlobalAdj_Both", X_vx[idx], True, "both", None),
        ]
        for sname, Xsub, use_cb, gmode, ctsplit in specs:
            ts = time.time()
            dc = bio[idx] if use_cb else cov[idx]
            rr = run_plsc_cv_custom(
                Xsub, Yf[idx], bat[idx], bio[idx], dc, cov[idx], strat[idx],
                use_combat=use_cb, ct_split_idx=ctsplit, global_ct=g_ct[idx], global_sa=g_sa[idx],
                global_mode=gmode, orient_col=ocol, orient_pos=True, n_perm_cv=N_PERM,
            )
            m_cache[(mname, sname)] = rr
            print(f"  {mname:12s} | {sname:28s}: CV r={rr['cv_r']:+.4f} ± {rr['fold_sd']:.4f} | p_cv={rr['p_cv']:.5f} (exc={rr['exceed']}) | OOF={rr['r_oof']:+.4f} [{time.time()-ts:.1f}s]", flush=True)
            res_rows.append({"Block": "Global_vs_Regional", "Model": mname, "Spec": sname, "p": Xsub.shape[1], "N": len(idx),
                             "cv_r": rr["cv_r"], "fold_sd": rr["fold_sd"], "rep_sd": rr["rep_sd"], "exceed": rr["exceed"], "p_cv": rr["p_cv"], "r_oof": rr["r_oof"], "p_oof": rr["p_oof"], "Note": ""})
        # OOF correlations & paired 40-repeat CV diffs
        for a, b in [("M1_Vertex_Full", "M0_Global2_OLS"), ("M2_Vertex_GlobalAdj_PerMetric", "M0_Global2_OLS"), ("M1_Vertex_Full", "M2_Vertex_GlobalAdj_PerMetric")]:
            ra, rb = m_cache[(mname, a)], m_cache[(mname, b)]
            dr = ra["rep_r"] - rb["rep_r"]
            ro, _ = stats.pearsonr(ra["lx_oof"], rb["lx_oof"])
            print(f"    Compare {a} vs {b}: Δrep_r={dr.mean():+.4f} [{np.percentile(dr, 2.5):+.4f}, {np.percentile(dr, 97.5):+.4f}] | OOF r={ro:+.3f}", flush=True)
            res_rows.append({"Block": "Global_vs_Regional_Diff", "Model": mname, "Spec": f"{a}_minus_{b}", "p": np.nan, "N": len(idx),
                             "cv_r": float(dr.mean()), "fold_sd": float(dr.std(ddof=1)), "rep_sd": float(np.percentile(dr, 2.5)), "exceed": np.nan, "p_cv": np.nan, "r_oof": float(ro), "p_oof": np.nan,
                             "Note": f"CI95=[{np.percentile(dr,2.5):+.4f},{np.percentile(dr,97.5):+.4f}]"})

    # Also test M0 global univariate differences (eTIV+age+sex+scanner adjusted) on Diag_AB_N90 & LCGO_AB_N72
    for lbl, idx, grp_col, pos_g in [("AB_N90", idx_ab90, "diagnosis", "BIPOLAR"), ("LCGO_N72", idx_lcgo72, "scid_group5", "BP-only")]:
        ybin = (df.iloc[idx][grp_col].to_numpy() == pos_g).astype(float)
        Xd = np.column_stack([np.ones(len(idx)), ybin, cov[idx]])
        dfr = len(idx) - Xd.shape[1]
        inv = np.linalg.inv(Xd.T @ Xd)
        for col, vec in [("global_mean_ct", g_ct[idx]), ("global_tot_sa", g_sa[idx])]:
            b = inv @ (Xd.T @ vec)
            mse = np.sum((vec - Xd @ b) ** 2) / dfr
            se = np.sqrt(mse * inv[1, 1])
            tv = b[1] / se
            pv = 2.0 * stats.t.sf(abs(tv), dfr)
            print(f"  Global adj GLM [{lbl}] {col:15s} (BD-ADHD): beta={b[1]:+.4f}, t={tv:+.3f}, p={pv:.4e}", flush=True)
            res_rows.append({"Block": "Global_GLM", "Model": lbl, "Spec": col, "p": 1, "N": len(idx),
                             "cv_r": float(b[1]), "fold_sd": float(se), "rep_sd": float(tv), "exceed": np.nan, "p_cv": float(pv), "r_oof": np.nan, "p_oof": np.nan, "Note": "BD_minus_ADHD_adj_age_sex_eTIV_scan"})

    # LV1-LV2 separation & bootstrap order-swap check (Vertex Diag_AB_N90 & rsFC Clin8 N=98)
    print("\n  [LV1-LV2 Separation & B=1,000 Bootstrap Order-Swap Audit]", flush=True)
    lv_vx = check_lv_separation_and_swap(X_vx[idx_ab90], Y_ab2[idx_ab90], bat[idx_ab90], bio[idx_ab90], cov[idx_ab90], df.iloc[idx_ab90]["diagnosis"].to_numpy(), n_boot=1000)
    print(f"    Vertex Diag_AB_N90: s1/s2={lv_vx['sigma_ratio']:.2f} (cov {lv_vx['cov1_pct']:.1f}% vs {lv_vx['cov2_pct']:.1f}%) | swaps={lv_vx['boot_swap_count']}/1000 ({lv_vx['boot_swap_pct']:.1f}%) | boot med ratio={lv_vx['boot_ratio_med']:.2f} (p05={lv_vx['boot_ratio_p05']:.2f})", flush=True)
    res_rows.append({"Block": "LV_Stability", "Model": "Vertex_Diag_AB_N90", "Spec": "LV1_vs_LV2", "p": X_vx.shape[1], "N": len(idx_ab90),
                     "cv_r": lv_vx["sigma_ratio"], "fold_sd": lv_vx["cov1_pct"], "rep_sd": lv_vx["cov2_pct"], "exceed": lv_vx["boot_swap_count"], "p_cv": lv_vx["boot_swap_pct"]/100.0, "r_oof": lv_vx["boot_ratio_med"], "p_oof": lv_vx["boot_ratio_p05"], "Note": "boot_ratio_p05_in_p_oof"})

    # Load fMRI cohort early for LV stability + LODO + FL perm
    pids_fc = list(fc_npz["participant_ids"])
    df_fc = sc_df.set_index("participant_id").loc[pids_fc].reset_index()
    X_fc = fc_npz["fc_net_gsr"].astype(np.float64)
    bio_fc = df_fc[["age", "gender_M", "mean_fd"]].to_numpy(float)
    bat_fc = df_fc["scanner_35426"].to_numpy(int)
    cov_fc = np.column_stack([bio_fc, bat_fc.astype(float)])
    idx_c98 = np.flatnonzero(df_fc["is_clinical"].to_numpy() == 1)
    Y_c8 = df_fc[v3.CLIN8].to_numpy(float)

    lv_fc = check_lv_separation_and_swap(X_fc[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], cov_fc[idx_c98], df_fc.iloc[idx_c98]["diagnosis"].to_numpy(), n_boot=1000)
    print(f"    rsFC Clin8_N98    : s1/s2={lv_fc['sigma_ratio']:.2f} (cov {lv_fc['cov1_pct']:.1f}% vs {lv_fc['cov2_pct']:.1f}%) | swaps={lv_fc['boot_swap_count']}/1000 ({lv_fc['boot_swap_pct']:.1f}%) | boot med ratio={lv_fc['boot_ratio_med']:.2f} (p05={lv_fc['boot_ratio_p05']:.2f})", flush=True)
    res_rows.append({"Block": "LV_Stability", "Model": "rsFC_Clin8_N98", "Spec": "LV1_vs_LV2", "p": X_fc.shape[1], "N": len(idx_c98),
                     "cv_r": lv_fc["sigma_ratio"], "fold_sd": lv_fc["cov1_pct"], "rep_sd": lv_fc["cov2_pct"], "exceed": lv_fc["boot_swap_count"], "p_cv": lv_fc["boot_swap_pct"]/100.0, "r_oof": lv_fc["boot_ratio_med"], "p_oof": lv_fc["boot_ratio_p05"], "Note": "boot_ratio_p05_in_p_oof"})

    # =========================================================================
    # [2] PRIORITY 2: SAME-RESOLUTION LOG-VOLUME CANCELLATION (DK-68 & VERTEX)
    # =========================================================================
    print("\n=== [2] Same-Resolution Log-Volume Cancellation (DK-68 & Vertex) ===", flush=True)
    ct68 = st_npz["ct_68"].astype(np.float64)
    sa68 = st_npz["sa_68"].astype(np.float64)
    roi68 = list(st_npz["roi_68_labels"])
    lct68 = np.log(ct68)
    lsa68 = np.log(sa68)
    S68 = lct68 + lsa68  # exact log cortical volume proxy
    D68 = lct68 - lsa68  # exact log CT-SA contrast
    SD68 = np.concatenate([S68, D68], axis=1)
    LCTSA68 = np.concatenate([lct68, lsa68], axis=1)
    CTSA68 = np.concatenate([ct68, sa68], axis=1)

    dk_cache = {}
    for mname, idx, Yf, strat, ocol in [
        ("Diag_AB_N90", idx_ab90, Y_ab2, df["diagnosis"].to_numpy(), 1),
        ("LCGO_AB_N72", idx_lcgo72, Y_bin, df["scid_group5"].to_numpy(), 0),
    ]:
        for sname, Xmat in [
            ("DK68_S_LogVol", S68),
            ("DK68_D_LogContrast", D68),
            ("DK68_SD_Both", SD68),
            ("DK68_LogCT_LogSA", LCTSA68),
            ("DK68_CT_SA_Lin", CTSA68),
        ]:
            rr = run_plsc_cv_custom(Xmat[idx], Yf[idx], bat[idx], bio[idx], bio[idx], cov[idx], strat[idx],
                                    use_combat=True, orient_col=ocol, orient_pos=True, n_perm_cv=N_PERM)
            dk_cache[(mname, sname)] = rr
            print(f"  {mname:12s} | {sname:20s} (p={Xmat.shape[1]:3d}): CV r={rr['cv_r']:+.4f} ± {rr['fold_sd']:.4f} | p_cv={rr['p_cv']:.5f} | OOF={rr['r_oof']:+.4f}", flush=True)
            res_rows.append({"Block": "DK68_Cancellation", "Model": mname, "Spec": sname, "p": Xmat.shape[1], "N": len(idx),
                             "cv_r": rr["cv_r"], "fold_sd": rr["fold_sd"], "rep_sd": rr["rep_sd"], "exceed": rr["exceed"], "p_cv": rr["p_cv"], "r_oof": rr["r_oof"], "p_oof": rr["p_oof"], "Note": ""})
        for a, b in [("DK68_D_LogContrast", "DK68_S_LogVol"), ("DK68_CT_SA_Lin", "DK68_S_LogVol"), ("DK68_SD_Both", "DK68_S_LogVol")]:
            dr = dk_cache[(mname, a)]["rep_r"] - dk_cache[(mname, b)]["rep_r"]
            print(f"    Δrep_r ({a} − {b}): {dr.mean():+.4f} [{np.percentile(dr, 2.5):+.4f}, {np.percentile(dr, 97.5):+.4f}]", flush=True)
            res_rows.append({"Block": "DK68_Cancel_Diff", "Model": mname, "Spec": f"{a}_minus_{b}", "p": np.nan, "N": len(idx),
                             "cv_r": float(dr.mean()), "fold_sd": float(dr.std(ddof=1)), "rep_sd": float(np.percentile(dr, 2.5)), "exceed": np.nan, "p_cv": np.nan, "r_oof": np.nan, "p_oof": np.nan,
                             "Note": f"CI95=[{np.percentile(dr,2.5):+.4f},{np.percentile(dr,97.5):+.4f}]"})

    # Direct regional identity: beta_logV = beta_logCT + beta_logSA across 68 DK regions (BD-only vs ADHD-only N=72)
    ybin72 = (df.iloc[idx_lcgo72]["scid_group5"].to_numpy() == "BP-only").astype(float)
    Xd72 = np.column_stack([np.ones(len(idx_lcgo72)), ybin72, cov[idx_lcgo72]])
    inv72 = np.linalg.inv(Xd72.T @ Xd72)
    b_ct = (inv72 @ (Xd72.T @ lct68[idx_lcgo72]))[1]
    b_sa = (inv72 @ (Xd72.T @ lsa68[idx_lcgo72]))[1]
    b_v = (inv72 @ (Xd72.T @ S68[idx_lcgo72]))[1]
    max_err = float(np.max(np.abs(b_v - (b_ct + b_sa))))
    opp = (b_ct * b_sa) < 0
    r_betas, p_betas = stats.pearsonr(b_ct, b_sa)
    atten = 1.0 - float(np.mean(np.abs(b_v)) / np.mean(np.abs(b_ct) + np.abs(b_sa)))
    # Also compute ADHD (negative b_sa means smaller in ADHD? Careful: BD-ADHD positive b_sa = larger in BD / smaller in ADHD!)
    n_bd_thin_adhd_small = int(((b_ct < 0) & (b_sa > 0)).sum())
    print(f"  DK-68 beta identity max|err|={max_err:.2e} | Opposite-sign={opp.sum()}/68 ({100*opp.mean():.1f}%) | BD-thin & ADHD-smallSA={n_bd_thin_adhd_small}/68 ({100*n_bd_thin_adhd_small/68:.1f}%)", flush=True)
    print(f"  DK-68 r(beta_logCT, beta_logSA)={r_betas:+.3f} (p={p_betas:.4f}) | mean|bCT|={np.abs(b_ct).mean():.4f}, mean|bSA|={np.abs(b_sa).mean():.4f}, mean|bV|={np.abs(b_v).mean():.4f} | atten={100*atten:.1f}%", flush=True)
    # Also standardized effect sizes (Cohen-like on residualized log features)
    res_lct = lct68[idx_lcgo72] - np.column_stack([np.ones(len(idx_lcgo72)), cov[idx_lcgo72]]) @ (np.linalg.pinv(np.column_stack([np.ones(len(idx_lcgo72)), cov[idx_lcgo72]])) @ lct68[idx_lcgo72])
    res_lsa = lsa68[idx_lcgo72] - np.column_stack([np.ones(len(idx_lcgo72)), cov[idx_lcgo72]]) @ (np.linalg.pinv(np.column_stack([np.ones(len(idx_lcgo72)), cov[idx_lcgo72]])) @ lsa68[idx_lcgo72])
    res_lv = S68[idx_lcgo72] - np.column_stack([np.ones(len(idx_lcgo72)), cov[idx_lcgo72]]) @ (np.linalg.pinv(np.column_stack([np.ones(len(idx_lcgo72)), cov[idx_lcgo72]])) @ S68[idx_lcgo72])
    df_dk68 = pd.DataFrame({
        "ROI": roi68,
        "beta_logCT_BD_minus_ADHD": b_ct,
        "beta_logSA_BD_minus_ADHD": b_sa,
        "beta_logVol_BD_minus_ADHD": b_v,
        "opposite_sign": opp.astype(int),
        "BD_thinner_and_ADHD_smaller_SA": ((b_ct < 0) & (b_sa > 0)).astype(int),
        "sd_res_logCT": res_lct.std(axis=0, ddof=1),
        "sd_res_logSA": res_lsa.std(axis=0, ddof=1),
        "sd_res_logVol": res_lv.std(axis=0, ddof=1),
    })
    df_dk68.to_csv(os.path.join(OUT_DIR, "advisor_dk68_cancellation.csv"), index=False)
    res_rows.append({"Block": "DK68_Beta_Summary", "Model": "LCGO_N72", "Spec": "beta_logCT_vs_beta_logSA", "p": 68, "N": 72,
                     "cv_r": float(r_betas), "fold_sd": float(100*opp.mean()), "rep_sd": float(100*atten), "exceed": int(opp.sum()), "p_cv": float(p_betas),
                     "r_oof": float(np.abs(b_v).mean()), "p_oof": float(np.abs(b_ct).mean()),
                     "Note": f"BD_thin_ADHD_small={n_bd_thin_adhd_small}/68;mean|bSA|={np.abs(b_sa).mean():.4f};max_err={max_err:.2e}"})

    # Vertex-scale log-volume S vs log-contrast D (strictly positive cortical vertices)
    ok_v = (X_ct.min(axis=0) > 0) & (X_sa.min(axis=0) > 0)
    print(f"  Vertex strictly positive CT&SA mask: {ok_v.sum()}/{n_ctx} vertices ({100*ok_v.mean():.2f}%)", flush=True)
    lv_ct = np.log(X_ct[:, ok_v])
    lv_sa = np.log(X_sa[:, ok_v])
    Sv = lv_ct + lv_sa
    Dv = lv_ct - lv_sa
    # Vertex-wise opposite sign %
    bv_ct = (inv72 @ (Xd72.T @ lv_ct[idx_lcgo72]))[1]
    bv_sa = (inv72 @ (Xd72.T @ lv_sa[idx_lcgo72]))[1]
    bv_v = bv_ct + bv_sa
    opp_v = (bv_ct * bv_sa) < 0
    bt_as_v = ((bv_ct < 0) & (bv_sa > 0)).sum()
    atten_v = 1.0 - float(np.mean(np.abs(bv_v)) / np.mean(np.abs(bv_ct) + np.abs(bv_sa)))
    print(f"  Vertex opposite-sign={opp_v.sum()}/{ok_v.sum()} ({100*opp_v.mean():.1f}%) | BD-thin & ADHD-smallSA={bt_as_v}/{ok_v.sum()} ({100*bt_as_v/ok_v.sum():.1f}%) | atten={100*atten_v:.1f}%", flush=True)
    res_rows.append({"Block": "Vertex_Beta_Summary", "Model": "LCGO_N72", "Spec": "beta_logCT_vs_beta_logSA", "p": int(ok_v.sum()), "N": 72,
                     "cv_r": float(stats.pearsonr(bv_ct, bv_sa)[0]), "fold_sd": float(100*opp_v.mean()), "rep_sd": float(100*atten_v), "exceed": int(opp_v.sum()), "p_cv": float(stats.pearsonr(bv_ct, bv_sa)[1]),
                     "r_oof": float(np.abs(bv_v).mean()), "p_oof": float(np.abs(bv_ct).mean()),
                     "Note": f"BD_thin_ADHD_small={bt_as_v}/{ok_v.sum()};mean|bSA|={np.abs(bv_sa).mean():.4f}"})

    for mname, idx, Yf, strat, ocol in [
        ("Diag_AB_N90", idx_ab90, Y_ab2, df["diagnosis"].to_numpy(), 1),
        ("LCGO_AB_N72", idx_lcgo72, Y_bin, df["scid_group5"].to_numpy(), 0),
    ]:
        for sname, Xmat in [("Vertex_S_LogVol", Sv), ("Vertex_D_LogContrast", Dv)]:
            ts = time.time()
            rr = run_plsc_cv_custom(Xmat[idx], Yf[idx], bat[idx], bio[idx], bio[idx], cov[idx], strat[idx],
                                    use_combat=True, orient_col=ocol, orient_pos=True, n_perm_cv=N_PERM)
            print(f"  {mname:12s} | {sname:22s} (p={Xmat.shape[1]}): CV r={rr['cv_r']:+.4f} ± {rr['fold_sd']:.4f} | p_cv={rr['p_cv']:.5f} | OOF={rr['r_oof']:+.4f} [{time.time()-ts:.1f}s]", flush=True)
            res_rows.append({"Block": "Vertex_Cancellation", "Model": mname, "Spec": sname, "p": Xmat.shape[1], "N": len(idx),
                             "cv_r": rr["cv_r"], "fold_sd": rr["fold_sd"], "rep_sd": rr["rep_sd"], "exceed": rr["exceed"], "p_cv": rr["p_cv"], "r_oof": rr["r_oof"], "p_oof": rr["p_oof"], "Note": ""})

    # =========================================================================
    # [3] PRIORITY 3: LEAVE-ONE-DIAGNOSIS-OUT (LODO) FUNCTIONAL TRANSFER
    # =========================================================================
    print("\n=== [3] Leave-One-Diagnosis-Out (LODO) Functional Transfer (rsFC_Net36) ===", flush=True)
    g5_fc = df_fc["scid_group5"].to_numpy()
    idx_ad = np.flatnonzero(g5_fc == "ADHD")
    idx_bd = np.flatnonzero(g5_fc == "BP-only")
    idx_co = np.flatnonzero(g5_fc == "BP+ADHD")
    idx_sz = np.flatnonzero(g5_fc == "SCHZ")
    idx_adbd59 = np.concatenate([idx_ad, idx_bd])
    idx_adbd71 = np.concatenate([idx_ad, idx_bd, idx_co])
    idx_bdsz = np.concatenate([idx_bd, idx_sz])
    idx_adsz = np.concatenate([idx_ad, idx_sz])

    lodo_specs = [
        ("Primary: SCHZ(27) -> ADHD+BD-only(59)", idx_sz, idx_adbd59),
        ("Primary: ADHD+BD-only(59) -> SCHZ(27)", idx_adbd59, idx_sz),
        ("Primary: BD-only+SCHZ(52) -> ADHD-only(34)", idx_bdsz, idx_ad),
        ("Primary: ADHD-only+SCHZ(61) -> BD-only(25)", idx_adsz, idx_bd),
        ("Secondary: SCHZ(27) -> ADHD+BD-all(71)", idx_sz, idx_adbd71),
        ("Secondary: ADHD+BD-all(71) -> SCHZ(27)", idx_adbd71, idx_sz),
    ]
    lodo_rows = []
    u_schz_ref = None
    v_schz_ref = None
    for lname, tr_i, te_i in lodo_specs:
        lr = eval_lodo_transfer(lname, X_fc, Y_c8, bat_fc, bio_fc, cov_fc, g5_fc, tr_i, te_i, orient_col=2, n_perm=N_PERM)
        sub_str = "; ".join([f"{k}(n={v[0]}):r={v[1]:+.3f}(p={v[2]:.3f})" for k, v in lr["sub_rs"].items()])
        print(f"  {lname:44s}: r={lr['r_obs']:+.3f} | p_refit_1s={lr['p_refit_1s']:.4f} (2s={lr['p_refit_2s']:.4f}) | p_fixed_1s={lr['p_fixed_1s']:.4f} | [{sub_str}]", flush=True)
        lodo_rows.append({
            "Transfer": lname, "N_train": lr["N_train"], "N_test": lr["N_test"],
            "r_obs": lr["r_obs"], "p_param_2s": lr["p_param_2s"],
            "p_refit_1s": lr["p_refit_1s"], "p_refit_2s": lr["p_refit_2s"],
            "p_fixed_1s": lr["p_fixed_1s"], "null_refit_sd": lr["null_refit_sd"],
            "Subgroup_r": sub_str,
        })
        if lname.startswith("Primary: SCHZ(27)"):
            u_schz_ref, v_schz_ref = lr["u_train"], lr["v_train"]

    # SCHZ (n=27) bootstrap weight stability (B=1,000) & cosine vs full N=98
    Xc_sz = v3.fast_combat_fit_apply(X_fc[idx_sz], bat_fc[idx_sz], bio_fc[idx_sz])
    Xz_sz = v3.fast_fit_deconfound_zscore(Xc_sz, bio_fc[idx_sz])
    Yz_sz = v3.fast_fit_deconfound_zscore(Y_c8[idx_sz], cov_fc[idx_sz])
    rng_b = np.random.default_rng(SEED)
    U_bs = np.empty((1000, Xz_sz.shape[1]))
    V_bs = np.empty((1000, Yz_sz.shape[1]))
    for b in range(1000):
        bi = rng_b.integers(0, len(idx_sz), len(idx_sz))
        Xb = Xz_sz[bi] - Xz_sz[bi].mean(axis=0, keepdims=True)
        Yb = Yz_sz[bi] - Yz_sz[bi].mean(axis=0, keepdims=True)
        Ub, _, Vtb = np.linalg.svd((Xb.T @ Yb) / (len(idx_sz) - 1), full_matrices=False)
        ub, vb = Ub[:, 0], Vtb[0]
        if vb[2] < 0:
            ub, vb = -ub, -vb
        U_bs[b], V_bs[b] = ub, vb
    # Compare full N=98 weights (diagnosis-demeaned) vs SCHZ-only weights
    Xc_98 = v3.fast_combat_fit_apply(X_fc[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98])
    g98 = g5_fc[idx_c98]
    d98 = np.column_stack([(g98 == g).astype(float) for g in np.unique(g98)[1:]])
    Xz_98 = v3.fast_fit_deconfound_zscore(Xc_98, np.column_stack([bio_fc[idx_c98], d98]))
    Yz_98 = v3.fast_fit_deconfound_zscore(Y_c8[idx_c98], np.column_stack([cov_fc[idx_c98], d98]))
    U98, _, Vt98 = np.linalg.svd((Xz_98.T @ Yz_98) / (len(idx_c98) - 1), full_matrices=False)
    u98, v98 = U98[:, 0], Vt98[0]
    if v98[2] < 0:
        u98, v98 = -u98, -v98
    cos_u_sz_98 = abs(float(np.dot(u_schz_ref, u98)))
    cos_v_sz_98 = abs(float(np.dot(v_schz_ref, v98)))
    cos_u_boot = np.abs(U_bs @ u_schz_ref)
    cos_v_boot = np.abs(V_bs @ v_schz_ref)
    print(f"  SCHZ(27) stability: vs full N=98 |cos u|={cos_u_sz_98:.3f}, |cos v|={cos_v_sz_98:.3f} | boot med |cos u|={np.median(cos_u_boot):.3f} [IQR {np.percentile(cos_u_boot,25):.3f}-{np.percentile(cos_u_boot,75):.3f}], |cos v|={np.median(cos_v_boot):.3f}", flush=True)
    lodo_rows.append({
        "Transfer": "SCHZ(27)_weight_stability_B1000", "N_train": 27, "N_test": 98,
        "r_obs": cos_u_sz_98, "p_param_2s": cos_v_sz_98,
        "p_refit_1s": float(np.median(cos_u_boot)), "p_refit_2s": float(np.median(cos_v_boot)),
        "p_fixed_1s": float(np.percentile(cos_u_boot, 25)), "null_refit_sd": float(np.percentile(cos_u_boot, 75)),
        "Subgroup_r": f"vs_N98_wd: cos_u={cos_u_sz_98:.3f}, cos_v={cos_v_sz_98:.3f}",
    })
    pd.DataFrame(lodo_rows).to_csv(os.path.join(OUT_DIR, "advisor_lodo_transfer.csv"), index=False)

    # =========================================================================
    # [4] PRIORITY 4 & 7: FREEDMAN-LANE RESIDUAL PERMUTATION + EXPANDED FDR-136
    # =========================================================================
    print("\n=== [4] Freedman-Lane Residual-Perm Exchangeability Check (B=5,000) ===", flush=True)
    fl_vx = run_plsc_cv_custom(X_vx[idx_ab90], Y_ab2[idx_ab90], bat[idx_ab90], bio[idx_ab90], bio[idx_ab90], cov[idx_ab90],
                               df.iloc[idx_ab90]["diagnosis"].to_numpy(), use_combat=True, orient_col=1, orient_pos=True,
                               n_perm_cv=N_PERM, perm_mode="fl_resid")
    fl_fc = run_plsc_cv_custom(X_fc[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], bio_fc[idx_c98], cov_fc[idx_c98],
                               df_fc.iloc[idx_c98]["diagnosis"].to_numpy(), use_combat=True, orient_col=2, orient_pos=True,
                               n_perm_cv=N_PERM, perm_mode="fl_resid")
    print(f"  Vertex Diag_AB_N90 (FL resid perm): CV r={fl_vx['cv_r']:+.4f}, exc={fl_vx['exceed']}, p_cv={fl_vx['p_cv']:.5f}", flush=True)
    print(f"  rsFC Clin8_N98     (FL resid perm): CV r={fl_fc['cv_r']:+.4f}, exc={fl_fc['exceed']}, p_cv={fl_fc['p_cv']:.5f}", flush=True)
    for lbl, rfl in [("Vertex_Diag_AB_N90", fl_vx), ("rsFC_Clin8_N98", fl_fc)]:
        res_rows.append({"Block": "FL_Perm_Exchangeability", "Model": lbl, "Spec": "fl_resid_perm", "p": np.nan, "N": len(rfl["lx_oof"]),
                         "cv_r": rfl["cv_r"], "fold_sd": rfl["fold_sd"], "rep_sd": rfl["rep_sd"], "exceed": rfl["exceed"], "p_cv": rfl["p_cv"], "r_oof": rfl["r_oof"], "p_oof": rfl["p_oof"], "Note": ""})

    # Expanded 136-LV BH-FDR (125 parcel/network + 11 vertex discovery LVs)
    df125 = pd.read_csv(os.path.join(SUB_DIR, "Table_S_All125_Discovery_CV_Permutations.csv"))
    vsum = pd.read_csv(os.path.join(OUT_DIR, "vertex_sbm_plsc_summary.csv"))
    v_disc = vsum[(vsum["FeatureSet"] == "Vertex_CT+SA") & (vsum["Model"] != "LCGO_AB_N72")].copy()
    p_all_136 = np.concatenate([df125["p_CV_Matched200"].to_numpy(float), v_disc["p_cv"].to_numpy(float)])
    names_136 = (
        [f"Grid:{r.Config_Label}|{r.Modality}|{r.LV}" for r in df125.itertuples()]
        + [f"Vertex:{r.Model}|{r.LV}" for r in v_disc.itertuples()]
    )
    _, q_136, _, _ = multipletests(p_all_136, method="fdr_bh")
    n_sig_136 = int((q_136 < 0.05).sum())
    print(f"  Expanded BH-FDR (125 grid + {len(v_disc)} vertex = {len(p_all_136)} LVs): {n_sig_136} LVs q < 0.05", flush=True)
    for i in np.argsort(q_136)[:18]:
        print(f"    {i+1:2d}. {names_136[i]:58s} p={p_all_136[i]:.5f}  q_136={q_136[i]:.4f}", flush=True)
    for key_match in ["Vertex:Diag_AB_N90|LV1", "Grid:ADHD & BD Diagnoses (ADHD+BD)|Morph_150|LV1", "Grid:Clinician 8 Scales (Clinical)|rsFC_Net36|LV1", "Vertex:Affect14_AB_N90|LV2", "Vertex:Core4_Clin_N140|LV1", "Vertex:Clin6_AB_N90|LV2"]:
        ii = names_136.index(key_match)
        res_rows.append({"Block": "Expanded_FDR136", "Model": key_match, "Spec": f"M={len(p_all_136)}", "p": np.nan, "N": np.nan,
                         "cv_r": np.nan, "fold_sd": np.nan, "rep_sd": np.nan, "exceed": n_sig_136, "p_cv": float(p_all_136[ii]), "r_oof": float(q_136[ii]), "p_oof": np.nan, "Note": "q_136_in_r_oof"})

    # =========================================================================
    # [5] PRIORITY 6 & 8: 3-STEP DECOMPOSITION, BOOTSTRAP CIs & CONTRAST C
    # =========================================================================
    print("\n=== [5] Comorbid 3-Step Relative Position, Bootstrap CIs & Post Hoc Contrast C ===", flush=True)
    vl = pd.read_csv(os.path.join(OUT_DIR, "vertex_sbm_lcgo_scores_n265.csv"))
    coords = pd.read_csv(os.path.join(REV_DIR, "p1_lcgo_2d_coords_n172.csv"))
    vm = vl.merge(coords[["participant_id", "LCGO_rsFC_Clin8_Act_z"]], on="participant_id", how="left")

    t1 = vm[vm["scid_group5"].isin(["ADHD", "BP-only", "BP+ADHD"])].copy()
    fm = t1[t1["in_fmri_n199"] == 1].copy()

    def rel_pos(co, ad, bd):
        return 100.0 * (co.mean() - ad.mean()) / (bd.mean() - ad.mean())

    def boot_rel_ci(co, ad, bd, n_boot=2000, seed=SEED):
        rng = np.random.default_rng(seed)
        bs = np.empty(n_boot)
        co, ad, bd = np.asarray(co, float), np.asarray(ad, float), np.asarray(bd, float)
        for b in range(n_boot):
            cm = rng.choice(co, len(co), replace=True).mean()
            am = rng.choice(ad, len(ad), replace=True).mean()
            bm = rng.choice(bd, len(bd), replace=True).mean()
            den = bm - am
            bs[b] = 100.0 * (cm - am) / den if abs(den) > 1e-6 else np.nan
        bs = bs[np.isfinite(bs)]
        return float(rel_pos(co, ad, bd)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    ad18 = t1.loc[t1["scid_group5"] == "ADHD", "Vertex_LCGO_Diff_z"].to_numpy()
    bd18 = t1.loc[t1["scid_group5"] == "BP-only", "Vertex_LCGO_Diff_z"].to_numpy()
    co18 = t1.loc[t1["scid_group5"] == "BP+ADHD", "Vertex_LCGO_Diff_z"].to_numpy()
    ad12 = fm.loc[fm["scid_group5"] == "ADHD", "Vertex_LCGO_Diff_z"].to_numpy()
    bd12 = fm.loc[fm["scid_group5"] == "BP-only", "Vertex_LCGO_Diff_z"].to_numpy()
    co12 = fm.loc[fm["scid_group5"] == "BP+ADHD", "Vertex_LCGO_Diff_z"].to_numpy()

    for lbl, co, ad, bd in [
        ("Full_T1w_n18_on_T1w_anchors", co18, ad18, bd18),
        ("fMRI_n12_on_FIXED_T1w_anchors", co12, ad18, bd18),
        ("fMRI_n12_on_fMRI_anchors", co12, ad12, bd12),
    ]:
        pt, lo, hi = boot_rel_ci(co, ad, bd, n_boot=2000)
        print(f"  RelPos [{lbl:30s}]: {pt:.1f}%  (fixed-score 95% CI [{lo:.1f}%, {hi:.1f}%])", flush=True)
        res_rows.append({"Block": "Comorbid_RelPos_Fixed", "Model": lbl, "Spec": "Vertex_LCGO", "p": np.nan, "N": len(co),
                         "cv_r": pt, "fold_sd": lo, "rep_sd": hi, "exceed": np.nan, "p_cv": np.nan, "r_oof": np.nan, "p_oof": np.nan, "Note": f"CI95=[{lo:.1f}%,{hi:.1f}%]"})

    # Full-model re-estimation bootstrap (B=200 stratified resamples of N=72 training + n=18/12 comorbid)
    print("  Running full-model re-estimation bootstrap (B=200) for Vertex LCGO relative positions...", flush=True)
    ts = time.time()
    rng_fb = np.random.default_rng(SEED)
    idx_ad_all = np.flatnonzero(df["scid_group5"].to_numpy() == "ADHD")
    idx_bd_all = np.flatnonzero(df["scid_group5"].to_numpy() == "BP-only")
    idx_co_all = np.flatnonzero(df["scid_group5"].to_numpy() == "BP+ADHD")
    in_fc_all = df["participant_id"].isin(coords["participant_id"]).to_numpy()
    idx_ad_fc_mask = np.isin(idx_ad_all, np.flatnonzero(in_fc_all))
    idx_bd_fc_mask = np.isin(idx_bd_all, np.flatnonzero(in_fc_all))
    idx_co_fc_mask = np.isin(idx_co_all, np.flatnonzero(in_fc_all))
    rp_full18, rp_fix12, rp_fm12 = [], [], []
    # Pre-harmonize once on full N=90? No — re-harmonize with fast OLS inside each draw so scanner adjustment uncertainty is captured!
    for b in range(200):
        ba = rng_fb.choice(idx_ad_all, len(idx_ad_all), replace=True)
        bb = rng_fb.choice(idx_bd_all, len(idx_bd_all), replace=True)
        bc = rng_fb.choice(idx_co_all, len(idx_co_all), replace=True)
        btr = np.concatenate([ba, bb])
        ytr = np.concatenate([np.zeros(len(ba)), np.ones(len(bb))])[:, None]
        # Fast OLS residualization + scaling inside bootstrap draw
        Xtr_z, Xco_z = v3.fast_fit_deconfound_zscore(X_vx[btr], cov[btr], X_vx[bc], cov[bc])
        Ytr_z = v3.fast_fit_deconfound_zscore(ytr, cov[btr])
        u = Xtr_z.T @ Ytr_z[:, 0]
        u /= np.linalg.norm(u)
        s_ad = Xtr_z[:len(ba)] @ u
        s_bd = Xtr_z[len(ba):] @ u
        s_co = Xco_z @ u
        if s_bd.mean() < s_ad.mean():
            s_ad, s_bd, s_co = -s_ad, -s_bd, -s_co
        m_a18, m_b18, m_c18 = s_ad.mean(), s_bd.mean(), s_co.mean()
        # Note: track which resampled indices are in fMRI
        fa_m, fb_m, fc_m = in_fc_all[ba], in_fc_all[bb], in_fc_all[bc]
        if (m_b18 - m_a18) > 1e-6 and fa_m.sum() > 0 and fb_m.sum() > 0 and fc_m.sum() > 0:
            rp_full18.append(100.0 * (m_c18 - m_a18) / (m_b18 - m_a18))
            rp_fix12.append(100.0 * (s_co[fc_m].mean() - m_a18) / (m_b18 - m_a18))
            den_f = s_bd[fb_m].mean() - s_ad[fa_m].mean()
            if abs(den_f) > 1e-6:
                rp_fm12.append(100.0 * (s_co[fc_m].mean() - s_ad[fa_m].mean()) / den_f)
    for lbl, arr in [("Full_T1w_n18_refit", rp_full18), ("fMRI_n12_fixed_T1w_refit", rp_fix12), ("fMRI_n12_fMRI_refit", rp_fm12)]:
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        med = float(np.median(arr))
        print(f"    Refit Boot [{lbl:25s}] (B={len(arr)}): med={med:.1f}%, 95% CI [{lo:.1f}%, {hi:.1f}%] [{time.time()-ts:.1f}s]", flush=True)
        res_rows.append({"Block": "Comorbid_RelPos_Refit", "Model": lbl, "Spec": "B200_OLS_refit", "p": np.nan, "N": len(arr),
                         "cv_r": med, "fold_sd": lo, "rep_sd": hi, "exceed": np.nan, "p_cv": np.nan, "r_oof": np.nan, "p_oof": np.nan, "Note": f"CI95=[{lo:.1f}%,{hi:.1f}%]"})

    # Direct post hoc contrast C = mu(BD+ADHD) - 0.5*(mu(ADHD) + mu(BD))
    def contrast_c(co, ad, bd, n_perm=5000, n_boot=5000, seed=SEED):
        co, ad, bd = np.asarray(co, float), np.asarray(ad, float), np.asarray(bd, float)
        c_obs = float(co.mean() - 0.5 * (ad.mean() + bd.mean()))
        # Welch-style SE
        se = float(np.sqrt(co.var(ddof=1) / len(co) + 0.25 * ad.var(ddof=1) / len(ad) + 0.25 * bd.var(ddof=1) / len(bd)))
        t_val = c_obs / se
        # Satterthwaite df
        num = (co.var(ddof=1) / len(co) + 0.25 * ad.var(ddof=1) / len(ad) + 0.25 * bd.var(ddof=1) / len(bd)) ** 2
        den = ((co.var(ddof=1) / len(co)) ** 2 / (len(co) - 1)
               + (0.25 * ad.var(ddof=1) / len(ad)) ** 2 / (len(ad) - 1)
               + (0.25 * bd.var(ddof=1) / len(bd)) ** 2 / (len(bd) - 1))
        df_s = num / den
        p_t = float(2.0 * stats.t.sf(abs(t_val), df_s))
        rng = np.random.default_rng(seed)
        bs = np.array([rng.choice(co, len(co), True).mean() - 0.5 * (rng.choice(ad, len(ad), True).mean() + rng.choice(bd, len(bd), True).mean()) for _ in range(n_boot)])
        pool = np.concatenate([co, ad, bd])
        nc, na, nb = len(co), len(ad), len(bd)
        np_arr = np.empty(n_perm)
        for b in range(n_perm):
            pp = rng.permutation(pool)
            np_arr[b] = pp[:nc].mean() - 0.5 * (pp[nc:nc+na].mean() + pp[nc+na:].mean())
        p_perm = float((1 + np.sum(np.abs(np_arr) >= abs(c_obs))) / (n_perm + 1))
        return c_obs, se, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), t_val, df_s, p_t, p_perm

    for lbl, sub_df, col_v, cur_only in [
        ("rsFC_Act_N71_All", fm, "LCGO_rsFC_Clin8_Act_z", False),
        ("rsFC_Act_N68_CurrentOnly", fm, "LCGO_rsFC_Clin8_Act_z", True),
        ("Vertex_Morph_N71_All", fm, "Vertex_LCGO_Diff_z", False),
        ("Vertex_Morph_N90_All", t1, "Vertex_LCGO_Diff_z", False),
    ]:
        co_m = (sub_df["scid_group5"] == "BP+ADHD") & ((sub_df["scid_adhd_status"] == "Current") if cur_only else True)
        co = sub_df.loc[co_m, col_v].to_numpy()
        ad = sub_df.loc[sub_df["scid_group5"] == "ADHD", col_v].to_numpy()
        bd = sub_df.loc[sub_df["scid_group5"] == "BP-only", col_v].to_numpy()
        c_obs, se, lo, hi, tv, dfs, pt, pp = contrast_c(co, ad, bd)
        print(f"  Contrast C [{lbl:26s}]: C={c_obs:+.3f} (SE={se:.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]) | Welch t({dfs:.1f})={tv:+.2f} (p={pt:.4f}) | perm p={pp:.4f}", flush=True)
        res_rows.append({"Block": "PostHoc_Contrast_C", "Model": lbl, "Spec": col_v, "p": np.nan, "N": len(co) + len(ad) + len(bd),
                         "cv_r": c_obs, "fold_sd": se, "rep_sd": tv, "exceed": np.nan, "p_cv": pp, "r_oof": lo, "p_oof": hi,
                         "Note": f"df={dfs:.1f};p_welch={pt:.4f};CI95=[{lo:+.3f},{hi:+.3f}]"})

    out_csv = os.path.join(OUT_DIR, "advisor_major_revision_results.csv")
    pd.DataFrame(res_rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(res_rows)} rows) in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
