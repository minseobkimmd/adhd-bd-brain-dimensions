"""Step 13 (Major Revision Suite — P0, P1, P2):
Comprehensive statistical audit, Leave-Comorbid-Group-Out (LCGO) projection,
leak-free out-of-fold (OOF) inference, formal 2x2 interaction permutation tests,
balanced 2x2 Multiblock subspace analysis, common-target block ablation, and
item-level YMRS/HAM-D/BPRS symptom analysis.

Saves all outputs cleanly under: <DS000030_BASE_DIR>/analysis/revised/
Does NOT overwrite existing verified files.
"""
from __future__ import annotations

import sys as _sys
import os as _os
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import os
import json
import time
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy import linalg, stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.linear_model import RidgeCV

core = load_src_module("core_plsc", "03_plsc_core.py")
scid_mod = load_src_module("scid_mod", "04_scid_coding.py")
u10 = load_src_module("u10", "07_discovery_3tier_plsc.py")
o12 = load_src_module("o12", "09_multiblock_plsc.py")

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
PHENO_DIR = os.path.join(BASE_DIR, "phenotype")
U_TABLES = os.path.join(BASE_DIR, "analysis", "unified", "tables")
OMNI_DIR = os.path.join(BASE_DIR, "analysis", "unified", "omnibus")
REV_DIR = os.path.join(BASE_DIR, "analysis", "revised")
os.makedirs(REV_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
GROUP5_ORDER = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]

CORE4 = o12.CORE4
CORE4_LABELS = o12.CORE4_LABELS
AB2 = o12.AB2
AB2_LABELS = o12.AB2_LABELS
CLIN8_COLS = u10.CLIN8_COLS
CLIN8_LABELS = u10.CLIN8_LABELS
CLIN6_COLS = u10.CLIN6_COLS
CLIN6_LABELS = u10.CLIN6_LABELS
SR8_COLS = u10.SR8_COLS
SR8_LABELS = u10.SR8_LABELS
Y_COV_COLS = o12.Y_COV_COLS


# ---------------------------------------------------------------------------
# Helpers: Strict Mathematical CV Verification & Leak-Free OOF Alignment
# ---------------------------------------------------------------------------
def summarize_fold_r(fold_r: np.ndarray) -> dict:
    """fold_r shape: (n_repeats, n_splits, n_lv). Computes separate fold- vs repeat-level SDs
    and verifies the mathematical lower bound: sd_fold >= mean_r * sqrt(q / (1 - q))."""
    n_rep, n_sp, n_lv = fold_r.shape
    flat = fold_r.reshape(n_rep * n_sp, n_lv)
    rep_means = fold_r.mean(axis=1)  # (n_rep, n_lv)
    mean_r = flat.mean(axis=0)
    sd_fold = flat.std(axis=0, ddof=1)
    sd_repeat = rep_means.std(axis=0, ddof=1)
    frac_pos_folds = (flat > 0).mean(axis=0)
    frac_pos_repeats = (rep_means > 0).mean(axis=0)

    # Mathematical bound check on ALL 200 raw folds
    min_sd_bound = np.zeros(n_lv, dtype=np.float64)
    bound_ok = np.ones(n_lv, dtype=bool)
    for k in range(n_lv):
        q = 1.0 - frac_pos_folds[k]
        if mean_r[k] > 0 and 0.0 < q < 1.0:
            mb = mean_r[k] * np.sqrt(q / (1.0 - q))
            min_sd_bound[k] = mb
            bound_ok[k] = (sd_fold[k] + 1e-9 >= mb)
    assert bound_ok.all(), f"CV SD bound violated! sd_fold={sd_fold}, min_bound={min_sd_bound}"
    return {
        "mean_r": mean_r, "sd_fold": sd_fold, "sd_repeat": sd_repeat,
        "frac_pos_folds": frac_pos_folds, "frac_pos_repeats": frac_pos_repeats,
        "min_sd_bound": min_sd_bound, "bound_ok": bound_ok,
    }


def align_uv_to_anchor(U: np.ndarray, V: np.ndarray, V_anchor: np.ndarray,
                       mode: str = "sign") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align training (U, V) strictly to training-only V_anchor (zero test leakage!)."""
    if mode == "procrustes":
        rot, _ = linalg.orthogonal_procrustes(V, V_anchor)
        V_al = V @ rot
        U_al = U @ rot
        cos_sim = np.sum(V_al * V_anchor, axis=0) / (
            np.linalg.norm(V_al, axis=0) * np.linalg.norm(V_anchor, axis=0) + 1e-12
        )
        return U_al, V_al, cos_sim
    else:
        n_lv = V.shape[1]
        U_al = U.copy()
        V_al = V.copy()
        cos_sim = np.zeros(n_lv, dtype=np.float64)
        for k in range(n_lv):
            dp = float(np.dot(V[:, k], V_anchor[:, k]))
            sgn = 1.0 if dp >= 0 else -1.0
            V_al[:, k] *= sgn
            U_al[:, k] *= sgn
            cos_sim[k] = abs(dp) / (np.linalg.norm(V[:, k]) * np.linalg.norm(V_anchor[:, k]) + 1e-12)
        return U_al, V_al, cos_sim


def run_cv_oof_single(X_raw: np.ndarray, Y_raw: np.ndarray, batch: np.ndarray,
                      bio_cov: np.ndarray, strat_labels: np.ndarray,
                      X_proj_raw: np.ndarray | None = None, batch_proj: np.ndarray | None = None,
                      bio_proj: np.ndarray | None = None,
                      n_lv_eval: int = 3, align_mode: str = "sign",
                      orient_idx: int | None = None, orient_sign: float = 1.0,
                      n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS,
                      n_perm_cv: int = 200, seed: int = SEED) -> dict:
    """Zero-leakage 40x5 CV returning raw fold_r, exact sd_fold & sd_repeat,
    strictly leak-free OOF (Lx_oof, Ly_oof), and 200-fold ensemble projected Lx_proj."""
    n = len(Y_raw)
    n_lv = min(n_lv_eval, X_raw.shape[1], Y_raw.shape[1])
    Y_cov = np.column_stack([bio_cov, batch.astype(np.float64)])
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = list(rskf.split(X_raw, strat_labels))

    fold_r = np.empty((n_repeats, n_splits, n_lv), dtype=np.float64)
    Lx_oof_sum = np.zeros((n, n_lv), dtype=np.float64)
    Ly_oof_sum = np.zeros((n, n_lv), dtype=np.float64)
    oof_cnt = np.zeros(n, dtype=np.float64)
    Lx_proj_sum = np.zeros((len(X_proj_raw), n_lv), dtype=np.float64) if X_proj_raw is not None else None
    cos_sims = np.empty((len(splits), n_lv), dtype=np.float64)
    V_anchor = None

    for si, (tr, te) in enumerate(splits):
        cb = u10.fit_combat(X_raw[tr], batch[tr], bio_cov[tr])
        Xtr = u10.apply_combat(X_raw[tr], batch[tr], bio_cov[tr], cb)
        Xte = u10.apply_combat(X_raw[te], batch[te], bio_cov[te], cb)
        mx = core.fit_deconfound(Xtr, bio_cov[tr])
        Xtr = core.apply_deconfound(Xtr, bio_cov[tr], mx)
        Xte = core.apply_deconfound(Xte, bio_cov[te], mx)

        my = core.fit_deconfound(Y_raw[tr], Y_cov[tr])
        Ytr = core.apply_deconfound(Y_raw[tr], Y_cov[tr], my)
        Yte = core.apply_deconfound(Y_raw[te], Y_cov[te], my)

        R = (Xtr.T @ Ytr) / (len(tr) - 1)
        U, _, Vt = np.linalg.svd(R, full_matrices=False)
        U_k = U[:, :n_lv]
        V_k = Vt.T[:, :n_lv]

        if V_anchor is None:
            # Strictly training-only anchor (rep=0, fold=0); orient sign nicely by Y column index if given
            V_anchor = V_k.copy()
            if orient_idx is not None:
                for k in range(n_lv):
                    if k == 0 and np.sign(V_anchor[orient_idx, 0]) != np.sign(orient_sign):
                        V_anchor[:, 0] *= -1.0
        U_al, V_al, cs = align_uv_to_anchor(U_k, V_k, V_anchor, mode=align_mode)
        cos_sims[si] = cs

        lx_te = Xte @ U_al
        ly_te = Yte @ V_al
        Lx_oof_sum[te] += lx_te
        Ly_oof_sum[te] += ly_te
        oof_cnt[te] += 1.0

        ri, fi = divmod(si, n_splits)
        for k in range(n_lv):
            fold_r[ri, fi, k] = (stats.pearsonr(lx_te[:, k], ly_te[:, k])[0]
                                 if (np.std(lx_te[:, k]) > 1e-12 and np.std(ly_te[:, k]) > 1e-12) else 0.0)

        if X_proj_raw is not None:
            Xp = u10.apply_combat(X_proj_raw, batch_proj, bio_proj, cb)
            Xp = core.apply_deconfound(Xp, bio_proj, mx)
            Lx_proj_sum += Xp @ U_al

    assert np.all(oof_cnt == n_repeats)
    Lx_oof = Lx_oof_sum / oof_cnt[:, None]
    Ly_oof = Ly_oof_sum / oof_cnt[:, None]
    Lx_proj = Lx_proj_sum / len(splits) if X_proj_raw is not None else None
    stats_d = summarize_fold_r(fold_r)
    stats_d["cos_sim_mean"] = cos_sims.mean(axis=0)
    stats_d["Lx_oof"] = Lx_oof
    stats_d["Ly_oof"] = Ly_oof
    stats_d["Lx_proj"] = Lx_proj
    stats_d["fold_r"] = fold_r
    stats_d["V_anchor"] = V_anchor

    # Fast exact permutation null CV (cached 10-rep ComBat splits)
    if n_perm_cv > 0:
        rng = np.random.default_rng(seed)
        n_cache = 10
        cache = []
        for ri in range(n_cache):
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 2000 + ri)
            rf = []
            for tr, te in skf.split(X_raw, strat_labels):
                cb = u10.fit_combat(X_raw[tr], batch[tr], bio_cov[tr])
                Xtr = core.apply_deconfound(u10.apply_combat(X_raw[tr], batch[tr], bio_cov[tr], cb),
                                            bio_cov[tr], core.fit_deconfound(u10.apply_combat(X_raw[tr], batch[tr], bio_cov[tr], cb), bio_cov[tr]))
                mx = core.fit_deconfound(u10.apply_combat(X_raw[tr], batch[tr], bio_cov[tr], cb), bio_cov[tr])
                Xte = core.apply_deconfound(u10.apply_combat(X_raw[te], batch[te], bio_cov[te], cb), bio_cov[te], mx)
                rf.append((tr, te, Xtr, Xte))
            cache.append(rf)
        null_means = np.empty((n_perm_cv, n_lv), dtype=np.float64)
        for pi in range(n_perm_cv):
            Yp = Y_raw[rng.permutation(n)]
            rf = cache[pi % n_cache]
            rtp = np.empty((n_splits, n_lv), dtype=np.float64)
            for fi, (tr, te, Xtr, Xte) in enumerate(rf):
                my = core.fit_deconfound(Yp[tr], Y_cov[tr])
                Ytr = core.apply_deconfound(Yp[tr], Y_cov[tr], my)
                Yte = core.apply_deconfound(Yp[te], Y_cov[te], my)
                R = (Xtr.T @ Ytr) / (len(tr) - 1)
                U, _, Vt = np.linalg.svd(R, full_matrices=False)
                lxt = Xte @ U[:, :n_lv]
                lyt = Yte @ Vt.T[:, :n_lv]
                for k in range(n_lv):
                    rtp[fi, k] = (stats.pearsonr(lxt[:, k], lyt[:, k])[0]
                                  if (np.std(lxt[:, k]) > 1e-12 and np.std(lyt[:, k]) > 1e-12) else 0.0)
            null_means[pi] = rtp.mean(axis=0)
        stats_d["p_cv"] = (1.0 + np.sum(null_means >= stats_d["mean_r"][None, :], axis=0)) / (n_perm_cv + 1.0)
    return stats_d


def run_cv_oof_multiblock(blocks_sub: dict, bio_sub: dict, batch_sub: np.ndarray,
                          Y_sub: np.ndarray, y_cov_sub: np.ndarray, strat_labels: np.ndarray,
                          mod_names: list[str], y_slices: dict, y_mode: str,
                          blocks_proj: dict | None = None, bio_proj: dict | None = None,
                          batch_proj: np.ndarray | None = None,
                          n_lv_eval: int = 4, n_perm_cv: int = 200,
                          align_mode: str = "sign", seed: int = SEED) -> dict:
    n = len(Y_sub)
    all_idx = np.arange(n)
    n_lv = min(n_lv_eval, Y_sub.shape[1])
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    splits = list(rskf.split(all_idx, strat_labels))

    fold_r = np.empty((N_REPEATS, N_SPLITS, n_lv), dtype=np.float64)
    Lx_oof_sum = np.zeros((n, n_lv), dtype=np.float64)
    Ly_oof_sum = np.zeros((n, n_lv), dtype=np.float64)
    Lx_proj_sum = np.zeros((len(batch_proj), n_lv), dtype=np.float64) if batch_proj is not None else None
    V_anchor = None
    cos_sims = np.empty((len(splits), n_lv), dtype=np.float64)

    for si, (tr, te) in enumerate(splits):
        Xtr, xmods, _ = o12.fit_transform_x_blocks(blocks_sub, bio_sub, batch_sub, tr, mod_names)
        Xte = o12.transform_x_blocks(blocks_sub, bio_sub, batch_sub, te, mod_names, xmods)
        Ytr, ymod = o12.fit_transform_y(Y_sub, y_cov_sub, tr, y_slices, y_mode)
        Yte = o12.transform_y(Y_sub, y_cov_sub, te, ymod)

        R = (Xtr.T @ Ytr) / (len(tr) - 1)
        U, _, Vt = np.linalg.svd(R, full_matrices=False)
        U_k, V_k = U[:, :n_lv], Vt.T[:, :n_lv]
        if V_anchor is None:
            V_anchor = V_k.copy()
        U_al, V_al, cs = align_uv_to_anchor(U_k, V_k, V_anchor, mode=align_mode)
        cos_sims[si] = cs

        lxt, lyt = Xte @ U_al, Yte @ V_al
        Lx_oof_sum[te] += lxt
        Ly_oof_sum[te] += lyt
        ri, fi = divmod(si, N_SPLITS)
        for k in range(n_lv):
            fold_r[ri, fi, k] = (stats.pearsonr(lxt[:, k], lyt[:, k])[0]
                                 if (np.std(lxt[:, k]) > 1e-12 and np.std(lyt[:, k]) > 1e-12) else 0.0)

        if batch_proj is not None:
            Xp = o12.transform_x_blocks(blocks_proj, bio_proj, batch_proj, np.arange(len(batch_proj)), mod_names, xmods)
            Lx_proj_sum += Xp @ U_al

    stats_d = summarize_fold_r(fold_r)
    stats_d["cos_sim_mean"] = cos_sims.mean(axis=0)
    stats_d["Lx_oof"] = Lx_oof_sum / N_REPEATS
    stats_d["Ly_oof"] = Ly_oof_sum / N_REPEATS
    stats_d["Lx_proj"] = Lx_proj_sum / len(splits) if batch_proj is not None else None
    stats_d["fold_r"] = fold_r

    if n_perm_cv > 0:
        rng = np.random.default_rng(seed)
        n_cache = 10
        cache = []
        for ri in range(n_cache):
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed + 3000 + ri)
            rf = []
            for tr, te in skf.split(all_idx, strat_labels):
                Xtr, xmods, _ = o12.fit_transform_x_blocks(blocks_sub, bio_sub, batch_sub, tr, mod_names)
                Xte = o12.transform_x_blocks(blocks_sub, bio_sub, batch_sub, te, mod_names, xmods)
                rf.append((tr, te, Xtr, Xte))
            cache.append(rf)
        null_means = np.empty((n_perm_cv, n_lv), dtype=np.float64)
        for pi in range(n_perm_cv):
            Yp = Y_sub[rng.permutation(n)]
            rf = cache[pi % n_cache]
            rtp = np.empty((N_SPLITS, n_lv), dtype=np.float64)
            for fi, (tr, te, Xtr, Xte) in enumerate(rf):
                Ytr, ymod = o12.fit_transform_y(Yp, y_cov_sub, tr, y_slices, y_mode)
                Yte = o12.transform_y(Yp, y_cov_sub, te, ymod)
                R = (Xtr.T @ Ytr) / (len(tr) - 1)
                U, _, Vt = np.linalg.svd(R, full_matrices=False)
                lxt, lyt = Xte @ U[:, :n_lv], Yte @ Vt.T[:, :n_lv]
                for k in range(n_lv):
                    rtp[fi, k] = (stats.pearsonr(lxt[:, k], lyt[:, k])[0]
                                  if (np.std(lxt[:, k]) > 1e-12 and np.std(lyt[:, k]) > 1e-12) else 0.0)
            null_means[pi] = rtp.mean(axis=0)
        stats_d["p_cv"] = (1.0 + np.sum(null_means >= stats_d["mean_r"][None, :], axis=0)) / (n_perm_cv + 1.0)
    return stats_d


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1))
    return float((b.mean() - a.mean()) / (sp + 1e-12))


def freedman_lane_interaction(y: np.ndarray, adhd: np.ndarray, bd: np.ndarray,
                              cov: np.ndarray, n_perm: int = 5000, seed: int = SEED) -> dict:
    """Formal 2x2 OLS interaction test with Freedman-Lane residual permutation + bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    inter = adhd * bd
    X_red = sm.add_constant(np.column_stack([adhd, bd, cov]))
    X_full = sm.add_constant(np.column_stack([adhd, bd, inter, cov]))

    m_full = sm.OLS(y, X_full).fit()
    b_a = float(m_full.params[1])
    b_b = float(m_full.params[2])
    b_ab = float(m_full.params[3])
    t_ab = float(m_full.tvalues[3])
    p_ab = float(m_full.pvalues[3])

    # Freedman-Lane permutation of the interaction term
    m_red = sm.OLS(y, X_red).fit()
    y_hat = m_red.fittedvalues
    resid = m_red.resid
    # Precompute projection matrix for t-stat speed
    Q, _ = np.linalg.qr(X_full)
    c = np.zeros(X_full.shape[1])
    c[3] = 1.0
    XtX_inv = np.linalg.inv(X_full.T @ X_full)
    se_fac = np.sqrt(XtX_inv[3, 3])
    dof = len(y) - X_full.shape[1]
    t_perm = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        yp = y_hat + resid[rng.permutation(len(y))]
        beta = XtX_inv @ (X_full.T @ yp)
        rss = np.sum((yp - X_full @ beta) ** 2)
        se = np.sqrt((rss / dof)) * se_fac
        t_perm[i] = beta[3] / (se + 1e-12)
    p_perm = float((1.0 + np.sum(np.abs(t_perm) >= abs(t_ab))) / (n_perm + 1.0))

    # Bootstrap 95% CI for beta_AB (stratified by 2x2 cell)
    cell = adhd.astype(int) * 2 + bd.astype(int)
    strata = [np.flatnonzero(cell == c_id) for c_id in np.unique(cell)]
    b_boot = np.empty(2000, dtype=np.float64)
    for b in range(2000):
        idx_b = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        try:
            b_boot[b] = np.linalg.lstsq(X_full[idx_b], y[idx_b], rcond=None)[0][3]
        except Exception:
            b_boot[b] = np.nan
    ci_lo, ci_hi = np.nanpercentile(b_boot, [2.5, 97.5])
    return {
        "n": len(y), "beta_A": b_a, "beta_B": b_b, "beta_AB": b_ab,
        "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
        "t_AB": t_ab, "p_param": p_ab, "p_perm_FL": p_perm,
    }


def main():
    t0 = time.time()
    print("=== Loading cohorts, imaging blocks, SCID & item-level phenotypes ===")
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    scid_raw = pd.read_csv(os.path.join(PHENO_DIR, "scid.tsv"), sep="\t")

    pids_st = list(st_npz["participant_ids"])
    pids_fc = list(fc_npz["participant_ids"])
    st_pos = {p: i for i, p in enumerate(pids_st)}
    st_idx_for_fc = np.array([st_pos[p] for p in pids_fc], dtype=int)

    df_st = sc_df.set_index("participant_id").loc[pids_st].reset_index()
    df_fc = sc_df.set_index("participant_id").loc[pids_fc].reset_index()
    scid_st = scid_mod.build_scid_matrices(df_st)
    scid_fc = scid_mod.build_scid_matrices(df_fc)

    # ------------------------------------------------------------------
    # P0-1: SCID & Strict DSM-IV MDD Audit
    # ------------------------------------------------------------------
    print("\n--- [P0-1] SCID & Strict MDD Audit ---")
    dx_cols = [f"scid_dx{i}" for i in range(1, 9)]
    def add_strict_dep_flags(df_in):
        mm = df_in[["participant_id", "diagnosis", "scid_group5", "scid_mdd_lifetime"]].merge(
            scid_raw[["participant_id"] + dx_cols], on="participant_id", how="left"
        )
        def has_any(row, pats):
            return int(any(isinstance(row[c], str) and any(p in row[c] for p in pats) for c in dx_cols))
        mm["strict_MDD_296"] = mm.apply(lambda r: has_any(r, ("296.2", "296.3")), axis=1)
        mm["dep_NOS_311"] = mm.apply(lambda r: has_any(r, ("311",)), axis=1)
        mm["dysthymia_3004"] = mm.apply(lambda r: has_any(r, ("300.4",)), axis=1)
        return mm

    audit_rows = []
    for cname, d_in, sm_in in [("Structural_N265", df_st, scid_st), ("rsfMRI_N199", df_fc, scid_fc)]:
        mm = add_strict_dep_flags(d_in)
        mm["SCID_ADHD"] = sm_in["SCID_ADHD"].values
        mm["SCID_Schizoaffective"] = sm_in["SCID_Schizoaffective"].values
        mm["SCID_Pure_SCHZ"] = sm_in["SCID_Pure_SCHZ"].values
        for g in ["CONTROL", "ADHD", "BIPOLAR", "SCHZ"]:
            sub = mm[mm["diagnosis"] == g]
            audit_rows.append({
                "cohort": cname, "recruitment_dx": g, "N": len(sub),
                "SCID_ADHD_n": int(sub["SCID_ADHD"].sum()),
                "SCID_ADHD_pct": round(100 * sub["SCID_ADHD"].mean(), 1),
                "SCID_Schizoaff_n": int(sub["SCID_Schizoaffective"].sum()),
                "Non_SA_SCHZ_n": int(sub["SCID_Pure_SCHZ"].sum()),
                "old_lifetime_dep_n": int(sub["scid_mdd_lifetime"].sum()),
                "strict_MDD_296_n": int(sub["strict_MDD_296"].sum()),
                "dep_NOS_311_n": int(sub["dep_NOS_311"].sum()),
                "dysthymia_3004_n": int(sub["dysthymia_3004"].sum()),
            })
        # Write cohort flag directly for revised Table 1
        d_in["strict_MDD_296"] = mm["strict_MDD_296"].values
        d_in["any_dep_disorder"] = mm["scid_mdd_lifetime"].values
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(os.path.join(REV_DIR, "p0_scid_mdd_audit.csv"), index=False)
    print(audit_df.to_string(index=False))

    # ------------------------------------------------------------------
    # P0-2 & P0-3: Raw-Fold CV Audit + Mathematical Bound + Leak-Free OOF + FDR
    # ------------------------------------------------------------------
    print("\n--- [P0-2/3] Raw-Fold CV Audit (sd_fold vs sd_repeat) + BH-FDR ---")
    # Compute BH-FDR across existing full discovery catalogs
    bm_s = pd.read_csv(os.path.join(U_TABLES, "master_3tier_benchmark.csv"))
    bm_o = pd.read_csv(os.path.join(OMNI_DIR, "omnibus_benchmark.csv"))
    _, bm_s["p_perm_fdr_125"], _, _ = multipletests(bm_s["p_perm"], method="fdr_bh")
    _, bm_s["p_cv_fdr_125"], _, _ = multipletests(bm_s["cv_p_perm"], method="fdr_bh")
    _, bm_o["p_perm_fdr_36"], _, _ = multipletests(bm_o["p_perm"], method="fdr_bh")
    _, bm_o["p_cv_fdr_36"], _, _ = multipletests(bm_o["cv_p_perm"], method="fdr_bh")
    bm_s.to_csv(os.path.join(REV_DIR, "p0_singlemod_125_fdr.csv"), index=False)
    bm_o.to_csv(os.path.join(REV_DIR, "p0_omnibus_36_fdr.csv"), index=False)
    print(f"  Single-mod 125 LVs: p_perm_FDR<0.05 = {int((bm_s['p_perm_fdr_125']<0.05).sum())}, p_cv_FDR<0.05 = {int((bm_s['p_cv_fdr_125']<0.05).sum())}")
    print(f"  Omnibus     36 LVs: p_perm_FDR<0.05 = {int((bm_o['p_perm_fdr_36']<0.05).sum())}, p_cv_FDR<0.05 = {int((bm_o['p_cv_fdr_36']<0.05).sum())}")

    # Run raw-fold CV audit + OOF for all 8 core single-modality models (+ T3_Clin16 rsFC)
    mod_data = {
        "rsFC_Net36":    (fc_npz["fc_net_gsr"].astype(np.float64), df_fc, scid_fc, ["age", "gender_M", "mean_fd"]),
        "rsFC_Par6216":  (fc_npz["fc_parcel_gsr"].astype(np.float64), df_fc, scid_fc, ["age", "gender_M", "mean_fd"]),
        "Morph_150":     (st_npz["morph_150"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
        "MIND_Deg68":    (md_npz["mind_degree"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
        "MIND_Edge2278": (md_npz["mind_edges"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
    }
    core_specs = [
        ("T3_AB14",      "Morph_150",     1, "ab",   "df",   CLIN6_COLS + SR8_COLS, True,  150, 1, 1.0),
        ("T1_AB2_AB",    "Morph_150",     0, "ab",   "scid", AB2,                   True,  200, 1, 1.0),
        ("T3_AB14",      "MIND_Deg68",    1, "ab",   "df",   CLIN6_COLS + SR8_COLS, True,  200, 1, 1.0),
        ("T2_Clin8",     "rsFC_Net36",    0, "clin", "df",   CLIN8_COLS,            True,  200, 6, 1.0),
        ("T1_AB2_AB",    "rsFC_Par6216",  1, "ab",   "scid", AB2,                   True,  100, 0, 1.0),
        ("T2_AB6",       "MIND_Edge2278", 1, "ab",   "df",   CLIN6_COLS,            True,  100, 0, 1.0),
        ("T1_AB2_AB",    "MIND_Deg68",    0, "ab",   "scid", AB2,                   True,  200, 1, 1.0),
        ("T1_Core4_All", "Morph_150",     1, "all",  "scid", CORE4,                 False, 200, 3, 1.0),
    ]

    cv_audit_rows = []
    oof_store = {}
    for cfg, mod, lvi, coh_f, y_src, y_cols, do_hc, n_pcv, or_idx, or_sgn in core_specs:
        X_all, df_m, sc_m, bcols = mod_data[mod]
        bio_all = df_m[bcols].to_numpy(dtype=np.float64)
        bat_all = df_m["scanner_35426"].to_numpy(dtype=int)
        dx_all = df_m["diagnosis"].to_numpy()
        Y_all = (sc_m if y_src == "scid" else df_m)[y_cols].to_numpy(dtype=np.float64)

        if coh_f == "ab":
            idx = np.flatnonzero(df_m["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
        elif coh_f == "clin":
            idx = np.flatnonzero(df_m["is_clinical"].to_numpy() == 1)
        else:
            idx = np.arange(len(df_m))
        idx_hc = np.flatnonzero(dx_all == "CONTROL") if do_hc else None

        res_cv = run_cv_oof_single(
            X_all[idx], Y_all[idx], bat_all[idx], bio_all[idx], dx_all[idx],
            X_proj_raw=X_all[idx_hc] if do_hc else None,
            batch_proj=bat_all[idx_hc] if do_hc else None,
            bio_proj=bio_all[idx_hc] if do_hc else None,
            n_lv_eval=max(lvi + 1, 2), align_mode="sign",
            orient_idx=or_idx, orient_sign=or_sgn, n_perm_cv=n_pcv, seed=SEED,
        )
        oof_store[f"{cfg}__{mod}"] = {"idx": idx, "idx_hc": idx_hc, "df": df_m, "res": res_cv, "lvi": lvi}

        # Pull FDR values from bm_s
        br = bm_s[(bm_s["config"] == cfg) & (bm_s["modality"] == mod) & (bm_s["LV"] == f"LV{lvi+1}")].iloc[0]
        r_oof = float(stats.pearsonr(res_cv["Lx_oof"][:, lvi], res_cv["Ly_oof"][:, lvi])[0])
        cv_audit_rows.append({
            "config": cfg, "modality": mod, "LV": f"LV{lvi+1}", "N": len(idx),
            "r_in_orig": float(br["r_insample"]),
            "r_oof_subject": r_oof,
            "mean_r_200folds": float(res_cv["mean_r"][lvi]),
            "sd_fold_200": float(res_cv["sd_fold"][lvi]),
            "sd_repeat_40": float(res_cv["sd_repeat"][lvi]),
            "min_sd_bound": float(res_cv["min_sd_bound"][lvi]),
            "bound_ok": bool(res_cv["bound_ok"][lvi]),
            "frac_pos_folds_200": float(res_cv["frac_pos_folds"][lvi]),
            "frac_pos_repeats_40": float(res_cv["frac_pos_repeats"][lvi]),
            "cos_sim_V_align": float(res_cv["cos_sim_mean"][lvi]),
            "p_perm_orig": float(br["p_perm"]),
            "p_perm_fdr_125": float(br["p_perm_fdr_125"]),
            "p_cv_new": float(res_cv["p_cv"][lvi]),
            "p_cv_fdr_125_orig": float(br["p_cv_fdr_125"]),
        })
        print(f"  {cfg:12s} {mod:13s} LV{lvi+1}: mean={res_cv['mean_r'][lvi]:+.3f} sd_fold={res_cv['sd_fold'][lvi]:.3f} "
              f"(min={res_cv['min_sd_bound'][lvi]:.3f} OK) sd_rep={res_cv['sd_repeat'][lvi]:.3f} "
              f"%pos_f={100*res_cv['frac_pos_folds'][lvi]:.1f}% %pos_r={100*res_cv['frac_pos_repeats'][lvi]:.1f}% "
              f"r_OOF={r_oof:+.3f} p_cv={res_cv['p_cv'][lvi]:.4f}")

    cv_audit_df = pd.DataFrame(cv_audit_rows)
    cv_audit_df.to_csv(os.path.join(REV_DIR, "p0_cv_audit_and_fdr.csv"), index=False)

    # ------------------------------------------------------------------
    # P1-1: LEAVE-COMORBID-GROUP-OUT (LCGO) PROJECTION — THE DECISIVE TEST
    # ------------------------------------------------------------------
    print("\n--- [P1-1] Leave-Comorbid-Group-Out (LCGO) Projection ---")
    lcgo_rows = []
    lcgo_pair_rows = []
    lcgo_store = {}

    def record_lcgo(exp_id, mod_name, lvi, df_m, idx_tr, idx_unseen, res_lcgo, lv_label):
        # Cross-fitted OOF for training subjects; 200-fold ensemble projection for unseen BD+ADHD & CONTROL
        lx_tr = res_lcgo["Lx_oof"][:, lvi]
        lx_un = res_lcgo["Lx_proj"][:, lvi]
        # Orient sign nicely so BD-only > ADHD (structural diff) or higher symptom = positive
        all_lx = np.concatenate([lx_tr, lx_un])
        all_g5 = np.concatenate([df_m.iloc[idx_tr]["scid_group5"].to_numpy(),
                                 df_m.iloc[idx_unseen]["scid_group5"].to_numpy()])
        all_st = np.concatenate([df_m.iloc[idx_tr]["scid_adhd_status"].astype(str).to_numpy(),
                                 df_m.iloc[idx_unseen]["scid_adhd_status"].astype(str).to_numpy()])
        all_pids = np.concatenate([df_m.iloc[idx_tr]["participant_id"].to_numpy(),
                                   df_m.iloc[idx_unseen]["participant_id"].to_numpy()])
        # Standardize across all evaluated subjects
        z = (all_lx - all_lx.mean()) / (all_lx.std(ddof=0) + 1e-12)
        if "Diff" in lv_label and z[all_g5 == "BP-only"].mean() < z[all_g5 == "ADHD"].mean():
            z = -z
            lx_tr, lx_un = -lx_tr, -lx_un
        elif "Act" in lv_label and z[all_g5 == "BP+ADHD"].mean() < z[all_g5 == "CONTROL"].mean():
            # Orient by positive correlation with Y_oof (clinician activation), NOT BD+ADHD mean!
            pass
        if "Act" in lv_label:
            ly_tr = res_lcgo["Ly_oof"][:, lvi]
            if stats.pearsonr(lx_tr, ly_tr)[0] < 0:
                z = -z
                lx_tr, lx_un = -lx_tr, -lx_un

        lcgo_store[exp_id] = {"pids": all_pids, "g5": all_g5, "status": all_st, "z": z, "raw": all_lx}

        def grp_ci(vals):
            if len(vals) < 2:
                return np.nan, np.nan, np.nan, np.nan
            rng_b = np.random.default_rng(SEED)
            bs = [rng_b.choice(vals, len(vals), replace=True).mean() for _ in range(2000)]
            return float(vals.mean()), float(vals.std(ddof=1)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

        row = {"experiment": exp_id, "modality": mod_name, "LV": f"LV{lvi+1}", "role": lv_label,
               "n_train": len(idx_tr), "cv_mean_r": float(res_lcgo["mean_r"][lvi]),
               "cv_sd_fold": float(res_lcgo["sd_fold"][lvi]), "cv_p": float(res_lcgo["p_cv"][lvi])}
        for g in GROUP5_ORDER:
            v = z[all_g5 == g]
            if len(v) > 0:
                mu, sd, lo, hi = grp_ci(v)
                row[f"{g}_n"] = len(v)
                row[f"{g}_mean"] = mu
                row[f"{g}_sd"] = sd
                row[f"{g}_ci_lo"] = lo
                row[f"{g}_ci_hi"] = hi
        # BD+ADHD Current vs Past
        bpa_cur = z[(all_g5 == "BP+ADHD") & (all_st == "Current")]
        bpa_pst = z[(all_g5 == "BP+ADHD") & (all_st == "Past")]
        row["BP+ADHD_cur_n"] = len(bpa_cur)
        row["BP+ADHD_cur_mean"] = float(bpa_cur.mean()) if len(bpa_cur) else np.nan
        row["BP+ADHD_past_n"] = len(bpa_pst)
        row["BP+ADHD_past_mean"] = float(bpa_pst.mean()) if len(bpa_pst) else np.nan

        # Exact normalized intermediate index for structural diff: (BD+ADHD - ADHD) / (BD - ADHD)
        if "ADHD" in all_g5 and "BP-only" in all_g5 and "BP+ADHD" in all_g5:
            m_a, m_b, m_ab = z[all_g5 == "ADHD"].mean(), z[all_g5 == "BP-only"].mean(), z[all_g5 == "BP+ADHD"].mean()
            row["intermed_ratio"] = float((m_ab - m_a) / (m_b - m_a + 1e-12))
        lcgo_rows.append(row)

        # Pairwise Welch t + Mann-Whitney U + BH-FDR
        present = [g for g in GROUP5_ORDER if np.sum(all_g5 == g) > 0]
        ps, tmp_p = [], []
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                g1, g2 = present[i], present[j]
                a, b = z[all_g5 == g1], z[all_g5 == g2]
                t_s, p_t = stats.ttest_ind(a, b, equal_var=False)
                u_s, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
                d = cohens_d(a, b)
                ps.append(p_t)
                tmp_p.append((g1, g2, d, float(t_s), float(p_t), float(p_u)))
        _, pfdr, _, _ = multipletests(ps, method="fdr_bh")
        for (g1, g2, d, ts, pt, pu), pf in zip(tmp_p, pfdr):
            lcgo_pair_rows.append({
                "experiment": exp_id, "role": lv_label, "group1": g1, "group2": g2,
                "cohens_d": d, "welch_t": ts, "p_welch": pt, "p_mwu": pu, "p_fdr": float(pf),
            })

        print(f"  [{exp_id}] N_tr={len(idx_tr)} CV={res_lcgo['mean_r'][lvi]:+.3f}±{res_lcgo['sd_fold'][lvi]:.3f}(p={res_lcgo['p_cv'][lvi]:.4f}) | "
              + " | ".join([f"{g}={row[f'{g}_mean']:+.2f}" for g in present])
              + f" [Cur={row['BP+ADHD_cur_mean']:+.2f}, Past={row['BP+ADHD_past_mean']:+.2f}]")

    # LCGO-A1: Morph_150 Structural Differentiation (train ADHD 41 + BD-only 31 = 72; project unseen BD+ADHD 18 + HC 125)
    idx_a_tr = np.flatnonzero(df_st["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy())
    idx_a_un = np.flatnonzero(df_st["scid_group5"].isin(["BP+ADHD", "CONTROL"]).to_numpy())
    Y_bin_st = (df_st["scid_group5"].to_numpy() == "BP-only").astype(np.float64)[:, None]
    bio_st = df_st[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64)
    bat_st = df_st["scanner_35426"].to_numpy(dtype=int)
    dx_st = df_st["scid_group5"].to_numpy()

    res_lcgo_a1 = run_cv_oof_single(
        st_npz["morph_150"].astype(np.float64)[idx_a_tr], Y_bin_st[idx_a_tr],
        bat_st[idx_a_tr], bio_st[idx_a_tr], dx_st[idx_a_tr],
        X_proj_raw=st_npz["morph_150"].astype(np.float64)[idx_a_un],
        batch_proj=bat_st[idx_a_un], bio_proj=bio_st[idx_a_un],
        n_lv_eval=1, align_mode="sign", orient_idx=0, orient_sign=1.0, n_perm_cv=200, seed=SEED,
    )
    record_lcgo("LCGO_A1_Morph_Diff", "Morph_150", 0, df_st, idx_a_tr, idx_a_un, res_lcgo_a1, "Struct_Diff")

    # LCGO-A2: MIND_Deg68 Structural Differentiation
    res_lcgo_a2 = run_cv_oof_single(
        md_npz["mind_degree"].astype(np.float64)[idx_a_tr], Y_bin_st[idx_a_tr],
        bat_st[idx_a_tr], bio_st[idx_a_tr], dx_st[idx_a_tr],
        X_proj_raw=md_npz["mind_degree"].astype(np.float64)[idx_a_un],
        batch_proj=bat_st[idx_a_un], bio_proj=bio_st[idx_a_un],
        n_lv_eval=1, align_mode="sign", orient_idx=0, orient_sign=1.0, n_perm_cv=200, seed=SEED,
    )
    record_lcgo("LCGO_A2_MIND_Diff", "MIND_Deg68", 0, df_st, idx_a_tr, idx_a_un, res_lcgo_a2, "Struct_Diff")

    # LCGO-B1: rsFC_Net36 Functional Activation (train ADHD 34 + BD-only 25 + SCHZ 27 = 86; project unseen BD+ADHD 12 + HC 101)
    idx_b1_tr = np.flatnonzero(df_fc["scid_group5"].isin(["ADHD", "BP-only", "SCHZ"]).to_numpy())
    idx_b1_un = np.flatnonzero(df_fc["scid_group5"].isin(["BP+ADHD", "CONTROL"]).to_numpy())
    bio_fc = df_fc[["age", "gender_M", "mean_fd"]].to_numpy(dtype=np.float64)
    bat_fc = df_fc["scanner_35426"].to_numpy(dtype=int)
    dx_fc = df_fc["scid_group5"].to_numpy()
    Y_c8 = df_fc[CLIN8_COLS].to_numpy(dtype=np.float64)
    res_lcgo_b1 = run_cv_oof_single(
        fc_npz["fc_net_gsr"].astype(np.float64)[idx_b1_tr], Y_c8[idx_b1_tr],
        bat_fc[idx_b1_tr], bio_fc[idx_b1_tr], dx_fc[idx_b1_tr],
        X_proj_raw=fc_npz["fc_net_gsr"].astype(np.float64)[idx_b1_un],
        batch_proj=bat_fc[idx_b1_un], bio_proj=bio_fc[idx_b1_un],
        n_lv_eval=2, align_mode="sign", orient_idx=6, orient_sign=1.0, n_perm_cv=200, seed=SEED,
    )
    record_lcgo("LCGO_B1_rsFC_Clin8_Act", "rsFC_Net36", 0, df_fc, idx_b1_tr, idx_b1_un, res_lcgo_b1, "Func_Act")

    # LCGO-B2: rsFC_Net36 Functional Activation WITHOUT SCHZ (train ADHD 34 + BD-only 25 = 59)
    idx_b2_tr = np.flatnonzero(df_fc["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy())
    idx_b2_un = np.flatnonzero(df_fc["scid_group5"].isin(["BP+ADHD", "CONTROL"]).to_numpy())
    Y_c6 = df_fc[CLIN6_COLS].to_numpy(dtype=np.float64)
    res_lcgo_b2 = run_cv_oof_single(
        fc_npz["fc_net_gsr"].astype(np.float64)[idx_b2_tr], Y_c6[idx_b2_tr],
        bat_fc[idx_b2_tr], bio_fc[idx_b2_tr], dx_fc[idx_b2_tr],
        X_proj_raw=fc_npz["fc_net_gsr"].astype(np.float64)[idx_b2_un],
        batch_proj=bat_fc[idx_b2_un], bio_proj=bio_fc[idx_b2_un],
        n_lv_eval=2, align_mode="sign", orient_idx=4, orient_sign=1.0, n_perm_cv=200, seed=SEED,
    )
    record_lcgo("LCGO_B2_rsFC_Clin6_AB_Act", "rsFC_Net36", 0, df_fc, idx_b2_tr, idx_b2_un, res_lcgo_b2, "Func_Act")

    # LCGO-C: Omni3 Multiblock trained ONLY on ADHD 34 + BD-only 25 = 59; project unseen BD+ADHD 12 + HC 101
    MOD3 = ["rsFC_Net36", "Morph_150", "MIND_Deg68"]
    blocks_ov = {
        "rsFC_Net36": fc_npz["fc_net_gsr"].astype(np.float64),
        "rsFC_Par6216": fc_npz["fc_parcel_gsr"].astype(np.float64),
        "Morph_150": st_npz["morph_150"][st_idx_for_fc].astype(np.float64),
        "MIND_Deg68": md_npz["mind_degree"][st_idx_for_fc].astype(np.float64),
        "MIND_Edge2278": md_npz["mind_edges"][st_idx_for_fc].astype(np.float64),
    }
    bio_ov = {
        "rsFC_Net36": bio_fc, "rsFC_Par6216": bio_fc,
        "Morph_150": df_fc[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64),
        "MIND_Deg68": df_fc[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64),
        "MIND_Edge2278": df_fc[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64),
    }
    ycov_ov = df_fc[Y_COV_COLS].to_numpy(dtype=np.float64)
    Y_omni_ab = np.hstack([scid_fc[AB2].to_numpy(dtype=np.float64),
                           df_fc[CLIN6_COLS].to_numpy(dtype=np.float64),
                           df_fc[SR8_COLS].to_numpy(dtype=np.float64)])
    y_slices_ab = {"SCID": (0, 2), "Clinician": (2, 8), "Self-Report": (8, 16)}

    # Note: inside ADHD+BD-only (59), SCID_ADHD + SCID_Bipolar = 1 so binary diff is exact
    res_lcgo_c_std = run_cv_oof_multiblock(
        {m: blocks_ov[m][idx_b2_tr] for m in MOD3}, {m: bio_ov[m][idx_b2_tr] for m in MOD3},
        bat_fc[idx_b2_tr], Y_omni_ab[idx_b2_tr], ycov_ov[idx_b2_tr], dx_fc[idx_b2_tr],
        MOD3, y_slices_ab, "std",
        blocks_proj={m: blocks_ov[m][idx_b2_un] for m in MOD3},
        bio_proj={m: bio_ov[m][idx_b2_un] for m in MOD3}, batch_proj=bat_fc[idx_b2_un],
        n_lv_eval=3, n_perm_cv=200, align_mode="sign", seed=SEED,
    )
    record_lcgo("LCGO_C_Omni3_Ystd_LV1", "Omni3", 0, df_fc, idx_b2_tr, idx_b2_un, res_lcgo_c_std, "Struct_Diff")
    record_lcgo("LCGO_C_Omni3_Ystd_LV2", "Omni3", 1, df_fc, idx_b2_tr, idx_b2_un, res_lcgo_c_std, "Func_Act")

    pd.DataFrame(lcgo_rows).to_csv(os.path.join(REV_DIR, "p1_lcgo_results.csv"), index=False)
    pd.DataFrame(lcgo_pair_rows).to_csv(os.path.join(REV_DIR, "p1_lcgo_pairwise.csv"), index=False)

    # Save common N=172 (CONTROL 101 + ADHD 34 + BD-only 25 + BD+ADHD 12) 2D coordinates for Figure 4!
    s_a1 = pd.Series(lcgo_store["LCGO_A1_Morph_Diff"]["z"], index=lcgo_store["LCGO_A1_Morph_Diff"]["pids"], name="LCGO_Morph_Diff_z")
    s_a2 = pd.Series(lcgo_store["LCGO_A2_MIND_Diff"]["z"], index=lcgo_store["LCGO_A2_MIND_Diff"]["pids"], name="LCGO_MIND_Diff_z")
    s_b1 = pd.Series(lcgo_store["LCGO_B1_rsFC_Clin8_Act"]["z"], index=lcgo_store["LCGO_B1_rsFC_Clin8_Act"]["pids"], name="LCGO_rsFC_Clin8_Act_z")
    s_b2 = pd.Series(lcgo_store["LCGO_B2_rsFC_Clin6_AB_Act"]["z"], index=lcgo_store["LCGO_B2_rsFC_Clin6_AB_Act"]["pids"], name="LCGO_rsFC_Clin6_Act_z")
    s_c2 = pd.Series(lcgo_store["LCGO_C_Omni3_Ystd_LV2"]["z"], index=lcgo_store["LCGO_C_Omni3_Ystd_LV2"]["pids"], name="LCGO_Omni3_Act_z")
    coords_df = pd.concat([s_a1, s_a2, s_b1, s_b2, s_c2], axis=1).reset_index().rename(columns={"index": "participant_id"})
    coords_df = coords_df.merge(
        df_fc[["participant_id", "scid_group5", "scid_adhd_status", "age", "gender_M", "scanner_35426", "mean_fd", "eTIV_L", "med_any_psychotropic", "med_lithium"]],
        on="participant_id", how="inner"
    )
    coords_df.to_csv(os.path.join(REV_DIR, "p1_lcgo_2d_coords_n172.csv"), index=False)
    ov71 = coords_df[coords_df["scid_group5"].isin(["ADHD", "BP-only", "BP+ADHD"])]
    r_2d_71, p_2d_71 = stats.pearsonr(ov71["LCGO_Morph_Diff_z"], ov71["LCGO_rsFC_Clin8_Act_z"])
    print(f"  Common N=71 LCGO 2D correlation r(Morph_Diff, rsFC_Act) = {r_2d_71:+.3f} (p={p_2d_71:.4f})")

    # ------------------------------------------------------------------
    # P1-2: Formal 2x2 Interaction (beta_AB) Test on Leak-Free Scores
    # ------------------------------------------------------------------
    print("\n--- [P1-2] Formal 2x2 Interaction (beta_AB) Freedman-Lane Tests ---")
    inter_rows = []
    # Build OOF+HC dataframes for T3_AB14 Morph_150 LV2 and MIND_Deg68 LV2
    def get_oof_all(key, lvi):
        d = oof_store[key]
        pids = np.concatenate([d["df"].iloc[d["idx"]]["participant_id"].to_numpy(),
                               d["df"].iloc[d["idx_hc"]]["participant_id"].to_numpy()])
        vals = np.concatenate([d["res"]["Lx_oof"][:, lvi], d["res"]["Lx_proj"][:, lvi]])
        # Orient positively with Ly_oof
        if stats.pearsonr(d["res"]["Lx_oof"][:, lvi], d["res"]["Ly_oof"][:, lvi])[0] < 0:
            vals = -vals
        z = (vals - vals.mean()) / (vals.std(ddof=0) + 1e-12)
        return pd.Series(z, index=pids)

    t3_morph_s = get_oof_all("T3_AB14__Morph_150", 1)
    t3_mind_s = get_oof_all("T3_AB14__MIND_Deg68", 1)

    inter_tests = [
        ("LCGO_Morph_Diff_T1w215", pd.Series(lcgo_store["LCGO_A1_Morph_Diff"]["z"], index=lcgo_store["LCGO_A1_Morph_Diff"]["pids"]), df_st, ["age", "gender_M", "scanner_35426", "eTIV_L"]),
        ("LCGO_MIND_Diff_T1w215",  pd.Series(lcgo_store["LCGO_A2_MIND_Diff"]["z"], index=lcgo_store["LCGO_A2_MIND_Diff"]["pids"]), df_st, ["age", "gender_M", "scanner_35426", "eTIV_L"]),
        ("OOF_T3_Morph_Aff_215",   t3_morph_s, df_st, ["age", "gender_M", "scanner_35426", "eTIV_L"]),
        ("OOF_T3_MIND_Aff_215",    t3_mind_s, df_st, ["age", "gender_M", "scanner_35426", "eTIV_L"]),
        ("LCGO_Morph_Diff_Com172", pd.Series(lcgo_store["LCGO_A1_Morph_Diff"]["z"], index=lcgo_store["LCGO_A1_Morph_Diff"]["pids"]), df_fc, ["age", "gender_M", "scanner_35426", "eTIV_L"]),
        ("LCGO_rsFC_Clin8_172",    pd.Series(lcgo_store["LCGO_B1_rsFC_Clin8_Act"]["z"], index=lcgo_store["LCGO_B1_rsFC_Clin8_Act"]["pids"]), df_fc, ["age", "gender_M", "scanner_35426", "mean_fd"]),
        ("LCGO_rsFC_Clin6_172",    pd.Series(lcgo_store["LCGO_B2_rsFC_Clin6_AB_Act"]["z"], index=lcgo_store["LCGO_B2_rsFC_Clin6_AB_Act"]["pids"]), df_fc, ["age", "gender_M", "scanner_35426", "mean_fd"]),
        ("LCGO_Omni3_Act_172",     pd.Series(lcgo_store["LCGO_C_Omni3_Ystd_LV2"]["z"], index=lcgo_store["LCGO_C_Omni3_Ystd_LV2"]["pids"]), df_fc, ["age", "gender_M", "scanner_35426", "mean_fd", "eTIV_L"]),
    ]

    for label, ser, df_ref, ccols in inter_tests:
        mm = df_ref[df_ref["scid_group5"].isin(["CONTROL", "ADHD", "BP-only", "BP+ADHD"])][
            ["participant_id", "scid_group5", "scid_adhd_status"] + ccols
        ].merge(ser.rename("y").rename_axis("participant_id").reset_index(), on="participant_id", how="inner")
        adhd = mm["scid_group5"].isin(["ADHD", "BP+ADHD"]).astype(np.float64).to_numpy()
        bd = mm["scid_group5"].isin(["BP-only", "BP+ADHD"]).astype(np.float64).to_numpy()
        # Lifetime ADHD
        res_lt = freedman_lane_interaction(mm["y"].to_numpy(), adhd, bd, mm[ccols].to_numpy(dtype=np.float64), n_perm=5000, seed=SEED)
        res_lt.update({"score": label, "adhd_def": "Lifetime"})
        inter_rows.append(res_lt)
        # Current ADHD only (exclude Past BD+ADHD)
        mm_cur = mm[~((mm["scid_group5"] == "BP+ADHD") & (mm["scid_adhd_status"] == "Past"))]
        adhd_c = mm_cur["scid_group5"].isin(["ADHD", "BP+ADHD"]).astype(np.float64).to_numpy()
        bd_c = mm_cur["scid_group5"].isin(["BP-only", "BP+ADHD"]).astype(np.float64).to_numpy()
        res_cu = freedman_lane_interaction(mm_cur["y"].to_numpy(), adhd_c, bd_c, mm_cur[ccols].to_numpy(dtype=np.float64), n_perm=5000, seed=SEED)
        res_cu.update({"score": label, "adhd_def": "Current_only"})
        inter_rows.append(res_cu)
        print(f"  {label:24s} | Lifetime β_AB={res_lt['beta_AB']:+.3f} (t={res_lt['t_AB']:+.2f}, p_FL={res_lt['p_perm_FL']:.4f}) | "
              f"Current β_AB={res_cu['beta_AB']:+.3f} (p_FL={res_cu['p_perm_FL']:.4f})")
    pd.DataFrame(inter_rows).to_csv(os.path.join(REV_DIR, "p1_interaction_2x2.csv"), index=False)

    # ------------------------------------------------------------------
    # P1-3: Leak-Free OOF Sensitivity Re-Verification
    # ------------------------------------------------------------------
    print("\n--- [P1-3] Leak-Free OOF Sensitivity Verification ---")
    oof_sens_rows = []
    for key, pack in oof_store.items():
        lvi = pack["lvi"]
        d_sub = pack["df"].iloc[pack["idx"]].reset_index(drop=True)
        lx = pack["res"]["Lx_oof"][:, lvi]
        ly = pack["res"]["Ly_oof"][:, lvi]
        r_oof, p_oof = stats.pearsonr(lx, ly)
        # 4 meds + Li partial r
        med_cols = ["med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "med_stimulant", "med_lithium"]
        M = sm.add_constant(d_sub[med_cols].to_numpy(dtype=np.float64))
        pr, pp = stats.pearsonr(sm.OLS(lx, M).fit().resid, sm.OLS(ly, M).fit().resid)
        # Unmedicated clinical
        um = (d_sub["is_clinical"].to_numpy() == 1) & (d_sub["med_any_psychotropic"].to_numpy() == 0)
        ur, up = stats.pearsonr(lx[um], ly[um]) if um.sum() >= 10 else (np.nan, np.nan)
        # Within scanner
        b0 = d_sub["scanner_35426"].to_numpy() == 0
        b1 = ~b0
        r0 = float(stats.pearsonr(lx[b0], ly[b0])[0])
        r1 = float(stats.pearsonr(lx[b1], ly[b1])[0])
        # Within diagnosis (if applicable)
        wg = {}
        for g in ["ADHD", "BP-only", "BP+ADHD", "SCHZ"]:
            gm = d_sub["scid_group5"].to_numpy() == g
            if gm.sum() >= 10 and np.std(lx[gm]) > 1e-10 and np.std(ly[gm]) > 1e-10:
                wg[g] = float(stats.pearsonr(lx[gm], ly[gm])[0])
            else:
                wg[g] = np.nan
        # Lithium in BD
        bp = d_sub["scid_group5"].isin(["BP-only", "BP+ADHD"]).to_numpy()
        if bp.sum() >= 10 and d_sub.loc[bp, "med_lithium"].sum() >= 3:
            li1 = lx[bp & (d_sub["med_lithium"].to_numpy() == 1)]
            li0 = lx[bp & (d_sub["med_lithium"].to_numpy() == 0)]
            _, p_li = stats.ttest_ind(li1, li0, equal_var=False)
        else:
            p_li = np.nan
        # HC residual scanner
        if pack["idx_hc"] is not None:
            lxhc = pack["res"]["Lx_proj"][:, lvi]
            hcb = pack["df"].iloc[pack["idx_hc"]]["scanner_35426"].to_numpy()
            _, p_hc_sc = stats.ttest_ind(lxhc[hcb == 0], lxhc[hcb == 1], equal_var=False)
        else:
            hcm = d_sub["scid_group5"].to_numpy() == "CONTROL"
            hcb = d_sub["scanner_35426"].to_numpy()
            _, p_hc_sc = stats.ttest_ind(lx[hcm & (hcb == 0)], lx[hcm & (hcb == 1)], equal_var=False)

        oof_sens_rows.append({
            "model": key, "LV": f"LV{lvi+1}", "r_oof": float(r_oof), "p_oof": float(p_oof),
            "partial_r_med_li_oof": float(pr), "partial_p_med_li_oof": float(pp),
            "unmed_clin_N": int(um.sum()), "unmed_clin_r_oof": float(ur), "unmed_clin_p_oof": float(up),
            "r_oof_scan35343": r0, "r_oof_scan35426": r1,
            "r_oof_ADHD": wg["ADHD"], "r_oof_BPonly": wg["BP-only"],
            "r_oof_BPADHD": wg["BP+ADHD"], "r_oof_SCHZ": wg["SCHZ"],
            "bp_lithium_p_oof": float(p_li), "hc_scanner_p_oof": float(p_hc_sc),
        })
        print(f"  {key:26s} r_OOF={r_oof:+.3f} med_pr={pr:+.3f} unmed={ur:+.3f}(n={int(um.sum())}) "
              f"s0={r0:+.2f}/s1={r1:+.2f} HC_sc_p={p_hc_sc:.3f}")
    pd.DataFrame(oof_sens_rows).to_csv(os.path.join(REV_DIR, "p1_oof_sensitivity.csv"), index=False)

    # ------------------------------------------------------------------
    # P1-4: Balanced 2x2 Multiblock Design (3 vs 5 Blocks x Ystd vs Yblk, N=71)
    # ------------------------------------------------------------------
    print("\n--- [P1-4] Balanced 2x2 Multiblock Design & Top-2 Subspace Principal Angles (N=71) ---")
    MOD5 = ["rsFC_Net36", "rsFC_Par6216", "Morph_150", "MIND_Deg68", "MIND_Edge2278"]
    idx71 = np.flatnonzero(df_fc["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
    idx_hc101 = np.flatnonzero(df_fc["diagnosis"].to_numpy() == "CONTROL")
    mb_defs = [
        ("Omni3_Ystd", MOD3, "std", 200),
        ("Omni3_Yblk", MOD3, "blk", 200),
        ("Omni5_Ystd", MOD5, "std", 150),
        ("Omni5_Yblk", MOD5, "blk", 150),
    ]
    mb_rows = []
    mb_store = {}
    for mid, mnames, ym, npcv in mb_defs:
        bs = {m: blocks_ov[m][idx71] for m in mnames}
        bios = {m: bio_ov[m][idx71] for m in mnames}
        bpj = {m: blocks_ov[m][idx_hc101] for m in mnames}
        biop = {m: bio_ov[m][idx_hc101] for m in mnames}
        X_full, xmods_f, xsl = o12.fit_transform_x_blocks(bs, bios, bat_fc[idx71], np.arange(len(idx71)), mnames)
        Y_full, _ = o12.fit_transform_y(Y_omni_ab[idx71], ycov_ov[idx71], np.arange(len(idx71)), y_slices_ab, ym)
        rf = o12.run_plsc_any_p(X_full, Y_full, n_perm=5000, n_boot=500, stratify_labels=dx_fc[idx71], seed=SEED)
        cv_m = run_cv_oof_multiblock(
            bs, bios, bat_fc[idx71], Y_omni_ab[idx71], ycov_ov[idx71], dx_fc[idx71],
            mnames, y_slices_ab, ym, blocks_proj=bpj, bio_proj=biop, batch_proj=bat_fc[idx_hc101],
            n_lv_eval=4, n_perm_cv=npcv, align_mode="sign", seed=SEED,
        )
        mb_store[mid] = {"rf": rf, "cv": cv_m, "x_slices": xsl, "mnames": mnames}
        for k in range(3):
            pct_strc = 100.0 * sum(float(np.sum(rf["U"][xsl[m][0]:xsl[m][1], k] ** 2)) for m in mnames if "rsFC" not in m)
            pct_func = 100.0 - pct_strc
            pct_scid = 100.0 * float(np.sum(rf["V"][0:2, k] ** 2))
            mb_rows.append({
                "model": mid, "n_blocks": len(mnames), "y_mode": ym, "LV": f"LV{k+1}",
                "cov_exp_pct": float(100 * rf["cov_exp"][k]), "p_perm": float(rf["p_perm"][k]),
                "cv_mean_r": float(cv_m["mean_r"][k]), "cv_sd_fold": float(cv_m["sd_fold"][k]),
                "cv_sd_repeat": float(cv_m["sd_repeat"][k]),
                "frac_pos_folds": float(cv_m["frac_pos_folds"][k]), "p_cv": float(cv_m["p_cv"][k]),
                "struct_energy_pct": pct_strc, "func_energy_pct": pct_func, "scid_tier_pct": pct_scid,
                "oof_ADHD": float(stats.zscore(cv_m["Lx_oof"][:, k])[df_fc.iloc[idx71]["scid_group5"].to_numpy() == "ADHD"].mean()),
                "oof_BPonly": float(stats.zscore(cv_m["Lx_oof"][:, k])[df_fc.iloc[idx71]["scid_group5"].to_numpy() == "BP-only"].mean()),
                "oof_BPADHD": float(stats.zscore(cv_m["Lx_oof"][:, k])[df_fc.iloc[idx71]["scid_group5"].to_numpy() == "BP+ADHD"].mean()),
            })
        print(f"  {mid:11s}: LV1 CV={cv_m['mean_r'][0]:+.3f}(p={cv_m['p_cv'][0]:.4f},str={mb_rows[-3]['struct_energy_pct']:.0f}%,scid={mb_rows[-3]['scid_tier_pct']:.0f}%) | "
              f"LV2 CV={cv_m['mean_r'][1]:+.3f}(p={cv_m['p_cv'][1]:.4f},str={mb_rows[-2]['struct_energy_pct']:.0f}%,scid={mb_rows[-2]['scid_tier_pct']:.0f}%)")
    pd.DataFrame(mb_rows).to_csv(os.path.join(REV_DIR, "p1_multiblock_2x2.csv"), index=False)

    # Top-2 subspace principal angles (in degrees) across all 6 model pairs
    sub_rows = []
    m_ids = [d[0] for d in mb_defs]
    for i in range(len(m_ids)):
        for j in range(i + 1, len(m_ids)):
            a, b = m_ids[i], m_ids[j]
            # Brain score top-2 subspace
            A_lx = mb_store[a]["cv"]["Lx_oof"][:, :2]
            B_lx = mb_store[b]["cv"]["Lx_oof"][:, :2]
            ang_lx = np.degrees(linalg.subspace_angles(A_lx, B_lx))
            # Phenotype loading top-2 subspace
            A_ld = mb_store[a]["rf"]["load_y_lx"][:, :2]
            B_ld = mb_store[b]["rf"]["load_y_lx"][:, :2]
            ang_ld = np.degrees(linalg.subspace_angles(A_ld, B_ld))
            # Individual LV max |r|
            r11 = abs(float(stats.pearsonr(A_lx[:, 0], B_lx[:, 0])[0]))
            r12 = abs(float(stats.pearsonr(A_lx[:, 0], B_lx[:, 1])[0]))
            r21 = abs(float(stats.pearsonr(A_lx[:, 1], B_lx[:, 0])[0]))
            r22 = abs(float(stats.pearsonr(A_lx[:, 1], B_lx[:, 1])[0]))
            sub_rows.append({
                "model_A": a, "model_B": b,
                "lx_angle1_deg": float(ang_lx[0]), "lx_angle2_deg": float(ang_lx[1]),
                "load_angle1_deg": float(ang_ld[0]), "load_angle2_deg": float(ang_ld[1]),
                "r_abs_11": r11, "r_abs_12": r12, "r_abs_21": r21, "r_abs_22": r22,
            })
            print(f"  Subspace {a} vs {b}: Lx angles=[{ang_lx[0]:.1f}°, {ang_lx[1]:.1f}°] | Load angles=[{ang_ld[0]:.1f}°, {ang_ld[1]:.1f}°]")
    pd.DataFrame(sub_rows).to_csv(os.path.join(REV_DIR, "p1_multiblock_subspace.csv"), index=False)

    # ------------------------------------------------------------------
    # P2-1: Common-Target Block Ablation (Fixed Y Target, N=71)
    # ------------------------------------------------------------------
    print("\n--- [P2-1] Common-Target Block Ablation (6 Modality Combinations, N=71) ---")
    ab_combos = [
        ("rsFC_only",       ["rsFC_Net36"]),
        ("Morph_only",      ["Morph_150"]),
        ("MIND_only",       ["MIND_Deg68"]),
        ("Morph+MIND",      ["Morph_150", "MIND_Deg68"]),
        ("rsFC+Morph",      ["rsFC_Net36", "Morph_150"]),
        ("rsFC+Morph+MIND", ["rsFC_Net36", "Morph_150", "MIND_Deg68"]),
    ]
    Y_aff14 = df_fc.iloc[idx71][CLIN6_COLS + SR8_COLS].to_numpy(dtype=np.float64)
    Y_diff2 = (df_fc.iloc[idx71]["scid_group5"].to_numpy() == "BP-only").astype(np.float64) - (
        df_fc.iloc[idx71]["scid_group5"].to_numpy() == "ADHD"
    ).astype(np.float64)
    Y_diff2 = Y_diff2[:, None]
    rskf_ab = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits_ab = list(rskf_ab.split(np.arange(len(idx71)), dx_fc[idx71]))

    abl_rows = []
    for t_name, Y_tgt_raw, is_pc1 in [("Affective_PC1_14", Y_aff14, True), ("Diag_BD_vs_ADHD", Y_diff2, False)]:
        rep_r_pls = {c[0]: np.empty(N_REPEATS) for c in ab_combos}
        rep_r_rdg = {c[0]: np.empty(N_REPEATS) for c in ab_combos}
        fold_r_pls = {c[0]: np.empty((N_REPEATS, N_SPLITS)) for c in ab_combos}
        fold_r_rdg = {c[0]: np.empty((N_REPEATS, N_SPLITS)) for c in ab_combos}
        alphas = np.logspace(-1, 4, 15)

        for si, (tr, te) in enumerate(splits_ab):
            ri, fi = divmod(si, N_SPLITS)
            # Fixed training-only phenotype target (ZERO test leakage!)
            my = core.fit_deconfound(Y_tgt_raw[tr], ycov_ov[idx71][tr])
            Ytr_z = core.apply_deconfound(Y_tgt_raw[tr], ycov_ov[idx71][tr], my)
            Yte_z = core.apply_deconfound(Y_tgt_raw[te], ycov_ov[idx71][te], my)
            if is_pc1:
                _, _, vt = np.linalg.svd(Ytr_z, full_matrices=False)
                w_y = vt[0]
                if np.sum(w_y) < 0:
                    w_y = -w_y
                y_tr = Ytr_z @ w_y
                y_te = Yte_z @ w_y
            else:
                y_tr = Ytr_z[:, 0]
                y_te = Yte_z[:, 0]

            # Pre-transform each single block ONCE per fold
            x_tr_b, x_te_b = {}, {}
            for m in MOD3:
                cb = u10.fit_combat(blocks_ov[m][idx71][tr], bat_fc[idx71][tr], bio_ov[m][idx71][tr])
                xt = u10.apply_combat(blocks_ov[m][idx71][tr], bat_fc[idx71][tr], bio_ov[m][idx71][tr], cb)
                xe = u10.apply_combat(blocks_ov[m][idx71][te], bat_fc[idx71][te], bio_ov[m][idx71][te], cb)
                mx = core.fit_deconfound(xt, bio_ov[m][idx71][tr])
                xt = core.apply_deconfound(xt, bio_ov[m][idx71][tr], mx)
                xe = core.apply_deconfound(xe, bio_ov[m][idx71][te], mx)
                f = float(np.linalg.norm(xt, "fro"))
                x_tr_b[m] = xt / f
                x_te_b[m] = xe / f

            for cname, mlist in ab_combos:
                Xtr = np.hstack([x_tr_b[m] for m in mlist])
                Xte = np.hstack([x_te_b[m] for m in mlist])
                # 1D PLSC/Correlation weight
                w_x = (Xtr.T @ y_tr) / (len(tr) - 1)
                p_pls = Xte @ w_x
                fold_r_pls[cname][ri, fi] = stats.pearsonr(p_pls, y_te)[0] if np.std(p_pls) > 1e-12 else 0.0
                # Inner-CV Ridge regression
                rdg = RidgeCV(alphas=alphas).fit(Xtr, y_tr)
                p_rdg = rdg.predict(Xte)
                fold_r_rdg[cname][ri, fi] = stats.pearsonr(p_rdg, y_te)[0] if np.std(p_rdg) > 1e-12 else 0.0

        # Summarize + paired delta vs best single modality (on repeat means)
        best_single_pls = max(["rsFC_only", "Morph_only", "MIND_only"], key=lambda k: fold_r_pls[k].mean())
        best_single_rdg = max(["rsFC_only", "Morph_only", "MIND_only"], key=lambda k: fold_r_rdg[k].mean())
        for cname, _ in ab_combos:
            sp = summarize_fold_r(fold_r_pls[cname][:, :, None])
            sr = summarize_fold_r(fold_r_rdg[cname][:, :, None])
            d_pls = fold_r_pls[cname].mean(axis=1) - fold_r_pls[best_single_pls].mean(axis=1)
            d_rdg = fold_r_rdg[cname].mean(axis=1) - fold_r_rdg[best_single_rdg].mean(axis=1)
            abl_rows.append({
                "target": t_name, "combo": cname,
                "pls_mean_r": float(sp["mean_r"][0]), "pls_sd_fold": float(sp["sd_fold"][0]),
                "pls_sd_repeat": float(sp["sd_repeat"][0]), "pls_delta_vs_best": float(d_pls.mean()),
                "best_single_pls": best_single_pls,
                "ridge_mean_r": float(sr["mean_r"][0]), "ridge_sd_fold": float(sr["sd_fold"][0]),
                "ridge_sd_repeat": float(sr["sd_repeat"][0]), "ridge_delta_vs_best": float(d_rdg.mean()),
                "best_single_ridge": best_single_rdg,
            })
            print(f"  [{t_name:16s}] {cname:16s}: PLSC r={sp['mean_r'][0]:+.3f}(Δ={d_pls.mean():+.3f}) | "
                  f"Ridge r={sr['mean_r'][0]:+.3f}(Δ={d_rdg.mean():+.3f})")
    pd.DataFrame(abl_rows).to_csv(os.path.join(REV_DIR, "p2_block_ablation.csv"), index=False)

    # ------------------------------------------------------------------
    # P2-2: Item-Level Symptom Analysis (YMRS, HAM-D 17, BPRS)
    # ------------------------------------------------------------------
    print("\n--- [P2-2] Item-Level Symptom Correlations vs. Leak-Free Functional Activation OOF ---")
    ymrs = pd.read_csv(os.path.join(PHENO_DIR, "ymrs.tsv"), sep="\t")
    ham = pd.read_csv(os.path.join(PHENO_DIR, "hamilton.tsv"), sep="\t")
    bprs = pd.read_csv(os.path.join(PHENO_DIR, "bprs.tsv"), sep="\t")

    def load_desc(jname):
        with open(os.path.join(PHENO_DIR, jname), encoding="utf-8") as f:
            d = json.load(f)
        return {k: str(v.get("Description", k)).strip() for k, v in d.items() if isinstance(v, dict)}

    desc_map = {}
    desc_map.update(load_desc("ymrs.json"))
    desc_map.update(load_desc("hamilton.json"))
    desc_map.update(load_desc("bprs.json"))

    domain_map = {
        # Motor / Activation / Excitement
        "ymrs2": "Motor/Activation", "ymrs6": "Motor/Activation", "ymrs3": "Motor/Activation",
        "bprs21": "Motor/Activation", "bprs23": "Motor/Activation", "bprs22": "Motor/Activation",
        # Irritability / Hostility / Agitation
        "ymrs5": "Irritability/Agitation", "ymrs9": "Irritability/Agitation",
        "hamilton9": "Irritability/Agitation", "bprs6": "Irritability/Agitation", "bprs20": "Irritability/Agitation",
        # Sleep / Insomnia
        "ymrs4": "Sleep/Insomnia", "hamilton4": "Sleep/Insomnia", "hamilton5": "Sleep/Insomnia", "hamilton6": "Sleep/Insomnia",
        # Anxiety / Tension
        "hamilton10": "Anxiety/Tension", "hamilton11": "Anxiety/Tension", "bprs2": "Anxiety/Tension", "bprs19": "Anxiety/Tension",
        # Elevated Mood / Grandiosity
        "ymrs1": "Elevated Mood/Grandiosity", "bprs7": "Elevated Mood/Grandiosity", "bprs8": "Elevated Mood/Grandiosity",
        # Depressed Mood / Guilt / Suicide
        "hamilton1": "Depressed/Guilt/Suicide", "hamilton2": "Depressed/Guilt/Suicide", "hamilton3": "Depressed/Guilt/Suicide",
        "bprs3": "Depressed/Guilt/Suicide", "bprs4": "Depressed/Guilt/Suicide", "bprs5": "Depressed/Guilt/Suicide",
        # Retardation / Negative / Withdrawal
        "hamilton8": "Retardation/Negative", "bprs13": "Retardation/Negative", "bprs16": "Retardation/Negative",
        "bprs17": "Retardation/Negative", "bprs18": "Retardation/Negative",
        # Psychosis / Thought Disorder
        "ymrs7": "Psychosis/Thought", "ymrs8": "Psychosis/Thought", "bprs9": "Psychosis/Thought",
        "bprs10": "Psychosis/Thought", "bprs11": "Psychosis/Thought", "bprs12": "Psychosis/Thought",
        "bprs14": "Psychosis/Thought", "bprs15": "Psychosis/Thought", "bprs24": "Psychosis/Thought",
    }
    item_cols_y = [f"ymrs{i}" for i in range(1, 12)]
    item_cols_h = [f"hamilton{i}" for i in range(1, 16)] + ["hamilton16a", "hamilton17"]
    item_cols_b = [f"bprs{i}" for i in range(1, 25)]

    t2_pack = oof_store["T2_Clin8__rsFC_Net36"]
    pids_c98 = t2_pack["df"].iloc[t2_pack["idx"]]["participant_id"].to_numpy()
    lx_t2_oof = t2_pack["res"]["Lx_oof"][:, 0]
    if stats.pearsonr(lx_t2_oof, t2_pack["res"]["Ly_oof"][:, 0])[0] < 0:
        lx_t2_oof = -lx_t2_oof
    s_t2 = pd.Series(lx_t2_oof, index=pids_c98, name="rsFC_OOF_Act")
    s_lcgo_b1 = pd.Series(lcgo_store["LCGO_B1_rsFC_Clin8_Act"]["z"],
                          index=lcgo_store["LCGO_B1_rsFC_Clin8_Act"]["pids"], name="rsFC_LCGO_Act")

    items_df = df_fc[df_fc["is_clinical"] == 1][["participant_id"]].merge(
        ymrs[["participant_id"] + item_cols_y], on="participant_id"
    ).merge(ham[["participant_id"] + item_cols_h], on="participant_id"
    ).merge(bprs[["participant_id"] + item_cols_b], on="participant_id"
    ).merge(s_t2.rename_axis("participant_id").reset_index(), on="participant_id").merge(
        s_lcgo_b1.rename_axis("participant_id").reset_index(), on="participant_id"
    )

    item_rows = []
    for scale, cols in [("YMRS", item_cols_y), ("HAM-D 17", item_cols_h), ("BPRS", item_cols_b)]:
        for c in cols:
            sub = items_df[[c, "rsFC_OOF_Act", "rsFC_LCGO_Act"]].dropna()
            if len(sub) < 20 or sub[c].std() < 1e-8:
                continue
            r1, p1 = stats.pearsonr(sub[c], sub["rsFC_OOF_Act"])
            rho1, _ = stats.spearmanr(sub[c], sub["rsFC_OOF_Act"])
            r2, p2 = stats.pearsonr(sub[c], sub["rsFC_LCGO_Act"])
            item_rows.append({
                "scale": scale, "item": c, "description": desc_map.get(c, c),
                "domain": domain_map.get(c, "Somatic/Other"), "n": len(sub),
                "r_T2_OOF": float(r1), "rho_T2_OOF": float(rho1), "p_T2_OOF": float(p1),
                "r_LCGO_B1": float(r2), "p_LCGO_B1": float(p2),
            })
    it_df = pd.DataFrame(item_rows)
    _, it_df["p_fdr_T2_OOF"], _, _ = multipletests(it_df["p_T2_OOF"], method="fdr_bh")
    it_df = it_df.sort_values("r_T2_OOF", ascending=False)
    it_df.to_csv(os.path.join(REV_DIR, "p2_item_level_loadings.csv"), index=False)

    dom_df = it_df.groupby("domain").agg(
        n_items=("item", "count"),
        mean_r_T2_OOF=("r_T2_OOF", "mean"),
        max_r_T2_OOF=("r_T2_OOF", "max"),
        mean_r_LCGO_B1=("r_LCGO_B1", "mean"),
    ).sort_values("mean_r_T2_OOF", ascending=False).reset_index()
    dom_df.to_csv(os.path.join(REV_DIR, "p2_item_domain_summary.csv"), index=False)
    print("  Domain Summary (vs leak-free T2 rsFC OOF & LCGO-B1):")
    print(dom_df.round(3).to_string(index=False))
    print("  Top 10 Individual Items:")
    print(it_df.head(10)[["scale", "item", "description", "domain", "r_T2_OOF", "p_fdr_T2_OOF", "r_LCGO_B1"]].round(3).to_string(index=False))

    # Save master pickle for figure generation
    with open(os.path.join(REV_DIR, "revised_results.pkl"), "wb") as f:
        pickle.dump({
            "audit_df": audit_df, "cv_audit_df": cv_audit_df,
            "lcgo_store": lcgo_store, "oof_store": {k: {"idx": v["idx"], "idx_hc": v["idx_hc"], "lvi": v["lvi"],
                                                         "Lx_oof": v["res"]["Lx_oof"], "Ly_oof": v["res"]["Ly_oof"],
                                                         "Lx_proj": v["res"]["Lx_proj"], "mean_r": v["res"]["mean_r"],
                                                         "sd_fold": v["res"]["sd_fold"], "sd_repeat": v["res"]["sd_repeat"]}
                                                     for k, v in oof_store.items()},
            "coords_df": coords_df, "it_df": it_df, "dom_df": dom_df,
        }, f)

    print(f"\n=== ALL P0/P1/P2 ANALYSES COMPLETED CLEANLY in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
