"""Step 15 (Round 2 Critical Analyses — Make-or-Break Verification):
Executes the 5 decisive analyses requested in Round 2 peer review:
  Block 1 (Priority 1): Within- vs. Between-Diagnosis covariance decomposition
                        of the functional activation LV (T2_Clin8 rsFC_Net36 LV1, N=98)
                        + pure within-diagnosis trained PLSC.
  Block 2 (Priority 2): Same-sample (N=71), same-target 2x2 Structure x Function
                        specificity (Delta_specificity) using strictly brain-blind
                        targets, plus Fisher-z & bootstrap 95% CIs for r=0.016.
  Block 3 (Priority 3): High-resolution CV permutations (B=5,000; fast exact
                        Gram-SVD) on core 8 + floor-hitting discovery models +
                        3 primary LCGO models; identical-N=172 interaction difference
                        Delta_beta = beta_AB,func - beta_AB,struct; identical-N=71 means.
  Block 4:              Post hoc 3-hypothesis clinical model comparison
                        (General vs Mood polarity vs Activation-retardation) and
                        YMRS-controlled activation-vs-retardation partial correlations.
  Block 5:              Detailed SCID provenance audit for the 18 BD+ADHD and
                        9 SCHZ+ADHD participants (scid_dx*, scid_alc*, scid_dxdef*,
                        ACDS, ASRS).

Does NOT overwrite any existing files. Saves all outputs under <DS000030_BASE_DIR>/analysis/revised/.
"""
from __future__ import annotations

import sys as _sys
import os as _os
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

core = load_src_module("core_plsc", "03_plsc_core.py")
scid_mod = load_src_module("scid_mod", "04_scid_coding.py")
u10 = load_src_module("u10", "07_discovery_3tier_plsc.py")
o12 = load_src_module("o12", "09_multiblock_plsc.py")
r13 = load_src_module("r13", "10_lcgo_and_sensitivity.py")

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
PHENO_DIR = os.path.join(BASE_DIR, "phenotype")
REV_DIR = os.path.join(BASE_DIR, "analysis", "revised")

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
CORE4 = o12.CORE4
AB2 = o12.AB2
CLIN8_COLS = u10.CLIN8_COLS
CLIN6_COLS = u10.CLIN6_COLS
SR8_COLS = u10.SR8_COLS
Y_COV_COLS = o12.Y_COV_COLS


def fast_svd_R(R: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k singular vectors (U_k, V_k) of R (p x q) using small Gram matrix."""
    p, q = R.shape
    k = min(k, p, q)
    if p >= q and q <= 64:
        G = R.T @ R
        evals, evecs = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1][:k]
        sv = np.sqrt(np.maximum(evals[order], 0.0))
        V_k = evecs[:, order]
        U_k = (R @ V_k) / (sv[None, :] + 1e-12)
        return U_k, V_k
    elif q > p and p <= 64:
        G = R @ R.T
        evals, evecs = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1][:k]
        sv = np.sqrt(np.maximum(evals[order], 0.0))
        U_k = evecs[:, order]
        V_k = (R.T @ U_k) / (sv[None, :] + 1e-12)
        return U_k, V_k
    else:
        U, _, Vt = np.linalg.svd(R, full_matrices=False)
        return U[:, :k], Vt.T[:, :k]


def pearson_r_fast(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
    return float(np.dot(ac, bc) / den) if den > 1e-12 else 0.0


def demean_by_group(arr: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] -= out[m].mean(axis=0, keepdims=True)
    return out


def within_group_perm_p(x: np.ndarray, y: np.ndarray, groups: np.ndarray,
                        n_perm: int = 5000, seed: int = SEED) -> tuple[float, float]:
    """Demean x, y within groups; compute pooled within-group r and stratified perm p."""
    xd = demean_by_group(x, groups)
    yd = demean_by_group(y, groups)
    r_obs = pearson_r_fast(xd, yd)
    rng = np.random.default_rng(seed)
    g_idxs = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    cnt = 0
    for _ in range(n_perm):
        yp = yd.copy()
        for gi in g_idxs:
            yp[gi] = yd[rng.permutation(gi)]
        rp = pearson_r_fast(xd, yp)
        if abs(rp) >= abs(r_obs):
            cnt += 1
    return r_obs, float((1.0 + cnt) / (n_perm + 1.0))


def paired_boot_diff_r(y: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                       n_boot: int = 5000, seed: int = SEED) -> tuple[float, float, float, float]:
    """Paired bootstrap test for r(y, p1) - r(y, p2)."""
    obs = pearson_r_fast(y, p1) - pearson_r_fast(y, p2)
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = pearson_r_fast(y[idx], p1[idx]) - pearson_r_fast(y[idx], p2[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided bootstrap p around 0
    p_two = float(2.0 * min((np.sum(diffs <= 0) + 1) / (n_boot + 1), (np.sum(diffs >= 0) + 1) / (n_boot + 1)))
    p_two = min(p_two, 1.0)
    return float(obs), float(lo), float(hi), p_two


def run_cv_perm_highres(X_raw: np.ndarray, Y_raw: np.ndarray, batch: np.ndarray,
                        bio_cov: np.ndarray, strat_labels: np.ndarray,
                        n_lv_eval: int = 3, n_perm_cv: int = 5000,
                        n_cache: int = 10, seed: int = SEED,
                        observed_mean_r: np.ndarray | None = None,
                        extra_dx_dummies: bool = False,
                        perm_within_groups: np.ndarray | None = None) -> dict:
    """Fast exact high-resolution CV permutation test (B=5,000) using cached 10-rep ComBat splits."""
    n = len(Y_raw)
    n_lv = min(n_lv_eval, X_raw.shape[1], Y_raw.shape[1])
    Y_cov = np.column_stack([bio_cov, batch.astype(np.float64)])
    if extra_dx_dummies:
        uniq = sorted(np.unique(strat_labels))
        dums = np.column_stack([(strat_labels == u).astype(np.float64) for u in uniq[1:]])
        X_cov = np.column_stack([bio_cov, dums])
        Y_cov = np.column_stack([Y_cov, dums])
    else:
        X_cov = bio_cov

    cache = []
    for ri in range(n_cache):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed + 2000 + ri)
        rf = []
        for tr, te in skf.split(X_raw, strat_labels):
            cb = u10.fit_combat(X_raw[tr], batch[tr], bio_cov[tr])
            Xtr_cb = u10.apply_combat(X_raw[tr], batch[tr], bio_cov[tr], cb)
            Xte_cb = u10.apply_combat(X_raw[te], batch[te], bio_cov[te], cb)
            mx = core.fit_deconfound(Xtr_cb, X_cov[tr])
            Xtr = core.apply_deconfound(Xtr_cb, X_cov[tr], mx)
            Xte = core.apply_deconfound(Xte_cb, X_cov[te], mx)
            rf.append((tr, te, Xtr, Xte))
        cache.append(rf)

    # Precompute observed mean_r across 40x5 if not provided
    if observed_mean_r is None:
        rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
        fold_r = np.empty((N_REPEATS, N_SPLITS, n_lv), dtype=np.float64)
        for si, (tr, te) in enumerate(rskf.split(X_raw, strat_labels)):
            cb = u10.fit_combat(X_raw[tr], batch[tr], bio_cov[tr])
            Xtr_cb = u10.apply_combat(X_raw[tr], batch[tr], bio_cov[tr], cb)
            Xte_cb = u10.apply_combat(X_raw[te], batch[te], bio_cov[te], cb)
            mx = core.fit_deconfound(Xtr_cb, X_cov[tr])
            Xtr = core.apply_deconfound(Xtr_cb, X_cov[tr], mx)
            Xte = core.apply_deconfound(Xte_cb, X_cov[te], mx)
            my = core.fit_deconfound(Y_raw[tr], Y_cov[tr])
            Ytr = core.apply_deconfound(Y_raw[tr], Y_cov[tr], my)
            Yte = core.apply_deconfound(Y_raw[te], Y_cov[te], my)
            R = (Xtr.T @ Ytr) / (len(tr) - 1)
            Uk, Vk = fast_svd_R(R, n_lv)
            lxt, lyt = Xte @ Uk, Yte @ Vk
            ri, fi = divmod(si, N_SPLITS)
            for k in range(n_lv):
                fold_r[ri, fi, k] = pearson_r_fast(lxt[:, k], lyt[:, k])
        obs_r = fold_r.reshape(-1, n_lv).mean(axis=0)
        sd_fold = fold_r.reshape(-1, n_lv).std(axis=0, ddof=1)
    else:
        obs_r = np.asarray(observed_mean_r, dtype=np.float64)[:n_lv]
        sd_fold = None

    rng = np.random.default_rng(seed)
    g_idxs = ([np.flatnonzero(perm_within_groups == g) for g in np.unique(perm_within_groups)]
              if perm_within_groups is not None else None)
    ge_cnt = np.zeros(n_lv, dtype=np.int64)
    null_means = np.empty((n_perm_cv, n_lv), dtype=np.float64)
    for pi in range(n_perm_cv):
        if g_idxs is None:
            pidx = rng.permutation(n)
        else:
            pidx = np.arange(n)
            for gi in g_idxs:
                pidx[gi] = rng.permutation(gi)
        Yp = Y_raw[pidx]
        rf = cache[pi % n_cache]
        rtp = np.empty((N_SPLITS, n_lv), dtype=np.float64)
        for fi, (tr, te, Xtr, Xte) in enumerate(rf):
            my = core.fit_deconfound(Yp[tr], Y_cov[tr])
            Ytr = core.apply_deconfound(Yp[tr], Y_cov[tr], my)
            Yte = core.apply_deconfound(Yp[te], Y_cov[te], my)
            R = (Xtr.T @ Ytr) / (len(tr) - 1)
            Uk, Vk = fast_svd_R(R, n_lv)
            lxt, lyt = Xte @ Uk, Yte @ Vk
            for k in range(n_lv):
                rtp[fi, k] = pearson_r_fast(lxt[:, k], lyt[:, k])
        nm = rtp.mean(axis=0)
        null_means[pi] = nm
        ge_cnt += (nm >= obs_r).astype(np.int64)
    p_cv = (1.0 + ge_cnt) / (n_perm_cv + 1.0)
    return {"obs_r": obs_r, "sd_fold": sd_fold, "p_cv": p_cv, "ge_cnt": ge_cnt, "null_95": np.percentile(null_means, 95, axis=0)}


def main():
    t0 = time.time()
    print("=== Loading cohorts, imaging blocks, SCID & clinician items ===")
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    scid_raw = pd.read_csv(os.path.join(PHENO_DIR, "scid.tsv"), sep="\t")
    coords_df = pd.read_csv(os.path.join(REV_DIR, "p1_lcgo_2d_coords_n172.csv"))

    pids_st = list(st_npz["participant_ids"])
    pids_fc = list(fc_npz["participant_ids"])
    df_st = sc_df.set_index("participant_id").loc[pids_st].reset_index()
    df_fc = sc_df.set_index("participant_id").loc[pids_fc].reset_index()
    scid_st = scid_mod.build_scid_matrices(df_st)
    scid_fc = scid_mod.build_scid_matrices(df_fc)

    mod_data = {
        "rsFC_Net36":    (fc_npz["fc_net_gsr"].astype(np.float64), df_fc, scid_fc, ["age", "gender_M", "mean_fd"]),
        "rsFC_Par6216":  (fc_npz["fc_parcel_gsr"].astype(np.float64), df_fc, scid_fc, ["age", "gender_M", "mean_fd"]),
        "Morph_150":     (st_npz["morph_150"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
        "MIND_Deg68":    (md_npz["mind_degree"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
        "MIND_Edge2278": (md_npz["mind_edges"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
    }

    # Build paired overlapping arrays (N=199) aligned to df_fc
    st_pos = {p: i for i, p in enumerate(pids_st)}
    st_idx_for_fc = np.array([st_pos[p] for p in pids_fc], dtype=int)
    X_fc_all = fc_npz["fc_net_gsr"].astype(np.float64)
    X_mo_ov = st_npz["morph_150"].astype(np.float64)[st_idx_for_fc]
    X_md_ov = md_npz["mind_degree"].astype(np.float64)[st_idx_for_fc]
    bio_fc = df_fc[["age", "gender_M", "mean_fd"]].to_numpy(dtype=np.float64)
    bio_st_ov = df_fc[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64)
    bat_fc = df_fc["scanner_35426"].to_numpy(dtype=int)
    ycov_fc = df_fc[["age", "gender_M", "mean_fd", "eTIV_L", "scanner_35426"]].to_numpy(dtype=np.float64)
    idx_c98 = np.flatnonzero(df_fc["is_clinical"].to_numpy() == 1)
    idx71 = np.flatnonzero(df_fc["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
    idx_b1_tr = np.flatnonzero(df_fc["scid_group5"].isin(["ADHD", "BP-only", "SCHZ"]).to_numpy())
    idx_b1_un = np.flatnonzero(df_fc["scid_group5"].isin(["BP+ADHD", "CONTROL"]).to_numpy())

    # =========================================================================
    # BLOCK 1 (Priority 1 — MAKE OR BREAK):
    # Within- vs. Between-Diagnosis Covariance Decomposition (T2_Clin8 rsFC LV1)
    # =========================================================================
    print("\n=== [Block 1] Within- vs. Between-Diagnosis Covariance Decomposition (N=98) ===")
    X98 = X_fc_all[idx_c98]
    Y98 = df_fc.iloc[idx_c98][CLIN8_COLS].to_numpy(dtype=np.float64)
    g98 = df_fc.iloc[idx_c98]["scid_group5"].to_numpy()
    dx98 = df_fc.iloc[idx_c98]["diagnosis"].to_numpy()
    bat98 = bat_fc[idx_c98]
    bio98 = bio_fc[idx_c98]
    ycov98 = ycov_fc[idx_c98]
    pids98 = df_fc.iloc[idx_c98]["participant_id"].to_numpy()

    # Full-sample ComBat-residualized matrices for exact algebraic S_XY = S_within + S_between
    cb_f = u10.fit_combat(X98, bat98, bio98)
    X98_cb = u10.apply_combat(X98, bat98, bio98, cb_f)
    mx_f = core.fit_deconfound(X98_cb, bio98)
    X98_r = core.apply_deconfound(X98_cb, bio98, mx_f)
    my_f = core.fit_deconfound(Y98, ycov98)
    Y98_r = core.apply_deconfound(Y98, ycov98, my_f)

    n98 = len(X98_r)
    S_tot = (X98_r.T @ Y98_r) / n98
    U_f, sv_f, Vt_f = np.linalg.svd(S_tot, full_matrices=False)
    u0, v0 = U_f[:, 0].copy(), Vt_f[0].copy()
    if v0[6] < 0:  # orient so BPRS Mania positive
        u0, v0 = -u0, -v0

    # Exact group decomposition: X_within = X - mean_g, X_between = mean_g - mean_all (mean_all=0)
    X_w = demean_by_group(X98_r, g98)
    Y_w = demean_by_group(Y98_r, g98)
    X_b = X98_r - X_w
    Y_b = Y98_r - Y_w
    S_w = (X_w.T @ Y_w) / n98
    S_b = (X_b.T @ Y_b) / n98
    # Verify exact algebraic identity
    max_err = float(np.max(np.abs((S_w + S_b) - S_tot)))
    assert max_err < 1e-10, f"Covariance decomposition identity error: {max_err}"

    C_tot = float(u0 @ S_tot @ v0)
    C_w = float(u0 @ S_w @ v0)
    C_b = float(u0 @ S_b @ v0)
    assert abs((C_w + C_b) - C_tot) < 1e-10
    print(f"  Exact Full-Sample S_XY decomposition (4 groups; max_err={max_err:.2e}):")
    print(f"    C_total   = {C_tot:+.4f} (100.0%)")
    print(f"    C_within  = {C_w:+.4f} ({100*C_w/C_tot:.1f}%)")
    print(f"    C_between = {C_b:+.4f} ({100*C_b/C_tot:.1f}%)")

    # Cross-fitted OOF T2_Clin8 (N=98)
    res_t2 = r13.run_cv_oof_single(
        X98, Y98, bat98, bio98, dx98,
        n_lv_eval=2, align_mode="sign", orient_idx=6, orient_sign=1.0,
        n_perm_cv=0, seed=SEED,
    )
    lx_t2, ly_t2 = res_t2["Lx_oof"][:, 0], res_t2["Ly_oof"][:, 0]
    if pearson_r_fast(lx_t2, ly_t2) < 0:
        lx_t2, ly_t2 = -lx_t2, -ly_t2

    # Exact OOF covariance decomposition
    lx_z = (lx_t2 - lx_t2.mean()) / lx_t2.std(ddof=0)
    ly_z = (ly_t2 - ly_t2.mean()) / ly_t2.std(ddof=0)
    lx_w = demean_by_group(lx_z, g98)
    ly_w = demean_by_group(ly_z, g98)
    lx_b = lx_z - lx_w
    ly_b = ly_z - ly_w
    cov_oof_tot = float(np.mean(lx_z * ly_z))
    cov_oof_w = float(np.mean(lx_w * ly_w))
    cov_oof_b = float(np.mean(lx_b * ly_b))
    print(f"  Exact OOF Score Covariance decomposition (4 groups):")
    print(f"    C_total   = {cov_oof_tot:+.4f} (100.0%) | C_within = {cov_oof_w:+.4f} ({100*cov_oof_w/cov_oof_tot:.1f}%) | C_between = {cov_oof_b:+.4f} ({100*cov_oof_b/cov_oof_tot:.1f}%)")

    # Also cross-fitted/projected LCGO_B1 (train ADHD+BD-only+SCHZ = 86; project BD+ADHD = 12)
    res_b1 = r13.run_cv_oof_single(
        X_fc_all[idx_b1_tr], df_fc.iloc[idx_b1_tr][CLIN8_COLS].to_numpy(dtype=np.float64),
        bat_fc[idx_b1_tr], bio_fc[idx_b1_tr], df_fc.iloc[idx_b1_tr]["scid_group5"].to_numpy(),
        X_proj_raw=X_fc_all[idx_b1_un], batch_proj=bat_fc[idx_b1_un], bio_proj=bio_fc[idx_b1_un],
        n_lv_eval=2, align_mode="sign", orient_idx=6, orient_sign=1.0,
        n_perm_cv=0, seed=SEED,
    )
    # Build aligned LCGO_B1 Y score for BD+ADHD using training-only deconfound + V_anchor
    my_b1 = core.fit_deconfound(df_fc.iloc[idx_b1_tr][CLIN8_COLS].to_numpy(dtype=np.float64), ycov_fc[idx_b1_tr])
    Y_b1_un_r = core.apply_deconfound(df_fc.iloc[idx_b1_un][CLIN8_COLS].to_numpy(dtype=np.float64), ycov_fc[idx_b1_un], my_b1)
    ly_b1_un = Y_b1_un_r @ res_b1["V_anchor"][:, 0]
    lx_b1_map = dict(zip(
        np.concatenate([df_fc.iloc[idx_b1_tr]["participant_id"].to_numpy(), df_fc.iloc[idx_b1_un]["participant_id"].to_numpy()]),
        np.concatenate([res_b1["Lx_oof"][:, 0], res_b1["Lx_proj"][:, 0]]),
    ))
    ly_b1_map = dict(zip(
        np.concatenate([df_fc.iloc[idx_b1_tr]["participant_id"].to_numpy(), df_fc.iloc[idx_b1_un]["participant_id"].to_numpy()]),
        np.concatenate([res_b1["Ly_oof"][:, 0], ly_b1_un]),
    ))
    lx_b1 = np.array([lx_b1_map[p] for p in pids98], dtype=np.float64)
    ly_b1 = np.array([ly_b1_map[p] for p in pids98], dtype=np.float64)
    if pearson_r_fast(lx_b1, ly_b1) < 0:
        lx_b1, ly_b1 = -lx_b1, -ly_b1

    # Also evaluate pure 4-group-residualized decomposition (within-diagnosis trained PLSC!)
    dums98 = np.column_stack([(g98 == g).astype(np.float64) for g in ["ADHD", "BP-only", "BP+ADHD"]])
    X98_w_full = core.apply_deconfound(X98_cb, np.column_stack([bio98, dums98]), core.fit_deconfound(X98_cb, np.column_stack([bio98, dums98])))
    Y98_w_full = core.apply_deconfound(Y98, np.column_stack([ycov98, dums98]), core.fit_deconfound(Y98, np.column_stack([ycov98, dums98])))
    U_w, _, Vt_w = np.linalg.svd((X98_w_full.T @ Y98_w_full) / n98, full_matrices=False)
    uw0, vw0 = U_w[:, 0], Vt_w[0]
    cos_u = abs(float(np.dot(u0, uw0) / (np.linalg.norm(u0) * np.linalg.norm(uw0))))
    cos_v = abs(float(np.dot(v0, vw0) / (np.linalg.norm(v0) * np.linalg.norm(vw0))))
    print(f"  Pure within-diagnosis PLSC (4-group dummies residualized in X & Y):")
    print(f"    Cosine similarity vs primary T2_Clin8 LV1: |cos(u)| = {cos_u:.3f}, |cos(v)| = {cos_v:.3f}")

    # Cross-validated pure within-diagnosis trained PLSC (40x5 CV + B=2,000 within-diagnosis perms)
    rskf_wd = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    fold_r_wd = np.empty((N_REPEATS, N_SPLITS), dtype=np.float64)
    lx_wd_oof = np.zeros(n98); ly_wd_oof = np.zeros(n98); cnt_wd = np.zeros(n98)
    v_anc_wd = None
    for si, (tr, te) in enumerate(rskf_wd.split(X98, g98)):
        cb = u10.fit_combat(X98[tr], bat98[tr], bio98[tr])
        Xtr_cb = u10.apply_combat(X98[tr], bat98[tr], bio98[tr], cb)
        Xte_cb = u10.apply_combat(X98[te], bat98[te], bio98[te], cb)
        xc_tr = np.column_stack([bio98[tr], dums98[tr]])
        xc_te = np.column_stack([bio98[te], dums98[te]])
        mx = core.fit_deconfound(Xtr_cb, xc_tr)
        Xtr = core.apply_deconfound(Xtr_cb, xc_tr, mx)
        Xte = core.apply_deconfound(Xte_cb, xc_te, mx)
        yc_tr = np.column_stack([ycov98[tr], dums98[tr]])
        yc_te = np.column_stack([ycov98[te], dums98[te]])
        my = core.fit_deconfound(Y98[tr], yc_tr)
        Ytr = core.apply_deconfound(Y98[tr], yc_tr, my)
        Yte = core.apply_deconfound(Y98[te], yc_te, my)
        Uk, Vk = fast_svd_R((Xtr.T @ Ytr) / (len(tr) - 1), 1)
        if v_anc_wd is None:
            v_anc_wd = Vk[:, 0].copy()
        sgn = 1.0 if np.dot(Vk[:, 0], v_anc_wd) >= 0 else -1.0
        lxt = (Xte @ (sgn * Uk[:, 0]))
        lyt = (Yte @ (sgn * Vk[:, 0]))
        lx_wd_oof[te] += lxt; ly_wd_oof[te] += lyt; cnt_wd[te] += 1.0
        ri, fi = divmod(si, N_SPLITS)
        fold_r_wd[ri, fi] = pearson_r_fast(lxt, lyt)
    lx_wd_oof /= cnt_wd; ly_wd_oof /= cnt_wd
    r_wd_oof, p_wd_oof = stats.pearsonr(lx_wd_oof, ly_wd_oof)
    res_wd_perm = run_cv_perm_highres(
        X98, Y98, bat98, bio98, g98, n_lv_eval=1, n_perm_cv=2000, seed=SEED,
        observed_mean_r=np.array([fold_r_wd.mean()]), extra_dx_dummies=True, perm_within_groups=g98,
    )
    print(f"    Within-dx trained PLSC 40x5 CV: mean_r={fold_r_wd.mean():+.3f} ± {fold_r_wd.std(ddof=1):.3f} "
          f"(within-dx perm p_cv={res_wd_perm['p_cv'][0]:.4f}) | r_OOF={r_wd_oof:+.3f} (p={p_wd_oof:.4f})")

    # Build complete association table (T2_Clin8 OOF and LCGO_B1)
    wb_rows = [
        {"analysis": "Exact_SXY_decomp_full", "subset": "Total_4grp", "n": n98,
         "cov_val": C_tot, "cov_pct": 100.0, "r": np.nan, "p": np.nan, "notes": f"max_err={max_err:.1e}"},
        {"analysis": "Exact_SXY_decomp_full", "subset": "Within_4grp", "n": n98,
         "cov_val": C_w, "cov_pct": 100.0 * C_w / C_tot, "r": np.nan, "p": np.nan, "notes": ""},
        {"analysis": "Exact_SXY_decomp_full", "subset": "Between_4grp", "n": n98,
         "cov_val": C_b, "cov_pct": 100.0 * C_b / C_tot, "r": np.nan, "p": np.nan, "notes": ""},
        {"analysis": "Exact_OOF_decomp", "subset": "Total_4grp", "n": n98,
         "cov_val": cov_oof_tot, "cov_pct": 100.0, "r": cov_oof_tot, "p": np.nan, "notes": ""},
        {"analysis": "Exact_OOF_decomp", "subset": "Within_4grp", "n": n98,
         "cov_val": cov_oof_w, "cov_pct": 100.0 * cov_oof_w / cov_oof_tot, "r": np.nan, "p": np.nan, "notes": ""},
        {"analysis": "Exact_OOF_decomp", "subset": "Between_4grp", "n": n98,
         "cov_val": cov_oof_b, "cov_pct": 100.0 * cov_oof_b / cov_oof_tot, "r": np.nan, "p": np.nan, "notes": ""},
        {"analysis": "WithinDx_Trained_PLSC", "subset": "4grp_residualized_CV", "n": n98,
         "cov_val": np.nan, "cov_pct": np.nan, "r": float(fold_r_wd.mean()),
         "p": float(res_wd_perm["p_cv"][0]),
         "notes": f"sd_fold={fold_r_wd.std(ddof=1):.3f}; r_OOF={r_wd_oof:+.3f}(p={p_wd_oof:.4f}); |cos_u|={cos_u:.3f}; |cos_v|={cos_v:.3f}"},
    ]

    for label_src, lx_s, ly_s in [("T2_Clin8_OOF", lx_t2, ly_t2), ("LCGO_B1_OOF_Proj", lx_b1, ly_b1)]:
        print(f"\n  [{label_src}] Brain-Clinical Score Associations:")
        # 1. Full clinical sample
        rt, pt = stats.pearsonr(lx_s, ly_s)
        wb_rows.append({"analysis": label_src, "subset": "Full_clinical_N98", "n": n98, "cov_val": np.nan, "cov_pct": np.nan, "r": float(rt), "p": float(pt), "notes": ""})
        print(f"    Full clinical (N=98)                  : r={rt:+.3f}, p={pt:.4f}")
        # 2. Pooled 4-group demeaned
        rw, pw = within_group_perm_p(lx_s, ly_s, g98, n_perm=5000, seed=SEED)
        wb_rows.append({"analysis": label_src, "subset": "Pooled_within_4grp_demeaned", "n": n98, "cov_val": np.nan, "cov_pct": np.nan, "r": rw, "p": pw, "notes": "5000 within-dx perms"})
        print(f"    4-group demeaned (N=98)               : r={rw:+.3f}, p_perm={pw:.4f}")
        # 3-6. Individual groups
        for g in ["ADHD", "BP-only", "BP+ADHD", "SCHZ"]:
            m = g98 == g
            rg, pg = stats.pearsonr(lx_s[m], ly_s[m])
            wb_rows.append({"analysis": label_src, "subset": f"Within_{g}", "n": int(m.sum()), "cov_val": np.nan, "cov_pct": np.nan, "r": float(rg), "p": float(pg), "notes": ""})
            print(f"    Within {g:7s} (n={int(m.sum()):2d})                 : r={rg:+.3f}, p={pg:.4f}")
        # 7. ADHD + BD combined (N=71) demeaned
        m71 = np.isin(g98, ["ADHD", "BP-only", "BP+ADHD"])
        r71w, p71w = within_group_perm_p(lx_s[m71], ly_s[m71], g98[m71], n_perm=5000, seed=SEED)
        wb_rows.append({"analysis": label_src, "subset": "ADHD_BD_N71_demeaned", "n": int(m71.sum()), "cov_val": np.nan, "cov_pct": np.nan, "r": r71w, "p": p71w, "notes": "3-grp demeaned, 5000 perms"})
        print(f"    ADHD+BD demeaned (N=71)               : r={r71w:+.3f}, p_perm={p71w:.4f}")
        # 8. ADHD-only + BD-only (N=59) demeaned
        m59 = np.isin(g98, ["ADHD", "BP-only"])
        r59w, p59w = within_group_perm_p(lx_s[m59], ly_s[m59], g98[m59], n_perm=5000, seed=SEED)
        wb_rows.append({"analysis": label_src, "subset": "ADHD_BDonly_N59_demeaned", "n": int(m59.sum()), "cov_val": np.nan, "cov_pct": np.nan, "r": r59w, "p": p59w, "notes": "2-grp demeaned, 5000 perms"})
        print(f"    ADHD-only+BD-only demeaned (N=59)     : r={r59w:+.3f}, p_perm={p59w:.4f}")
        # Also raw ADHD+BD N=71 (no demeaning)
        r71r, p71r = stats.pearsonr(lx_s[m71], ly_s[m71])
        wb_rows.append({"analysis": label_src, "subset": "ADHD_BD_N71_raw", "n": int(m71.sum()), "cov_val": np.nan, "cov_pct": np.nan, "r": float(r71r), "p": float(p71r), "notes": "unadjusted"})
        print(f"    ADHD+BD unadjusted (N=71)             : r={r71r:+.3f}, p={p71r:.4f}")

    pd.DataFrame(wb_rows).to_csv(os.path.join(REV_DIR, "r2_func_within_between.csv"), index=False)

    # =========================================================================
    # BLOCK 2 (Priority 2): Same-Sample (N=71) Same-Target 2x2 Specificity
    # =========================================================================
    print("\n=== [Block 2] Same-Sample (N=71 & N=98) Same-Target 2x2 Structure x Function Specificity ===")
    # Also report Fisher-z & bootstrap 95% CIs for r(LCGO_Morph_Diff, LCGO_rsFC_Clin8_Act) on N=71
    ov71_c = coords_df[coords_df["scid_group5"].isin(["ADHD", "BP-only", "BP+ADHD"])]
    rx = ov71_c["LCGO_Morph_Diff_z"].to_numpy()
    ry = ov71_c["LCGO_rsFC_Clin8_Act_z"].to_numpy()
    r71_2d, p71_2d = stats.pearsonr(rx, ry)
    z_f = np.arctanh(r71_2d); se_f = 1.0 / np.sqrt(len(rx) - 3)
    ci_fz = (float(np.tanh(z_f - 1.96 * se_f)), float(np.tanh(z_f + 1.96 * se_f)))
    rng_b = np.random.default_rng(SEED)
    b_r = [pearson_r_fast(rx[ii], ry[ii]) for ii in (rng_b.integers(0, len(rx), len(rx)) for _ in range(5000))]
    ci_bt = (float(np.percentile(b_r, 2.5)), float(np.percentile(b_r, 97.5)))
    print(f"  N=71 LCGO 2D r = {r71_2d:+.3f} (p={p71_2d:.3f}) | Fisher-z 95% CI [{ci_fz[0]:+.3f}, {ci_fz[1]:+.3f}] | Boot 95% CI [{ci_bt[0]:+.3f}, {ci_bt[1]:+.3f}]")

    def run_2x2_spec(label_set, idx_s, target_diag_raw, target_act_raw, act_mode, target_name):
        n_s = len(idx_s)
        g_s = df_fc.iloc[idx_s]["scid_group5"].to_numpy()
        strat_s = df_fc.iloc[idx_s]["diagnosis"].to_numpy()
        bat_s = bat_fc[idx_s]
        yc_s = ycov_fc[idx_s]
        Xm = X_mo_ov[idx_s]
        Xmm = np.column_stack([X_mo_ov[idx_s], X_md_ov[idx_s]])  # Morph+MIND sensitivity
        Xf = X_fc_all[idx_s]
        bm = bio_st_ov[idx_s]
        bf = bio_fc[idx_s]

        rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
        alphas = np.logspace(-1, 4, 15)

        out_rows = []
        # Store OOF predictions (averaged across 40 repeats) for paired subject-level bootstrap
        preds_rdg = {k: np.zeros(n_s) for k in ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act", "Amm_MorphMIND_Diag", "Bmm_MorphMIND_Act"]}
        preds_pls = {k: np.zeros(n_s) for k in ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act", "Amm_MorphMIND_Diag", "Bmm_MorphMIND_Act"]}
        y_diag_oof = np.zeros(n_s)
        y_act_oof = np.zeros(n_s)
        cnt_s = np.zeros(n_s)
        rep_delta_rdg = np.empty(N_REPEATS)
        rep_delta_pls = np.empty(N_REPEATS)
        fold_r_rdg = {k: np.empty((N_REPEATS, N_SPLITS)) for k in preds_rdg}
        fold_r_pls = {k: np.empty((N_REPEATS, N_SPLITS)) for k in preds_pls}

        for si, (tr, te) in enumerate(rskf.split(np.arange(n_s), strat_s)):
            ri, fi = divmod(si, N_SPLITS)
            # Harmonize each feature block strictly inside training fold
            cb_m = u10.fit_combat(Xm[tr], bat_s[tr], bm[tr])
            Xm_tr_c = u10.apply_combat(Xm[tr], bat_s[tr], bm[tr], cb_m)
            Xm_te_c = u10.apply_combat(Xm[te], bat_s[te], bm[te], cb_m)
            mx_m = core.fit_deconfound(Xm_tr_c, bm[tr])
            Xm_tr = core.apply_deconfound(Xm_tr_c, bm[tr], mx_m)
            Xm_te = core.apply_deconfound(Xm_te_c, bm[te], mx_m)

            cb_md = u10.fit_combat(X_md_ov[idx_s][tr], bat_s[tr], bm[tr])
            Xmd_tr_c = u10.apply_combat(X_md_ov[idx_s][tr], bat_s[tr], bm[tr], cb_md)
            Xmd_te_c = u10.apply_combat(X_md_ov[idx_s][te], bat_s[te], bm[te], cb_md)
            mx_md = core.fit_deconfound(Xmd_tr_c, bm[tr])
            Xmd_tr = core.apply_deconfound(Xmd_tr_c, bm[tr], mx_md)
            Xmd_te = core.apply_deconfound(Xmd_te_c, bm[te], mx_md)
            # Block-equalized Morph+MIND
            Xmm_tr = np.hstack([Xm_tr / (np.linalg.norm(Xm_tr) + 1e-12), Xmd_tr / (np.linalg.norm(Xmd_tr) + 1e-12)])
            Xmm_te = np.hstack([Xm_te / (np.linalg.norm(Xm_tr) + 1e-12), Xmd_te / (np.linalg.norm(Xmd_tr) + 1e-12)])

            cb_f = u10.fit_combat(Xf[tr], bat_s[tr], bf[tr])
            Xf_tr_c = u10.apply_combat(Xf[tr], bat_s[tr], bf[tr], cb_f)
            Xf_te_c = u10.apply_combat(Xf[te], bat_s[te], bf[te], cb_f)
            mx_f = core.fit_deconfound(Xf_tr_c, bf[tr])
            Xf_tr = core.apply_deconfound(Xf_tr_c, bf[tr], mx_f)
            Xf_te = core.apply_deconfound(Xf_te_c, bf[te], mx_f)

            # Strictly brain-blind targets inside fold
            md_y = core.fit_deconfound(target_diag_raw[tr], yc_s[tr])
            yd_tr = core.apply_deconfound(target_diag_raw[tr], yc_s[tr], md_y)[:, 0]
            yd_te = core.apply_deconfound(target_diag_raw[te], yc_s[te], md_y)[:, 0]

            ma_y = core.fit_deconfound(target_act_raw[tr], yc_s[tr])
            Ya_tr = core.apply_deconfound(target_act_raw[tr], yc_s[tr], ma_y)
            Ya_te = core.apply_deconfound(target_act_raw[te], yc_s[te], ma_y)
            if act_mode == "apriori_act":
                # Fixed brain-blind weights: [BPRS_Mania +1, YMRS +1, ACDS_Hyp +1, BPRS_Neg -1]
                w_a = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float64)
                w_a /= np.linalg.norm(w_a)
            elif act_mode == "pc1":
                _, _, vt = np.linalg.svd(Ya_tr, full_matrices=False)
                w_a = vt[0]
                if np.sum(w_a) < 0:
                    w_a = -w_a
            ya_tr = Ya_tr @ w_a
            ya_te = Ya_te @ w_a

            y_diag_oof[te] += yd_te
            y_act_oof[te] += ya_te
            cnt_s[te] += 1.0

            for key_rdg, Xtr_u, Xte_u, yt_tr, yt_te in [
                ("A_Morph_Diag",       Xm_tr,  Xm_te,  yd_tr, yd_te),
                ("B_Morph_Act",        Xm_tr,  Xm_te,  ya_tr, ya_te),
                ("C_rsFC_Diag",        Xf_tr,  Xf_te,  yd_tr, yd_te),
                ("D_rsFC_Act",         Xf_tr,  Xf_te,  ya_tr, ya_te),
                ("Amm_MorphMIND_Diag", Xmm_tr, Xmm_te, yd_tr, yd_te),
                ("Bmm_MorphMIND_Act",  Xmm_tr, Xmm_te, ya_tr, ya_te),
            ]:
                # Nested RidgeCV
                rdg = RidgeCV(alphas=alphas).fit(Xtr_u, yt_tr)
                pr = rdg.predict(Xte_u)
                preds_rdg[key_rdg][te] += pr
                fold_r_rdg[key_rdg][ri, fi] = pearson_r_fast(yt_te, pr)
                # 1D PLSC projection (unit weight vector along X^T y)
                w_p = Xtr_u.T @ yt_tr
                w_p = w_p / (np.linalg.norm(w_p) + 1e-12)
                pp = Xte_u @ w_p
                preds_pls[key_rdg][te] += pp
                fold_r_pls[key_rdg][ri, fi] = pearson_r_fast(yt_te, pp)

        y_diag_oof /= cnt_s; y_act_oof /= cnt_s
        for k in preds_rdg:
            preds_rdg[k] /= cnt_s
            preds_pls[k] /= cnt_s

        for method, pdict, fdict in [("RidgeCV", preds_rdg, fold_r_rdg), ("PLSC_1D", preds_pls, fold_r_pls)]:
            rA = pearson_r_fast(y_diag_oof, pdict["A_Morph_Diag"])
            rB = pearson_r_fast(y_act_oof,  pdict["B_Morph_Act"])
            rC = pearson_r_fast(y_diag_oof, pdict["C_rsFC_Diag"])
            rD = pearson_r_fast(y_act_oof,  pdict["D_rsFC_Act"])
            rAmm = pearson_r_fast(y_diag_oof, pdict["Amm_MorphMIND_Diag"])
            rBmm = pearson_r_fast(y_act_oof,  pdict["Bmm_MorphMIND_Act"])
            d_diag, d_diag_lo, d_diag_hi, p_diag = paired_boot_diff_r(y_diag_oof, pdict["A_Morph_Diag"], pdict["C_rsFC_Diag"], 5000, SEED)
            d_act, d_act_lo, d_act_hi, p_act = paired_boot_diff_r(y_act_oof, pdict["D_rsFC_Act"], pdict["B_Morph_Act"], 5000, SEED)

            # Paired 5,000-draw bootstrap for Delta_specificity = (rA - rC) - (rB - rD)
            rng_sp = np.random.default_rng(SEED)
            deltas = np.empty(5000, dtype=np.float64)
            deltas_mm = np.empty(5000, dtype=np.float64)
            for b in range(5000):
                ii = rng_sp.integers(0, n_s, size=n_s)
                ra_b = pearson_r_fast(y_diag_oof[ii], pdict["A_Morph_Diag"][ii])
                rb_b = pearson_r_fast(y_act_oof[ii],  pdict["B_Morph_Act"][ii])
                rc_b = pearson_r_fast(y_diag_oof[ii], pdict["C_rsFC_Diag"][ii])
                rd_b = pearson_r_fast(y_act_oof[ii],  pdict["D_rsFC_Act"][ii])
                deltas[b] = (ra_b - rc_b) - (rb_b - rd_b)
                ram_b = pearson_r_fast(y_diag_oof[ii], pdict["Amm_MorphMIND_Diag"][ii])
                rbm_b = pearson_r_fast(y_act_oof[ii],  pdict["Bmm_MorphMIND_Act"][ii])
                deltas_mm[b] = (ram_b - rc_b) - (rbm_b - rd_b)
            obs_delta = (rA - rC) - (rB - rD)
            lo_sp, hi_sp = np.percentile(deltas, [2.5, 97.5])
            p_sp = float(min(1.0, 2.0 * min((np.sum(deltas <= 0) + 1) / 5001, (np.sum(deltas >= 0) + 1) / 5001)))
            obs_dmm = (rAmm - rC) - (rBmm - rD)
            lo_mm, hi_mm = np.percentile(deltas_mm, [2.5, 97.5])
            p_mm = float(min(1.0, 2.0 * min((np.sum(deltas_mm <= 0) + 1) / 5001, (np.sum(deltas_mm >= 0) + 1) / 5001)))

            rep_d = (fdict["A_Morph_Diag"].mean(axis=1) - fdict["C_rsFC_Diag"].mean(axis=1)) - (
                fdict["B_Morph_Act"].mean(axis=1) - fdict["D_rsFC_Act"].mean(axis=1)
            )
            out_rows.append({
                "cohort": label_set, "act_target": target_name, "method": method, "n": n_s,
                "rA_Morph_Diag": rA, "rB_Morph_Act": rB, "rC_rsFC_Diag": rC, "rD_rsFC_Act": rD,
                "rA_minus_rC": d_diag, "p_rA_minus_rC": p_diag, "ci_diag_lo": d_diag_lo, "ci_diag_hi": d_diag_hi,
                "rD_minus_rB": d_act,  "p_rD_minus_rB": p_act,  "ci_act_lo": d_act_lo,  "ci_act_hi": d_act_hi,
                "Delta_spec_OOF": obs_delta, "Delta_ci_lo": float(lo_sp), "Delta_ci_hi": float(hi_sp), "p_Delta_boot": p_sp,
                "Delta_rep_mean": float(rep_d.mean()), "Delta_rep_sd": float(rep_d.std(ddof=1)),
                "Delta_MorphMIND_vs_rsFC": obs_dmm, "p_Delta_MorphMIND": p_mm, "rAmm_Diag": rAmm, "rBmm_Act": rBmm,
            })
            print(f"  [{label_set} | {target_name} | {method}] "
                  f"rA(M→D)={rA:+.3f} rB(M→A)={rB:+.3f} rC(F→D)={rC:+.3f} rD(F→A)={rD:+.3f} | "
                  f"Δ_spec={obs_delta:+.3f} [{lo_sp:+.3f},{hi_sp:+.3f}] p={p_sp:.4f} | "
                  f"M+MIND Δ={obs_dmm:+.3f} (p={p_mm:.4f})")
        return out_rows

    ACT4_COLS = ["bprs_mania", "ymrs_score", "adult_hyperactivity", "bprs_negative"]
    Y_diag_71_g = ((df_fc.iloc[idx71]["scid_group5"].to_numpy() == "BP-only").astype(np.float64) -
                   (df_fc.iloc[idx71]["scid_group5"].to_numpy() == "ADHD").astype(np.float64))[:, None]
    Y_diag_71_scid = (scid_fc.iloc[idx71]["SCID_Bipolar_I"].to_numpy(dtype=np.float64) -
                      scid_fc.iloc[idx71]["SCID_ADHD"].to_numpy(dtype=np.float64))[:, None]
    Y_act4_71 = df_fc.iloc[idx71][ACT4_COLS].to_numpy(dtype=np.float64)
    Y_clin6_71 = df_fc.iloc[idx71][CLIN6_COLS].to_numpy(dtype=np.float64)
    Y_diag_98_scid = (scid_fc.iloc[idx_c98]["SCID_Bipolar_I"].to_numpy(dtype=np.float64) -
                      scid_fc.iloc[idx_c98]["SCID_ADHD"].to_numpy(dtype=np.float64))[:, None]
    Y_act4_98 = df_fc.iloc[idx_c98][ACT4_COLS].to_numpy(dtype=np.float64)

    spec_rows = []
    spec_rows += run_2x2_spec("N71_ADHD_BD", idx71, Y_diag_71_g, Y_act4_71, "apriori_act", "Apriori_Act4")
    spec_rows += run_2x2_spec("N71_ADHD_BD", idx71, Y_diag_71_g, Y_clin6_71, "pc1", "Clin6_PC1")
    spec_rows += run_2x2_spec("N71_ADHD_BD", idx71, Y_diag_71_scid, Y_act4_71, "apriori_act", "SCID_Diff_vs_AprioriAct4")
    spec_rows += run_2x2_spec("N98_AllClin", idx_c98, Y_diag_98_scid, Y_act4_98, "apriori_act", "Apriori_Act4")
    # Save Fisher-z & bootstrap CI note in separate column/row
    spec_rows.append({
        "cohort": "N71_LCGO_2D_r", "act_target": "Morph_vs_rsFC", "method": "Pearson_CI", "n": len(rx),
        "rA_Morph_Diag": float(r71_2d), "Delta_ci_lo": ci_fz[0], "Delta_ci_hi": ci_fz[1],
        "ci_diag_lo": ci_bt[0], "ci_diag_hi": ci_bt[1], "p_Delta_boot": float(p71_2d),
    })
    pd.DataFrame(spec_rows).to_csv(os.path.join(REV_DIR, "r2_2x2_specificity.csv"), index=False)

    # =========================================================================
    # BLOCK 3 (Priority 3): High-Resolution CV Permutations (B=5,000) &
    # Identical-N=172 Interaction Difference (Delta_beta) + N=71 Table
    # =========================================================================
    print("\n=== [Block 3A] High-Resolution CV Permutations (B=5,000; fast Gram-SVD) ===")
    bm_s = pd.read_csv(os.path.join(REV_DIR, "p0_singlemod_125_fdr.csv"))
    cv_audit_prev = pd.read_csv(os.path.join(REV_DIR, "p0_cv_audit_and_fdr.csv"))

    # Core 8 + any extra model in bm_s hitting cv_p_perm <= 0.015 (capped <= 15 total unique models)
    core_pairs = [(r.config, r.modality, r.LV) for r in cv_audit_prev.itertuples()]
    extra_hits = bm_s[bm_s["cv_p_perm"] <= 0.015].sort_values("cv_p_perm")
    pair_map = {}
    for c, m, lv in core_pairs:
        pair_map.setdefault((c, m), set()).add(lv)
    for r in extra_hits.itertuples():
        if len(pair_map) >= 15 and (r.config, r.modality) not in pair_map:
            continue
        pair_map.setdefault((r.config, r.modality), set()).add(r.LV)
    print(f"  Running B=5,000 CV perms on {len(pair_map)} unique (config, modality) models...")

    # Map config name -> (cohort_key, y_src, y_cols)
    def get_cfg_spec(cfg):
        if cfg == "T1_AB2_AB":     return "ab",   "scid", AB2
        if cfg == "T1_Core4_All":  return "all",  "scid", CORE4
        if cfg == "T1_Core4_Clin": return "clin", "scid", CORE4
        if cfg == "T2_Clin8":      return "clin", "df",   CLIN8_COLS
        if cfg == "T2_AB6":        return "ab",   "df",   CLIN6_COLS
        if cfg == "T3_AB14":       return "ab",   "df",   CLIN6_COLS + SR8_COLS
        if cfg == "T3_Clin16":     return "clin", "df",   CLIN8_COLS + SR8_COLS
        if cfg == "T3_All8":       return "all",  "df",   SR8_COLS
        return None

    hr_rows = []
    bm_upd = bm_s.copy()
    bm_upd["p_cv_highres"] = bm_upd["cv_p_perm"].astype(np.float64)
    for (cfg, mod), lvs in pair_map.items():
        cspec = get_cfg_spec(cfg)
        if cspec is None:
            print(f"    [skip unmapped cfg] {cfg} {mod}")
            continue
        coh_f, y_src, y_cols = cspec
        X_all, df_m, sc_m, bcols = mod_data[mod]
        if coh_f == "ab":
            idx = np.flatnonzero(df_m["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
        elif coh_f == "clin":
            idx = np.flatnonzero(df_m["is_clinical"].to_numpy() == 1)
        else:
            idx = np.arange(len(df_m))
        bio_all = df_m[bcols].to_numpy(dtype=np.float64)
        bat_all = df_m["scanner_35426"].to_numpy(dtype=int)
        dx_all = df_m["diagnosis"].to_numpy()
        Y_all = (sc_m if y_src == "scid" else df_m)[y_cols].to_numpy(dtype=np.float64)
        max_lv = max(int(lv.replace("LV", "")) for lv in lvs)

        # Use verified 40x5 mean_r from p0_cv_audit_and_fdr.csv if present, else compute fresh inside run_cv_perm_highres
        obs_vec = None
        if all(((cv_audit_prev["config"] == cfg) & (cv_audit_prev["modality"] == mod) & (cv_audit_prev["LV"] == f"LV{k+1}")).any() for k in range(max_lv)):
            pass
        hr = run_cv_perm_highres(X_all[idx], Y_all[idx], bat_all[idx], bio_all[idx], dx_all[idx],
                                 n_lv_eval=max_lv, n_perm_cv=5000, n_cache=10, seed=SEED)
        for lv in sorted(lvs):
            k = int(lv.replace("LV", "")) - 1
            prev_row = bm_s[(bm_s["config"] == cfg) & (bm_s["modality"] == mod) & (bm_s["LV"] == lv)].iloc[0]
            mask = (bm_upd["config"] == cfg) & (bm_upd["modality"] == mod) & (bm_upd["LV"] == lv)
            bm_upd.loc[mask, "p_cv_highres"] = float(hr["p_cv"][k])
            hr_rows.append({
                "model": f"{cfg}__{mod}", "LV": lv, "N": len(idx), "n_perm_cv": 5000,
                "cv_mean_r": float(hr["obs_r"][k]),
                "cv_sd_fold": float(hr["sd_fold"][k]) if hr["sd_fold"] is not None else np.nan,
                "p_cv_prev_200": float(prev_row["cv_p_perm"]),
                "p_cv_5000": float(hr["p_cv"][k]),
                "exceed_cnt_5000": int(hr["ge_cnt"][k]),
            })
            print(f"    {cfg:13s} {mod:13s} {lv}: r={hr['obs_r'][k]:+.3f} | p_cv(200)={prev_row['cv_p_perm']:.4f} → p_cv(5000)={hr['p_cv'][k]:.5f} (cnt={int(hr['ge_cnt'][k])})")

    # Recompute catalog-wide BH-FDR across ALL 125 single-block LVs
    _, bm_upd["p_cv_fdr_125_highres"], _, _ = multipletests(bm_upd["p_cv_highres"], method="fdr_bh")
    n_fdr_hr = int((bm_upd["p_cv_fdr_125_highres"] < 0.05).sum())
    print(f"  Catalog-wide BH-FDR (125 LVs) with B=5,000 high-res p_cv: p_FDR<0.05 = {n_fdr_hr} / 125")
    for rr in hr_rows:
        c, m = rr["model"].split("__")
        fdr_val = float(bm_upd[(bm_upd["config"] == c) & (bm_upd["modality"] == m) & (bm_upd["LV"] == rr["LV"])]["p_cv_fdr_125_highres"].iloc[0])
        rr["p_cv_fdr_125_highres"] = fdr_val

    # 3 primary LCGO models at B=5,000
    idx_a_tr = np.flatnonzero(df_st["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy())
    Y_bin_st = (df_st["scid_group5"].to_numpy() == "BP-only").astype(np.float64)[:, None]
    bio_st = df_st[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64)
    bat_st = df_st["scanner_35426"].to_numpy(dtype=int)
    dx_st = df_st["scid_group5"].to_numpy()
    for lname, X_u, b_u, bt_u, s_u, Y_u in [
        ("LCGO_A1_Morph_Diff", st_npz["morph_150"].astype(np.float64)[idx_a_tr], bio_st[idx_a_tr], bat_st[idx_a_tr], dx_st[idx_a_tr], Y_bin_st[idx_a_tr]),
        ("LCGO_A2_MIND_Diff",  md_npz["mind_degree"].astype(np.float64)[idx_a_tr], bio_st[idx_a_tr], bat_st[idx_a_tr], dx_st[idx_a_tr], Y_bin_st[idx_a_tr]),
        ("LCGO_B1_rsFC_Clin8_Act", X_fc_all[idx_b1_tr], bio_fc[idx_b1_tr], bat_fc[idx_b1_tr], df_fc.iloc[idx_b1_tr]["scid_group5"].to_numpy(), df_fc.iloc[idx_b1_tr][CLIN8_COLS].to_numpy(dtype=np.float64)),
    ]:
        hr_l = run_cv_perm_highres(X_u, Y_u, bt_u, b_u, s_u, n_lv_eval=1, n_perm_cv=5000, n_cache=10, seed=SEED)
        hr_rows.append({
            "model": lname, "LV": "LV1", "N": len(Y_u), "n_perm_cv": 5000,
            "cv_mean_r": float(hr_l["obs_r"][0]), "cv_sd_fold": float(hr_l["sd_fold"][0]),
            "p_cv_prev_200": np.nan, "p_cv_5000": float(hr_l["p_cv"][0]),
            "exceed_cnt_5000": int(hr_l["ge_cnt"][0]), "p_cv_fdr_125_highres": np.nan,
        })
        print(f"    [LCGO] {lname:22s}: r={hr_l['obs_r'][0]:+.3f} ± {hr_l['sd_fold'][0]:.3f} | p_cv(5000)={hr_l['p_cv'][0]:.5f} (cnt={int(hr_l['ge_cnt'][0])})")
    pd.DataFrame(hr_rows).to_csv(os.path.join(REV_DIR, "r2_highres_cv_perm.csv"), index=False)

    print("\n=== [Block 3B] Identical-N=172 Interaction Difference (Delta_beta) & Identical-N=71 Group Means ===")
    ccols_172 = ["age", "gender_M", "scanner_35426", "mean_fd", "eTIV_L"]
    m172 = coords_df.merge(df_fc[["participant_id"] + ccols_172 + (["scid_adhd_status"] if "scid_adhd_status" not in coords_df.columns else [])], on="participant_id", how="inner")
    m172["y_st"] = stats.zscore(m172["LCGO_Morph_Diff_z"].to_numpy())
    m172["y_fc"] = stats.zscore(m172["LCGO_rsFC_Clin8_Act_z"].to_numpy())
    m172["y_diff"] = m172["y_fc"] - m172["y_st"]

    id_rows = []
    for def_lbl, df_u in [("Lifetime_N172", m172), ("CurrentOnly_N169", m172[~((m172["scid_group5"] == "BP+ADHD") & (m172["scid_adhd_status"] == "Past"))])]:
        adhd = df_u["scid_group5"].isin(["ADHD", "BP+ADHD"]).astype(np.float64).to_numpy()
        bd = df_u["scid_group5"].isin(["BP-only", "BP+ADHD"]).astype(np.float64).to_numpy()
        Cmat = df_u[ccols_172].to_numpy(dtype=np.float64)
        for col_y, role in [("y_st", "Morph_Diff_std172"), ("y_fc", "rsFC_Act_std172"), ("y_diff", "Delta_beta_func_minus_struct")]:
            fl = r13.freedman_lane_interaction(df_u[col_y].to_numpy(), adhd, bd, Cmat, n_perm=5000, seed=SEED)
            fl.update({"cohort": def_lbl, "score": role})
            id_rows.append(fl)
            print(f"  [{def_lbl:16s}] {role:29s}: β_AB={fl['beta_AB']:+.3f} [{fl['ci_lo']:+.3f},{fl['ci_hi']:+.3f}] t={fl['t_AB']:+.2f} p_FL={fl['p_perm_FL']:.4f}")

    # Identical N=71 (+101 HC) side-by-side table
    for g in ["CONTROL", "ADHD", "BP-only", "BP+ADHD"]:
        sub = m172[m172["scid_group5"] == g]
        for col_y, sname in [("LCGO_Morph_Diff_z", "Morph_Diff_N172"), ("LCGO_rsFC_Clin8_Act_z", "rsFC_Act_N172")]:
            v = sub[col_y].to_numpy()
            rng_c = np.random.default_rng(SEED)
            bs = [rng_c.choice(v, len(v), replace=True).mean() for _ in range(2000)]
            id_rows.append({
                "cohort": f"GroupMean_{g}", "score": sname, "n": len(v),
                "beta_AB": float(v.mean()), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
            })
    for st_v in ["Current", "Past"]:
        sub = m172[(m172["scid_group5"] == "BP+ADHD") & (m172["scid_adhd_status"] == st_v)]
        for col_y, sname in [("LCGO_Morph_Diff_z", "Morph_Diff_N172"), ("LCGO_rsFC_Clin8_Act_z", "rsFC_Act_N172")]:
            id_rows.append({"cohort": f"BD+ADHD_{st_v}", "score": sname, "n": len(sub), "beta_AB": float(sub[col_y].mean())})
    m_a = m172[m172["scid_group5"] == "ADHD"]["LCGO_Morph_Diff_z"].mean()
    m_b = m172[m172["scid_group5"] == "BP-only"]["LCGO_Morph_Diff_z"].mean()
    m_ab = m172[m172["scid_group5"] == "BP+ADHD"]["LCGO_Morph_Diff_z"].mean()
    rat71 = float((m_ab - m_a) / (m_b - m_a))
    id_rows.append({"cohort": "Intermediate_Ratio_N71", "score": "Morph_Diff_N172", "n": 71, "beta_AB": rat71})
    print(f"  Identical N=71 Morph Diff intermediate ratio (ADHD=0, BD=1): {rat71:.3f} ({100*rat71:.1f}%)")
    pd.DataFrame(id_rows).to_csv(os.path.join(REV_DIR, "r2_interaction_diff_and_n172.csv"), index=False)

    # =========================================================================
    # BLOCK 4: Post Hoc 3-Hypothesis Clinical Model Comparison & YMRS Control
    # =========================================================================
    print("\n=== [Block 4] 3-Hypothesis Clinical Model Comparison & YMRS-Controlled Test ===")
    ymrs = pd.read_csv(os.path.join(PHENO_DIR, "ymrs.tsv"), sep="\t")
    ham = pd.read_csv(os.path.join(PHENO_DIR, "hamilton.tsv"), sep="\t")
    bprs = pd.read_csv(os.path.join(PHENO_DIR, "bprs.tsv"), sep="\t")
    it_prev = pd.read_csv(os.path.join(REV_DIR, "p2_item_level_loadings.csv"))
    dom_map = dict(zip(it_prev["item"], it_prev["domain"]))

    item_cols_y = [f"ymrs{i}" for i in range(1, 12)]
    item_cols_h = [f"hamilton{i}" for i in range(1, 16)] + ["hamilton16a", "hamilton17"]
    item_cols_b = [f"bprs{i}" for i in range(1, 25)]
    all_items = item_cols_y + item_cols_h + item_cols_b

    mdf = df_fc.iloc[idx_c98][["participant_id", "scid_group5", "ymrs_score", "hamd_17"]].merge(
        ymrs[["participant_id"] + item_cols_y], on="participant_id"
    ).merge(ham[["participant_id"] + item_cols_h], on="participant_id"
    ).merge(bprs[["participant_id"] + item_cols_b], on="participant_id")
    # Attach leak-free T2_Clin8 OOF & LCGO_B1 brain scores
    mdf["lx_t2"] = pd.Series(lx_t2, index=pids98).loc[mdf["participant_id"]].to_numpy()
    mdf["lx_b1"] = pd.Series(lx_b1, index=pids98).loc[mdf["participant_id"]].to_numpy()

    # Standardize items (impute rare 1-2 missing values with 0 after z-scoring for composite sums only)
    Z_it = pd.DataFrame(index=mdf.index)
    for c in all_items:
        v = pd.to_numeric(mdf[c], errors="coerce").to_numpy(dtype=np.float64)
        mu, sd = np.nanmean(v), np.nanstd(v)
        Z_it[c] = np.where(np.isfinite(v) & (sd > 1e-8), (v - mu) / (sd + 1e-12), 0.0)

    # 3 competing a priori domain templates
    tpl_general = {d: +1.0 for d in set(dom_map.values())}
    tpl_polarity = {
        "Elevated Mood/Grandiosity": +1.0, "Motor/Activation": +1.0, "Irritability/Agitation": +1.0,
        "Depressed/Guilt/Suicide": -1.0, "Retardation/Negative": -1.0,
        "Anxiety/Tension": 0.0, "Sleep/Insomnia": 0.0, "Psychosis/Thought": 0.0, "Somatic/Other": 0.0,
    }
    tpl_actret = {
        "Elevated Mood/Grandiosity": +1.0, "Motor/Activation": +1.0,
        "Anxiety/Tension": +1.0, "Irritability/Agitation": +1.0, "Sleep/Insomnia": +1.0,
        "Retardation/Negative": -1.0,
        "Depressed/Guilt/Suicide": 0.0, "Psychosis/Thought": 0.0, "Somatic/Other": 0.0,
    }

    def build_comp(tpl):
        w_vec = np.array([tpl.get(dom_map.get(c, "Somatic/Other"), 0.0) for c in all_items], dtype=np.float64)
        vals = Z_it[all_items].to_numpy() @ w_vec
        return (vals - vals.mean()) / (vals.std(ddof=0) + 1e-12), w_vec

    c_gen, wg = build_comp(tpl_general)
    c_pol, wp = build_comp(tpl_polarity)
    c_act, wa = build_comp(tpl_actret)

    # Domain-template correlations against observed 52-item r_T2_OOF
    obs_item_r = np.array([it_prev.set_index("item").loc[c, "r_T2_OOF"] if c in it_prev["item"].values else 0.0 for c in all_items])
    mc_rows = []
    for mname, comp, wv in [
        ("H1_General_Psychopathology", c_gen, wg),
        ("H2_Mood_Polarity", c_pol, wp),
        ("H3_Activation_Retardation", c_act, wa),
    ]:
        r_tpl = pearson_r_fast(obs_item_r, wv) if np.std(wv) > 1e-8 else np.nan
        r_t2, p_t2 = stats.pearsonr(mdf["lx_t2"].to_numpy(), comp)
        r_b1, p_b1 = stats.pearsonr(mdf["lx_b1"].to_numpy(), comp)
        mc_rows.append({
            "test": "Model_Comparison", "name": mname, "n": len(mdf),
            "template_r_52items": r_tpl, "r_T2_OOF": float(r_t2), "p_T2_OOF": float(p_t2),
            "r_LCGO_B1": float(r_b1), "p_LCGO_B1": float(p_b1),
        })
        print(f"  {mname:28s}: item-template r={r_tpl:+.3f} | T2_OOF r={r_t2:+.3f} (p={p_t2:.4f}) | LCGO_B1 r={r_b1:+.3f} (p={p_b1:.4f})")

    for cname, ca, cb in [("H3_vs_H1_Gen", c_act, c_gen), ("H3_vs_H2_Pol", c_act, c_pol)]:
        d, lo, hi, pp = paired_boot_diff_r(mdf["lx_t2"].to_numpy(), ca, cb, 5000, SEED)
        mc_rows.append({"test": "Paired_Diff_T2_OOF", "name": cname, "n": len(mdf),
                        "r_T2_OOF": d, "ci_lo": lo, "ci_hi": hi, "p_T2_OOF": pp})
        print(f"  Paired diff {cname:14s}: Δr={d:+.3f} [{lo:+.3f}, {hi:+.3f}], p={pp:.4f}")

    # YMRS-controlled partial correlations (and YMRS + 4-group dummies!)
    ymrs_tot = mdf["ymrs_score"].to_numpy(dtype=np.float64)
    gdum = np.column_stack([(mdf["scid_group5"].to_numpy() == g).astype(np.float64) for g in ["ADHD", "BP-only", "BP+ADHD"]])
    motor_items = [c for c in all_items if dom_map.get(c) == "Motor/Activation"]
    ret_items = [c for c in all_items if dom_map.get(c) == "Retardation/Negative"]
    anx_items = [c for c in all_items if dom_map.get(c) == "Anxiety/Tension"]
    comp_mot_minus_ret = Z_it[motor_items].mean(axis=1).to_numpy() - Z_it[ret_items].mean(axis=1).to_numpy()
    comp_bprs_ret_blu = Z_it[["bprs16", "bprs18"]].mean(axis=1).to_numpy()
    comp_anx = Z_it[anx_items].mean(axis=1).to_numpy()
    comp_hamd = mdf["hamd_17"].to_numpy(dtype=np.float64)
    comp_ret_all = Z_it[ret_items].mean(axis=1).to_numpy()

    for cname, yv in [
        ("Motor_minus_Retardation_domain", comp_mot_minus_ret),
        ("BPRS16_18_Blunted_MotorRet", comp_bprs_ret_blu),
        ("Retardation_Negative_domain", comp_ret_all),
        ("Anxiety_Tension_domain", comp_anx),
        ("HAMD_17_total", comp_hamd),
    ]:
        # Raw, partial YMRS, partial YMRS + dx dummies
        r0, p0 = stats.pearsonr(mdf["lx_t2"].to_numpy(), yv)
        M1 = sm.add_constant(ymrs_tot)
        r1, p1 = stats.pearsonr(sm.OLS(mdf["lx_t2"].to_numpy(), M1).fit().resid, sm.OLS(yv, M1).fit().resid)
        M2 = sm.add_constant(np.column_stack([ymrs_tot, gdum]))
        r2, p2 = stats.pearsonr(sm.OLS(mdf["lx_t2"].to_numpy(), M2).fit().resid, sm.OLS(yv, M2).fit().resid)
        mc_rows.append({
            "test": "YMRS_Controlled_Partial", "name": cname, "n": len(mdf),
            "r_T2_OOF": float(r0), "p_T2_OOF": float(p0),
            "partial_r_YMRS": float(r1), "partial_p_YMRS": float(p1),
            "partial_r_YMRS_dx": float(r2), "partial_p_YMRS_dx": float(p2),
        })
        print(f"  [YMRS ctrl] {cname:30s}: raw={r0:+.3f}(p={p0:.4f}) | |YMRS={r1:+.3f}(p={p1:.4f}) | |YMRS+dx={r2:+.3f}(p={p2:.4f})")

    pd.DataFrame(mc_rows).to_csv(os.path.join(REV_DIR, "r2_activation_model_comparison.csv"), index=False)

    # =========================================================================
    # BLOCK 5: Detailed SCID Provenance Audit (18 BD+ADHD + 9 SCHZ+ADHD)
    # =========================================================================
    print("\n=== [Block 5] Detailed SCID Provenance Audit (18 BD+ADHD & 9 SCHZ+ADHD) ===")
    dx_cols = [f"scid_dx{i}" for i in range(1, 9)]
    alc_cols = [f"scid_alc{i}" for i in range(1, 9)]
    def_cols = [f"scid_dxdef{i}" for i in range(1, 9)]
    prov_rows = []
    sub_all = df_st[df_st["scid_group5"].isin(["BP+ADHD"]) | ((df_st["diagnosis"] == "SCHZ") & (scid_st["SCID_ADHD"].values == 1))].merge(
        scid_raw[["participant_id"] + dx_cols + alc_cols + def_cols], on="participant_id", how="left"
    )
    in_fmri = set(pids_fc)
    for _, r in sub_all.iterrows():
        adhd_slot, adhd_code, adhd_st, adhd_def = "", "", "", ""
        for i in range(1, 9):
            val = str(r.get(f"scid_dx{i}", ""))
            if "314" in val or "attention" in val.lower():
                adhd_slot = f"scid_dx{i}"
                adhd_code = val
                adhd_st = r.get(f"scid_alc{i}", "")
                adhd_def = r.get(f"scid_dxdef{i}", "")
                break
        prov_rows.append({
            "participant_id": r["participant_id"],
            "recruitment_dx": r["diagnosis"],
            "scid_group5": r["scid_group5"],
            "in_rsfMRI_N199": int(r["participant_id"] in in_fmri),
            "primary_scid_dx1": str(r.get("scid_dx1", "")),
            "adhd_slot": adhd_slot,
            "adhd_dx_code": adhd_code,
            "adhd_status_code": adhd_st,
            "adhd_deferred_flag": adhd_def,
            "ACDS_Attention": r.get("adult_attention", np.nan),
            "ACDS_Hyperactivity": r.get("adult_hyperactivity", np.nan),
            "ASRS_total": r.get("asrs_score", np.nan),
        })
    prov_df = pd.DataFrame(prov_rows).sort_values(["recruitment_dx", "adhd_status_code", "participant_id"])
    prov_df.to_csv(os.path.join(REV_DIR, "r2_scid_provenance_audit.csv"), index=False)
    print(f"  Saved {len(prov_df)} rows (BD+ADHD={int((prov_df['recruitment_dx']=='BIPOLAR').sum())}, SCHZ+ADHD={int((prov_df['recruitment_dx']=='SCHZ').sum())})")
    print("  ADHD slot distribution:")
    print(prov_df.groupby(["recruitment_dx", "adhd_slot", "adhd_status_code"]).size().to_string())
    print("  Mean ACDS/ASRS by recruitment_dx & status (1=Current, 2=Past):")
    print(prov_df.groupby(["recruitment_dx", "adhd_status_code"])[["ACDS_Attention", "ACDS_Hyperactivity", "ASRS_total"]].mean().round(2).to_string())

    print(f"\n=== ALL ROUND 2 CRITICAL ANALYSES COMPLETED CLEANLY in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
