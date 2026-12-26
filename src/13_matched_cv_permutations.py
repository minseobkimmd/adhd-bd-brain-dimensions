"""Step 18 (Round 4 Pre-Submission Fix): Exact 200-Split Matched CV Permutation Tests (B = 5,000).

Fixes the split-count mismatch discovered in Round 4 review:
  Previously (15_run_round2_critical_analyses.py), T_obs averaged 40x5 = 200 folds,
  whereas each permutation averaged only 1 cached 5-fold split (cache[pi % 10]).

Here, BOTH T_obs AND every permutation T_perm^(b) (b = 1..5,000) are evaluated
on the EXACT SAME 40x5 = 200 RepeatedStratifiedKFold splits using identical
in-fold parametric Empirical Bayes ComBat, covariate OLS residualization,
and z-scoring.

Fast exact algebra:
  - ComBat + X residualization depend only on X and covariates (invariant to Y permutation),
    so they are fitted once per split (200 times total per model).
  - When p > n_tr, thin SVD Xtr = U S V^T maps Xtr -> U S and Xte -> Xte V,
    preserving singular values, V, and test projections Xte @ U to ~1e-14.
  - Exact OLS residualization operators M_tr = I - D_tr pinv(D_tr) and A_te = D_te pinv(D_tr)
    vectorize Y residualization across chunks of 500 permutations simultaneously.
"""
from __future__ import annotations

import sys as _sys
import os as _os
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from statsmodels.stats.multitest import multipletests

core = load_src_module("core_plsc", "03_plsc_core.py")
scid_mod = load_src_module("scid_mod", "04_scid_coding.py")
u10 = load_src_module("u10_plsc", "07_discovery_3tier_plsc.py")

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
REV_DIR = os.path.join(BASE_DIR, "analysis", "revised")

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
N_PERM = 5000
CHUNK = 500

CLIN8_COLS = u10.CLIN8_COLS
CLIN6_COLS = u10.CLIN6_COLS
SR8_COLS = u10.SR8_COLS
CORE4 = ["SCID_ADHD", "SCID_Bipolar_I", "SCID_Schizoaffective", "SCID_Pure_SCHZ"]
AB2 = ["SCID_ADHD", "SCID_Bipolar_I"]


def batched_pearson_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r along axis=1 for arrays shaped (B, n_te, n_lv)."""
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = np.sum(ac * bc, axis=1)
    den = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1))
    return np.where(den > 1e-15, num / den, 0.0)


def build_resid_ops(C_tr: np.ndarray, C_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact OLS residualization operators matching core.fit_deconfound / apply_deconfound."""
    c_mean = C_tr.mean(axis=0)
    c_std = C_tr.std(axis=0, ddof=1)
    c_std = np.where(c_std < 1e-10, 1.0, c_std)
    D_tr = np.column_stack([np.ones(len(C_tr)), (C_tr - c_mean) / c_std])
    D_te = np.column_stack([np.ones(len(C_te)), (C_te - c_mean) / c_std])
    pinv_D = np.linalg.pinv(D_tr)
    M_tr = np.eye(len(C_tr)) - D_tr @ pinv_D
    A_te = D_te @ pinv_D
    return M_tr, A_te


def run_exact_matched_cv_perm(
    X_raw: np.ndarray,
    Y_raw: np.ndarray,
    batch: np.ndarray,
    X_bio_cov: np.ndarray,
    X_deconf_cov: np.ndarray,
    Y_deconf_cov: np.ndarray,
    strat_labels: np.ndarray,
    n_lv_eval: int,
    n_perm_cv: int = N_PERM,
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
    seed: int = SEED,
    perm_within_groups: np.ndarray | None = None,
    verify_equiv: bool = False,
    chunk_size: int = CHUNK,
) -> dict:
    """Exact matched 40x5 = 200-split CV permutation test."""
    n = len(Y_raw)
    n_lv = min(n_lv_eval, X_raw.shape[1], Y_raw.shape[1])
    total_folds = n_splits * n_repeats

    # Pre-generate all B permutation index rows once (fixed across all 200 splits!)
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

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    obs_fold_r = np.empty((n_repeats, n_splits, n_lv), dtype=np.float64)
    null_sum = np.zeros((n_perm_cv, n_lv), dtype=np.float64)

    for si, (tr, te) in enumerate(rskf.split(X_raw, strat_labels)):
        ri, fi = divmod(si, n_splits)

        # 1. Fit ComBat + X deconfound on training fold only
        cb = u10.fit_combat(X_raw[tr], batch[tr], X_bio_cov[tr])
        Xtr_cb = u10.apply_combat(X_raw[tr], batch[tr], X_bio_cov[tr], cb)
        Xte_cb = u10.apply_combat(X_raw[te], batch[te], X_bio_cov[te], cb)
        mx = core.fit_deconfound(Xtr_cb, X_deconf_cov[tr])
        Xtr = core.apply_deconfound(Xtr_cb, X_deconf_cov[tr], mx)
        Xte = core.apply_deconfound(Xte_cb, X_deconf_cov[te], mx)

        # 2. Exact Gram kernels (eliminates p completely; invariant to positive scaling of lxt!)
        #    Note: for R = (Xtr^T Ytr)/denom, R^T R = Ytr^T K_tr Ytr, and Xte R V = (K_te Ytr) V
        denom = float(len(tr) - 1)
        K_tr = (Xtr @ Xtr.T) / (denom * denom)  # (n_tr, n_tr)
        K_te = (Xte @ Xtr.T) / denom            # (n_te, n_tr)
        n_tr, n_te, q = len(tr), len(te), Y_raw.shape[1]

        # 3. Exact OLS residualization operators for Y
        M_tr, A_te = build_resid_ops(Y_deconf_cov[tr], Y_deconf_cov[te])

        # 4. Observed fold correlation (using exact same Gram-kernel path)
        Ytr_res_o = M_tr @ Y_raw[tr]
        Yte_res_o = Y_raw[te] - A_te @ Y_raw[tr]
        rm_o = Ytr_res_o.mean(axis=0, keepdims=True)
        rs_o = Ytr_res_o.std(axis=0, ddof=1, keepdims=True)
        rs_o = np.where(rs_o < 1e-10, 1.0, rs_o)
        Ytr_o = (Ytr_res_o - rm_o) / rs_o
        Yte_o = (Yte_res_o - rm_o) / rs_o

        G_o = Ytr_o.T @ (K_tr @ Ytr_o)
        _, evec_o = np.linalg.eigh(G_o)
        Vk_o = evec_o[:, ::-1][:, :n_lv]
        lxt_o = (K_te @ Ytr_o) @ Vk_o
        lyt_o = Yte_o @ Vk_o
        r_obs_vec = batched_pearson_r(lxt_o[None, :, :], lyt_o[None, :, :])[0]
        obs_fold_r[ri, fi] = r_obs_vec

        # Optional strict numerical equivalence assertion on first split
        if verify_equiv and si == 0:
            my_ref = core.fit_deconfound(Y_raw[tr], Y_deconf_cov[tr])
            Ytr_ref = core.apply_deconfound(Y_raw[tr], Y_deconf_cov[tr], my_ref)
            Yte_ref = core.apply_deconfound(Y_raw[te], Y_deconf_cov[te], my_ref)
            y_diff = max(
                float(np.max(np.abs(Ytr_o - Ytr_ref))),
                float(np.max(np.abs(Yte_o - Yte_ref))),
            )
            U_ref, _, Vt_ref = np.linalg.svd((Xtr.T @ Ytr_ref) / denom, full_matrices=False)
            lxt_ref = Xte @ U_ref[:, :n_lv]
            lyt_ref = Yte_ref @ Vt_ref[:n_lv].T
            r_ref = np.array([
                float(np.corrcoef(lxt_ref[:, k], lyt_ref[:, k])[0, 1]) for k in range(n_lv)
            ])
            r_signed_diff = float(np.max(np.abs(r_obs_vec - r_ref)))
            print(f"  [EQUIV CHECK split 0] Y_max_abs_diff={y_diff:.2e} | r_signed_diff={r_signed_diff:.2e}")
            assert y_diff < 1e-11, f"Y residualization mismatch: {y_diff}"
            assert r_signed_diff < 1e-11, f"Gram-kernel vs SVD correlation mismatch: {r_signed_diff}"

        # 5. Fast BLAS-batched exact permutation evaluation on the exact same split
        for start in range(0, n_perm_cv, chunk_size):
            end = min(start + chunk_size, n_perm_cv)
            C = end - start
            Pc = P_idx[start:end]
            # (C, n_tr, q) -> (n_tr, C*q) for single BLAS dgemm
            Y_tr_raw_2d = Y_raw[Pc[:, tr]].transpose(1, 0, 2).reshape(n_tr, C * q)
            Y_te_raw_2d = Y_raw[Pc[:, te]].transpose(1, 0, 2).reshape(n_te, C * q)

            Y_tr_res_2d = M_tr @ Y_tr_raw_2d
            Y_te_res_2d = Y_te_raw_2d - A_te @ Y_tr_raw_2d

            Y_tr_res = Y_tr_res_2d.reshape(n_tr, C, q)
            r_mean = Y_tr_res.mean(axis=0, keepdims=True)
            r_std = Y_tr_res.std(axis=0, ddof=1, keepdims=True)
            r_std = np.where(r_std < 1e-10, 1.0, r_std)
            Y_tr = (Y_tr_res - r_mean) / r_std                      # (n_tr, C, q)
            Y_te = (Y_te_res_2d.reshape(n_te, C, q) - r_mean) / r_std  # (n_te, C, q)

            Y_tr_2d = Y_tr.reshape(n_tr, C * q)
            KY = (K_tr @ Y_tr_2d).reshape(n_tr, C, q)
            Kte_Y = (K_te @ Y_tr_2d).reshape(n_te, C, q)

            # Batched (C, q, q) Gram matrix via BLAS bmm (@)
            Y_tr_b = Y_tr.transpose(1, 0, 2)       # (C, n_tr, q)
            KY_b = KY.transpose(1, 0, 2)           # (C, n_tr, q)
            G = np.matmul(Y_tr_b.transpose(0, 2, 1), KY_b)  # (C, q, q)
            _, evecs = np.linalg.eigh(G)
            Vk = evecs[:, :, -n_lv:][:, :, ::-1]   # (C, q, n_lv)

            lxt = np.matmul(Kte_Y.transpose(1, 0, 2), Vk)  # (C, n_te, n_lv)
            lyt = np.matmul(Y_te.transpose(1, 0, 2), Vk)   # (C, n_te, n_lv)
            null_sum[start:end] += batched_pearson_r(lxt, lyt)

    T_obs = obs_fold_r.reshape(-1, n_lv).mean(axis=0)
    T_null = null_sum / float(total_folds)
    fold_sd = obs_fold_r.reshape(-1, n_lv).std(axis=0, ddof=1)
    repeat_sd = obs_fold_r.mean(axis=1).std(axis=0, ddof=1)
    frac_pos = (obs_fold_r.reshape(-1, n_lv) > 0).mean(axis=0)
    exceed = (T_null >= T_obs[None, :]).sum(axis=0).astype(np.int64)
    p_cv = (1.0 + exceed) / (n_perm_cv + 1.0)

    return {
        "T_obs": T_obs,
        "fold_sd": fold_sd,
        "repeat_sd": repeat_sd,
        "frac_pos": frac_pos,
        "exceed": exceed,
        "p_cv": p_cv,
        "null_mean": T_null.mean(axis=0),
        "null_sd": T_null.std(axis=0, ddof=1),
        "null_95": np.percentile(T_null, 95, axis=0),
    }


def main():
    t0 = time.time()
    print("=== Step 18: Exact 200-Split Matched CV Permutations (B = 5,000) ===")

    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)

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

    def get_cfg_spec(cfg: str):
        if cfg == "T1_AB2_AB":     return "ab",   "scid", AB2
        if cfg == "T1_Core4_All":  return "all",  "scid", CORE4
        if cfg == "T1_Core4_Clin": return "clin", "scid", CORE4
        if cfg == "T2_Clin8":      return "clin", "df",   CLIN8_COLS
        if cfg == "T2_AB6":        return "ab",   "df",   CLIN6_COLS
        if cfg == "T3_AB14":       return "ab",   "df",   CLIN6_COLS + SR8_COLS
        if cfg == "T3_Clin16":     return "clin", "df",   CLIN8_COLS + SR8_COLS
        if cfg == "T3_All8":       return "all",  "df",   SR8_COLS
        raise ValueError(f"Unknown cfg: {cfg}")

    bm_s = pd.read_csv(os.path.join(REV_DIR, "p0_singlemod_125_fdr.csv"))
    prev_hr = pd.read_csv(os.path.join(REV_DIR, "r2_highres_cv_perm.csv"))
    bm_upd = bm_s.copy()
    bm_upd["p_cv_matched200"] = bm_upd["cv_p_perm"].astype(np.float64)

    disc_rows = prev_hr[~prev_hr["model"].str.startswith("LCGO_")].copy()
    out_rows = []

    print(f"\n--- Running 9 Discovery Models (exact 40x5=200 splits, B={N_PERM}) ---")
    for ri, row in enumerate(disc_rows.itertuples()):
        cfg, mod = row.model.split("__")
        lv = row.LV
        k = int(lv.replace("LV", "")) - 1
        coh_f, y_src, y_cols = get_cfg_spec(cfg)
        X_all, df_m, sc_m, bcols = mod_data[mod]
        if coh_f == "ab":
            idx = np.flatnonzero(df_m["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
        elif coh_f == "clin":
            idx = np.flatnonzero(df_m["is_clinical"].to_numpy() == 1)
        else:
            idx = np.arange(len(df_m))

        bio_sub = df_m.iloc[idx][bcols].to_numpy(dtype=np.float64)
        bat_sub = df_m.iloc[idx]["scanner_35426"].to_numpy(dtype=int)
        dx_sub = df_m.iloc[idx]["diagnosis"].to_numpy()
        Y_sub = (sc_m if y_src == "scid" else df_m).iloc[idx][y_cols].to_numpy(dtype=np.float64)
        ycov_sub = np.column_stack([bio_sub, bat_sub.astype(np.float64)])

        ts = time.time()
        res = run_exact_matched_cv_perm(
            X_all[idx], Y_sub, bat_sub, bio_sub, bio_sub, ycov_sub, dx_sub,
            n_lv_eval=k + 1, n_perm_cv=N_PERM, verify_equiv=(ri == 0),
        )
        dt = time.time() - ts

        mask = (bm_upd["config"] == cfg) & (bm_upd["modality"] == mod) & (bm_upd["LV"] == lv)
        bm_upd.loc[mask, "p_cv_matched200"] = float(res["p_cv"][k])

        out_rows.append({
            "model": row.model,
            "category": "Discovery",
            "LV": lv,
            "N": int(len(idx)),
            "n_splits_matched": N_SPLITS * N_REPEATS,
            "B": N_PERM,
            "cv_r_200": float(res["T_obs"][k]),
            "fold_sd": float(res["fold_sd"][k]),
            "repeat_sd": float(res["repeat_sd"][k]),
            "frac_pos_folds": float(res["frac_pos"][k]),
            "exceedances": int(res["exceed"][k]),
            "p_cv_matched200": float(res["p_cv"][k]),
            "null_mean": float(res["null_mean"][k]),
            "null_sd": float(res["null_sd"][k]),
            "null_95": float(res["null_95"][k]),
            "p_cv_prev_5split": float(row.p_cv_5000),
            "exceed_prev_5split": int(row.exceed_cnt_5000),
            "elapsed_sec": round(dt, 2),
        })
        print(
            f"  {row.model:26s} {lv} (N={len(idx):3d}): r={res['T_obs'][k]:+.3f} "
            f"(fSD={res['fold_sd'][k]:.3f}, rSD={res['repeat_sd'][k]:.3f}, pos={100*res['frac_pos'][k]:.1f}%) | "
            f"exc={int(res['exceed'][k]):4d}/{N_PERM} p={res['p_cv'][k]:.5f} "
            f"(prev_5spl={row.p_cv_5000:.5f}, exc={int(row.exceed_cnt_5000)}) [{dt:.1f}s]"
        )

    # Recompute catalog-wide BH-FDR across ALL 125 single-block LVs
    _, q_125, _, _ = multipletests(bm_upd["p_cv_matched200"], method="fdr_bh")
    bm_upd["q_cv_125_matched200"] = q_125
    n_fdr = int((q_125 < 0.05).sum())
    print(f"\n  Catalog-wide BH-FDR (125 LVs, matched 200-split): {n_fdr} / 125 rejected at q < 0.05")
    for rr in out_rows:
        cfg, mod = rr["model"].split("__")
        qv = float(bm_upd[(bm_upd["config"] == cfg) & (bm_upd["modality"] == mod) & (bm_upd["LV"] == rr["LV"])]["q_cv_125_matched200"].iloc[0])
        rr["q_cv_125_bh"] = qv

    # --- 3 LCGO Models (exact 40x5=200 splits, B=5,000) ---
    print(f"\n--- Running 3 LCGO Models (exact 40x5=200 splits, B={N_PERM}) ---")
    idx_a_tr = np.flatnonzero(df_st["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy())
    Y_bin_st = (df_st["scid_group5"].to_numpy() == "BP-only").astype(np.float64)[:, None]
    bio_st = df_st[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64)
    bat_st = df_st["scanner_35426"].to_numpy(dtype=int)
    dx_st = df_st["scid_group5"].to_numpy()

    idx_b1_tr = np.flatnonzero(df_fc["scid_group5"].isin(["ADHD", "BP-only", "SCHZ"]).to_numpy())
    bio_fc = df_fc[["age", "gender_M", "mean_fd"]].to_numpy(dtype=np.float64)
    bat_fc = df_fc["scanner_35426"].to_numpy(dtype=int)
    dx_fc = df_fc["scid_group5"].to_numpy()
    X_fc_all = fc_npz["fc_net_gsr"].astype(np.float64)

    for lname, X_u, Y_u, bt_u, b_u, s_u in [
        ("LCGO_A1_Morph_Diff", st_npz["morph_150"].astype(np.float64)[idx_a_tr], Y_bin_st[idx_a_tr], bat_st[idx_a_tr], bio_st[idx_a_tr], dx_st[idx_a_tr]),
        ("LCGO_A2_MIND_Diff",  md_npz["mind_degree"].astype(np.float64)[idx_a_tr], Y_bin_st[idx_a_tr], bat_st[idx_a_tr], bio_st[idx_a_tr], dx_st[idx_a_tr]),
        ("LCGO_B1_rsFC_Clin8_Act", X_fc_all[idx_b1_tr], df_fc.iloc[idx_b1_tr][CLIN8_COLS].to_numpy(dtype=np.float64), bat_fc[idx_b1_tr], bio_fc[idx_b1_tr], dx_fc[idx_b1_tr]),
    ]:
        ts = time.time()
        yc_u = np.column_stack([b_u, bt_u.astype(np.float64)])
        res = run_exact_matched_cv_perm(
            X_u, Y_u, bt_u, b_u, b_u, yc_u, s_u,
            n_lv_eval=1, n_perm_cv=N_PERM,
        )
        dt = time.time() - ts
        prev_row = prev_hr[prev_hr["model"] == lname].iloc[0]
        out_rows.append({
            "model": lname,
            "category": "LCGO",
            "LV": "LV1",
            "N": int(len(Y_u)),
            "n_splits_matched": N_SPLITS * N_REPEATS,
            "B": N_PERM,
            "cv_r_200": float(res["T_obs"][0]),
            "fold_sd": float(res["fold_sd"][0]),
            "repeat_sd": float(res["repeat_sd"][0]),
            "frac_pos_folds": float(res["frac_pos"][0]),
            "exceedances": int(res["exceed"][0]),
            "p_cv_matched200": float(res["p_cv"][0]),
            "null_mean": float(res["null_mean"][0]),
            "null_sd": float(res["null_sd"][0]),
            "null_95": float(res["null_95"][0]),
            "p_cv_prev_5split": float(prev_row["p_cv_5000"]),
            "exceed_prev_5split": int(prev_row["exceed_cnt_5000"]),
            "q_cv_125_bh": np.nan,
            "elapsed_sec": round(dt, 2),
        })
        print(
            f"  {lname:26s} LV1 (N={len(Y_u):3d}): r={res['T_obs'][0]:+.3f} "
            f"(fSD={res['fold_sd'][0]:.3f}, rSD={res['repeat_sd'][0]:.3f}, pos={100*res['frac_pos'][0]:.1f}%) | "
            f"exc={int(res['exceed'][0]):4d}/{N_PERM} p={res['p_cv'][0]:.5f} "
            f"(prev_5spl={prev_row['p_cv_5000']:.5f}, exc={int(prev_row['exceed_cnt_5000'])}) [{dt:.1f}s]"
        )

    # --- Within-Diagnosis Retrained Functional PLSC (exact 40x5=200 splits, B=5,000, within-dx perm) ---
    print(f"\n--- Running Within-Diagnosis Retrained Functional PLSC (exact 40x5=200 splits, B={N_PERM}) ---")
    idx_c98 = np.flatnonzero(df_fc["is_clinical"].to_numpy() == 1)
    X98 = X_fc_all[idx_c98]
    Y98 = df_fc.iloc[idx_c98][CLIN8_COLS].to_numpy(dtype=np.float64)
    g98 = df_fc.iloc[idx_c98]["scid_group5"].to_numpy()
    bat98 = bat_fc[idx_c98]
    bio98 = bio_fc[idx_c98]
    ycov98 = df_fc.iloc[idx_c98][["age", "gender_M", "mean_fd", "eTIV_L", "scanner_35426"]].to_numpy(dtype=np.float64)
    dums98 = np.column_stack([(g98 == g).astype(np.float64) for g in ["ADHD", "BP-only", "BP+ADHD"]])
    X_cov_wd = np.column_stack([bio98, dums98])
    Y_cov_wd = np.column_stack([ycov98, dums98])

    ts = time.time()
    res_wd = run_exact_matched_cv_perm(
        X98, Y98, bat98, bio98, X_cov_wd, Y_cov_wd, g98,
        n_lv_eval=1, n_perm_cv=N_PERM, perm_within_groups=g98,
    )
    dt = time.time() - ts
    out_rows.append({
        "model": "WithinDx_Retrained__rsFC_Net36",
        "category": "WithinDx",
        "LV": "LV1",
        "N": int(len(Y98)),
        "n_splits_matched": N_SPLITS * N_REPEATS,
        "B": N_PERM,
        "cv_r_200": float(res_wd["T_obs"][0]),
        "fold_sd": float(res_wd["fold_sd"][0]),
        "repeat_sd": float(res_wd["repeat_sd"][0]),
        "frac_pos_folds": float(res_wd["frac_pos"][0]),
        "exceedances": int(res_wd["exceed"][0]),
        "p_cv_matched200": float(res_wd["p_cv"][0]),
        "null_mean": float(res_wd["null_mean"][0]),
        "null_sd": float(res_wd["null_sd"][0]),
        "null_95": float(res_wd["null_95"][0]),
        "p_cv_prev_5split": 0.025,
        "exceed_prev_5split": -1,
        "q_cv_125_bh": np.nan,
        "elapsed_sec": round(dt, 2),
    })
    print(
        f"  {'WithinDx_Retrained_rsFC':26s} LV1 (N={len(Y98):3d}): r={res_wd['T_obs'][0]:+.3f} "
        f"(fSD={res_wd['fold_sd'][0]:.3f}, rSD={res_wd['repeat_sd'][0]:.3f}, pos={100*res_wd['frac_pos'][0]:.1f}%) | "
        f"exc={int(res_wd['exceed'][0]):4d}/{N_PERM} p={res_wd['p_cv'][0]:.5f} (prev_2000=0.025) [{dt:.1f}s]"
    )

    out_path = os.path.join(REV_DIR, "r4_exact_matched_cv_perm.csv")
    pd.DataFrame(out_rows).to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(out_rows)} rows) | Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
