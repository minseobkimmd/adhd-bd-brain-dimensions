"""Step 11: Final Statistical Reconciliation for BP:CNNI v2.

Fixes and computes:
  1. Leak-free in-fold H0: rank <= 1 test (B=2,000) using IDENTICAL c72_base
     fold cache & in-fold Y covariate residualization -> exact parity with
     Table 2 (Tier_Eq LV2 obs r = 0.203444; Raw_Z LV2 obs r = 0.224355).
  2. Canonical SA CLR LV1-LV3 using IDENTICAL c72_clrdx cache from
     07_run_final_6_freeze.py -> exact parity (CV r = 0.3343, p = 0.0120)
     across Table 2, Table 3, and Table S6; updates v2_t1_n72_plsc_table2.csv.
  3. HC3 heteroscedasticity-robust OLS slope-interaction tests (both Y|X and
     X|Y) on exact OOF scores for CT+SA (Dx-rm), SA LogProp (Dx-rm), and SA CLR
     (Dx-rm).
  4. Stratified bootstrap 95% CIs (B=2,000) for comorbid BD+ADHD ADHD->BD
     relative position on CT+SA Tier_Eq LV1, Raw_Z LV1, Global D68 (T1w n=18
     and fMRI n=12).
  5. Complete T1w N=72 SA-exploration multiplicity table (M=18) from
     v2_final5_sa_decomp_and_fdr.csv.
  6. Exact cosine similarity between equal-weight 14-scale vector v_equal and
     CT+SA / SA CLR clinical weight vectors V.

Outputs (all inside d:/project/ds000030/analysis/unified_v2/):
  - v2_t1_n72_rank1_infold_fixed.csv
  - v2_slope_hc3_and_comorbid_cis.csv
  - v2_t1_n72_sa_family_fdr.csv
  - Updates SA_CLR_68_DxRm_Y14 rows in v2_t1_n72_plsc_table2.csv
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

s10 = SourceFileLoader(
    "s10_r11",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "10_run_t1_n72_plsc_discovery_table.py"),
).load_module()
m07 = s10.m07
m05 = s10.m05
m03 = s10.m03
m18 = s10.m18
u10 = s10.u10

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("DS000030_BASE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "unified_v2")
SEED = 42
N_SPLITS = 5
N_REPEATS = 40
N_PERM_CLR = 5000
N_PERM_RANK = 2000
CHUNK = 1000
CLIN6 = s10.CLIN6
SR8 = s10.SR8
Y14_NAMES = CLIN6 + SR8


def run_infold_rank1_test(
    cache: list[dict],
    X_full: np.ndarray,
    Y_raw: np.ndarray,
    ycov_full: np.ndarray,
    x_keys: list[str],
    x_mode: str,
    y_mode: str,
    n_perm: int = 2000,
    seed: int = SEED,
) -> dict:
    """Exact leak-free in-fold 200-split H0: rank <= 1 test matching eval_plsc_cv exactly."""
    n, q = Y_raw.shape
    n_folds = len(cache)
    x_sls = [slice(0, 68), slice(68, 136)] if x_keys == ["CT", "SA"] else [slice(0, X_full.shape[1])]
    y_sls = m03.get_y_slices_for(y_mode, q)

    # Full-sample rank-1 decomposition in covariate-residualized space (for FL H0: rank <= 1)
    Yz_full = m03.resid_zscore(Y_raw, ycov_full)
    x_sc_f = m03.block_scales(X_full, x_sls, "Raw_Z" if x_mode == "Raw_Z" else "Block")
    y_sc_f = m03.block_scales(Yz_full, y_sls, y_mode)
    Xf_b = m03.apply_blk(X_full, x_sls, x_sc_f)
    Yf_b = m03.apply_blk(Yz_full, y_sls, y_sc_f)
    Uf, _, _ = np.linalg.svd((Xf_b.T @ Yf_b) / float(n - 1), full_matrices=False)
    t1_f = Xf_b @ Uf[:, 0]
    beta1_f = (t1_f @ Yf_b) / max(float(t1_f @ t1_f), 1e-12)
    Yhat1_res = np.outer(t1_f, beta1_f)
    E_Y_res = Yf_b - Yhat1_res

    rng = np.random.default_rng(seed)
    P = np.array([rng.permutation(n) for _ in range(n_perm)], dtype=np.int32)

    obs_lv2_r = 0.0
    obs_dcov2 = 0.0
    obs_defl_r = 0.0
    null_lv2_unres = np.zeros(n_perm, dtype=np.float64)
    null_dcov2_unres = np.zeros(n_perm, dtype=np.float64)
    null_defl = np.zeros(n_perm, dtype=np.float64)
    null_fl_lv2 = np.zeros(n_perm, dtype=np.float64)
    null_fl_dcov2 = np.zeros(n_perm, dtype=np.float64)

    for f in cache:
        tr, te = f["tr"], f["te"]
        n_tr, n_te = len(tr), len(te)
        denom = float(n_tr - 1)
        M_tr, A_te = m18.build_resid_ops(ycov_full[tr], ycov_full[te])

        Xtr = np.concatenate([f["Z_ct_tr"], f["Z_sa_tr"]], axis=1)
        Xte = np.concatenate([f["Z_ct_te"], f["Z_sa_te"]], axis=1)
        x_sc = m03.block_scales(Xtr, x_sls, "Raw_Z" if x_mode == "Raw_Z" else "Block")
        Xtr_b = m03.apply_blk(Xtr, x_sls, x_sc)
        Xte_b = m03.apply_blk(Xte, x_sls, x_sc)

        # In-fold Y residualization & block scaling (identical to eval_plsc_cv)
        Ytr_r = M_tr @ Y_raw[tr]
        Yte_r = Y_raw[te] - A_te @ Y_raw[tr]
        ym = Ytr_r.mean(0, keepdims=True)
        ys = np.where(Ytr_r.std(0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_r.std(0, ddof=1, keepdims=True))
        Ytr_z = (Ytr_r - ym) / ys
        Yte_z = (Yte_r - ym) / ys
        y_sc = m03.block_scales(Ytr_z, y_sls, y_mode)
        Ytr_b = m03.apply_blk(Ytr_z, y_sls, y_sc)
        Yte_b = m03.apply_blk(Yte_z, y_sls, y_sc)

        S_tr = (Xtr_b.T @ Ytr_b) / denom
        U, _, Vt = np.linalg.svd(S_tr, full_matrices=False)
        U2, V2 = U[:, :2], Vt[:2].T
        lxt = Xte_b @ U2
        lyt = Yte_b @ V2
        obs_lv2_r += float(stats.pearsonr(lxt[:, 1], lyt[:, 1])[0])
        lc2 = lxt[:, 1] - lxt[:, 1].mean()
        yc2 = lyt[:, 1] - lyt[:, 1].mean()
        obs_dcov2 += float((lc2 @ yc2) / float(n_te - 1))

        # In-fold rank-1 deflation
        t1_tr = Xtr_b @ U2[:, 0]
        s1_tr = Ytr_b @ V2[:, 0]
        p1 = (Xtr_b.T @ t1_tr) / max(float(t1_tr @ t1_tr), 1e-12)
        q1 = (Ytr_b.T @ s1_tr) / max(float(s1_tr @ s1_tr), 1e-12)
        Xd_tr = Xtr_b - np.outer(t1_tr, p1)
        Xd_te = Xte_b - np.outer(Xte_b @ U2[:, 0], p1)
        Yd_tr = Ytr_b - np.outer(s1_tr, q1)
        Yd_te = Yte_b - np.outer(Yte_b @ V2[:, 0], q1)
        Ur, _, Vtr = np.linalg.svd((Xd_tr.T @ Yd_tr) / denom, full_matrices=False)
        obs_defl_r += float(stats.pearsonr(Xd_te @ Ur[:, 0], Yd_te @ Vtr[0])[0])

        # Gram kernels for fast exact batched permutations
        K_tr = (Xtr_b @ Xtr_b.T) / (denom * denom)
        K_te = (Xte_b @ Xtr_b.T) / denom
        Xte_c_K = ((Xte_b - Xte_b.mean(0, keepdims=True)) @ Xtr_b.T) / denom
        Kd_tr = (Xd_tr @ Xd_tr.T) / (denom * denom)
        Kd_te = (Xd_te @ Xd_tr.T) / denom
        Yd_all = np.zeros((n, q), dtype=np.float64)
        Yd_all[tr] = Yd_tr
        Yd_all[te] = Yd_te

        for st in range(0, n_perm, CHUNK):
            en = min(st + CHUNK, n_perm)
            C = en - st
            Pc = P[st:en]

            # (1,2) Unrestricted raw-Y permutation with EXACT in-fold M_tr / A_te re-residualization
            Yt_raw = Y_raw[Pc[:, tr]].transpose(1, 0, 2).reshape(n_tr, C * q)
            Ye_raw = Y_raw[Pc[:, te]].transpose(1, 0, 2).reshape(n_te, C * q)
            Yt = (M_tr @ Yt_raw).reshape(n_tr, C, q)
            Ye = (Ye_raw - A_te @ Yt_raw).reshape(n_te, C, q)
            rm = Yt.mean(0, keepdims=True)
            rs = np.where(Yt.std(0, ddof=1, keepdims=True) < 1e-10, 1.0, Yt.std(0, ddof=1, keepdims=True))
            Yt = (Yt - rm) / rs
            Ye = (Ye - rm) / rs
            if y_mode != "Raw_Z":
                for sl in y_sls:
                    bn = np.sqrt(np.maximum(np.sum(Yt[:, :, sl] ** 2, axis=(0, 2), keepdims=True), 1e-18))
                    Yt[:, :, sl] /= bn
                    Ye[:, :, sl] /= bn
            Y2d = Yt.reshape(n_tr, C * q)
            KY = (K_tr @ Y2d).reshape(n_tr, C, q)
            Kte_Y = (K_te @ Y2d).reshape(n_te, C, q)
            Kte_cY = (Xte_c_K @ Y2d).reshape(n_te, C, q)
            G = np.matmul(Yt.transpose(1, 2, 0), KY.transpose(1, 0, 2))
            ev, evec = np.linalg.eigh(G)
            v2p = evec[:, :, -2:-1]
            sig2 = np.sqrt(np.maximum(ev[:, -2], 1e-24))
            lxt_p = np.matmul(Kte_Y.transpose(1, 0, 2), v2p)
            lyt_p = np.matmul(Ye.transpose(1, 0, 2), v2p)
            null_lv2_unres[st:en] += m18.batched_pearson_r(lxt_p, lyt_p)[:, 0]
            lxt_cp = np.matmul(Kte_cY.transpose(1, 0, 2), v2p)[:, :, 0] / sig2[:, None]
            lyt_cp = lyt_p[:, :, 0] - lyt_p[:, :, 0].mean(1, keepdims=True)
            null_dcov2_unres[st:en] += np.sum(lxt_cp * lyt_cp, axis=1) / float(n_te - 1)

            # (3) Deflated rank-1 residual permutation
            Ydt = Yd_all[Pc[:, tr]].transpose(1, 0, 2)
            Yde = Yd_all[Pc[:, te]].transpose(1, 0, 2)
            rmd = Ydt.mean(0, keepdims=True)
            Ydt = Ydt - rmd
            Yde = Yde - rmd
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

            # (4) Freedman-Lane H0: rank <= 1 (in covariate-residualized space + re-apply M_tr/A_te in-fold)
            Yft_0 = (Yhat1_res[tr][:, None, :] + E_Y_res[Pc[:, tr]].transpose(1, 0, 2)).reshape(n_tr, C * q)
            Yfe_0 = (Yhat1_res[te][:, None, :] + E_Y_res[Pc[:, te]].transpose(1, 0, 2)).reshape(n_te, C * q)
            Yft = (M_tr @ Yft_0).reshape(n_tr, C, q)
            Yfe = (Yfe_0 - A_te @ Yft_0).reshape(n_te, C, q)
            rmf = Yft.mean(0, keepdims=True)
            Yft = Yft - rmf
            Yfe = Yfe - rmf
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
        "obs_lv2_r": obs_lv2_r,
        "obs_dcov2": obs_dcov2,
        "obs_defl_r": obs_defl_r,
        "p_lv2_unres": float((1 + np.sum(null_lv2_unres / n_folds >= obs_lv2_r)) / (n_perm + 1)),
        "p_dcov2_unres": float((1 + np.sum(null_dcov2_unres / n_folds >= obs_dcov2)) / (n_perm + 1)),
        "p_defl_r1": float((1 + np.sum(null_defl / n_folds >= obs_defl_r)) / (n_perm + 1)),
        "p_fl_r1_lv2": float((1 + np.sum(null_fl_lv2 / n_folds >= obs_lv2_r)) / (n_perm + 1)),
        "p_fl_r1_dcov2": float((1 + np.sum(null_fl_dcov2 / n_folds >= obs_dcov2)) / (n_perm + 1)),
    }


def hc3_ols_interaction(x: np.ndarray, y: np.ndarray, g_bin: np.ndarray) -> dict:
    """HC3 heteroscedasticity-robust OLS test for interaction term in y ~ 1 + xc + g + xc*g."""
    n = len(x)
    xc = x - x.mean()
    X = np.column_stack([np.ones(n), xc, g_bin, xc * g_bin])
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    h = np.sum((X @ XtX_inv) * X, axis=1)
    h = np.clip(h, 0.0, 1.0 - 1e-8)
    w = (e ** 2) / ((1.0 - h) ** 2)
    cov_hc3 = XtX_inv @ (X.T * w) @ X @ XtX_inv
    se = float(np.sqrt(max(cov_hc3[3, 3], 1e-18)))
    t_hc3 = float(b[3] / se)
    df = n - 4
    p_hc3 = float(2.0 * stats.t.sf(abs(t_hc3), df=df))
    # Also conventional OLS t/p for reference
    s2 = float(np.sum(e ** 2)) / df
    se_ols = float(np.sqrt(max(s2 * XtX_inv[3, 3], 1e-18)))
    t_ols = float(b[3] / se_ols)
    p_ols = float(2.0 * stats.t.sf(abs(t_ols), df=df))
    return {"beta_int": float(b[3]), "t_OLS": t_ols, "p_OLS": p_ols, "t_HC3": t_hc3, "p_HC3": p_hc3, "df": df}


def relpos_boot_ci(ad: np.ndarray, bd: np.ndarray, co: np.ndarray, B: int = 2000, seed: int = SEED) -> tuple[float, float, float]:
    obs = 100.0 * (co.mean() - ad.mean()) / (bd.mean() - ad.mean())
    rng = np.random.default_rng(seed)
    vals = np.empty(B, dtype=float)
    for b in range(B):
        ab = rng.choice(ad, len(ad), True).mean()
        bb = rng.choice(bd, len(bd), True).mean()
        cb = rng.choice(co, len(co), True).mean()
        vals[b] = 100.0 * (cb - ab) / (bb - ab) if abs(bb - ab) > 1e-6 else np.nan
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def main():
    t0 = time.time()
    print("=== Step 11: Final Statistical Reconciliation ===", flush=True)

    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    pids_st = list(st_npz["participant_ids"])
    pids_fc_set = set(fc_npz["participant_ids"])

    df_t1 = sc_df.set_index("participant_id").loc[pids_st].reset_index()
    ct_265 = st_npz["ct_68"].astype(float)
    sa_265 = st_npz["sa_68"].astype(float)
    idx72 = np.flatnonzero(np.isin(df_t1["scid_group5"], ["ADHD", "BP-only"]))
    idx_pr193 = np.flatnonzero(np.isin(df_t1["scid_group5"], ["CONTROL", "BP+ADHD", "SCHZ"]))

    df72 = df_t1.iloc[idx72].copy().reset_index(drop=True)
    df_pr193 = df_t1.iloc[idx_pr193].copy().reset_index(drop=True)
    g72 = df72["scid_group5"].to_numpy()
    g_pr193 = df_pr193["scid_group5"].to_numpy()
    yb72 = (g72 == "BP-only").astype(int)
    dx72 = yb72.astype(float)[:, None]
    m_ad72, m_bd72 = g72 == "ADHD", g72 == "BP-only"

    ct72, sa72 = ct_265[idx72], sa_265[idx72]
    ct_p193, sa_p193 = ct_265[idx_pr193], sa_265[idx_pr193]
    bio72 = df72[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_p193 = df_pr193[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bat72 = df72["scanner_35426"].to_numpy(int)
    bat_p193 = df_pr193["scanner_35426"].to_numpy(int)
    ycov72 = df72[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float)
    ycov72_wd = np.column_stack([ycov72, dx72])
    Y15_72 = np.column_stack([yb72.astype(float), df72[CLIN6].to_numpy(float), df72[SR8].to_numpy(float)])
    Y14_72 = Y15_72[:, 1:].copy()

    sa_lp72 = np.log(np.maximum(sa72 / sa72.sum(1, keepdims=True), 1e-12))
    sa_clr72 = np.log(np.maximum(sa72, 1e-12))
    sa_clr72 = sa_clr72 - sa_clr72.mean(axis=1, keepdims=True)

    sp72 = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros((72, 1)), g72))
    P72_w = m05.make_wd_perms(g72, N_PERM_CLR, SEED)
    c72_base = m05.build_cache_flex(sp72, ct72, sa72, bat72, bio72)
    c72_clrdx = m05.build_cache_flex(sp72, ct72, sa_clr72, bat72, bio72, extra_dx=dx72)
    c72_lpdx = m05.build_cache_flex(sp72, ct72, sa_lp72, bat72, bio72, extra_dx=dx72)

    def mk_full(ct, sa, ex_d=None):
        st = np.concatenate([ct, sa], axis=1)
        cb = u10.fit_combat(st, bat72, bio72)
        stc = u10.apply_combat(st, bat72, bio72, cb)
        cs = np.column_stack([bio72, ex_d]) if ex_d is not None else bio72
        zst = m03.resid_zscore(stc, cs)
        return {"CT": zst[:, :68], "SA": zst[:, 68:]}

    xf72_b = mk_full(ct72, sa72)
    xf72_clrdx = mk_full(ct72, sa_clr72, ex_d=dx72)
    xf72_lpdx = mk_full(ct72, sa_lp72, ex_d=dx72)

    # 1. Leak-free in-fold H0: rank <= 1 (exact parity with Table 2!)
    print("[1/5] Leak-free in-fold H0: rank <= 1 (B=2,000)...", flush=True)
    X72_full_cat = np.concatenate([xf72_b["CT"], xf72_b["SA"]], axis=1)
    r1_rows = []
    targets = {"Tier_Eq": 0.203444, "Raw_Z": 0.224355}
    for ym, exp_r in targets.items():
        rr = run_infold_rank1_test(c72_base, X72_full_cat, Y15_72, ycov72, ["CT", "SA"], "3Block_Eq", ym, n_perm=N_PERM_RANK, seed=SEED)
        diff = abs(rr["obs_lv2_r"] - exp_r)
        print(f"  [{ym:7s}] obs_lv2_r={rr['obs_lv2_r']:.6f} (Table 2={exp_r:.6f}, |diff|={diff:.2e}) | p_unres={rr['p_lv2_unres']:.4f} | p_defl={rr['p_defl_r1']:.4f} | p_FL_LV2={rr['p_fl_r1_lv2']:.4f} | p_FL_dCov2={rr['p_fl_r1_dcov2']:.4f}", flush=True)
        assert diff < 1e-5, f"Parity check FAILED for {ym}: diff={diff}"
        r1_rows.append({"Model": f"CT+SA_136_{ym}_Y15", **rr, "Table2_CV_r": exp_r, "abs_diff": diff})
    pd.DataFrame(r1_rows).to_csv(os.path.join(OUT_DIR, "v2_t1_n72_rank1_infold_fixed.csv"), index=False)

    # 2. Canonical SA CLR LV1-LV3 via c72_clrdx (exact parity with Table 3 / Table S6 = 0.3343, p=0.0120)
    print("[2/5] Canonical SA CLR LV1-LV3 (c72_clrdx, exact parity check)...", flush=True)
    res_clr = m03.eval_plsc_cv(c72_clrdx, xf72_clrdx, Y14_72, ycov72_wd, g72, ["SA"], "Raw_Z", "Raw_Z", n_lv_eval=3, P_idx=P72_w)
    res_clr = m07.orient_sev(res_clr, Y14_NAMES, y_is_15=False)
    for k, lr in enumerate(res_clr["lvs"]):
        print(f"  SA_CLR_68_DxRm_Y14 {lr['LV']}: CV_r={lr['CV_r']:+.4f}, p_cv={lr['p_cv']:.4f}, r_BD={lr['r_Within_BD']:+.3f}, r_AD={lr['r_Within_ADHD']:+.3f}", flush=True)
    assert abs(res_clr["lvs"][0]["CV_r"] - 0.3343) < 5e-4, "CLR parity check failed!"

    # Update SA_CLR_68_DxRm_Y14 rows in v2_t1_n72_plsc_table2.csv
    t2_path = os.path.join(OUT_DIR, "v2_t1_n72_plsc_table2.csv")
    t2 = pd.read_csv(t2_path)
    ref_ct = m03.resid_zscore(df72[["global_mean_ct"]].to_numpy(float), ycov72)[:, 0]
    ref_sa = m03.resid_zscore(df72[["global_tot_sa"]].to_numpy(float), ycov72)[:, 0]
    d68_72 = (np.log(sa72) - np.log(ct72)).mean(axis=1, keepdims=True)
    ref_d68 = m03.resid_zscore(d68_72, ycov72)[:, 0]
    clr_lv1_score = res_clr["lx_oof"][:, 0]
    q3_clr = m03.bh_fdr(np.array([lr["p_cv"] for lr in res_clr["lvs"]]))
    for k, lr in enumerate(res_clr["lvs"]):
        m = (t2["Model"] == "SA_CLR_68_DxRm_Y14") & (t2["LV"] == lr["LV"])
        tk = res_clr["lx_oof"][:, k]
        vk = res_clr["V_full"][:, k]
        vn2 = float(np.sum(vk ** 2))
        t2.loc[m, "sigma"] = lr["sigma"]
        t2.loc[m, "Cov_Pct"] = lr["Cov_Pct"]
        t2.loc[m, "CV_r"] = lr["CV_r"]
        t2.loc[m, "Fold_SD"] = lr["Fold_SD"]
        t2.loc[m, "p_cv"] = lr["p_cv"]
        t2.loc[m, "r_OOF"] = lr["r_OOF"]
        t2.loc[m, "v_Diag_pct"] = 0.0
        t2.loc[m, "v_Clin6_pct"] = 100.0 * float(np.sum(vk[:6] ** 2)) / vn2
        t2.loc[m, "v_SR8_pct"] = 100.0 * float(np.sum(vk[6:14] ** 2)) / vn2
        t2.loc[m, "Within_Cov_Pct"] = lr["Within_Cov_Share_Pct"]
        t2.loc[m, "r_WithinDx"] = lr["r_Within_Demeaned"]
        t2.loc[m, "r_ADHD"] = lr["r_Within_ADHD"]
        t2.loc[m, "r_BD"] = lr["r_Within_BD"]
        t2.loc[m, "r_Global_CT"] = float(stats.pearsonr(tk, ref_ct)[0])
        t2.loc[m, "r_Total_SA"] = float(stats.pearsonr(tk, ref_sa)[0])
        t2.loc[m, "r_D68_SA_minus_CT"] = float(stats.pearsonr(tk, ref_d68)[0])
        t2.loc[m, "r_SA_CLR_score"] = float(stats.pearsonr(tk, clr_lv1_score)[0])
        t2.loc[m, "Cohen_d_BD_vs_ADHD"] = m03.cohens_d(tk[m_bd72], tk[m_ad72])
        t2.loc[m, "q_BH3"] = q3_clr[k]
    t2.to_csv(t2_path, index=False)

    # 3. HC3 heteroscedasticity-robust slope interactions (Y|X and X|Y)
    print("[3/5] HC3 heteroscedasticity-robust slope interactions...", flush=True)
    res_lp = m03.eval_plsc_cv(c72_lpdx, xf72_lpdx, Y14_72, ycov72_wd, g72, ["SA"], "Raw_Z", "Raw_Z", n_lv_eval=1, P_idx=None)
    res_lp = m07.orient_sev(res_lp, Y14_NAMES, y_is_15=False)
    pz = np.load(os.path.join(OUT_DIR, "v2_paper_plot_cache.npz"), allow_pickle=True)
    out_rows = []
    for mnm, tx, ty in [
        ("T1_N72_CellD",        pz["celld_lx"], pz["celld_ly"]),
        ("T1_N72_SA_LogProp_D", res_lp["lx_oof"][:, 0], res_lp["ly_oof"][:, 0]),
        ("T1_N72_SA_CLR_D",     pz["clr_lx"], pz["clr_ly"]),
    ]:
        h_yx = hc3_ols_interaction(tx, ty, yb72.astype(float))
        h_xy = hc3_ols_interaction(ty, tx, yb72.astype(float))
        print(f"  {mnm:20s} | Y|X: t_HC3={h_yx['t_HC3']:+.2f} p_HC3={h_yx['p_HC3']:.4f} (p_OLS={h_yx['p_OLS']:.4f}) | X|Y: t_HC3={h_xy['t_HC3']:+.2f} p_HC3={h_xy['p_HC3']:.4f} (p_OLS={h_xy['p_OLS']:.4f})", flush=True)
        out_rows.append({"Section": "HC3_Interaction", "Model": mnm, "Dir": "Y_on_X", **h_yx})
        out_rows.append({"Section": "HC3_Interaction", "Model": mnm, "Dir": "X_on_Y", **h_xy})

    # 4. Comorbid BD+ADHD relative position bootstrap 95% CIs (B=2,000)
    print("[4/5] Comorbid BD+ADHD relative position bootstrap 95% CIs...", flush=True)
    lbl_all = np.concatenate([g72, g_pr193])
    # D68 T1w n=18 & fMRI n=12
    g4_all = -np.concatenate([pz["g4_oof"], pz["g4_pr"]])  # SA - CT (BD > ADHD)
    ad_d68, bd_d68, co_d68 = g4_all[lbl_all == "ADHD"], g4_all[lbl_all == "BP-only"], g4_all[lbl_all == "BP+ADHD"]
    rp, lo, hi = relpos_boot_ci(ad_d68, bd_d68, co_d68, B=2000, seed=SEED)
    print(f"  Global D68 (T1w n=18): {rp:.1f}% [95% CI {lo:.1f}%, {hi:.1f}%]", flush=True)
    out_rows.append({"Section": "Comorbid_RelPos_CI", "Model": "Global_D68_T1w18", "Dir": "ADHD_to_BD", "beta_int": rp, "t_OLS": lo, "p_OLS": hi})

    # fMRI subset mask aligned to g72 + g_pr193
    pids_72 = df72["participant_id"].tolist()
    pids_pr = df_pr193["participant_id"].tolist()
    in_fmri_all = np.array([p in pids_fc_set for p in (pids_72 + pids_pr)])
    rp_f, lo_f, hi_f = relpos_boot_ci(
        g4_all[(lbl_all == "ADHD") & in_fmri_all],
        g4_all[(lbl_all == "BP-only") & in_fmri_all],
        g4_all[(lbl_all == "BP+ADHD") & in_fmri_all],
        B=2000, seed=SEED,
    )
    print(f"  Global D68 (fMRI n=12, T1w-fitted model): {rp_f:.1f}% [95% CI {lo_f:.1f}%, {hi_f:.1f}%]", flush=True)
    out_rows.append({"Section": "Comorbid_RelPos_CI", "Model": "Global_D68_fMRI12_on_T1fit", "Dir": "ADHD_to_BD", "beta_int": rp_f, "t_OLS": lo_f, "p_OLS": hi_f})

    # Integrated PLSC Tier_Eq LV1 and Raw_Z LV1
    for mnm, ym in [("CT+SA_136_TierEq_Y15", "Tier_Eq"), ("CT+SA_136_RawZ_Y15", "Raw_Z")]:
        res_m = m03.eval_plsc_cv(c72_base, xf72_b, Y15_72, ycov72, g72, ["CT", "SA"], "3Block_Eq", ym, n_lv_eval=1, P_idx=None)
        full_m = s10.fit_full_plsc(xf72_b, Y15_72, ycov72, ["CT", "SA"], "3Block_Eq", ym, g72, True)
        lx_o = res_m["lx_oof"][:, :1].copy()
        if lx_o[m_bd72, 0].mean() < lx_o[m_ad72, 0].mean():
            lx_o *= -1
        lx_p, _ = s10.eval_withheld_projections(
            ct72, sa72, bat72, bio72, ct_p193, sa_p193, bat_p193, bio_p193,
            None, None, False, ["CT", "SA"], "3Block_Eq", full_m["U"], n_lv=1,
        )
        all_lv1 = np.concatenate([lx_o[:, 0], lx_p[:, 0]])
        rp_m, lo_m, hi_m = relpos_boot_ci(all_lv1[lbl_all == "ADHD"], all_lv1[lbl_all == "BP-only"], all_lv1[lbl_all == "BP+ADHD"], B=2000, seed=SEED)
        print(f"  {mnm:22s}: {rp_m:.1f}% [95% CI {lo_m:.1f}%, {hi_m:.1f}%]", flush=True)
        out_rows.append({"Section": "Comorbid_RelPos_CI", "Model": mnm, "Dir": "ADHD_to_BD", "beta_int": rp_m, "t_OLS": lo_m, "p_OLS": hi_m})

    pd.DataFrame(out_rows).to_csv(os.path.join(OUT_DIR, "v2_slope_hc3_and_comorbid_cis.csv"), index=False)

    # 5. Full T1w N=72 SA-exploration multiplicity table (M=18) + v_equal cosine check
    print("[5/5] T1w N=72 SA-exploration M=18 FDR & v_equal cosine...", flush=True)
    f5 = pd.read_csv(os.path.join(OUT_DIR, "v2_final5_sa_decomp_and_fdr.csv"))
    sa18 = f5[(f5["Section"] == "5A_SA_Decomp") & (f5["Cohort"] == "T1_N72") & (f5["SA_Model"] != "log_SA_total_1")].copy()
    sa18["q_BH18_T1_SA"] = m03.bh_fdr(sa18["p_cv"].to_numpy())
    sa18[["SA_Model", "Y_Config", "LV", "CV_r", "p_cv", "q_BH18_T1_SA", "r_OOF", "r_Within_Demeaned"]].to_csv(
        os.path.join(OUT_DIR, "v2_t1_n72_sa_family_fdr.csv"), index=False
    )
    print(sa18[["SA_Model", "Y_Config", "LV", "CV_r", "p_cv", "q_BH18_T1_SA"]].round(4).to_string(index=False))

    ld = pd.read_csv(os.path.join(OUT_DIR, "v2_freeze1_clinical_loadings.csv"))
    veq = np.ones(14) / np.sqrt(14.0)
    for mnm in ["T1_N72_CellD", "T1_N72_SA_CLR_D"]:
        v = ld[ld["Model"] == mnm]["V_weight14"].to_numpy(float)
        v = v / np.linalg.norm(v)
        print(f"  cos(V, v_equal) [{mnm}]: {float(v @ veq):.4f} (range {v.min():.3f}–{v.max():.3f})", flush=True)

    print(f"=== Step 11 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
