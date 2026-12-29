"""Step 10: Complete T1w N=72 Integrated PLSC Discovery Table, Subspace/Rank Tests,
MDD & Sign-Unified D68 (log SA - log CT) Audit, and Figure 1 Cache.

Outputs (all in <DS000030_BASE_DIR>/analysis/unified_v2/):
  - v2_t1_n72_plsc_table2.csv
  - v2_t1_n72_subspace_and_rank.csv
  - v2_table1_mdd_and_d68_fix.csv
  - v2_fig1_plsc_cache.npz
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

m07 = SourceFileLoader(
    "m07_s10",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "07_run_final_6_freeze.py"),
).load_module()
m05 = m07.m05
m03 = m07.m03
m18 = m07.m18
u10 = m07.u10

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("DS000030_BASE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "unified_v2")
SCID_PATH = os.path.join(BASE_DIR, "phenotype", "scid.tsv")

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
TOTAL_FOLDS = N_SPLITS * N_REPEATS
N_PERM = 5000
CLIN6 = m03.CLIN6
SR8 = m03.SR8
Y15_NAMES = m03.Y15_NAMES
Y14_NAMES = CLIN6 + SR8


def clr_transform(sa: np.ndarray) -> np.ndarray:
    ls = np.log(np.maximum(sa.astype(np.float64), 1e-12))
    return ls - ls.mean(axis=1, keepdims=True)


def compute_strict_mdd_and_any_dep(pids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    raw = pd.read_csv(SCID_PATH, sep="\t")
    dx_cols = [
        c for c in raw.columns
        if c.startswith("scid_dx") and not c.endswith("status") and not c.endswith("code")
    ]
    sub = raw.set_index("participant_id").reindex(pids)
    strict = np.zeros(len(pids), dtype=int)
    any_dep = np.zeros(len(pids), dtype=int)
    for i, (_, row) in enumerate(sub.iterrows()):
        vals = [str(row[c]) for c in dx_cols]
        if any(("296.2" in v or "296.3" in v) for v in vals):
            strict[i] = 1
        if any(any(k in v for k in ("296.2", "296.3", "311", "300.4")) for v in vals):
            any_dep[i] = 1
    return strict, any_dep


def fit_full_plsc(X_dict: dict, Y_raw: np.ndarray, ycov: np.ndarray,
                  x_keys: list[str], x_mode: str, y_mode: str,
                  g_vec: np.ndarray, has_diag_col0: bool):
    """Full-sample SVD returning block-scaled U, V, singular values, scores, and norm shares."""
    X_cat = np.concatenate([X_dict[k] for k in x_keys], axis=1)
    x_sls = []
    pos = 0
    for k in x_keys:
        sz = X_dict[k].shape[1]
        x_sls.append(slice(pos, pos + sz))
        pos += sz
    x_sc = m03.block_scales(X_cat, x_sls, "Raw_Z" if x_mode == "Raw_Z" else "Block")
    Xb = m03.apply_blk(X_cat, x_sls, x_sc)

    Yz = m03.resid_zscore(Y_raw, ycov)
    y_sls = m03.get_y_slices_for(y_mode, Y_raw.shape[1])
    y_sc = m03.block_scales(Yz, y_sls, y_mode)
    Yb = m03.apply_blk(Yz, y_sls, y_sc)

    S = (Xb.T @ Yb) / float(len(Yb) - 1)
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    V = Vt.T
    lx = Xb @ U
    ly = Yb @ V

    m_ad = g_vec == "ADHD"
    m_bd = g_vec == "BP-only"
    U, V, lx, ly = m03.orient_lv_sign(U, V, lx, ly, m_ad, m_bd, has_diag_col0)

    return {
        "U": U, "V": V, "s": s, "lx": lx, "ly": ly,
        "x_sls": x_sls, "x_sc": x_sc, "y_sls": y_sls, "y_sc": y_sc,
        "Xb": Xb, "Yb": Yb,
    }


def eval_withheld_projections(
    ct_tr_raw: np.ndarray, sa_tr_raw: np.ndarray,
    bat_tr: np.ndarray, bio_tr: np.ndarray,
    ct_pr_raw: np.ndarray, sa_pr_raw: np.ndarray,
    bat_pr: np.ndarray, bio_pr: np.ndarray,
    G_tr: np.ndarray | None, G_pr: np.ndarray | None,
    use_clr: bool, x_keys: list[str], x_mode: str,
    U_full: np.ndarray, n_lv: int = 3,
    g_tr: np.ndarray | None = None, g_pr: np.ndarray | None = None,
    lx_oof: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Project withheld participants strictly using N=72-fitted ComBat/OLS/scaling/SVD."""
    if use_clr:
        Xtr_raw = clr_transform(sa_tr_raw)
        Xpr_raw = clr_transform(sa_pr_raw)
    else:
        Xtr_raw = np.concatenate([ct_tr_raw, sa_tr_raw], axis=1)
        Xpr_raw = np.concatenate([ct_pr_raw, sa_pr_raw], axis=1)

    cb = u10.fit_combat(Xtr_raw, bat_tr, bio_tr)
    Xtr_c = u10.apply_combat(Xtr_raw, bat_tr, bio_tr, cb)
    Xpr_c = u10.apply_combat(Xpr_raw, bat_pr, bio_pr, cb)

    ctr = np.column_stack([bio_tr, G_tr]) if G_tr is not None else bio_tr
    cpr = np.column_stack([bio_pr, G_pr]) if G_pr is not None else bio_pr
    Xtr_z, Xpr_z = m03.resid_zscore(Xtr_c, ctr, Xpr_c, cpr)

    if use_clr:
        x_sls = [slice(0, 68)]
    else:
        x_sls = [slice(0, 68), slice(68, 136)]
    x_sc = m03.block_scales(Xtr_z, x_sls, "Raw_Z" if x_mode == "Raw_Z" else "Block")
    Xpr_b = m03.apply_blk(Xpr_z, x_sls, x_sc)
    if (not use_clr) and x_keys == ["SA"]:
        Xpr_b = Xpr_b[:, 68:]
    lx_pr = Xpr_b @ U_full[:, :n_lv]

    # Standardize each LV across N=265 combined (OOF for N=72, projected for N=193)
    stats_out = {}
    if lx_oof is not None and g_tr is not None and g_pr is not None:
        lbl_all = np.concatenate([g_tr, g_pr])
        for k in range(n_lv):
            all_sc = np.concatenate([lx_oof[:, k], lx_pr[:, k]])
            mu, sd = all_sc.mean(), max(all_sc.std(ddof=1), 1e-12)
            z_all = (all_sc - mu) / sd
            m_hc = lbl_all == "CONTROL"
            m_ad = lbl_all == "ADHD"
            m_bd = lbl_all == "BP-only"
            m_co = lbl_all == "BP+ADHD"
            m_sz = lbl_all == "SCHZ"
            ad_m, bd_m, co_m = float(z_all[m_ad].mean()), float(z_all[m_bd].mean()), float(z_all[m_co].mean())
            denom = bd_m - ad_m
            rel_pos = float((co_m - ad_m) / denom * 100.0) if abs(denom) > 0.05 else np.nan
            stats_out[k] = {
                "HC_mean_z": float(z_all[m_hc].mean()),
                "ADHD_mean_z": ad_m,
                "BD_mean_z": bd_m,
                "BD_ADHD_mean_z": co_m,
                "SCHZ_mean_z": float(z_all[m_sz].mean()),
                "BD_ADHD_RelPos_Pct": rel_pos,
            }
    return lx_pr, stats_out


def bootstrap_subspace_stability(X_dict: dict, Y_raw: np.ndarray, ycov: np.ndarray,
                                 g_vec: np.ndarray, x_keys: list[str], x_mode: str, y_mode: str,
                                 B: int = 500, seed: int = SEED) -> dict:
    """Stratified bootstrap rank-2 subspace similarity, swap rates, and permutation null."""
    full = fit_full_plsc(X_dict, Y_raw, ycov, x_keys, x_mode, y_mode, g_vec, has_diag_col0=True)
    U_f, V_f, s_f = full["U"][:, :2], full["V"][:, :2], full["s"]
    Xb_f, Yb_f = full["Xb"], full["Yb"]

    rng = np.random.default_rng(seed)
    idx_ad = np.flatnonzero(g_vec == "ADHD")
    idx_bd = np.flatnonzero(g_vec == "BP-only")

    sim_x, sim_y, t1_x, t2_x = [], [], [], []
    swap_1 = swap_2 = 0
    for _ in range(B):
        bi = np.concatenate([
            rng.choice(idx_ad, len(idx_ad), replace=True),
            rng.choice(idx_bd, len(idx_bd), replace=True),
        ])
        X_b = Xb_f[bi] - Xb_f[bi].mean(axis=0, keepdims=True)
        Y_b = Yb_f[bi] - Yb_f[bi].mean(axis=0, keepdims=True)
        Ub, _, Vtb = np.linalg.svd((X_b.T @ Y_b) / float(len(bi) - 1), full_matrices=False)
        Ub2, Vb2 = Ub[:, :2], Vtb[:2].T
        _, _, tx1, tx2, sx = m03.subspace_metrics(U_f, Ub2)
        _, _, _, _, sy = m03.subspace_metrics(V_f, Vb2)
        sim_x.append(sx); sim_y.append(sy); t1_x.append(tx1); t2_x.append(tx2)
        # Swap check on Y singular vectors (higher stability anchor)
        C = np.abs(V_f.T @ Vb2)
        if C[0, 1] > C[0, 0]:
            swap_1 += 1
        if C[1, 0] > C[1, 1]:
            swap_2 += 1

    # Permutation null subspace similarity (B = 500)
    rng_n = np.random.default_rng(seed + 100)
    null_sim_x, null_sim_y = [], []
    for _ in range(B):
        pi = rng_n.permutation(len(g_vec))
        Yp = Yb_f[pi] - Yb_f[pi].mean(axis=0, keepdims=True)
        Un, _, Vtn = np.linalg.svd((Xb_f.T @ Yp) / float(len(g_vec) - 1), full_matrices=False)
        null_sim_x.append(m03.subspace_metrics(U_f, Un[:, :2])[4])
        null_sim_y.append(m03.subspace_metrics(V_f, Vtn[:2].T)[4])

    return {
        "s1_s2": float(s_f[0] / max(s_f[1], 1e-12)),
        "s2_s3": float(s_f[1] / max(s_f[2], 1e-12)),
        "boot_Sim_X_mean": float(np.mean(sim_x)),
        "boot_Sim_X_med": float(np.median(sim_x)),
        "boot_Sim_X_p05": float(np.percentile(sim_x, 5)),
        "boot_theta1_X_mean": float(np.mean(t1_x)),
        "boot_theta2_X_mean": float(np.mean(t2_x)),
        "boot_Sim_Y_mean": float(np.mean(sim_y)),
        "swap_LV1_pct": float(100.0 * swap_1 / B),
        "swap_LV2_pct": float(100.0 * swap_2 / B),
        "null_Sim_X_mean": float(np.mean(null_sim_x)),
        "null_Sim_Y_mean": float(np.mean(null_sim_y)),
        "U2": U_f, "V2": V_f,
    }


def eval_clr_plsc_cv(clr_72: np.ndarray, Y14_72: np.ndarray, bat72: np.ndarray,
                     bio72: np.ndarray, ycov72_wd: np.ndarray, dx72: np.ndarray,
                     g72: np.ndarray, splits: list, P_wd: np.ndarray) -> dict:
    """Exact 40x5 leak-free CV for relative SA CLR (68) x Y14 (Dx-removed)."""
    # Build cache matching build_cache_flex layout (put CLR into "SA" slot)
    cache = []
    for tr, te in splits:
        cb = u10.fit_combat(clr_72[tr], bat72[tr], bio72[tr])
        Xtr_c = u10.apply_combat(clr_72[tr], bat72[tr], bio72[tr], cb)
        Xte_c = u10.apply_combat(clr_72[te], bat72[te], bio72[te], cb)
        ctr = np.column_stack([bio72[tr], dx72[tr]])
        cte = np.column_stack([bio72[te], dx72[te]])
        Ztr, Zte = m03.resid_zscore(Xtr_c, ctr, Xte_c, cte)
        M_tr, A_te = m18.build_resid_ops(ycov72_wd[tr], ycov72_wd[te])
        cache.append({
            "tr": tr, "te": te,
            "Z_ct_tr": Ztr, "Z_sa_tr": Ztr, "Z_fc_tr": Ztr[:, :1],
            "Z_ct_te": Zte, "Z_sa_te": Zte, "Z_fc_te": Zte[:, :1],
            "M_tr": M_tr, "A_te": A_te,
        })
    cb_f = u10.fit_combat(clr_72, bat72, bio72)
    X_c = u10.apply_combat(clr_72, bat72, bio72, cb_f)
    Z_f = m03.resid_zscore(X_c, np.column_stack([bio72, dx72]))
    X_full = {"SA": Z_f}
    res = m03.eval_plsc_cv(cache, X_full, Y14_72, ycov72_wd, g72, ["SA"], "Raw_Z", "Raw_Z", n_lv_eval=3, P_idx=P_wd)
    return res, X_full


def main():
    t0 = time.time()
    print("=== Step 10: Complete T1w N=72 PLSC Discovery Table & Audit Fixes ===", flush=True)

    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    pids_st = list(st_npz["participant_ids"])
    aseg_df = m07.parse_aseg_volumes(pids_st)
    df_t1 = (
        sc_df.set_index("participant_id").loc[pids_st].reset_index()
        .merge(aseg_df, on="participant_id", how="left")
    )

    # Verify strict DSM-IV MDD vs any depressive disorder directly from phenotype/scid.tsv
    strict_mdd, any_dep = compute_strict_mdd_and_any_dep(pids_st)
    df_t1["strict_mdd"] = strict_mdd
    df_t1["any_dep"] = any_dep

    ct_265 = st_npz["ct_68"].astype(np.float64)
    sa_265 = st_npz["sa_68"].astype(np.float64)
    # Sign-unified D68 = mean(log SA - log CT) -> higher = BD-like, lower = ADHD-like
    df_t1["D68_SA_minus_CT"] = (np.log(sa_265) - np.log(ct_265)).mean(axis=1)
    df_t1["S68_SA_plus_CT"] = (np.log(sa_265) + np.log(ct_265)).mean(axis=1)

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
    clr72 = clr_transform(sa72)
    clr_p193 = clr_transform(sa_p193)

    G72 = df72[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    G_p193 = df_pr193[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    bio72 = df72[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_p193 = df_pr193[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bat72 = df72["scanner_35426"].to_numpy(int)
    bat_p193 = df_pr193["scanner_35426"].to_numpy(int)
    ycov72 = df72[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float)
    ycov72_wd = np.column_stack([ycov72, dx72])

    Y15_72 = np.column_stack([yb72.astype(float), df72[CLIN6].to_numpy(float), df72[SR8].to_numpy(float)])
    Y14_72 = Y15_72[:, 1:].copy()

    # Exact splits and synchronized permutation matrices (identical to 05/07)
    sp72 = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros((72, 1)), g72))
    rng_u = np.random.default_rng(SEED)
    P72_u = np.array([rng_u.permutation(72) for _ in range(N_PERM)], dtype=np.int32)
    P72_w = m05.make_wd_perms(g72, N_PERM, SEED)

    # Reference covariate-adjusted global scalars on T1w N=72
    ref_ct = m03.resid_zscore(df72[["global_mean_ct"]].to_numpy(float), ycov72)[:, 0]
    ref_sa = m03.resid_zscore(df72[["global_tot_sa"]].to_numpy(float), ycov72)[:, 0]
    ref_d68 = m03.resid_zscore(df72[["D68_SA_minus_CT"]].to_numpy(float), ycov72)[:, 0]

    # Build caches matching 05_run_final_5_verifications.py exactly
    print("[1/4] Building 200-fold ComBat + OLS caches for T1w N=72...", flush=True)
    c72_base = m05.build_cache_flex(sp72, ct72, sa72, bat72, bio72)
    c72_ngdx = m05.build_cache_flex(sp72, ct72, sa72, bat72, bio72, extra_glob=G72, extra_dx=dx72)

    def full_dict(ct, sa, bat, bio, ex_g=None, ex_d=None):
        st = np.concatenate([ct, sa], axis=1)
        cb = u10.fit_combat(st, bat, bio)
        st_c = u10.apply_combat(st, bat, bio, cb)
        cs = bio
        if ex_g is not None:
            cs = np.column_stack([cs, ex_g])
        if ex_d is not None:
            cs = np.column_stack([cs, ex_d])
        zst = m03.resid_zscore(st_c, cs)
        return {"CT": zst[:, :68], "SA": zst[:, 68:]}

    Xf72_base = full_dict(ct72, sa72, bat72, bio72)
    Xf72_ngdx = full_dict(ct72, sa72, bat72, bio72, ex_g=G72, ex_d=dx72)

    # First obtain the reference SA CLR (Dx-removed) OOF brain score so all Table 2 LVs correlate against it
    print("[2/4] Running T1w N=72 PLSC models (B=5,000 matched 200-split perms)...", flush=True)
    res_clr, Xf_clr = eval_clr_plsc_cv(clr72, Y14_72, bat72, bio72, ycov72_wd, dx72, g72, sp72, P72_w)
    ref_clr_score = res_clr["lx_oof"][:, 0].copy()
    # Orient ref_clr_score positive toward higher severity (BPRS mania / Chapman hypomania)
    if float(np.corrcoef(ref_clr_score, df72["chaphypo_total"].to_numpy(float))[0, 1]) < 0:
        ref_clr_score = -ref_clr_score

    model_specs = [
        ("CT+SA_136_TierEq_Y15",    c72_base, Xf72_base, Y15_72, ycov72,    ["CT", "SA"], "3Block_Eq", "Tier_Eq", P72_u, True,  None, False),
        ("CT+SA_136_RawZ_Y15",      c72_base, Xf72_base, Y15_72, ycov72,    ["CT", "SA"], "3Block_Eq", "Raw_Z",   P72_u, True,  None, False),
        ("SA_only_68_TierEq_Y15",   c72_base, Xf72_base, Y15_72, ycov72,    ["SA"],       "Raw_Z",     "Tier_Eq", P72_u, True,  None, False),
        ("CT+SA_NoGlob_DxRm_Y14",   c72_ngdx, Xf72_ngdx, Y14_72, ycov72_wd, ["CT", "SA"], "3Block_Eq", "Raw_Z",   P72_w, False, G72,  False),
    ]

    t2_rows = []
    fig1_data = {"Y15_names": np.array(Y15_NAMES, dtype=object)}

    def collect_rows(mname, res, Xf, Yraw, yc, x_keys, x_mode, y_mode, has_diag, ex_g, use_clr):
        full = fit_full_plsc(Xf, Yraw, yc, x_keys, x_mode, y_mode, g72, has_diag)
        U_f, V_f = full["U"], full["V"]
        lx_oof = res["lx_oof"].copy()
        ly_oof = res["ly_oof"].copy()

        # Re-orient OOF scores consistently with full-sample LV orientation
        for k in range(3):
            if has_diag and k == 0:
                if lx_oof[m_bd72, k].mean() < lx_oof[m_ad72, k].mean():
                    lx_oof[:, k] *= -1; ly_oof[:, k] *= -1
            else:
                # Match full-sample severity anchor for non-diagnostic LVs
                if float(np.corrcoef(lx_oof[:, k], full["lx"][:, k])[0, 1]) < 0:
                    lx_oof[:, k] *= -1; ly_oof[:, k] *= -1

        # Save Fig 1 phenotype weights
        if mname == "CT+SA_136_TierEq_Y15":
            fig1_data["V_TierEq_LV1"] = V_f[:, 0]
            fig1_data["V_TierEq_LV2"] = V_f[:, 1]
        elif mname == "CT+SA_136_RawZ_Y15":
            fig1_data["V_RawZ_LV1"] = V_f[:, 0]
            fig1_data["V_RawZ_LV2"] = V_f[:, 1]
        elif mname == "CT+SA_NoGlob_DxRm_Y14":
            fig1_data["V_RegDxRm_LV1"] = V_f[:, 0]

        # Withheld projections (only valid for non-Dx-removed models or using base covariates for reference groups)
        if mname in ("CT+SA_136_TierEq_Y15", "CT+SA_136_RawZ_Y15", "SA_only_68_TierEq_Y15"):
            _, pr_stats = eval_withheld_projections(
                ct72, sa72, bat72, bio72, ct_p193, sa_p193, bat_p193, bio_p193,
                None, None, False, x_keys, x_mode, U_f, n_lv=3,
                g_tr=g72, g_pr=g_pr193, lx_oof=lx_oof,
            )
        else:
            pr_stats = {}

        # Exact squared-norm shares
        p_tot = U_f.shape[0]
        q_tot = V_f.shape[0]
        for k, lr in enumerate(res["lvs"]):
            uk, vk = U_f[:, k], V_f[:, k]
            u_norm2 = max(float(np.sum(uk ** 2)), 1e-12)
            v_norm2 = max(float(np.sum(vk ** 2)), 1e-12)
            if use_clr or x_keys == ["SA"]:
                u_ct_pct, u_sa_pct = 0.0, 100.0
            else:
                u_ct_pct = 100.0 * float(np.sum(uk[:68] ** 2)) / u_norm2
                u_sa_pct = 100.0 * float(np.sum(uk[68:136] ** 2)) / u_norm2
            if has_diag:
                v_diag_pct = 100.0 * float(vk[0] ** 2) / v_norm2
                v_clin_pct = 100.0 * float(np.sum(vk[1:7] ** 2)) / v_norm2
                v_sr_pct = 100.0 * float(np.sum(vk[7:15] ** 2)) / v_norm2
            else:
                v_diag_pct = 0.0
                v_clin_pct = 100.0 * float(np.sum(vk[:6] ** 2)) / v_norm2
                v_sr_pct = 100.0 * float(np.sum(vk[6:14] ** 2)) / v_norm2

            tk = lx_oof[:, k]
            sk = ly_oof[:, k]
            r_gct = float(stats.pearsonr(tk, ref_ct)[0])
            r_gsa = float(stats.pearsonr(tk, ref_sa)[0])
            r_d68 = float(stats.pearsonr(tk, ref_d68)[0])
            r_clr = float(stats.pearsonr(tk, ref_clr_score)[0])
            d_bd_ad = m03.cohens_d(tk[m_bd72], tk[m_ad72])

            row = {
                "Model": mname, "LV": lr["LV"], "sigma": lr["sigma"], "Cov_Pct": lr["Cov_Pct"],
                "CV_r": lr["CV_r"], "Fold_SD": lr["Fold_SD"], "p_cv": lr["p_cv"],
                "r_OOF": float(stats.pearsonr(tk, sk)[0]),
                "v_Diag_pct": v_diag_pct, "v_Clin6_pct": v_clin_pct, "v_SR8_pct": v_sr_pct,
                "u_CT_pct": u_ct_pct, "u_SA_pct": u_sa_pct,
                "Within_Cov_Pct": lr["Within_Cov_Share_Pct"],
                "r_WithinDx": lr["r_Within_Demeaned"],
                "r_ADHD": lr["r_Within_ADHD"], "r_BD": lr["r_Within_BD"],
                "r_Global_CT": r_gct, "r_Total_SA": r_gsa,
                "r_D68_SA_minus_CT": r_d68, "r_SA_CLR_score": r_clr,
                "Cohen_d_BD_vs_ADHD": d_bd_ad,
            }
            ps = pr_stats.get(k, {})
            for pk in ("HC_mean_z", "ADHD_mean_z", "BD_mean_z", "BD_ADHD_mean_z", "SCHZ_mean_z", "BD_ADHD_RelPos_Pct"):
                row[pk] = ps.get(pk, np.nan)
            t2_rows.append(row)
            print(f"  {mname:24s} {lr['LV']} | s={lr['sigma']:.4f} Cov={lr['Cov_Pct']:5.1f}% CV_r={lr['CV_r']:+.4f} (p={lr['p_cv']:.4f}) | Diag/C6/S8={v_diag_pct:4.1f}/{v_clin_pct:4.1f}/{v_sr_pct:4.1f} | D68={r_d68:+.3f} CLR={r_clr:+.3f} d={d_bd_ad:+.2f}", flush=True)

    for spec in model_specs:
        mname, cc, xf, Yraw, yc, xks, xm, ym, Pm, has_d, ex_g, uclr = spec
        res = m03.eval_plsc_cv(cc, xf, Yraw, yc, g72, xks, xm, ym, n_lv_eval=3, P_idx=Pm)
        collect_rows(mname, res, xf, Yraw, yc, xks, xm, ym, has_d, ex_g, uclr)

    # Also collect CLR row
    collect_rows("SA_CLR_68_DxRm_Y14", res_clr, Xf_clr, Y14_72, ycov72_wd, ["SA"], "Raw_Z", "Raw_Z", False, G72, True)

    df_t2 = pd.DataFrame(t2_rows)
    # Family BH-FDR: q_BH3 within each model's 3 LVs; q_BH6 across primary 2x3 CT+SA x Y15 models
    df_t2["q_BH3"] = np.nan
    for m in df_t2["Model"].unique():
        mm = df_t2["Model"] == m
        df_t2.loc[mm, "q_BH3"] = m03.bh_fdr(df_t2.loc[mm, "p_cv"].to_numpy())
    df_t2["q_BH6_PrimaryY15"] = np.nan
    mp = df_t2["Model"].isin(["CT+SA_136_TierEq_Y15", "CT+SA_136_RawZ_Y15"])
    df_t2.loc[mp, "q_BH6_PrimaryY15"] = m03.bh_fdr(df_t2.loc[mp, "p_cv"].to_numpy())
    df_t2.to_csv(os.path.join(OUT_DIR, "v2_t1_n72_plsc_table2.csv"), index=False)

    # Save Fig 1 cache arrays
    for mname, key in [("CT+SA_136_TierEq_Y15", "TierEq"), ("CT+SA_136_RawZ_Y15", "RawZ"), ("SA_only_68_TierEq_Y15", "SAonly")]:
        sub = df_t2[df_t2["Model"] == mname].sort_values("LV")
        fig1_data[f"{key}_CV_r"] = sub["CV_r"].to_numpy(float)
        fig1_data[f"{key}_p_cv"] = sub["p_cv"].to_numpy(float)
        fig1_data[f"{key}_Cov_Pct"] = sub["Cov_Pct"].to_numpy(float)
        fig1_data[f"{key}_v_Diag"] = sub["v_Diag_pct"].to_numpy(float)
        fig1_data[f"{key}_v_Clin6"] = sub["v_Clin6_pct"].to_numpy(float)
        fig1_data[f"{key}_v_SR8"] = sub["v_SR8_pct"].to_numpy(float)
        fig1_data[f"{key}_u_CT"] = sub["u_CT_pct"].to_numpy(float)
        fig1_data[f"{key}_u_SA"] = sub["u_SA_pct"].to_numpy(float)
    np.savez(os.path.join(OUT_DIR, "v2_fig1_plsc_cache.npz"), **fig1_data)

    # 3. Subspace Stability & Freedman-Lane H0: rank <= 1 on T1w N=72 CT+SA x Y15
    print("[3/4] Running T1w N=72 rank-2 subspace stability & FL H0: rank<=1 tests...", flush=True)
    bs_te = bootstrap_subspace_stability(Xf72_base, Y15_72, ycov72, g72, ["CT", "SA"], "3Block_Eq", "Tier_Eq", B=500, seed=SEED)
    bs_rz = bootstrap_subspace_stability(Xf72_base, Y15_72, ycov72, g72, ["CT", "SA"], "3Block_Eq", "Raw_Z", B=500, seed=SEED)
    _, _, tx1_bt, tx2_bt, sx_bt = m03.subspace_metrics(bs_te["U2"], bs_rz["U2"])
    _, _, ty1_bt, ty2_bt, sy_bt = m03.subspace_metrics(bs_te["V2"], bs_rz["V2"])

    sub_rows = [
        {"Section": "Between_Scaling", "Model": "TierEq_vs_RawZ", "Sim_X": sx_bt, "theta1_X": tx1_bt, "theta2_X": tx2_bt,
         "Sim_Y": sy_bt, "theta1_Y": ty1_bt, "theta2_Y": ty2_bt},
    ]
    for mnm, bs in [("CT+SA_136_TierEq_Y15", bs_te), ("CT+SA_136_RawZ_Y15", bs_rz)]:
        sub_rows.append({
            "Section": "Bootstrap_500", "Model": mnm,
            "s1_s2": bs["s1_s2"], "s2_s3": bs["s2_s3"],
            "Sim_X": bs["boot_Sim_X_mean"], "Sim_X_p05": bs["boot_Sim_X_p05"],
            "theta1_X": bs["boot_theta1_X_mean"], "theta2_X": bs["boot_theta2_X_mean"],
            "Sim_Y": bs["boot_Sim_Y_mean"],
            "swap_LV1_pct": bs["swap_LV1_pct"], "swap_LV2_pct": bs["swap_LV2_pct"],
            "null_Sim_X": bs["null_Sim_X_mean"], "null_Sim_Y": bs["null_Sim_Y_mean"],
        })

    # FL H0: rank <= 1 (B = 2,000)
    X72_cat = np.concatenate([Xf72_base["CT"], Xf72_base["SA"]], axis=1)
    Y15_72_z = m03.resid_zscore(Y15_72, ycov72)
    rng_fl = np.random.default_rng(SEED)
    P_fl = np.array([rng_fl.permutation(72) for _ in range(2000)], dtype=np.int32)
    for mnm, ym in [("CT+SA_136_TierEq_Y15", "Tier_Eq"), ("CT+SA_136_RawZ_Y15", "Raw_Z")]:
        x_sls = [slice(0, 68), slice(68, 136)]
        y_sls = m03.get_y_slices_for(ym, 15)
        fl_res = m05.fast_plsc_rank2_tests(
            X72_cat, Y15_72_z, sp72, 2000, x_sls, y_sls, "Block", ym, seed=SEED, run_fl_rank1=True
        )
        sub_rows.append({
            "Section": "FL_Rank1_2000", "Model": mnm,
            "obs_lv2_r": fl_res["obs_lv2_r"], "obs_dcov2": fl_res["obs_dcov2"],
            "p_lv2_unres": fl_res["p_lv2_unres"], "p_dcov2_unres": fl_res["p_dcov2_unres"],
            "p_defl_r1": fl_res["p_defl_r1"],
            "p_fl_r1_lv2": fl_res["p_fl_r1_lv2"], "p_fl_r1_dcov2": fl_res["p_fl_r1_dcov2"],
        })
        print(f"  FL Rank<=1 [{mnm}]: obs_lv2_r={fl_res['obs_lv2_r']:+.4f} p_lv2_unres={fl_res['p_lv2_unres']:.4f} p_fl_lv2={fl_res['p_fl_r1_lv2']:.4f} p_fl_dcov2={fl_res['p_fl_r1_dcov2']:.4f}", flush=True)

    pd.DataFrame(sub_rows).to_csv(os.path.join(OUT_DIR, "v2_t1_n72_subspace_and_rank.csv"), index=False)

    # 4. Table 1 MDD split + sign-unified D68 (log SA - log CT) + unified two-sided fixed-scalar p-values
    print("[4/4] Computing strict MDD vs any-dep counts, sign-unified D68, and unified two-sided scalar p-values...", flush=True)
    grp_ord = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]
    t1_fix_rows = []
    for col, lbl in [("strict_mdd", "Recorded lifetime MDD (DSM-IV 296.2x/296.3x)"), ("any_dep", "Any recorded depressive disorder")]:
        row = {"Section": "Table1_MDD_Fix", "Metric": lbl}
        for g in grp_ord:
            sub = df_t1.loc[df_t1["scid_group5"] == g, col].to_numpy(int)
            row[g] = f"{sub.sum()} ({100.0 * sub.mean():.1f}%)"
        t1_fix_rows.append(row)
        print(f"  {lbl}: " + " | ".join(f"{g}={row[g]}" for g in grp_ord), flush=True)

    # Sign-unified D68 = mean(log SA - log CT) and S68 = mean(log SA + log CT)
    for col, lbl in [("D68_SA_minus_CT", "Log SA-CT contrast (D68, mm2/mm)"), ("S68_SA_plus_CT", "Log SA+CT proxy (S68, mm2*mm)")]:
        vals_l = []
        row = {"Section": "Table1_D68_Unified", "Metric": lbl}
        for g in grp_ord:
            sub = df_t1.loc[df_t1["scid_group5"] == g, col].to_numpy(float)
            row[g] = f"{sub.mean():.2f} ± {sub.std(ddof=1):.2f}"
            vals_l.append(sub)
        f_st, p_an = stats.f_oneway(*vals_l)
        row["Stat"] = f"F={f_st:.2f}"
        row["p"] = float(p_an)
        t1_fix_rows.append(row)
        print(f"  {lbl}: " + " | ".join(f"{g}={row[g]}" for g in grp_ord) + f" | {row['Stat']}, p={p_an:.3f}", flush=True)

    # Unified two-sided fixed-scalar B=5,000 permutation p-values for T1w N=72 (using m07.eval_binary_directional)
    scalar_rows = []
    gd2_72 = np.log(df72["global_tot_sa"].to_numpy(float)) - np.log(df72["global_mean_ct"].to_numpy(float))
    for fnm, xarr, fsgn in [
        ("Global_CT",         df72["global_mean_ct"].to_numpy(float)[:, None], -1.0),
        ("Total_SA",          df72["global_tot_sa"].to_numpy(float)[:, None],  +1.0),
        ("Global_CT+SA_2D",   G72,                                             +1.0),
        ("D68_SA_minus_CT",   df72["D68_SA_minus_CT"].to_numpy(float)[:, None],+1.0),
        ("Glob_LogSA_m_CT",   gd2_72[:, None],                                 +1.0),
        ("S68_SA_plus_CT",    df72["S68_SA_plus_CT"].to_numpy(float)[:, None], +1.0),
        ("log_CortexVol",     np.log(df72["CortexVol"].to_numpy(float))[:, None], +1.0),
        ("log_TotalGrayVol",  np.log(df72["TotalGrayVol"].to_numpy(float))[:, None], +1.0),
    ]:
        rr = m07.eval_binary_directional(xarr, yb72, ycov72, sp72, P72_u, fixed_sign=fsgn)
        scalar_rows.append({
            "Section": "Unified_Scalar_p_T1N72", "Metric": fnm,
            "CV_r": rr["CV_r"], "p_cv_2s": rr["p_cv"], "r_OOF": rr["r_OOF"],
            "AUC_OOF": rr["AUC_OOF"], "AUC_CV_mean": rr["AUC_CV_mean"], "Cohen_d_OOF": rr["Cohen_d_OOF"],
        })
        print(f"  Scalar {fnm:18s}: CV_r={rr['CV_r']:+.4f} p_cv={rr['p_cv']:.4f} AUC_OOF={rr['AUC_OOF']:.4f} d={rr['Cohen_d_OOF']:+.2f}", flush=True)

    df_sc = pd.DataFrame(scalar_rows)
    df_sc["q_BH5_Core"] = np.nan
    m5 = df_sc["Metric"].isin(["Global_CT", "Total_SA", "Global_CT+SA_2D", "D68_SA_minus_CT", "S68_SA_plus_CT"])
    df_sc.loc[m5, "q_BH5_Core"] = m03.bh_fdr(df_sc.loc[m5, "p_cv_2s"].to_numpy())
    print("  Unified Family 2 BH-5 q-values:\n" + df_sc.loc[m5, ["Metric", "CV_r", "p_cv_2s", "q_BH5_Core"]].round(4).to_string(index=False), flush=True)

    pd.concat([pd.DataFrame(t1_fix_rows), df_sc], ignore_index=True).to_csv(
        os.path.join(OUT_DIR, "v2_table1_mdd_and_d68_fix.csv"), index=False
    )
    print(f"=== Completed Step 10 in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
