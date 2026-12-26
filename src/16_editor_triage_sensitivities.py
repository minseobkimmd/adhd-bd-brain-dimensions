"""Step 20 (BP:CNNI Editor-in-Chief Desk-Triage Sensitivity Checks):
  Check A: Fixed-effect OLS scanner residualization on X (replacing ComBat) across
           primary discovery, LCGO, and within-diagnosis models (40x5 CV, B=5,000 matched).
  Check B: Strict DSM-IV MDD (296.2x/296.3x), any depressive disorder, and lifetime SUD
           confound audit (partial r, fresh in-fold adjusted CV, ADHD-no-MDD vs BD-only,
           and depression-free HC projections).
  Check C: No-GSR resting-state FC sensitivity (fc_net_nogsr) for Clinician Network rsFC
           and Within-Diagnosis PLSC (CV r, matched p_cv, weight cosines, top edge signs).
  Check D: SAGER sex-stratified LCGO positioning (T1w N=215 & shared fMRI N=172) and
           formal Sex x Group interaction tests.

Saves: <DS000030_BASE_DIR>/analysis/revised/r6_editor_triage_sensitivities.csv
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
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import RepeatedStratifiedKFold

m18 = load_src_module("m18_mod", "13_matched_cv_permutations.py")
core = m18.core
scid_mod = m18.scid_mod
u10 = m18.u10

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
PHENO_DIR = os.path.join(BASE_DIR, "phenotype")
REV_DIR = os.path.join(BASE_DIR, "analysis", "revised")

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
N_PERM = 5000
CHUNK = 500
CLIN8_COLS = u10.CLIN8_COLS
AB2 = ["SCID_ADHD", "SCID_Bipolar_I"]
CLIN14_COLS = u10.CLIN6_COLS + u10.SR8_COLS


def run_cv_with_optional_combat(
    X_raw: np.ndarray,
    Y_raw: np.ndarray,
    batch: np.ndarray,
    X_bio_cov: np.ndarray,
    X_deconf_cov: np.ndarray,
    Y_deconf_cov: np.ndarray,
    strat_labels: np.ndarray,
    use_combat: bool,
    n_lv_eval: int,
    orient_col: int | None,
    orient_pos: bool = True,
    n_perm_cv: int = N_PERM,
    perm_within_groups: np.ndarray | None = None,
    X_proj_raw: np.ndarray | None = None,
    batch_proj: np.ndarray | None = None,
    X_bio_proj: np.ndarray | None = None,
    X_deconf_proj: np.ndarray | None = None,
    seed: int = SEED,
) -> dict:
    """Matched 200-split (40x5) CV + OOF + optional unseen projection + BLAS Gram-kernel perms."""
    n = len(Y_raw)
    n_lv = min(n_lv_eval, X_raw.shape[1], Y_raw.shape[1])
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

    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    obs_fold_r = np.empty((N_REPEATS, N_SPLITS, n_lv), dtype=np.float64)
    null_sum = np.zeros((n_perm_cv, n_lv), dtype=np.float64)
    lx_oof = np.zeros((n, n_lv), dtype=np.float64)
    ly_oof = np.zeros((n, n_lv), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    has_proj = X_proj_raw is not None
    lx_proj = np.zeros((len(X_proj_raw), n_lv), dtype=np.float64) if has_proj else None
    v_anchor: np.ndarray | None = None

    for si, (tr, te) in enumerate(rskf.split(X_raw, strat_labels)):
        ri, fi = divmod(si, N_SPLITS)
        if use_combat:
            cb = u10.fit_combat(X_raw[tr], batch[tr], X_bio_cov[tr])
            Xtr_c = u10.apply_combat(X_raw[tr], batch[tr], X_bio_cov[tr], cb)
            Xte_c = u10.apply_combat(X_raw[te], batch[te], X_bio_cov[te], cb)
            Xp_c = u10.apply_combat(X_proj_raw, batch_proj, X_bio_proj, cb) if has_proj else None
        else:
            Xtr_c, Xte_c = X_raw[tr], X_raw[te]
            Xp_c = X_proj_raw if has_proj else None

        mx = core.fit_deconfound(Xtr_c, X_deconf_cov[tr])
        Xtr = core.apply_deconfound(Xtr_c, X_deconf_cov[tr], mx)
        Xte = core.apply_deconfound(Xte_c, X_deconf_cov[te], mx)
        Xp = core.apply_deconfound(Xp_c, X_deconf_proj, mx) if has_proj else None

        denom = float(len(tr) - 1)
        K_tr = (Xtr @ Xtr.T) / (denom * denom)
        K_te = (Xte @ Xtr.T) / denom
        n_tr, n_te, q = len(tr), len(te), Y_raw.shape[1]

        M_tr, A_te = m18.build_resid_ops(Y_deconf_cov[tr], Y_deconf_cov[te])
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
        Uk_o = (Xtr.T @ Ytr_o) @ Vk_o / denom
        Uk_o = Uk_o / np.maximum(np.linalg.norm(Uk_o, axis=0, keepdims=True), 1e-15)

        # Deterministic fold-local clinical sign orientation for OOF scores
        k_ref = n_lv - 1
        if orient_col is not None:
            if (orient_pos and Vk_o[orient_col, k_ref] < 0) or (not orient_pos and Vk_o[orient_col, k_ref] > 0):
                Vk_o[:, k_ref] = -Vk_o[:, k_ref]
                Uk_o[:, k_ref] = -Uk_o[:, k_ref]
        else:
            if v_anchor is None:
                v_anchor = Vk_o[:, k_ref].copy()
            elif float(np.dot(Vk_o[:, k_ref], v_anchor)) < 0.0:
                Vk_o[:, k_ref] = -Vk_o[:, k_ref]
                Uk_o[:, k_ref] = -Uk_o[:, k_ref]

        lxt_o = Xte @ Uk_o
        lyt_o = Yte_o @ Vk_o
        lx_oof[te] += lxt_o
        ly_oof[te] += lyt_o
        cnt[te] += 1.0
        if has_proj:
            lx_proj += Xp @ Uk_o
        obs_fold_r[ri, fi] = m18.batched_pearson_r(lxt_o[None, :, :], lyt_o[None, :, :])[0]

        if n_perm_cv > 0:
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
                r_std = Y_tr_res.std(axis=0, ddof=1, keepdims=True)
                r_std = np.where(r_std < 1e-10, 1.0, r_std)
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
                null_sum[start:end] += m18.batched_pearson_r(lxt, lyt)

    lx_oof /= cnt[:, None]
    ly_oof /= cnt[:, None]
    if has_proj:
        lx_proj /= float(total_folds)
    k_eval = n_lv - 1
    r_oof, p_oof = stats.pearsonr(lx_oof[:, k_eval], ly_oof[:, k_eval])
    T_obs = obs_fold_r.reshape(-1, n_lv).mean(axis=0)
    fold_sd = obs_fold_r.reshape(-1, n_lv).std(axis=0, ddof=1)
    T_null = null_sum / float(total_folds) if n_perm_cv > 0 else None
    exc = int((T_null[:, k_eval] >= T_obs[k_eval]).sum()) if n_perm_cv > 0 else -1
    p_cv = float((1.0 + exc) / (n_perm_cv + 1.0)) if n_perm_cv > 0 else np.nan
    return {
        "cv_r": float(T_obs[k_eval]), "fold_sd": float(fold_sd[k_eval]),
        "B": n_perm_cv, "exceed": exc, "p_cv": p_cv,
        "r_oof": float(r_oof), "p_oof": float(p_oof),
        "lx_oof": lx_oof[:, k_eval], "ly_oof": ly_oof[:, k_eval],
        "lx_proj": lx_proj[:, k_eval] if has_proj else None,
    }


def partial_corr(x, y, covs):
    M = sm.add_constant(np.asarray(covs, dtype=np.float64))
    rx = sm.OLS(np.asarray(x, dtype=np.float64), M).fit().resid
    ry = sm.OLS(np.asarray(y, dtype=np.float64), M).fit().resid
    return stats.pearsonr(rx, ry)


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / (sp + 1e-12))


def main():
    t0 = time.time()
    print("=== Step 20: BP:CNNI Editor-in-Chief Desk-Triage Sensitivities ===")

    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    scid_raw = pd.read_csv(os.path.join(PHENO_DIR, "scid.tsv"), sep="\t")
    dx_cols = [f"scid_dx{i}" for i in range(1, 9)]

    def flag_strict_mdd(row):
        return int(any(str(row.get(c, "")).startswith(("296.2", "296.3")) for c in dx_cols))

    def flag_any_dep(row):
        for c in dx_cols:
            v = str(row.get(c, ""))
            if v.startswith(("296.2", "296.3", "311", "300.4")):
                return 1
        return 0

    scid_raw["strict_mdd"] = scid_raw.apply(flag_strict_mdd, axis=1)
    scid_raw["any_dep"] = scid_raw.apply(flag_any_dep, axis=1)
    sc_df = sc_df.merge(scid_raw[["participant_id", "strict_mdd", "any_dep"]], on="participant_id", how="left")

    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)

    df_st = sc_df.set_index("participant_id").loc[list(st_npz["participant_ids"])].reset_index()
    df_fc = sc_df.set_index("participant_id").loc[list(fc_npz["participant_ids"])].reset_index()
    scid_st = scid_mod.build_scid_matrices(df_st)

    print("Strict DSM-IV MDD check (T1w N=265):", df_st.groupby("scid_group5")["strict_mdd"].sum().to_dict())
    print("Any dep (MDD+NOS+Dysth) (T1w N=265):", df_st.groupby("scid_group5")["any_dep"].sum().to_dict())
    print("Strict DSM-IV MDD check (fMRI N=199):", df_fc.groupby("scid_group5")["strict_mdd"].sum().to_dict())
    print("Any dep (MDD+NOS+Dysth) (fMRI N=199):", df_fc.groupby("scid_group5")["any_dep"].sum().to_dict())

    idx_ab_st = np.flatnonzero(df_st["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
    idx_hc_st = np.flatnonzero(df_st["diagnosis"].to_numpy() == "CONTROL")
    idx_lcgo_st = np.flatnonzero(df_st["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy())
    idx_pr_st = np.flatnonzero(df_st["scid_group5"].isin(["BP+ADHD", "CONTROL"]).to_numpy())

    idx_c98 = np.flatnonzero(df_fc["is_clinical"].to_numpy() == 1)
    idx_hc_fc = np.flatnonzero(df_fc["diagnosis"].to_numpy() == "CONTROL")
    idx_lcgo_fc = np.flatnonzero(df_fc["scid_group5"].isin(["ADHD", "BP-only", "SCHZ"]).to_numpy())
    idx_pr_fc = np.flatnonzero(df_fc["scid_group5"].isin(["BP+ADHD", "CONTROL"]).to_numpy())

    X_mo = st_npz["morph_150"].astype(np.float64)
    X_md = md_npz["mind_degree"].astype(np.float64)
    X_fc = fc_npz["fc_net_gsr"].astype(np.float64)
    X_fc_ng = fc_npz["fc_net_nogsr"].astype(np.float64)

    bio_st = df_st[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bat_st = df_st["scanner_35426"].to_numpy(int)
    cov_st = np.column_stack([bio_st, bat_st.astype(float)])

    bio_fc = df_fc[["age", "gender_M", "mean_fd"]].to_numpy(float)
    bat_fc = df_fc["scanner_35426"].to_numpy(int)
    cov_fc = np.column_stack([bio_fc, bat_fc.astype(float)])

    Y_ab2 = scid_st[AB2].to_numpy(float)
    Y_bin_st = (df_st["scid_group5"].to_numpy() == "BP-only").astype(float)[:, None]
    Y_ab14 = df_st[CLIN14_COLS].to_numpy(float)
    Y_c8 = df_fc[CLIN8_COLS].to_numpy(float)

    rows = []

    # =========================================================================
    # CHECK A: Fixed-Effect OLS Scanner Residualization on X (replacing ComBat)
    # =========================================================================
    print("\n=== [Check A] Fixed-Effect OLS Scanner Residualization on X (B=5,000 matched) ===")
    g98 = df_fc.iloc[idx_c98]["scid_group5"].to_numpy()
    dums98 = np.column_stack([(g98 == g).astype(float) for g in ["ADHD", "BP-only", "BP+ADHD"]])
    ols_specs = [
        ("Diag_Morph_LV1", X_mo[idx_ab_st], Y_ab2[idx_ab_st], bat_st[idx_ab_st], cov_st[idx_ab_st], cov_st[idx_ab_st],
         df_st.iloc[idx_ab_st]["diagnosis"].to_numpy(), 1, 1, True, None,
         X_mo[idx_hc_st], cov_st[idx_hc_st], bat_st[idx_hc_st], df_st.iloc[idx_hc_st]["scid_group5"].to_numpy()),
        ("Diag_MIND_LV1", X_md[idx_ab_st], Y_ab2[idx_ab_st], bat_st[idx_ab_st], cov_st[idx_ab_st], cov_st[idx_ab_st],
         df_st.iloc[idx_ab_st]["diagnosis"].to_numpy(), 1, 1, True, None,
         X_md[idx_hc_st], cov_st[idx_hc_st], bat_st[idx_hc_st], df_st.iloc[idx_hc_st]["scid_group5"].to_numpy()),
        ("Affect_Morph_LV2", X_mo[idx_ab_st], Y_ab14[idx_ab_st], bat_st[idx_ab_st], cov_st[idx_ab_st], cov_st[idx_ab_st],
         df_st.iloc[idx_ab_st]["diagnosis"].to_numpy(), 2, None, True, None,
         X_mo[idx_hc_st], cov_st[idx_hc_st], bat_st[idx_hc_st], df_st.iloc[idx_hc_st]["scid_group5"].to_numpy()),
        ("Clin_rsFC_LV1", X_fc[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98], cov_fc[idx_c98], cov_fc[idx_c98],
         df_fc.iloc[idx_c98]["diagnosis"].to_numpy(), 1, 6, True, None,
         X_fc[idx_hc_fc], cov_fc[idx_hc_fc], bat_fc[idx_hc_fc], df_fc.iloc[idx_hc_fc]["scid_group5"].to_numpy()),
        ("LCGO_Morph_LV1", X_mo[idx_lcgo_st], Y_bin_st[idx_lcgo_st], bat_st[idx_lcgo_st], cov_st[idx_lcgo_st], cov_st[idx_lcgo_st],
         df_st.iloc[idx_lcgo_st]["scid_group5"].to_numpy(), 1, 0, True, None,
         X_mo[idx_pr_st], cov_st[idx_pr_st], bat_st[idx_pr_st], df_st.iloc[idx_pr_st]["scid_group5"].to_numpy()),
        ("LCGO_rsFC_LV1", X_fc[idx_lcgo_fc], Y_c8[idx_lcgo_fc], bat_fc[idx_lcgo_fc], cov_fc[idx_lcgo_fc], cov_fc[idx_lcgo_fc],
         df_fc.iloc[idx_lcgo_fc]["scid_group5"].to_numpy(), 1, 6, True, None,
         X_fc[idx_pr_fc], cov_fc[idx_pr_fc], bat_fc[idx_pr_fc], df_fc.iloc[idx_pr_fc]["scid_group5"].to_numpy()),
        ("WithinDx_rsFC_LV1", X_fc[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98],
         np.column_stack([cov_fc[idx_c98], dums98]), np.column_stack([cov_fc[idx_c98], dums98]),
         g98, 1, 6, True, g98, None, None, None, None),
    ]
    for name, Xu, Yu, btu, xcu, ycu, su, nlv, ocol, opos, pwg, Xpr, xcpr, btpr, gpr in ols_specs:
        r = run_cv_with_optional_combat(
            Xu, Yu, btu, xcu, xcu, ycu, su, use_combat=False,
            n_lv_eval=nlv, orient_col=ocol, orient_pos=opos, n_perm_cv=N_PERM,
            perm_within_groups=pwg,
            X_proj_raw=Xpr, batch_proj=btpr, X_bio_proj=xcpr, X_deconf_proj=xcpr,
        )
        m0 = btu == 0; m1 = btu == 1
        r_s0 = float(stats.pearsonr(r["lx_oof"][m0], r["ly_oof"][m0])[0])
        r_s1 = float(stats.pearsonr(r["lx_oof"][m1], r["ly_oof"][m1])[0])
        hc_t, hc_p = np.nan, np.nan
        bdab_str = ""
        if Xpr is not None:
            hc_m = gpr == "CONTROL"
            hv0 = r["lx_proj"][hc_m & (btpr == 0)]
            hv1 = r["lx_proj"][hc_m & (btpr == 1)]
            hc_t, hc_p = stats.ttest_ind(hv0, hv1, equal_var=False)
            if name == "LCGO_Morph_LV1":
                sd_ref = np.std(np.concatenate([r["lx_oof"], r["lx_proj"][gpr == "BP+ADHD"]]))
                ma = float(np.mean(r["lx_oof"][su == "ADHD"]) / sd_ref)
                mb = float(np.mean(r["lx_oof"][su == "BP-only"]) / sd_ref)
                mab = float(np.mean(r["lx_proj"][gpr == "BP+ADHD"]) / sd_ref)
                pct = 100.0 * (mab - ma) / (mb - ma)
                bdab_str = f" | T1w18 interp={pct:.1f}% (ADHD={ma:+.3f}, BD={mb:+.3f}, BD+ADHD={mab:+.3f})"
        print(f"  [OLS] {name:20s}: CV r={r['cv_r']:+.3f} (fSD={r['fold_sd']:.3f}) exc={r['exceed']:3d}/5000 p={r['p_cv']:.5f} | OOF={r['r_oof']:+.3f} | S0/S1={r_s0:+.3f}/{r_s1:+.3f} | HC scan p={hc_p:.4f}{bdab_str}")
        rows.append({
            "check": "A_OLS_Scanner", "model": name, "n": len(Yu),
            "cv_r": r["cv_r"], "fold_sd": r["fold_sd"], "exceed": r["exceed"], "p_cv": r["p_cv"],
            "r_oof": r["r_oof"], "p_oof": r["p_oof"], "r_sc35343": r_s0, "r_sc35426": r_s1,
            "hc_scan_t": float(hc_t) if np.isfinite(hc_t) else np.nan,
            "hc_scan_p": float(hc_p) if np.isfinite(hc_p) else np.nan,
        })

    # =========================================================================
    # CHECK B: Strict DSM-IV MDD (296.2x/296.3x), Any Dep, & Lifetime SUD Audit
    # =========================================================================
    print("\n=== [Check B] Strict DSM-IV MDD, Any Dep, & Lifetime SUD Confound Audit ===")
    # 1. Partial correlations on ComBat OOF scores
    for name, Xu, Yu, btu, biou, covu, df_u, nlv, ocol, opos in [
        ("Diag_Morph_LV1", X_mo[idx_ab_st], Y_ab2[idx_ab_st], bat_st[idx_ab_st], bio_st[idx_ab_st], cov_st[idx_ab_st], df_st.iloc[idx_ab_st], 1, 1, True),
        ("Diag_MIND_LV1", X_md[idx_ab_st], Y_ab2[idx_ab_st], bat_st[idx_ab_st], bio_st[idx_ab_st], cov_st[idx_ab_st], df_st.iloc[idx_ab_st], 1, 1, True),
        ("Affect_Morph_LV2", X_mo[idx_ab_st], Y_ab14[idx_ab_st], bat_st[idx_ab_st], bio_st[idx_ab_st], cov_st[idx_ab_st], df_st.iloc[idx_ab_st], 2, None, True),
        ("Clin_rsFC_LV1", X_fc[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], cov_fc[idx_c98], df_fc.iloc[idx_c98], 1, 6, True),
    ]:
        ro = run_cv_with_optional_combat(
            Xu, Yu, btu, biou, biou, covu, df_u["diagnosis"].to_numpy(),
            use_combat=True, n_lv_eval=nlv, orient_col=ocol, orient_pos=opos, n_perm_cv=0,
        )
        C_mdd_sud = df_u[["strict_mdd", "scid_sud_lifetime"]].to_numpy(float)
        C_dep_sud = df_u[["any_dep", "scid_sud_lifetime"]].to_numpy(float)
        rp1, pp1 = partial_corr(ro["lx_oof"], ro["ly_oof"], C_mdd_sud)
        rp2, pp2 = partial_corr(ro["lx_oof"], ro["ly_oof"], C_dep_sud)
        print(f"  [Partial] {name:18s}: OOF={ro['r_oof']:+.3f} | |MDD+SUD={rp1:+.3f} (p={pp1:.4f}) | |AnyDep+SUD={rp2:+.3f} (p={pp2:.4f})")
        rows.append({
            "check": "B_MDD_SUD_Partial", "model": name, "n": len(Yu),
            "r_oof": ro["r_oof"], "p_oof": ro["p_oof"],
            "partial_mdd_sud_r": float(rp1), "partial_mdd_sud_p": float(pp1),
            "partial_dep_sud_r": float(rp2), "partial_dep_sud_p": float(pp2),
        })

    # 2. Fresh in-fold ComBat CV adding strict_mdd + scid_sud_lifetime to X & Y covariates
    mdd_sud_ab = df_st.iloc[idx_ab_st][["strict_mdd", "scid_sud_lifetime"]].to_numpy(float)
    r_dm_adj = run_cv_with_optional_combat(
        X_mo[idx_ab_st], Y_ab2[idx_ab_st], bat_st[idx_ab_st], bio_st[idx_ab_st],
        np.column_stack([bio_st[idx_ab_st], mdd_sud_ab]),
        np.column_stack([cov_st[idx_ab_st], mdd_sud_ab]),
        df_st.iloc[idx_ab_st]["diagnosis"].to_numpy(),
        use_combat=True, n_lv_eval=1, orient_col=1, orient_pos=True, n_perm_cv=N_PERM,
    )
    print(f"  [InFold MDD+SUD] Diag_Morph_LV1 (N=90): CV r={r_dm_adj['cv_r']:+.3f} exc={r_dm_adj['exceed']}/5000 p={r_dm_adj['p_cv']:.5f} | OOF={r_dm_adj['r_oof']:+.3f}")
    rows.append({"check": "B_InFold_MDD_SUD", "model": "Diag_Morph_LV1", "n": 90,
                 "cv_r": r_dm_adj["cv_r"], "fold_sd": r_dm_adj["fold_sd"], "exceed": r_dm_adj["exceed"], "p_cv": r_dm_adj["p_cv"], "r_oof": r_dm_adj["r_oof"]})

    # 3. ADHD-without-MDD (n=21) vs BD-only (n=31) -> N=52 fresh ComBat 40x5 CV + OOF d
    idx_nomdd = np.flatnonzero(
        ((df_st["scid_group5"] == "ADHD") & (df_st["strict_mdd"] == 0)) | (df_st["scid_group5"] == "BP-only")
    )
    g_nomdd = df_st.iloc[idx_nomdd]["scid_group5"].to_numpy()
    r_nomdd = run_cv_with_optional_combat(
        X_mo[idx_nomdd], Y_bin_st[idx_nomdd], bat_st[idx_nomdd], bio_st[idx_nomdd],
        bio_st[idx_nomdd], cov_st[idx_nomdd], g_nomdd,
        use_combat=True, n_lv_eval=1, orient_col=0, orient_pos=True, n_perm_cv=N_PERM,
    )
    # Also existing LCGO Morph ComBat N=72 OOF scores on ADHD-no-MDD vs BD-only
    r_lcgo_cb_t1 = run_cv_with_optional_combat(
        X_mo[idx_lcgo_st], Y_bin_st[idx_lcgo_st], bat_st[idx_lcgo_st], bio_st[idx_lcgo_st],
        bio_st[idx_lcgo_st], cov_st[idx_lcgo_st], df_st.iloc[idx_lcgo_st]["scid_group5"].to_numpy(),
        use_combat=True, n_lv_eval=1, orient_col=0, orient_pos=True, n_perm_cv=0,
        X_proj_raw=X_mo[idx_pr_st], batch_proj=bat_st[idx_pr_st],
        X_bio_proj=bio_st[idx_pr_st], X_deconf_proj=bio_st[idx_pr_st],
    )
    df_l72 = df_st.iloc[idx_lcgo_st].copy()
    df_l72["lcgo_m"] = r_lcgo_cb_t1["lx_oof"]
    df_pr_st = df_st.iloc[idx_pr_st].copy()
    df_pr_st["lcgo_m"] = r_lcgo_cb_t1["lx_proj"]
    # Standardize to HC+ADHD+BD SD just like p1
    sd_t1 = np.std(np.concatenate([df_l72["lcgo_m"].to_numpy(), df_pr_st["lcgo_m"].to_numpy()]))
    mu_t1 = np.mean(np.concatenate([df_l72["lcgo_m"].to_numpy(), df_pr_st["lcgo_m"].to_numpy()]))
    df_l72["lcgo_mz"] = (df_l72["lcgo_m"] - mu_t1) / sd_t1
    df_pr_st["lcgo_mz"] = (df_pr_st["lcgo_m"] - mu_t1) / sd_t1

    a_nm = df_l72.loc[(df_l72["scid_group5"] == "ADHD") & (df_l72["strict_mdd"] == 0), "lcgo_mz"].to_numpy()
    a_wm = df_l72.loc[(df_l72["scid_group5"] == "ADHD") & (df_l72["strict_mdd"] == 1), "lcgo_mz"].to_numpy()
    b_on = df_l72.loc[df_l72["scid_group5"] == "BP-only", "lcgo_mz"].to_numpy()
    d_nm = cohens_d(b_on, a_nm)
    t_nm, p_nm = stats.ttest_ind(b_on, a_nm)
    t_am, p_am = stats.ttest_ind(a_nm, a_wm)
    print(f"  [NoMDD N={len(idx_nomdd)}] Fresh LCGO Morph (ADHD-noMDD n={len(a_nm)} vs BD n={len(b_on)}): CV r={r_nomdd['cv_r']:+.3f} exc={r_nomdd['exceed']}/5000 p={r_nomdd['p_cv']:.5f}")
    print(f"  [NoMDD OOF] Existing LCGO Morph: BD vs ADHD-noMDD d={d_nm:+.2f} (p={p_nm:.4f}) | ADHD-noMDD ({a_nm.mean():+.3f}) vs ADHD+MDD ({a_wm.mean():+.3f}) p={p_am:.4f}")
    rows.append({"check": "B_ADHD_noMDD_vs_BD", "model": "Fresh_LCGO_Morph", "n": len(idx_nomdd),
                 "cv_r": r_nomdd["cv_r"], "fold_sd": r_nomdd["fold_sd"], "exceed": r_nomdd["exceed"], "p_cv": r_nomdd["p_cv"],
                 "cohens_d": d_nm, "p_oof": float(p_nm)})

    # 4. Depression-free HC projected means (Morph T1w + rsFC)
    hc_st_all = df_pr_st[df_pr_st["scid_group5"] == "CONTROL"]
    coords_fc = pd.read_csv(os.path.join(REV_DIR, "p1_lcgo_2d_coords_n172.csv")).merge(
        df_fc[["participant_id", "strict_mdd", "any_dep"]], on="participant_id", how="left"
    )
    hc_fc_all = coords_fc[coords_fc["scid_group5"] == "CONTROL"]
    for label, s_df, col_v in [("HC_Morph_T1w_z", hc_st_all, "lcgo_mz"), ("HC_rsFC_z", hc_fc_all, "LCGO_rsFC_Clin8_Act_z")]:
        m_all = float(s_df[col_v].mean())
        m_nomdd = float(s_df.loc[s_df["strict_mdd"] == 0, col_v].mean())
        m_nodep = float(s_df.loc[s_df["any_dep"] == 0, col_v].mean())
        n_all, n_nm, n_nd = len(s_df), int((s_df["strict_mdd"] == 0).sum()), int((s_df["any_dep"] == 0).sum())
        _, p_hc_mdd = stats.ttest_ind(s_df.loc[s_df["strict_mdd"] == 0, col_v], s_df.loc[s_df["strict_mdd"] == 1, col_v])
        print(f"  [{label}] All(n={n_all})={m_all:+.3f} | NoMDD(n={n_nm})={m_nomdd:+.3f} | NoAnyDep(n={n_nd})={m_nodep:+.3f} | MDD+ vs MDD- p={p_hc_mdd:.4f}")
        rows.append({"check": "B_HC_DepFree", "model": label, "n": n_all, "mean_all": m_all, "mean_nomdd": m_nomdd, "mean_nodep": m_nodep, "p_oof": float(p_hc_mdd)})

    # =========================================================================
    # CHECK C: No-GSR Resting-State FC Sensitivity (fc_net_nogsr)
    # =========================================================================
    print("\n=== [Check C] No-GSR Resting-State FC Sensitivity (B=5,000 matched) ===")
    cb_g = u10.fit_combat(X_fc[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98])
    Xg_d = core.apply_deconfound(u10.apply_combat(X_fc[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], cb_g), bio_fc[idx_c98], core.fit_deconfound(u10.apply_combat(X_fc[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], cb_g), bio_fc[idx_c98]))
    Yg_d = core.apply_deconfound(Y_c8[idx_c98], cov_fc[idx_c98], core.fit_deconfound(Y_c8[idx_c98], cov_fc[idx_c98]))
    Ug, _, Vtg = np.linalg.svd((Xg_d.T @ Yg_d) / len(Xg_d), full_matrices=False)
    ug0, vg0 = Ug[:, 0], Vtg[0]
    if vg0[6] < 0: ug0, vg0 = -ug0, -vg0

    cb_n = u10.fit_combat(X_fc_ng[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98])
    Xn_cb = u10.apply_combat(X_fc_ng[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], cb_n)
    Xn_d = core.apply_deconfound(Xn_cb, bio_fc[idx_c98], core.fit_deconfound(Xn_cb, bio_fc[idx_c98]))
    Un, _, Vtn = np.linalg.svd((Xn_d.T @ Yg_d) / len(Xn_d), full_matrices=False)
    un0, vn0 = Un[:, 0], Vtn[0]
    if vn0[6] < 0: un0, vn0 = -un0, -vn0

    cos_u_ng = abs(float(np.dot(ug0, un0)))
    cos_v_ng = abs(float(np.dot(vg0, vn0)))

    r_ng = run_cv_with_optional_combat(
        X_fc_ng[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], bio_fc[idx_c98], cov_fc[idx_c98],
        df_fc.iloc[idx_c98]["diagnosis"].to_numpy(), use_combat=True, n_lv_eval=1, orient_col=6, orient_pos=True, n_perm_cv=N_PERM,
    )
    r_ng_wd = run_cv_with_optional_combat(
        X_fc_ng[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98],
        np.column_stack([bio_fc[idx_c98], dums98]), np.column_stack([cov_fc[idx_c98], dums98]),
        g98, use_combat=True, n_lv_eval=1, orient_col=6, orient_pos=True, n_perm_cv=N_PERM, perm_within_groups=g98,
    )
    net_labels = list(fc_npz["net_pair_labels"])
    print(f"  [No-GSR] Clin_rsFC_LV1   : CV r={r_ng['cv_r']:+.3f} exc={r_ng['exceed']}/5000 p={r_ng['p_cv']:.5f} | OOF={r_ng['r_oof']:+.3f} | |cos u|={cos_u_ng:.3f}, |cos v|={cos_v_ng:.3f}")
    print(f"  [No-GSR] WithinDx_rsFC   : CV r={r_ng_wd['cv_r']:+.3f} exc={r_ng_wd['exceed']}/5000 p={r_ng_wd['p_cv']:.5f} | OOF={r_ng_wd['r_oof']:+.3f}")
    for key_e in ["SomMot–Limbic", "SomMot–Default", "SomMot–SalVentAttn", "DorsAttn–Subcortical", "DorsAttn–Limbic", "Cont (within)", "Default (within)", "Limbic–Default"]:
        if key_e in net_labels:
            ii = net_labels.index(key_e)
            print(f"    {key_e:24s}: GSR u={ug0[ii]:+.3f} | No-GSR u={un0[ii]:+.3f}")
    rows.append({"check": "C_NoGSR", "model": "Clin_rsFC_LV1", "n": 98, "cv_r": r_ng["cv_r"], "fold_sd": r_ng["fold_sd"], "exceed": r_ng["exceed"], "p_cv": r_ng["p_cv"], "r_oof": r_ng["r_oof"], "cos_u": cos_u_ng, "cos_v": cos_v_ng})
    rows.append({"check": "C_NoGSR", "model": "WithinDx_rsFC_LV1", "n": 98, "cv_r": r_ng_wd["cv_r"], "fold_sd": r_ng_wd["fold_sd"], "exceed": r_ng_wd["exceed"], "p_cv": r_ng_wd["p_cv"], "r_oof": r_ng_wd["r_oof"]})

    # =========================================================================
    # CHECK D: SAGER Sex-Stratified LCGO Positioning & Sex x Group Interactions
    # =========================================================================
    print("\n=== [Check D] SAGER Sex-Stratified Positioning & Sex x Group Interactions ===")
    df_t1_all = pd.concat([df_l72[["participant_id", "scid_group5", "scid_adhd_status", "gender_M", "lcgo_mz"]],
                           df_pr_st[["participant_id", "scid_group5", "scid_adhd_status", "gender_M", "lcgo_mz"]]], ignore_index=True)
    for dlabel, dsub, col_v in [
        ("T1w_LCGO_Morph_N90", df_t1_all[df_t1_all["scid_group5"].isin(["ADHD", "BP-only", "BP+ADHD"])], "lcgo_mz"),
        ("fMRI_LCGO_Morph_N71", coords_fc[coords_fc["scid_group5"].isin(["ADHD", "BP-only", "BP+ADHD"])], "LCGO_Morph_Diff_z"),
        ("fMRI_LCGO_rsFC_N71", coords_fc[coords_fc["scid_group5"].isin(["ADHD", "BP-only", "BP+ADHD"])], "LCGO_rsFC_Clin8_Act_z"),
    ]:
        print(f"  [{dlabel}]")
        for g in ["ADHD", "BP-only", "BP+ADHD"]:
            for sx, sname in [(1, "Male"), (0, "Female")]:
                vv = dsub.loc[(dsub["scid_group5"] == g) & (dsub["gender_M"] == sx), col_v].to_numpy()
                mu = float(np.mean(vv)) if len(vv) else np.nan
                print(f"    {g:8s} {sname:6s} (n={len(vv):2d}): mean={mu:+.3f}")
                rows.append({"check": "D_SAGER_Sex", "model": f"{dlabel}_{g}_{sname}", "n": len(vv), "mean_all": mu})
        # Formal Sex x Group ANOVA interaction
        fit = smf.ols(f"{col_v} ~ C(scid_group5) * C(gender_M)", data=dsub).fit()
        aov = sm.stats.anova_lm(fit, typ=2)
        f_int = float(aov.loc["C(scid_group5):C(gender_M)", "F"])
        p_int = float(aov.loc["C(scid_group5):C(gender_M)", "PR(>F)"])
        print(f"    -> Sex x Group interaction: F={f_int:.2f}, p={p_int:.4f}")
        rows.append({"check": "D_SAGER_Interaction", "model": dlabel, "n": len(dsub), "hc_scan_t": f_int, "hc_scan_p": p_int})

    out_csv = os.path.join(REV_DIR, "r6_editor_triage_sensitivities.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(rows)} rows) | Elapsed: {time.time() - t0:.1f}s")


def run_check_e(append_csv: bool = True):
    """Check E (Peer-Review Defense Audits, B=5,000 matched):
      E1. Global Signal SD (roi_timeseries_raw.npz) vs. activation score, motion, & symptoms (N=98).
      E2. Stricter motion threshold (mean_fd <= 0.25 mm, N=87) for Clin_rsFC_LV1 & WithinDx_rsFC_LV1.
      E3. Excluding 5 SCHZ participants with past ADHD codes from LCGO Functional (N=81 vs N=86).
      E4. Acute mood state & medication stratification / adjustment on LCGO_rsFC_Clin8_Act_z.
    """
    print("\n=== [Check E] Motion/GS-SD, SCHZ-no-ADHD LCGO, and Acute Mood/Medication Audits (B=5,000) ===")
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    scid_raw = pd.read_csv(os.path.join(PHENO_DIR, "scid.tsv"), sep="\t")
    dx_cols = [f"scid_dx{i}" for i in range(1, 9)]
    scid_raw["any_adhd"] = scid_raw.apply(
        lambda r: int(any("314" in str(r.get(c, "")) for c in dx_cols)), axis=1
    )

    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    ts_npz = np.load(os.path.join(DATA_DIR, "roi_timeseries_raw.npz"), allow_pickle=True)
    df_fc = sc_df.set_index("participant_id").loc[list(fc_npz["participant_ids"])].reset_index()
    df_fc = df_fc.merge(scid_raw[["participant_id", "any_adhd"]], on="participant_id", how="left")

    X_fc = fc_npz["fc_net_gsr"].astype(np.float64)
    bio_fc = df_fc[["age", "gender_M", "mean_fd"]].to_numpy(float)
    bat_fc = df_fc["scanner_35426"].to_numpy(int)
    cov_fc = np.column_stack([bio_fc, bat_fc.astype(float)])
    Y_c8 = df_fc[CLIN8_COLS].to_numpy(float)
    coords = pd.read_csv(os.path.join(REV_DIR, "p1_lcgo_2d_coords_n172.csv"))

    rows_e: list[dict] = []

    # E1. Global Signal SD correlations (Clinical N=98)
    gs_ts = np.nanmean(ts_npz["timeseries"], axis=2)  # (199, 152)
    gs_sd = np.nanstd(gs_ts, axis=1)
    gs_map = dict(zip(list(ts_npz["participant_ids"]), gs_sd))
    df_fc["gs_sd"] = df_fc["participant_id"].map(gs_map)
    m_gs = df_fc.merge(
        coords[["participant_id", "LCGO_rsFC_Clin8_Act_z", "med_any_psychotropic"]],
        on="participant_id",
        how="left",
        suffixes=("", "_c"),
    )
    c98 = m_gs[m_gs["is_clinical"] == 1]
    print("  [E1] Global Signal SD correlations (Clinical N=98):")
    for col in ["mean_fd", "LCGO_rsFC_Clin8_Act_z", "ymrs_score", "bprs_mania", "bprs_negative", "hamd_17"]:
        v = c98[["gs_sd", col]].dropna()
        rr, pp = stats.pearsonr(v["gs_sd"], v[col])
        print(f"    GS_SD vs {col:22s}: r={rr:+.4f}, p={pp:.4e}")
        rows_e.append({"check": "E1_GS_SD_Corr", "model": f"GS_SD_vs_{col}", "n": len(v), "r_oof": float(rr), "p_oof": float(pp)})

    # E2. Stricter motion threshold (mean_fd <= 0.25 mm, N=87) at B=5,000 matched
    idx_fd25 = np.flatnonzero((df_fc["is_clinical"].to_numpy() == 1) & (df_fc["mean_fd"].to_numpy() <= 0.25))
    g87 = df_fc.iloc[idx_fd25]["scid_group5"].to_numpy()
    dums87 = np.column_stack([(g87 == g).astype(float) for g in ["ADHD", "BP-only", "BP+ADHD"]])
    r_fd25 = run_cv_with_optional_combat(
        X_fc[idx_fd25], Y_c8[idx_fd25], bat_fc[idx_fd25], bio_fc[idx_fd25], bio_fc[idx_fd25], cov_fc[idx_fd25],
        df_fc.iloc[idx_fd25]["diagnosis"].to_numpy(), use_combat=True,
        n_lv_eval=1, orient_col=6, orient_pos=True, n_perm_cv=N_PERM,
    )
    r_wd_fd25 = run_cv_with_optional_combat(
        X_fc[idx_fd25], Y_c8[idx_fd25], bat_fc[idx_fd25], bio_fc[idx_fd25],
        np.column_stack([bio_fc[idx_fd25], dums87]), np.column_stack([cov_fc[idx_fd25], dums87]),
        g87, use_combat=True, n_lv_eval=1, orient_col=6, orient_pos=True, n_perm_cv=N_PERM, perm_within_groups=g87,
    )
    print(f"  [E2] Motion <= 0.25 mm (N={len(idx_fd25)}, B=5,000):")
    print(f"    Clin_rsFC_LV1    : CV r={r_fd25['cv_r']:+.4f} (fSD={r_fd25['fold_sd']:.4f}) exc={r_fd25['exceed']}/5000 p_cv={r_fd25['p_cv']:.5f} | OOF={r_fd25['r_oof']:+.4f} (p={r_fd25['p_oof']:.4f})")
    print(f"    WithinDx_rsFC_LV1: CV r={r_wd_fd25['cv_r']:+.4f} (fSD={r_wd_fd25['fold_sd']:.4f}) exc={r_wd_fd25['exceed']}/5000 p_cv={r_wd_fd25['p_cv']:.5f} | OOF={r_wd_fd25['r_oof']:+.4f} (p={r_wd_fd25['p_oof']:.4f})")
    for lbl, rr in [("Clin_rsFC_LV1_FD025", r_fd25), ("WithinDx_rsFC_LV1_FD025", r_wd_fd25)]:
        rows_e.append({
            "check": "E2_Motion_FD025", "model": lbl, "n": len(idx_fd25),
            "cv_r": rr["cv_r"], "fold_sd": rr["fold_sd"], "exceed": rr["exceed"], "p_cv": rr["p_cv"],
            "r_oof": rr["r_oof"], "p_oof": rr["p_oof"],
        })

    # E3. LCGO Functional excluding 5 SCHZ with past ADHD codes (N=81 vs N=86, B=5,000)
    idx_lcgo86 = np.flatnonzero(df_fc["scid_group5"].isin(["ADHD", "BP-only", "SCHZ"]).to_numpy())
    idx_lcgo81 = np.flatnonzero(
        df_fc["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy()
        | ((df_fc["scid_group5"] == "SCHZ").to_numpy() & (df_fc["any_adhd"].to_numpy() == 0))
    )
    idx_pr = np.flatnonzero(df_fc["scid_group5"].isin(["BP+ADHD", "CONTROL"]).to_numpy())

    def full_fit_uv(idxs):
        cb = u10.fit_combat(X_fc[idxs], bat_fc[idxs], bio_fc[idxs])
        Xc = u10.apply_combat(X_fc[idxs], bat_fc[idxs], bio_fc[idxs], cb)
        Xd = core.apply_deconfound(Xc, bio_fc[idxs], core.fit_deconfound(Xc, bio_fc[idxs]))
        Yd = core.apply_deconfound(Y_c8[idxs], cov_fc[idxs], core.fit_deconfound(Y_c8[idxs], cov_fc[idxs]))
        U, _, Vt = np.linalg.svd((Xd.T @ Yd) / len(Xd), full_matrices=False)
        u0, v0 = U[:, 0], Vt[0]
        if v0[6] < 0:
            u0, v0 = -u0, -v0
        return u0, v0

    u86, v86 = full_fit_uv(idx_lcgo86)
    u81, v81 = full_fit_uv(idx_lcgo81)
    cos_u81 = abs(float(np.dot(u86, u81)))
    cos_v81 = abs(float(np.dot(v86, v81)))

    r_l81 = run_cv_with_optional_combat(
        X_fc[idx_lcgo81], Y_c8[idx_lcgo81], bat_fc[idx_lcgo81], bio_fc[idx_lcgo81], bio_fc[idx_lcgo81], cov_fc[idx_lcgo81],
        df_fc.iloc[idx_lcgo81]["scid_group5"].to_numpy(), use_combat=True,
        n_lv_eval=1, orient_col=6, orient_pos=True, n_perm_cv=N_PERM,
        X_proj_raw=X_fc[idx_pr], batch_proj=bat_fc[idx_pr], X_bio_proj=bio_fc[idx_pr], X_deconf_proj=bio_fc[idx_pr],
    )
    all_s = np.concatenate([r_l81["lx_oof"], r_l81["lx_proj"]])
    mu81, sd81 = all_s.mean(), all_s.std()
    gtr = df_fc.iloc[idx_lcgo81]["scid_group5"].to_numpy()
    gpr = df_fc.iloc[idx_pr]["scid_group5"].to_numpy()
    print(f"  [E3] LCGO Functional excl. 5 SCHZ-past-ADHD (N={len(idx_lcgo81)}, B=5,000):")
    print(f"    CV r={r_l81['cv_r']:+.4f} (fSD={r_l81['fold_sd']:.4f}) exc={r_l81['exceed']}/5000 p_cv={r_l81['p_cv']:.5f} | OOF={r_l81['r_oof']:+.4f} | |cos u|={cos_u81:.3f}, |cos v|={cos_v81:.3f}")
    rows_e.append({
        "check": "E3_LCGO_NoSCHZ_ADHD", "model": "LCGO_rsFC_N81", "n": len(idx_lcgo81),
        "cv_r": r_l81["cv_r"], "fold_sd": r_l81["fold_sd"], "exceed": r_l81["exceed"], "p_cv": r_l81["p_cv"],
        "r_oof": r_l81["r_oof"], "p_oof": r_l81["p_oof"], "cos_u": cos_u81, "cos_v": cos_v81,
    })
    for gname, arr in [
        ("ADHD", r_l81["lx_oof"][gtr == "ADHD"]),
        ("BP-only", r_l81["lx_oof"][gtr == "BP-only"]),
        ("SCHZ_noADHD", r_l81["lx_oof"][gtr == "SCHZ"]),
        ("BP+ADHD", r_l81["lx_proj"][gpr == "BP+ADHD"]),
        ("CONTROL", r_l81["lx_proj"][gpr == "CONTROL"]),
    ]:
        mz = float((arr.mean() - mu81) / sd81)
        print(f"    {gname:12s} (n={len(arr):3d}): mean_z={mz:+.4f}")
        rows_e.append({"check": "E3_LCGO_NoSCHZ_ADHD_Mean", "model": gname, "n": len(arr), "mean_all": mz})

    # E4. Acute mood state & medication stratification / regressions on LCGO_rsFC_Clin8_Act_z
    m_e4 = coords.merge(
        sc_df[["participant_id", "ymrs_score", "hamd_17", "bprs_mania", "med_mood_stabilizer"]],
        on="participant_id", how="left",
    )
    print("  [E4] Medication-stratified LCGO_rsFC_Clin8_Act_z means:")
    for (g, md), sub in m_e4.groupby(["scid_group5", "med_any_psychotropic"]):
        mu_v = float(sub["LCGO_rsFC_Clin8_Act_z"].mean())
        sd_v = float(sub["LCGO_rsFC_Clin8_Act_z"].std(ddof=1)) if len(sub) > 1 else np.nan
        print(f"    {g:8s} med={int(md)} (n={len(sub):3d}): mean={mu_v:+.4f}, SD={sd_v:.4f}")
        rows_e.append({"check": "E4_Med_Strat_rsFC", "model": f"{g}_med{int(md)}", "n": len(sub), "mean_all": mu_v})

    for cohort_lbl, grps in [("N71_Comorb_vs_Single", ["ADHD", "BP-only", "BP+ADHD"]), ("N37_Comorb_vs_BDonly", ["BP-only", "BP+ADHD"])]:
        ds = m_e4[m_e4["scid_group5"].isin(grps)].copy()
        ds["is_comorb"] = (ds["scid_group5"] == "BP+ADHD").astype(float)
        yv = ds["LCGO_rsFC_Clin8_Act_z"].to_numpy(float)
        print(f"  [E4] Regression {cohort_lbl}:")
        for mname, cols in [
            ("Unadjusted", ["is_comorb"]),
            ("Adj_Med_MS", ["is_comorb", "med_any_psychotropic", "med_mood_stabilizer"]),
            ("Adj_YMRS_HAMD", ["is_comorb", "ymrs_score", "hamd_17"]),
            ("Adj_YMRS_HAMD_Med_MS", ["is_comorb", "ymrs_score", "hamd_17", "med_any_psychotropic", "med_mood_stabilizer"]),
        ]:
            fit = sm.OLS(yv, sm.add_constant(ds[cols].to_numpy(float))).fit()
            print(f"    {mname:22s}: beta={fit.params[1]:+.4f} (SE={fit.bse[1]:.4f}, t={fit.tvalues[1]:+.2f}, p={fit.pvalues[1]:.4f})")
            rows_e.append({
                "check": f"E4_Reg_{cohort_lbl}", "model": mname, "n": len(ds),
                "mean_all": float(fit.params[1]), "fold_sd": float(fit.bse[1]),
                "hc_scan_t": float(fit.tvalues[1]), "hc_scan_p": float(fit.pvalues[1]),
            })

    if append_csv:
        out_csv = os.path.join(REV_DIR, "r6_editor_triage_sensitivities.csv")
        base_df = pd.read_csv(out_csv)
        base_df = base_df[~base_df["check"].astype(str).str.startswith("E")]
        pd.concat([base_df, pd.DataFrame(rows_e)], ignore_index=True).to_csv(out_csv, index=False)
        print(f"  Appended {len(rows_e)} Check E rows to {out_csv} (total {len(base_df) + len(rows_e)} rows).")
    return rows_e


def run_check_f(append_csv: bool = True):
    """Check F (Peer-Review Defense Memo Audits, B=5,000 matched):
      F1. 45 leading-LV (LV1-only) BH-FDR & Tier 1 Holm-Bonferroni (m=2, m=3).
      F2. Row-centered No-GSR (subtracting per-subject 36-block mean FC) B=5,000 CV perm.
      F3. Common-slope interaction test (Brain_OOF ~ Phenotype_OOF * Diagnosis, N=98).
      F4. IPW attrition-weighted LCGO means (N=90 -> N=71) & 80% power MDE.
      F5. Separate 4-drug-class regressions (N=71, n=37) & ADHD-only stimulant test (n=34).
      F6. Scanner Fisher z-test (Morph LV1) & Ridge(alpha=1e4) vs RidgeCV check (N=59).
    """
    from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
    from statsmodels.stats.power import TTestIndPower

    print("\n=== [Check F] Two-Tier FDR, Row-Centered No-GSR, Common Slope, IPW, Drug Classes & Ridge ===")
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    coords = pd.read_csv(os.path.join(REV_DIR, "p1_lcgo_2d_coords_n172.csv"))
    df_fc = sc_df.set_index("participant_id").loc[list(fc_npz["participant_ids"])].reset_index()
    df_st = sc_df.set_index("participant_id").loc[list(st_npz["participant_ids"])].reset_index()
    idx_c98 = np.flatnonzero(df_fc["is_clinical"].to_numpy() == 1)

    X_fc = fc_npz["fc_net_gsr"].astype(np.float64)
    X_fc_ng = fc_npz["fc_net_nogsr"].astype(np.float64)
    bio_fc = df_fc[["age", "gender_M", "mean_fd"]].to_numpy(float)
    bat_fc = df_fc["scanner_35426"].to_numpy(int)
    cov_fc = np.column_stack([bio_fc, bat_fc.astype(float)])
    Y_c8 = df_fc[CLIN8_COLS].to_numpy(float)

    rows_f: list[dict] = []

    # F1. 45 leading-LV BH-FDR & Holm-Bonferroni (m=2, m=3)
    csv125 = pd.read_csv(os.path.join(BASE_DIR, "analysis", "submission", "Table_S_All125_Discovery_CV_Permutations.csv"))
    lv1 = csv125[csv125["LV"] == "LV1"].copy().reset_index(drop=True)
    p45 = lv1["p_CV_Matched200"].to_numpy(float)
    ord45 = np.argsort(p45)
    q45_m = np.minimum.accumulate((p45[ord45] * len(p45) / np.arange(1, len(p45) + 1))[::-1])[::-1]
    q45 = np.empty_like(q45_m)
    q45[ord45] = q45_m
    lv1["q_45_LV1"] = q45
    print("  [F1] 45 Leading-LV BH-FDR (top 4):")
    for _, rr in lv1.sort_values("p_CV_Matched200").head(4).iterrows():
        print(f"    {rr['Config_Label']:36s} {rr['Modality']:12s}: p={rr['p_CV_Matched200']:.5f}, q45={rr['q_45_LV1']:.4f}, q125={rr['q_CV_BH125']:.4f}")
        rows_f.append({"check": "F1_LV1_BH45", "model": f"{rr['Config_Label']}__{rr['Modality']}", "n": int(rr["N"]), "cv_r": float(rr["CV_Mean_r_200"]), "p_cv": float(rr["p_CV_Matched200"]), "mean_all": float(rr["q_45_LV1"])})
    # Holm-Bonferroni m=2 (Morph LV1=0.00020, Clin rsFC LV1=0.00320) & m=3 (+MIND LV1=0.00840)
    print("  [F1] Holm-Bonferroni m=2: Morph=0.00040, rsFC=0.00320 | m=3: Morph=0.00060, rsFC=0.00640, MIND=0.00840")

    # F2. Row-centered No-GSR (B=5,000 matched)
    X_fc_ng_rc = X_fc_ng - X_fc_ng.mean(axis=1, keepdims=True)
    r_ng_rc = run_cv_with_optional_combat(
        X_fc_ng_rc[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], bio_fc[idx_c98], cov_fc[idx_c98],
        df_fc.iloc[idx_c98]["diagnosis"].to_numpy(), use_combat=True,
        n_lv_eval=1, orient_col=6, orient_pos=True, n_perm_cv=N_PERM,
    )
    print(f"  [F2] Row-Centered No-GSR (N=98, B=5,000): CV r={r_ng_rc['cv_r']:+.4f} (fSD={r_ng_rc['fold_sd']:.4f}) exc={r_ng_rc['exceed']}/5000 p_cv={r_ng_rc['p_cv']:.5f} | OOF={r_ng_rc['r_oof']:+.4f} (p={r_ng_rc['p_oof']:.4f})")
    rows_f.append({
        "check": "F2_NoGSR_RowCentered", "model": "Clin_rsFC_LV1_NoGSR_RC", "n": 98,
        "cv_r": r_ng_rc["cv_r"], "fold_sd": r_ng_rc["fold_sd"], "exceed": r_ng_rc["exceed"], "p_cv": r_ng_rc["p_cv"],
        "r_oof": r_ng_rc["r_oof"], "p_oof": r_ng_rc["p_oof"],
    })

    # F3. Common-slope interaction test on N=98 functional OOF scores
    r98 = run_cv_with_optional_combat(
        X_fc[idx_c98], Y_c8[idx_c98], bat_fc[idx_c98], bio_fc[idx_c98], bio_fc[idx_c98], cov_fc[idx_c98],
        df_fc.iloc[idx_c98]["diagnosis"].to_numpy(), use_combat=True, n_lv_eval=1, orient_col=6, orient_pos=True, n_perm_cv=0,
    )
    df98 = df_fc.iloc[idx_c98][["participant_id", "scid_group5"]].copy()
    df98["lx"] = r98["lx_oof"]
    df98["ly"] = r98["ly_oof"]
    aov_sl = sm.stats.anova_lm(smf.ols("lx ~ ly * C(scid_group5)", data=df98).fit(), typ=2)
    f_ly, p_ly = float(aov_sl.loc["ly", "F"]), float(aov_sl.loc["ly", "PR(>F)"])
    f_int, p_int = float(aov_sl.loc["ly:C(scid_group5)", "F"]), float(aov_sl.loc["ly:C(scid_group5)", "PR(>F)"])
    print(f"  [F3] Common-Slope Test (N=98): ly F={f_ly:.2f} (p={p_ly:.4f}) | ly*Dx F={f_int:.2f} (p={p_int:.4f})")
    rows_f.append({"check": "F3_CommonSlope", "model": "ly_main", "n": 98, "hc_scan_t": f_ly, "hc_scan_p": p_ly})
    rows_f.append({"check": "F3_CommonSlope", "model": "ly_x_Dx_interaction", "n": 98, "hc_scan_t": f_int, "hc_scan_p": p_int})
    for g in ["ADHD", "BP-only", "BP+ADHD", "SCHZ"]:
        s = df98[df98["scid_group5"] == g]
        sl, _, rv, pv, _ = stats.linregress(s["ly"], s["lx"])
        sd_y = float(s["ly"].std(ddof=1))
        print(f"    {g:8s} (n={len(s):2d}): SD(ly)={sd_y:.3f}, slope={sl:+.3f}, r={rv:+.3f} (p={pv:.4f})")
        rows_f.append({"check": "F3_GroupSlope", "model": g, "n": len(s), "fold_sd": sd_y, "mean_all": float(sl), "r_oof": float(rv), "p_oof": float(pv)})

    # F4. Morphology-Calibrated IPW Attrition Weighting (N=90 -> N=71), Exact Entropy-Tilting Calibration, & 80% Power MDE
    from scipy.optimize import brentq
    idx_lcgo_st = np.flatnonzero(df_st["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy())
    idx_pr_st = np.flatnonzero(df_st["scid_group5"].isin(["BP+ADHD", "CONTROL"]).to_numpy())
    X_mo = st_npz["morph_150"].astype(np.float64)
    bio_st = df_st[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bat_st = df_st["scanner_35426"].to_numpy(int)
    cov_st = np.column_stack([bio_st, bat_st.astype(float)])
    Y_bin_st = (df_st["scid_group5"].to_numpy() == "BP-only").astype(float)[:, None]
    r_cb_t1 = run_cv_with_optional_combat(
        X_mo[idx_lcgo_st], Y_bin_st[idx_lcgo_st], bat_st[idx_lcgo_st], bio_st[idx_lcgo_st], bio_st[idx_lcgo_st], cov_st[idx_lcgo_st],
        df_st.iloc[idx_lcgo_st]["scid_group5"].to_numpy(), use_combat=True, n_lv_eval=1, orient_col=0, orient_pos=True, n_perm_cv=0,
        X_proj_raw=X_mo[idx_pr_st], batch_proj=bat_st[idx_pr_st], X_bio_proj=bio_st[idx_pr_st], X_deconf_proj=bio_st[idx_pr_st],
    )
    s_all_t1 = np.concatenate([r_cb_t1["lx_oof"], r_cb_t1["lx_proj"]])
    mu_t1, sd_t1 = s_all_t1.mean(), s_all_t1.std()
    t1_map = dict(zip(df_st.iloc[idx_lcgo_st]["participant_id"], (r_cb_t1["lx_oof"] - mu_t1) / sd_t1))
    t1_map.update(zip(df_st.iloc[idx_pr_st]["participant_id"], (r_cb_t1["lx_proj"] - mu_t1) / sd_t1))

    ab90 = df_st[df_st["diagnosis"].isin(["ADHD", "BIPOLAR"])].copy()
    ab90["t1_morph"] = ab90["participant_id"].map(t1_map)
    ab90["passed_fmri"] = ab90["participant_id"].isin(coords["participant_id"]).astype(int)
    ab90["is_bd_only"] = (ab90["scid_group5"] == "BP-only").astype(float)
    ab90["is_comorb"] = (ab90["scid_group5"] == "BP+ADHD").astype(float)
    ab90["is_past_adhd"] = ((ab90["scid_group5"] == "BP+ADHD") & (ab90["scid_adhd_status"] == "Past")).astype(float)
    ab90["comorb_x_male"] = ab90["is_comorb"] * ab90["gender_M"]
    ab90["comorb_x_morph"] = ab90["is_comorb"] * ab90["t1_morph"]
    cal_cols = ["age", "gender_M", "is_bd_only", "is_comorb", "is_past_adhd", "t1_morph", "comorb_x_male", "comorb_x_morph", "ymrs_score", "hamd_17"]
    Xi = ab90[cal_cols].fillna(0).to_numpy(float)
    Xi_z = (Xi - Xi.mean(0)) / (Xi.std(0) + 1e-12)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xi_z, ab90["passed_fmri"].to_numpy())
    ab90["ipw_cal"] = 1.0 / np.clip(lr.predict_proba(Xi_z)[:, 1], 0.08, 0.99)
    ab71 = coords[coords["scid_group5"].isin(["ADHD", "BP-only", "BP+ADHD"])].merge(
        ab90[["participant_id", "t1_morph", "ipw_cal"]], on="participant_id", how="left"
    )
    print("  [F4] Morphology-Calibrated IPW Means (N=71):")
    for col in ["t1_morph", "LCGO_rsFC_Clin8_Act_z"]:
        wm = {}
        for g in ["ADHD", "BP-only", "BP+ADHD"]:
            s = ab71[ab71["scid_group5"] == g]
            wm[g] = float(np.average(s[col], weights=s["ipw_cal"]))
            rows_f.append({"check": "F4_IPW_Calibrated", "model": f"{col}_{g}", "n": len(s), "mean_all": wm[g]})
        extra = f" | interp={100*(wm['BP+ADHD']-wm['ADHD'])/(wm['BP-only']-wm['ADHD']):.1f}%" if col == "t1_morph" else ""
        print(f"    {col:22s}: ADHD={wm['ADHD']:+.3f}, BD-only={wm['BP-only']:+.3f}, BD+ADHD={wm['BP+ADHD']:+.3f}{extra}")

    sub12 = ab71[ab71["scid_group5"] == "BP+ADHD"]
    m12 = sub12["t1_morph"].to_numpy(float)
    f12 = sub12["LCGO_rsFC_Clin8_Act_z"].to_numpy(float)
    target_m = float(ab90.loc[ab90["scid_group5"] == "BP+ADHD", "t1_morph"].mean())
    lam = brentq(lambda l: np.sum(np.exp(l * m12) * m12) / np.sum(np.exp(l * m12)) - target_m, -5, 5)
    w_tilt = np.exp(lam * m12); w_tilt /= w_tilt.sum()
    tilt_f = float(np.sum(w_tilt * f12))
    eff_n = float(1.0 / np.sum(w_tilt ** 2))
    print(f"    Entropy-tilting (n=12 -> T1w target {target_m:+.3f}): calibrated rsFC={tilt_f:+.3f} (eff n={eff_n:.1f})")
    rows_f.append({"check": "F4_Entropy_Tilting", "model": "BD+ADHD_rsFC_cal", "n": 12, "mean_all": tilt_f, "fold_sd": eff_n, "mean_nomdd": target_m})

    pw = TTestIndPower()
    d25 = float(pw.solve_power(effect_size=None, nobs1=12, ratio=25 / 12, alpha=0.05, power=0.80))
    d34 = float(pw.solve_power(effect_size=None, nobs1=12, ratio=34 / 12, alpha=0.05, power=0.80))
    print(f"    80% power MDE (two-sided alpha=0.05): n=12 vs 25 -> d={d25:.2f}; n=12 vs 34 -> d={d34:.2f}")
    rows_f.append({"check": "F4_Power_MDE", "model": "n12_vs_n25", "n": 37, "cohens_d": d25})
    rows_f.append({"check": "F4_Power_MDE", "model": "n12_vs_n34", "n": 46, "cohens_d": d34})

    # F5. Separate 4-drug-class regressions & ADHD stimulant check
    m_f5 = coords.merge(
        sc_df[["participant_id", "ymrs_score", "hamd_17", "adult_attention", "adult_hyperactivity",
               "med_stimulant", "med_antipsychotic", "med_mood_stabilizer", "med_antidepressant"]],
        on="participant_id", how="left",
    )
    print("  [F5] Separate 4-Drug-Class Regressions:")
    for lbl, grps in [("N71_Comorb_vs_Single", ["ADHD", "BP-only", "BP+ADHD"]), ("N37_Comorb_vs_BDonly", ["BP-only", "BP+ADHD"])]:
        ds = m_f5[m_f5["scid_group5"].isin(grps)].copy()
        ds["is_comorb"] = (ds["scid_group5"] == "BP+ADHD").astype(float)
        yv = ds["LCGO_rsFC_Clin8_Act_z"].to_numpy(float)
        for mn, cols in [
            ("Adj_4DrugClasses", ["is_comorb", "med_stimulant", "med_antipsychotic", "med_mood_stabilizer", "med_antidepressant"]),
            ("Adj_4DrugClasses_YMRS_HAMD", ["is_comorb", "med_stimulant", "med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "ymrs_score", "hamd_17"]),
        ]:
            fit = sm.OLS(yv, sm.add_constant(ds[cols].to_numpy(float))).fit()
            print(f"    {lbl} | {mn:26s}: beta={fit.params[1]:+.4f} (SE={fit.bse[1]:.4f}, t={fit.tvalues[1]:+.2f}, p={fit.pvalues[1]:.4f})")
            rows_f.append({"check": f"F5_DrugReg_{lbl}", "model": mn, "n": len(ds), "mean_all": float(fit.params[1]), "fold_sd": float(fit.bse[1]), "hc_scan_t": float(fit.tvalues[1]), "hc_scan_p": float(fit.pvalues[1])})
    ad = m_f5[m_f5["scid_group5"] == "ADHD"].copy()
    _, p_st = stats.ttest_ind(ad.loc[ad["med_stimulant"] == 1, "LCGO_rsFC_Clin8_Act_z"], ad.loc[ad["med_stimulant"] == 0, "LCGO_rsFC_Clin8_Act_z"], equal_var=False)
    fit_sa = sm.OLS(ad["LCGO_rsFC_Clin8_Act_z"], sm.add_constant(ad[["med_stimulant", "adult_attention", "adult_hyperactivity", "ymrs_score"]])).fit()
    m_st1 = float(ad.loc[ad["med_stimulant"] == 1, "LCGO_rsFC_Clin8_Act_z"].mean())
    m_st0 = float(ad.loc[ad["med_stimulant"] == 0, "LCGO_rsFC_Clin8_Act_z"].mean())
    print(f"    ADHD-only stimulant (n={int(ad['med_stimulant'].sum())} vs {int((ad['med_stimulant']==0).sum())}): {m_st1:+.3f} vs {m_st0:+.3f} (p={p_st:.4f}); ACDS+YMRS-adj beta={fit_sa.params['med_stimulant']:+.3f} (p={fit_sa.pvalues['med_stimulant']:.4f})")
    rows_f.append({"check": "F5_ADHD_Stimulant", "model": "Stim_vs_NoStim", "n": len(ad), "mean_all": m_st1, "mean_nomdd": m_st0, "p_oof": float(p_st), "hc_scan_t": float(fit_sa.params["med_stimulant"]), "hc_scan_p": float(fit_sa.pvalues["med_stimulant"])})

    # F6. Scanner Fisher z-test & Ridge(alpha=1e4) check on N=59
    z_f = (np.arctanh(0.227) - np.arctanh(0.532)) / np.sqrt(1 / (47 - 3) + 1 / (43 - 3))
    p_f = float(2 * stats.norm.sf(abs(z_f)))
    print(f"  [F6] Morph LV1 Scanner Fisher z (35343 n=47 r=+0.227 vs 35426 n=43 r=+0.532): z={z_f:+.3f}, p={p_f:.4f}")
    rows_f.append({"check": "F6_Scanner_FisherZ", "model": "Diag_Morph_LV1", "n": 90, "hc_scan_t": float(z_f), "hc_scan_p": p_f})

    idx59 = np.flatnonzero((df_st["participant_id"].isin(list(fc_npz["participant_ids"])) & df_st["scid_group5"].isin(["ADHD", "BP-only"])).to_numpy())
    X59 = st_npz["morph_150"][idx59].astype(float)
    y59 = (df_st.iloc[idx59]["scid_group5"].to_numpy() == "BP-only").astype(float)
    bio59 = df_st.iloc[idx59][["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bat59 = df_st.iloc[idx59]["scanner_35426"].to_numpy(int)
    cov59 = np.column_stack([bio59, bat59.astype(float)])
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    rs_r4, rs_r5, rs_cv = [], [], []
    for tr, te in rskf.split(X59, y59):
        cb = u10.fit_combat(X59[tr], bat59[tr], bio59[tr])
        Xtr_c, Xte_c = u10.apply_combat(X59[tr], bat59[tr], bio59[tr], cb), u10.apply_combat(X59[te], bat59[te], bio59[te], cb)
        mx = core.fit_deconfound(Xtr_c, bio59[tr])
        Xtr, Xte = core.apply_deconfound(Xtr_c, bio59[tr], mx), core.apply_deconfound(Xte_c, bio59[te], mx)
        my = core.fit_deconfound(y59[tr][:, None], cov59[tr])
        ytr, yte = core.apply_deconfound(y59[tr][:, None], cov59[tr], my)[:, 0], core.apply_deconfound(y59[te][:, None], cov59[te], my)[:, 0]
        rs_r4.append(stats.pearsonr(yte, Ridge(alpha=1e4).fit(Xtr, ytr).predict(Xte))[0])
        rs_r5.append(stats.pearsonr(yte, Ridge(alpha=1e5).fit(Xtr, ytr).predict(Xte))[0])
        rs_cv.append(stats.pearsonr(yte, RidgeCV(alphas=np.logspace(-1, 4, 15)).fit(Xtr, ytr).predict(Xte))[0])
    print(f"  [F6] N=59 Morph->Diag: RidgeCV(GCV)={np.mean(rs_cv):+.3f} | Ridge(1e4)={np.mean(rs_r4):+.3f} | Ridge(1e5)={np.mean(rs_r5):+.3f}")
    rows_f.append({"check": "F6_Ridge_Alpha", "model": "RidgeCV_GCV", "n": 59, "cv_r": float(np.mean(rs_cv))})
    rows_f.append({"check": "F6_Ridge_Alpha", "model": "Ridge_alpha_1e4", "n": 59, "cv_r": float(np.mean(rs_r4))})

    if append_csv:
        out_csv = os.path.join(REV_DIR, "r6_editor_triage_sensitivities.csv")
        base_df = pd.read_csv(out_csv)
        base_df = base_df[~base_df["check"].astype(str).str.startswith("F")]
        pd.concat([base_df, pd.DataFrame(rows_f)], ignore_index=True).to_csv(out_csv, index=False)
        print(f"  Appended {len(rows_f)} Check F rows to {out_csv} (total {len(base_df) + len(rows_f)} rows).")
    return rows_f


if __name__ == "__main__":
    import sys
    if "--check-e-only" in sys.argv:
        run_check_e(append_csv=True)
    elif "--check-f-only" in sys.argv:
        run_check_f(append_csv=True)
    else:
        main()
        run_check_e(append_csv=True)
        run_check_f(append_csv=True)
