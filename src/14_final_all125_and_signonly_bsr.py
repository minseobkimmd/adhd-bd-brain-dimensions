"""Step 19 (Round 5 Final Statistical Audit):
  Fix 1: Exact 200-split (40x5) matched CV permutations across ALL 125 discovery LVs
         (keeping existing B=5,000 exact 200-split results for the 11 already-completed LVs;
          running B=1,000 exact 200-split for all remaining discovery LVs, and auto-promoting
          any newly discovered LV with p_cv <= 0.015 to B=5,000).
         Exports full 125-row machine-readable CSV to both revised/ and submission/.
  Fix 2: Harmonize Within-Diagnosis Retrained rsFC covariates (remove eTIV_L from Y residualization)
         so covariates match Clinician Network rsFC identically (+ 3 diagnostic dummies).
  Fix 3: Exact sign-only LV1 stratified bootstrap BSRs (n_boot = 1,000) for Morph_150,
         MIND_Deg68, and rsFC_Net36, eliminating square orthogonal Procrustes collapse on V.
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
from sklearn.model_selection import RepeatedStratifiedKFold
from statsmodels.stats.multitest import multipletests

m18 = load_src_module("m18_mod", "13_matched_cv_permutations.py")
core = m18.core
scid_mod = m18.scid_mod
u10 = m18.u10

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
REV_DIR = os.path.join(BASE_DIR, "analysis", "revised")
SUB_DIR = os.path.join(BASE_DIR, "analysis", "submission")

SEED = 42
N_SPLITS = 5
N_REPEATS = 40

CLIN8_COLS = u10.CLIN8_COLS
CLIN6_COLS = u10.CLIN6_COLS
SR8_COLS = u10.SR8_COLS
CORE4 = ["SCID_ADHD", "SCID_Bipolar_I", "SCID_Schizoaffective", "SCID_Pure_SCHZ"]
AB2 = ["SCID_ADHD", "SCID_Bipolar_I"]
EXT7 = CORE4 + ["SCID_Unipolar_Dep", "SCID_Alcohol_UD", "SCID_Cannabis_Other_SUD"]


def add_ext_scid(df_in: pd.DataFrame) -> pd.DataFrame:
    sm = scid_mod.build_scid_matrices(df_in)
    sm["SCID_Cannabis_Other_SUD"] = ((sm["SCID_Cannabis_UD"] > 0) | (sm["SCID_Other_SUD"] > 0)).astype(int)
    return sm


def get_cfg_spec(cfg: str):
    if cfg == "T1_Core4_All":  return "all",  "scid", CORE4,                "Core 4 Diagnoses (All)"
    if cfg == "T1_Core4_Clin": return "clin", "scid", CORE4,                "Core 4 Diagnoses (Clinical)"
    if cfg == "T1_AB2_HAB":    return "hab",  "scid", AB2,                  "ADHD & BD Diagnoses (ADHD+BD+HC)"
    if cfg == "T1_AB2_AB":     return "ab",   "scid", AB2,                  "ADHD & BD Diagnoses (ADHD+BD)"
    if cfg == "T1_Ext7_All":   return "all",  "scid", EXT7,                 "Extended 7 Diagnoses (All)"
    if cfg == "T2_Clin8":      return "clin", "df",   CLIN8_COLS,           "Clinician 8 Scales (Clinical)"
    if cfg == "T2_AB6":        return "ab",   "df",   CLIN6_COLS,           "Clinician 6 Scales (ADHD+BD)"
    if cfg == "T3_Clin16":     return "clin", "df",   CLIN8_COLS + SR8_COLS,"Clinician+Self-Report 16 (Clinical)"
    if cfg == "T3_AB14":       return "ab",   "df",   CLIN6_COLS + SR8_COLS,"Clinician+Self-Report 14 (ADHD+BD)"
    raise ValueError(f"Unknown cfg: {cfg}")


def sign_only_boot_lv1(X: np.ndarray, Y: np.ndarray, strat_labels: np.ndarray,
                       orient_col: int, orient_pos: bool = True,
                       n_boot: int = 1000, seed: int = SEED) -> dict:
    """Exact sign-only LV1 stratified bootstrap BSR (on singular weights U and V)."""
    rng = np.random.default_rng(seed)
    n = len(Y)
    R = (X.T @ Y) / (n - 1)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    u0 = U[:, 0].copy()
    v0 = Vt[0].copy()
    # Fix deterministic clinical/diagnostic polarity
    if (orient_pos and v0[orient_col] < 0) or (not orient_pos and v0[orient_col] > 0):
        u0, v0 = -u0, -v0

    strata = [np.flatnonzero(strat_labels == u) for u in np.unique(strat_labels)]
    Ub_arr = np.empty((n_boot, X.shape[1]), dtype=np.float64)
    Vb_arr = np.empty((n_boot, Y.shape[1]), dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(st, size=len(st), replace=True) for st in strata])
        Xb = X[idx] - X[idx].mean(axis=0, keepdims=True)
        Yb = Y[idx] - Y[idx].mean(axis=0, keepdims=True)
        Ub, _, Vtb = np.linalg.svd((Xb.T @ Yb) / (n - 1), full_matrices=False)
        ub0, vb0 = Ub[:, 0], Vtb[0]
        if np.dot(vb0, v0) < 0:
            ub0, vb0 = -ub0, -vb0
        Ub_arr[b] = ub0
        Vb_arr[b] = vb0

    se_u = Ub_arr.std(axis=0, ddof=1)
    se_v = Vb_arr.std(axis=0, ddof=1)
    bsr_u = np.divide(u0, se_u, out=np.zeros_like(u0), where=se_u > 1e-12)
    bsr_v = np.divide(v0, se_v, out=np.zeros_like(v0), where=se_v > 1e-12)
    return {"u0": u0, "v0": v0, "bsr_u": bsr_u, "bsr_v": bsr_v, "se_u": se_u, "se_v": se_v}


def main():
    t0 = time.time()
    print("=== Step 19: Round 5 Final Statistical Audit ===")

    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)

    df_st = sc_df.set_index("participant_id").loc[list(st_npz["participant_ids"])].reset_index()
    df_fc = sc_df.set_index("participant_id").loc[list(fc_npz["participant_ids"])].reset_index()
    scid_st = add_ext_scid(df_st)
    scid_fc = add_ext_scid(df_fc)

    mod_data = {
        "rsFC_Net36":    (fc_npz["fc_net_gsr"].astype(np.float64), df_fc, scid_fc, ["age", "gender_M", "mean_fd"]),
        "rsFC_Par6216":  (fc_npz["fc_parcel_gsr"].astype(np.float64), df_fc, scid_fc, ["age", "gender_M", "mean_fd"]),
        "Morph_150":     (st_npz["morph_150"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
        "MIND_Deg68":    (md_npz["mind_degree"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
        "MIND_Edge2278": (md_npz["mind_edges"].astype(np.float64), df_st, scid_st, ["age", "gender_M", "eTIV_L"]),
    }

    # =========================================================================
    # FIX 2: Within-Diagnosis Retrained rsFC WITHOUT eTIV_L (exact match to T2_Clin8!)
    # =========================================================================
    print("\n--- [Fix 2] Within-Diagnosis Retrained rsFC (NO eTIV_L in Y covariates) ---")
    idx_c98 = np.flatnonzero(df_fc["is_clinical"].to_numpy() == 1)
    X98 = fc_npz["fc_net_gsr"][idx_c98].astype(np.float64)
    Y98 = df_fc.iloc[idx_c98][CLIN8_COLS].to_numpy(dtype=np.float64)
    g98 = df_fc.iloc[idx_c98]["scid_group5"].to_numpy()
    bat98 = df_fc.iloc[idx_c98]["scanner_35426"].to_numpy(dtype=int)
    bio98 = df_fc.iloc[idx_c98][["age", "gender_M", "mean_fd"]].to_numpy(dtype=np.float64)
    ycov98_no_etiv = np.column_stack([bio98, bat98.astype(np.float64)])
    dums98 = np.column_stack([(g98 == g).astype(np.float64) for g in ["ADHD", "BP-only", "BP+ADHD"]])

    # Full-sample cosines vs primary T2_Clin8 LV1
    cb_f = u10.fit_combat(X98, bat98, bio98)
    X98_cb = u10.apply_combat(X98, bat98, bio98, cb_f)
    X98_r = core.apply_deconfound(X98_cb, bio98, core.fit_deconfound(X98_cb, bio98))
    Y98_r = core.apply_deconfound(Y98, ycov98_no_etiv, core.fit_deconfound(Y98, ycov98_no_etiv))
    U0, _, Vt0 = np.linalg.svd((X98_r.T @ Y98_r) / len(X98_r), full_matrices=False)
    u0_fc, v0_fc = U0[:, 0].copy(), Vt0[0].copy()

    X_cov_wd = np.column_stack([bio98, dums98])
    Y_cov_wd = np.column_stack([ycov98_no_etiv, dums98])
    X98_w = core.apply_deconfound(X98_cb, X_cov_wd, core.fit_deconfound(X98_cb, X_cov_wd))
    Y98_w = core.apply_deconfound(Y98, Y_cov_wd, core.fit_deconfound(Y98, Y_cov_wd))
    Uw, _, Vtw = np.linalg.svd((X98_w.T @ Y98_w) / len(X98_w), full_matrices=False)
    cos_u_wd = abs(float(np.dot(u0_fc, Uw[:, 0])))
    cos_v_wd = abs(float(np.dot(v0_fc, Vtw[0])))

    # Cross-fitted OOF with fold-local fixed BPRS Mania sign (index 6)
    rskf_wd = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    lx_wd_oof = np.zeros(len(X98)); ly_wd_oof = np.zeros(len(X98)); cnt_wd = np.zeros(len(X98))
    for tr, te in rskf_wd.split(X98, g98):
        cb = u10.fit_combat(X98[tr], bat98[tr], bio98[tr])
        Xtr_cb = u10.apply_combat(X98[tr], bat98[tr], bio98[tr], cb)
        Xte_cb = u10.apply_combat(X98[te], bat98[te], bio98[te], cb)
        mx = core.fit_deconfound(Xtr_cb, X_cov_wd[tr])
        Xtr = core.apply_deconfound(Xtr_cb, X_cov_wd[tr], mx)
        Xte = core.apply_deconfound(Xte_cb, X_cov_wd[te], mx)
        my = core.fit_deconfound(Y98[tr], Y_cov_wd[tr])
        Ytr = core.apply_deconfound(Y98[tr], Y_cov_wd[tr], my)
        Yte = core.apply_deconfound(Y98[te], Y_cov_wd[te], my)
        U_k, _, Vt_k = np.linalg.svd((Xtr.T @ Ytr) / (len(tr) - 1), full_matrices=False)
        uk, vk = U_k[:, 0], Vt_k[0]
        if vk[6] < 0:
            uk, vk = -uk, -vk
        lx_wd_oof[te] += Xte @ uk
        ly_wd_oof[te] += Yte @ vk
        cnt_wd[te] += 1.0
    lx_wd_oof /= cnt_wd; ly_wd_oof /= cnt_wd
    r_oof_wd, p_oof_wd = stats.pearsonr(lx_wd_oof, ly_wd_oof)

    ts = time.time()
    res_wd = m18.run_exact_matched_cv_perm(
        X98, Y98, bat98, bio98, X_cov_wd, Y_cov_wd, g98,
        n_lv_eval=1, n_perm_cv=5000, perm_within_groups=g98,
    )
    print(f"  No-eTIV cosines: |cos(u)|={cos_u_wd:.4f}, |cos(v)|={cos_v_wd:.4f}")
    print(f"  No-eTIV 40x5 CV: r={res_wd['T_obs'][0]:+.4f} (fSD={res_wd['fold_sd'][0]:.4f}, rSD={res_wd['repeat_sd'][0]:.4f}, pos={100*res_wd['frac_pos'][0]:.1f}%)")
    print(f"  No-eTIV within-dx perm (B=5000, 200-split matched): exc={int(res_wd['exceed'][0])}/5000, p_cv={res_wd['p_cv'][0]:.5f} [{time.time()-ts:.1f}s]")
    print(f"  No-eTIV r_OOF={r_oof_wd:+.4f}, p_OOF={p_oof_wd:.5f}")

    pd.DataFrame([{
        "model": "WithinDx_Retrained__rsFC_Net36_noETIV",
        "N": len(X98), "cos_u": cos_u_wd, "cos_v": cos_v_wd,
        "cv_r_200": float(res_wd["T_obs"][0]), "fold_sd": float(res_wd["fold_sd"][0]),
        "repeat_sd": float(res_wd["repeat_sd"][0]), "frac_pos_folds": float(res_wd["frac_pos"][0]),
        "B": 5000, "exceedances": int(res_wd["exceed"][0]), "p_cv_matched200": float(res_wd["p_cv"][0]),
        "r_oof": float(r_oof_wd), "p_oof": float(p_oof_wd),
    }]).to_csv(os.path.join(REV_DIR, "r5_within_dx_no_etiv.csv"), index=False)

    # =========================================================================
    # FIX 3: Exact Sign-Only LV1 Stratified Bootstrap BSRs (n_boot = 1,000)
    # =========================================================================
    print("\n--- [Fix 3] Sign-Only LV1 Stratified Bootstrap BSRs (n_boot = 1,000) ---")
    idx_ab = np.flatnonzero(df_st["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
    bsr_dict = {}
    summary_rows = []
    specs_bsr = [
        ("Morph_150", st_npz["morph_150"][idx_ab].astype(float),
         scid_st.iloc[idx_ab][AB2].to_numpy(float), df_st.iloc[idx_ab],
         ["age", "gender_M", "eTIV_L"], list(st_npz["morph_150_labels"]), 1, True),   # BD index 1 > 0
        ("MIND_Deg68", md_npz["mind_degree"][idx_ab].astype(float),
         scid_st.iloc[idx_ab][AB2].to_numpy(float), df_st.iloc[idx_ab],
         ["age", "gender_M", "eTIV_L"], list(md_npz["roi_68_labels"]), 1, True),     # BD index 1 > 0
        ("rsFC_Net36", X98, Y98, df_fc.iloc[idx_c98],
         ["age", "gender_M", "mean_fd"], list(fc_npz["net_pair_labels"]), 6, True),  # BPRS Mania index 6 > 0
    ]
    for name, X_raw, Y_raw, df_m, bcols, flabels, ocol, opos in specs_bsr:
        bio = df_m[bcols].to_numpy(float)
        bat = df_m["scanner_35426"].to_numpy(int)
        dx = df_m["diagnosis"].to_numpy()
        cb = u10.fit_combat(X_raw, bat, bio)
        X_cb = u10.apply_combat(X_raw, bat, bio, cb)
        X_d = core.apply_deconfound(X_cb, bio, core.fit_deconfound(X_cb, bio))
        yc = np.column_stack([bio, bat.astype(float)])
        Y_d = core.apply_deconfound(Y_raw, yc, core.fit_deconfound(Y_raw, yc))
        res_b = sign_only_boot_lv1(X_d, Y_d, dx, orient_col=ocol, orient_pos=opos, n_boot=1000, seed=SEED)
        bsr_dict[f"{name}_bsr_X"] = res_b["bsr_u"]
        bsr_dict[f"{name}_bsr_Y"] = res_b["bsr_v"]
        bsr_dict[f"{name}_u0"] = res_b["u0"]
        bsr_dict[f"{name}_v0"] = res_b["v0"]
        # Store feature ranks
        ord_i = np.argsort(np.abs(res_b["bsr_u"]))[::-1]
        print(f"  {name}: |BSR|>=1.96 count = {int((np.abs(res_b['bsr_u'])>=1.96).sum())}/{len(flabels)}, max|BSR|={np.max(np.abs(res_b['bsr_u'])):.2f}")
        for rk, i in enumerate(ord_i):
            summary_rows.append({
                "model": name, "rank": rk + 1, "feature": flabels[i],
                "u0": float(res_b["u0"][i]), "bsr_signonly": float(res_b["bsr_u"][i]),
            })
            if rk < 12:
                print(f"    {rk+1:2d}. {flabels[i]:32s}: BSR = {res_b['bsr_u'][i]:+6.2f}")
    np.savez(os.path.join(REV_DIR, "r5_signonly_bsr.npz"), **bsr_dict)
    pd.DataFrame(summary_rows).to_csv(os.path.join(REV_DIR, "r5_signonly_bsr_summary.csv"), index=False)

    # =========================================================================
    # FIX 1: Exact 200-Split Matched CV Permutations Across ALL 125 Discovery LVs
    # =========================================================================
    print("\n--- [Fix 1] Exact 200-Split Matched CV Permutations Across ALL 125 Discovery LVs ---")
    bm = pd.read_csv(os.path.join(REV_DIR, "p0_singlemod_125_fdr.csv"))
    r4 = pd.read_csv(os.path.join(REV_DIR, "r4_exact_matched_cv_perm.csv"))
    r4_disc = r4[r4["category"] == "Discovery"].copy()
    r4_map = {(r.model, r.LV): r for r in r4_disc.itertuples()}

    # Group all 45 (config, modality) pairs
    groups = bm.groupby(["config", "modality"], sort=False)
    print(f"  Evaluating {len(groups)} unique (config, modality) pairs (125 LVs total)...")

    res_lookup = {}
    for (cfg, mod), gdf in groups:
        mkey = f"{cfg}__{mod}"
        lvs_needed = sorted(gdf["LV"].tolist(), key=lambda x: int(x.replace("LV", "")))
        max_lv = max(int(x.replace("LV", "")) for x in lvs_needed)
        # Skip pair if ALL its LVs are already in r4_map at B=5,000
        if all((mkey, lv) in r4_map for lv in lvs_needed):
            for lv in lvs_needed:
                rr = r4_map[(mkey, lv)]
                res_lookup[(cfg, mod, lv)] = (rr.cv_r_200, rr.fold_sd, rr.repeat_sd, rr.frac_pos_folds, 5000, rr.exceedances, rr.p_cv_matched200)
            continue

        coh_f, y_src, y_cols, _ = get_cfg_spec(cfg)
        X_all, df_m, sc_m, bcols = mod_data[mod]
        if coh_f == "ab":
            mask = df_m["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy()
        elif coh_f == "hab":
            mask = df_m["diagnosis"].isin(["CONTROL", "ADHD", "BIPOLAR"]).to_numpy()
        elif coh_f == "clin":
            mask = df_m["is_clinical"].to_numpy() == 1
        else:
            mask = np.ones(len(df_m), dtype=bool)
        idx = np.flatnonzero(mask)
        assert len(idx) == int(gdf["n_subj"].iloc[0]), f"N mismatch for {mkey}: {len(idx)} vs {gdf['n_subj'].iloc[0]}"

        bio_sub = df_m.iloc[idx][bcols].to_numpy(dtype=np.float64)
        bat_sub = df_m.iloc[idx]["scanner_35426"].to_numpy(dtype=int)
        dx_sub = df_m.iloc[idx]["diagnosis"].to_numpy()
        Y_sub = (sc_m if y_src == "scid" else df_m).iloc[idx][y_cols].to_numpy(dtype=np.float64)
        ycov_sub = np.column_stack([bio_sub, bat_sub.astype(np.float64)])

        ts = time.time()
        res_1k = m18.run_exact_matched_cv_perm(
            X_all[idx], Y_sub, bat_sub, bio_sub, bio_sub, ycov_sub, dx_sub,
            n_lv_eval=max_lv, n_perm_cv=1000,
        )
        # Check if ANY non-r4 LV hits p <= 0.015 -> auto-promote to B = 5,000!
        promote = any(
            (mkey, lv) not in r4_map and res_1k["p_cv"][int(lv.replace("LV", "")) - 1] <= 0.015
            for lv in lvs_needed
        )
        if promote:
            print(f"    [PROMOTE -> B=5000] {mkey} hit p<=0.015 in B=1000 matched screening!")
            res_u = m18.run_exact_matched_cv_perm(
                X_all[idx], Y_sub, bat_sub, bio_sub, bio_sub, ycov_sub, dx_sub,
                n_lv_eval=max_lv, n_perm_cv=5000,
            )
            B_u = 5000
        else:
            res_u = res_1k
            B_u = 1000
        dt = time.time() - ts
        for lv in lvs_needed:
            if (mkey, lv) in r4_map:
                rr = r4_map[(mkey, lv)]
                res_lookup[(cfg, mod, lv)] = (rr.cv_r_200, rr.fold_sd, rr.repeat_sd, rr.frac_pos_folds, 5000, rr.exceedances, rr.p_cv_matched200)
            else:
                k = int(lv.replace("LV", "")) - 1
                res_lookup[(cfg, mod, lv)] = (
                    float(res_u["T_obs"][k]), float(res_u["fold_sd"][k]), float(res_u["repeat_sd"][k]),
                    float(res_u["frac_pos"][k]), B_u, int(res_u["exceed"][k]), float(res_u["p_cv"][k])
                )
        msg = ", ".join(f"{lv}: r={res_lookup[(cfg,mod,lv)][0]:+.3f}, p={res_lookup[(cfg,mod,lv)][6]:.4f}(B={res_lookup[(cfg,mod,lv)][4]})" for lv in lvs_needed)
        print(f"  {mkey:26s} (N={len(idx):3d}) [{dt:4.1f}s] -> {msg}")

    # Assemble clean 125-row publication CSV
    rows_125 = []
    for r in bm.itertuples():
        rv, fsd, rsd, fp, bu, exc, pv = res_lookup[(r.config, r.modality, r.LV)]
        _, _, _, clab = get_cfg_spec(r.config)
        rows_125.append({
            "Tier": r.tier,
            "Config": r.config,
            "Config_Label": clab,
            "Modality": r.modality,
            "N": int(r.n_subj),
            "N_X": int(r.n_x),
            "N_Y": int(r.n_y),
            "LV": r.LV,
            "Cov_Explained_Pct": round(float(r.cov_exp_pct), 2),
            "FullSample_p_perm": float(r.p_perm),
            "CV_Mean_r_200": round(rv, 6),
            "Fold_SD": round(fsd, 6),
            "Repeat_SD": round(rsd, 6),
            "Frac_Pos_Folds": round(fp, 4),
            "B_Perm_Matched200": int(bu),
            "Exceedances": int(exc),
            "p_CV_Matched200": float(pv),
        })
    df125 = pd.DataFrame(rows_125)
    _, q125, _, _ = multipletests(df125["p_CV_Matched200"], method="fdr_bh")
    df125["q_CV_BH125"] = q125

    # Conservative check: set all B<5000 LVs to p=1.0
    p_cons = np.where(df125["B_Perm_Matched200"] == 5000, df125["p_CV_Matched200"], 1.0)
    _, q_cons, _, _ = multipletests(p_cons, method="fdr_bh")
    df125["q_CV_BH125_Conservative_p1"] = q_cons

    df125_sorted = df125.sort_values(["p_CV_Matched200", "Config", "Modality", "LV"]).reset_index(drop=True)
    df125_sorted.to_csv(os.path.join(REV_DIR, "r5_all125_matched_cv_perm.csv"), index=False)

    pub_cols = [
        "Tier", "Config_Label", "Modality", "N", "N_X", "N_Y", "LV",
        "Cov_Explained_Pct", "FullSample_p_perm", "CV_Mean_r_200", "Fold_SD",
        "Repeat_SD", "Frac_Pos_Folds", "B_Perm_Matched200", "Exceedances",
        "p_CV_Matched200", "q_CV_BH125",
    ]
    df125_sorted[pub_cols].to_csv(os.path.join(SUB_DIR, "Table_S_All125_Discovery_CV_Permutations.csv"), index=False)

    n_b5k = int((df125_sorted["B_Perm_Matched200"] == 5000).sum())
    n_fdr = int((df125_sorted["q_CV_BH125"] < 0.05).sum())
    n_fdr_c = int((df125_sorted["q_CV_BH125_Conservative_p1"] < 0.05).sum())
    print(f"\n=== ALL 125 DISCOVERY LVs COMPLETE ===")
    print(f"  B=5,000 LVs: {n_b5k} | B=1,000 LVs: {125 - n_b5k}")
    print(f"  BH-FDR q<0.05 (all 125 matched): {n_fdr} / 125")
    print(f"  BH-FDR q<0.05 (conservative B<5000 set to p=1): {n_fdr_c} / 125")
    print("\n  Top 16 LVs:")
    print(df125_sorted.head(16)[["Config", "Modality", "LV", "N", "CV_Mean_r_200", "B_Perm_Matched200", "Exceedances", "p_CV_Matched200", "q_CV_BH125", "q_CV_BH125_Conservative_p1"]].to_string(index=False))
    print(f"\nTotal elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
