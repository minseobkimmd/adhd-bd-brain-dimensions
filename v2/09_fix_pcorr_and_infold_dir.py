"""Fix BD-only partial-correlation df, verify training-fold-only directional AUCs,
and generate exact Table 1 statistics + extra v2 plotting cache.

Outputs:
  - v2_freeze7_pcorr_and_dir_fix.csv
  - v2_table1_stats.csv
  - v2_paper_plot_cache.npz
  - Updates 4C_BD_Confounders in v2_freeze4_bd_vs_adhd_slopes.csv
"""
from __future__ import annotations

import os
import warnings
from importlib.machinery import SourceFileLoader

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

m07 = SourceFileLoader(
    "m07_fix",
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
SEED = 42
CLIN6 = m07.CLIN6
SR8 = m07.SR8
Y14_NAMES = m07.Y14_NAMES


def exact_pcorr_and_fl(x: np.ndarray, y: np.ndarray, cov: np.ndarray, B: int = 5000, seed: int = SEED) -> dict:
    """Exact rank-adjusted parametric partial correlation AND Freedman-Lane permutation p."""
    n = len(x)
    M = np.column_stack([np.ones(n), cov])
    rank_M = int(np.linalg.matrix_rank(M))
    df = n - rank_M - 1
    pm = np.linalg.pinv(M)
    rx = x - M @ (pm @ x)
    ry = y - M @ (pm @ y)
    r = float(stats.pearsonr(rx, ry)[0])
    t_stat = float(r * np.sqrt(df / max(1.0 - r * r, 1e-12)))
    p_param = float(2.0 * stats.t.sf(abs(t_stat), df=df))

    # Freedman-Lane permutation test for y ~ M + x (exact partial association test!)
    Xf = np.column_stack([M, x])
    pf = np.linalg.pinv(Xf)
    rank_f = int(np.linalg.matrix_rank(Xf))
    df_f = n - rank_f
    yhat_r = M @ (pm @ y)
    e_r = y - yhat_r
    c_vec = pf[-1]
    cc_norm = float(np.sum(c_vec ** 2))
    M_res_f = np.eye(n) - Xf @ pf
    rng = np.random.default_rng(seed)
    t_null = np.empty(B, dtype=float)
    t_obs_fl = float((c_vec @ y) / max(np.sqrt((np.sum((M_res_f @ y) ** 2) / df_f) * cc_norm), 1e-12))
    for b in range(B):
        yb = yhat_r + e_r[rng.permutation(n)]
        rb = M_res_f @ yb
        s2b = float(np.sum(rb ** 2)) / max(df_f, 1)
        t_null[b] = float((c_vec @ yb) / max(np.sqrt(s2b * cc_norm), 1e-12))
    p_fl = float((1.0 + np.sum(np.abs(t_null) >= abs(t_obs_fl))) / (B + 1.0))
    return {"r": r, "rank_M": rank_M, "df": df, "t_param": t_stat, "p_param": p_param, "p_FL": p_fl}


def eval_infold_signed_auc(X_feat: np.ndarray, y_bin: np.ndarray, cov_mat: np.ndarray, splits: list) -> dict:
    """Strictly training-fold-determined direction (u = sign(X_tr^T y_tr) for 1D, X_tr^T y_tr for 2D)."""
    n, p = X_feat.shape
    y_col = y_bin.astype(float)[:, None]
    lx_oof = np.zeros(n, dtype=float)
    cnt = np.zeros(n, dtype=float)
    obs_r, obs_auc = [], []
    n_pos_sign = 0
    for tr, te in splits:
        Xtr_z, Xte_z = m03.resid_zscore(X_feat[tr], cov_mat[tr], X_feat[te], cov_mat[te])
        M_tr, A_te = m18.build_resid_ops(cov_mat[tr], cov_mat[te])
        ytr_r = M_tr @ y_col[tr]
        yte_r = y_col[te] - A_te @ y_col[tr]
        ym, ys = ytr_r.mean(), max(float(ytr_r.std(ddof=1)), 1e-10)
        ytr_z, yte_z = (ytr_r - ym) / ys, (yte_r - ym) / ys
        if p == 1:
            c = float((Xtr_z[:, 0] @ ytr_z[:, 0]))
            sgn = 1.0 if c >= 0.0 else -1.0
            n_pos_sign += int(sgn > 0)
            u = np.array([sgn])
        else:
            u = m03.unit_vec((Xtr_z.T @ ytr_z)[:, 0])
            n_pos_sign += 1
        t_te = Xte_z @ u
        lx_oof[te] += t_te
        cnt[te] += 1.0
        obs_r.append(float(stats.pearsonr(t_te, yte_z[:, 0])[0]))
        obs_auc.append(float(roc_auc_score(y_bin[te], t_te)))
    lx_oof /= cnt
    y_full_r = m03.resid_zscore(y_col, cov_mat)[:, 0]
    r_oof = float(stats.pearsonr(lx_oof, y_full_r)[0])
    return {
        "CV_r_infold": float(np.mean(obs_r)),
        "r_OOF_infold": r_oof,
        "AUC_OOF_infold": float(roc_auc_score(y_bin, lx_oof)),
        "AUC_CV_infold": float(np.mean(obs_auc)),
        "frac_pos_folds": n_pos_sign / float(len(splits)),
        "lx_oof": lx_oof,
    }


def main():
    print("=== Step 1: Partial-Correlation df Fix, In-Fold Direction Audit & Table 1 Stats ===", flush=True)
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    pids_st = list(st_npz["participant_ids"])
    pids_fc = list(fc_npz["participant_ids"])
    aseg_df = m07.parse_aseg_volumes(pids_st)
    df_t1 = sc_df.set_index("participant_id").loc[pids_st].reset_index().merge(aseg_df, on="participant_id", how="left")
    df_t1["D68"] = (np.log(st_npz["ct_68"].astype(float)) - np.log(st_npz["sa_68"].astype(float))).mean(axis=1)
    df_t1["S68"] = (np.log(st_npz["ct_68"].astype(float)) + np.log(st_npz["sa_68"].astype(float))).mean(axis=1)
    df_t1["in_fmri"] = df_t1["participant_id"].isin(set(pids_fc)).astype(int)

    df_fc = df_t1.set_index("participant_id").loc[pids_fc].reset_index()
    idx72 = np.flatnonzero(np.isin(df_t1["scid_group5"], ["ADHD", "BP-only"]))
    idx90 = np.flatnonzero(np.isin(df_t1["scid_group5"], ["ADHD", "BP-only", "BP+ADHD"]))
    idx_pr193 = np.flatnonzero(np.isin(df_t1["scid_group5"], ["CONTROL", "BP+ADHD", "SCHZ"]))
    idx59 = np.flatnonzero(np.isin(df_fc["scid_group5"], ["ADHD", "BP-only"]))

    df72 = df_t1.iloc[idx72].copy().reset_index(drop=True)
    df90 = df_t1.iloc[idx90].copy().reset_index(drop=True)
    df_pr193 = df_t1.iloc[idx_pr193].copy().reset_index(drop=True)
    df59 = df_fc.iloc[idx59].copy().reset_index(drop=True)

    g72, g90, g59 = df72["scid_group5"].to_numpy(), df90["scid_group5"].to_numpy(), df59["scid_group5"].to_numpy()
    yb72 = (g72 == "BP-only").astype(int)
    yb90 = np.isin(g90, ["BP-only", "BP+ADHD"]).astype(int)
    yb59 = (g59 == "BP-only").astype(int)
    bd72 = g72 == "BP-only"

    # Load exact OOF scores saved in v2_freeze_plot_cache.npz
    pz = np.load(os.path.join(OUT_DIR, "v2_freeze_plot_cache.npz"), allow_pickle=True)
    celld_lx, celld_ly = pz["celld_lx"], pz["celld_ly"]
    clr_lx, clr_ly = pz["clr_lx"], pz["clr_ly"]

    # 1. Exact rank-adjusted partial correlations + Freedman-Lane B=5,000 for BD-only (n=31)
    conf_cols = ["med_lithium", "med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "med_any_psychotropic", "bp_active_episode", "scid_mdd_lifetime"]
    fix_rows = []
    f4_new_4c = []
    print("\n--- [1A] Corrected BD-only (n=31) Partial Correlations (exact rank df & FL B=5,000) ---", flush=True)
    for mnm, lx, ly in [("T1_N72_CellD", celld_lx[bd72], celld_ly[bd72]), ("T1_N72_SA_CLR_D", clr_lx[bd72], clr_ly[bd72])]:
        # Unadjusted baseline
        r0, p0 = stats.pearsonr(lx, ly)
        print(f"  {mnm} UNADJUSTED: r={r0:+.4f}, df=29, p={p0:.4f}", flush=True)
        for cc_col in conf_cols + ["ALL_MEDS_AND_STATE"]:
            if cc_col == "ALL_MEDS_AND_STATE":
                cmat = df72.loc[bd72, ["med_lithium", "med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "bp_active_episode", "scid_mdd_lifetime"]].to_numpy(float)
            else:
                cmat = df72.loc[bd72, [cc_col]].to_numpy(float)
            if np.all(cmat.std(axis=0) < 1e-12):
                fix_rows.append({"Section": "1A_BD_PartialCorr", "Model": mnm, "Confounder": cc_col, "r": np.nan, "rank_M": 1, "df": 29, "p_param": np.nan, "p_FL": np.nan, "Note": "constant_zero_in_BD"})
                continue
            res = exact_pcorr_and_fl(lx, ly, cmat, B=5000, seed=SEED)
            fix_rows.append({"Section": "1A_BD_PartialCorr", "Model": mnm, "Confounder": cc_col, **res, "Note": ""})
            f4_new_4c.append({"Section": "4C_BD_Confounders", "Model": f"{mnm}|{cc_col}", "r_BD": res["r"], "Fisher_p": res["p_param"], "df_exact": res["df"], "p_FL_5000": res["p_FL"]})
            print(f"  {mnm:16s} | {cc_col:21s}: r={res['r']:+.4f} rank(M)={res['rank_M']} df={res['df']} p_param={res['p_param']:.4f} p_FL={res['p_FL']:.4f}", flush=True)

    # Update 4C_BD_Confounders inside v2_freeze4_bd_vs_adhd_slopes.csv
    f4_path = os.path.join(OUT_DIR, "v2_freeze4_bd_vs_adhd_slopes.csv")
    f4_old = pd.read_csv(f4_path)
    f4_keep = f4_old[f4_old["Section"] != "4C_BD_Confounders"]
    f4_upd = pd.concat([f4_keep, pd.DataFrame(f4_new_4c)], ignore_index=True)
    f4_upd.to_csv(f4_path, index=False)

    # 2. Strictly training-fold-determined directional AUCs (NO a priori sign!)
    print("\n--- [1B] Strictly Training-Fold-Determined Directional AUCs ---", flush=True)
    sp72 = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=40, random_state=SEED).split(np.zeros((72, 1)), g72))
    sp90 = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=40, random_state=SEED).split(np.zeros((90, 1)), g90))
    sp59 = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=40, random_state=SEED).split(np.zeros((59, 1)), g59))

    for coh, dfc, yb, sp, ccols in [
        ("T1_N72", df72, yb72, sp72, ["age", "gender_M", "scanner_35426", "eTIV_L"]),
        ("N59",    df59, yb59, sp59, ["age", "gender_M", "scanner_35426", "mean_fd", "eTIV_L"]),
        ("T1_N90", df90, yb90, sp90, ["age", "gender_M", "scanner_35426", "eTIV_L"]),
    ]:
        cm = dfc[ccols].to_numpy(float)
        gct, gsa = dfc["global_mean_ct"].to_numpy(float), dfc["global_tot_sa"].to_numpy(float)
        d68, s68 = dfc["D68"].to_numpy(float), dfc["S68"].to_numpy(float)
        gd2 = np.log(gct) - np.log(gsa)
        cvol = np.log(dfc["CortexVol"].to_numpy(float))
        tgray = np.log(dfc["TotalGrayVol"].to_numpy(float))
        for fnm, xf in [
            ("Global_CT", gct[:, None]), ("Total_SA", gsa[:, None]),
            ("Global_CT+SA", np.column_stack([gct, gsa])),
            ("LogDiff_D68", d68[:, None]), ("Glob_LogDiff2", gd2[:, None]),
            ("LogVol_S68", s68[:, None]), ("log_CortexVol", cvol[:, None]),
            ("log_TotalGrayVol", tgray[:, None]),
        ]:
            rr = eval_infold_signed_auc(xf, yb, cm, sp)
            fix_rows.append({"Section": "1B_InFold_AUC", "Model": f"{coh}|{fnm}", "Confounder": "infold_sign",
                             "r": rr["CV_r_infold"], "df": len(yb), "p_param": rr["AUC_OOF_infold"],
                             "p_FL": rr["AUC_CV_infold"], "Note": f"frac_pos={rr['frac_pos_folds']:.3f},rOOF={rr['r_OOF_infold']:+.3f}"})
            if coh == "T1_N72":
                print(f"  T1_N72 {fnm:16s}: CV_r={rr['CV_r_infold']:+.3f} | AUC_OOF={rr['AUC_OOF_infold']:.3f} | AUC_CV={rr['AUC_CV_infold']:.3f} | frac_pos={rr['frac_pos_folds']:.3f}", flush=True)

    pd.DataFrame(fix_rows).to_csv(os.path.join(OUT_DIR, "v2_freeze7_pcorr_and_dir_fix.csv"), index=False)

    # 3. Exact Table 1 Statistics across all 5 groups (T1 N=265)
    print("\n--- [1C] Exact Table 1 Stats (N=265) ---", flush=True)
    grp_ord = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]
    cont_cols = [
        ("age", "Age (y)"), ("school_yrs", "Education (y)"), ("eTIV_L", "eTIV (L)"),
        ("global_mean_ct", "Global mean CT (mm)"), ("global_tot_sa", "Total SA (mm^2)"),
        ("CortexVol", "FreeSurfer CortexVol (mm^3)"), ("TotalGrayVol", "FreeSurfer TotalGrayVol (mm^3)"),
        ("D68", "Log CT-SA contrast (D68)"), ("S68", "Log CT+SA sum (S68)"),
        ("mean_fd", "Mean FD (mm, fMRI)"),
        ("adult_attention", "ACDS Attention"), ("adult_hyperactivity", "ACDS Hyperactivity"),
        ("ymrs_score", "YMRS"), ("hamd_17", "HAM-D 17"),
        ("bprs_mania", "BPRS Mania"), ("bprs_depanx", "BPRS Dep/Anx"),
        ("asrs_score", "ASRS"), ("bipollarii_mood", "Bipolar II Mood"),
        ("bipollarii_energy", "Bipolar II Energy"), ("chaphypo_total", "Chapman Hypomania"),
        ("bis_2attimp", "BIS-11 Attentional"), ("bis_2motimp", "BIS-11 Motor"),
        ("bis_2npimp", "BIS-11 Non-planning"), ("hopkins_globalseverity", "Hopkins GSI"),
    ]
    t1_rows = []
    for col, lbl in cont_cols:
        rec = {"Variable": lbl, "Col": col, "Type": "cont"}
        vals_list = []
        for g in grp_ord:
            sub = df_t1.loc[df_t1["scid_group5"] == g, col].dropna().to_numpy(float)
            rec[f"{g}_n"] = len(sub)
            rec[f"{g}_val"] = f"{sub.mean():.2f} ± {sub.std(ddof=1):.2f}" if len(sub) > 1 else "—"
            if len(sub) > 1 and sub.std(ddof=1) > 0:
                vals_list.append(sub)
        if len(vals_list) >= 2:
            f_stat, p_val = stats.f_oneway(*vals_list)
            rec["Stat"] = f"F={f_stat:.2f}"
            rec["p"] = float(p_val)
        t1_rows.append(rec)

    cat_cols = [
        ("gender_M", "Male sex, n (%)"),
        ("scanner_35426", "Scanner 35426, n (%)"),
        ("scid_mdd_lifetime", "Lifetime MDD, n (%)"),
        ("scid_sud_lifetime", "Lifetime SUD, n (%)"),
        ("med_any_psychotropic", "Any psychotropic, n (%)"),
        ("med_antipsychotic", "Antipsychotic, n (%)"),
        ("med_mood_stabilizer", "Mood stabilizer, n (%)"),
        ("med_lithium", "Lithium, n (%)"),
        ("med_antidepressant", "Antidepressant, n (%)"),
        ("med_stimulant", "Stimulant, n (%)"),
        ("bp_active_episode", "Active mood episode, n (%)"),
    ]
    for col, lbl in cat_cols:
        rec = {"Variable": lbl, "Col": col, "Type": "cat"}
        tab = []
        for g in grp_ord:
            sub = df_t1.loc[df_t1["scid_group5"] == g, col].dropna().to_numpy(float)
            k = int(sub.sum()); n_g = len(sub)
            rec[f"{g}_n"] = n_g
            rec[f"{g}_val"] = f"{k} ({100.0*k/n_g:.1f}%)" if n_g > 0 else "—"
            if n_g > 0 and (col not in ("med_any_psychotropic","med_antipsychotic","med_mood_stabilizer","med_lithium","med_antidepressant","med_stimulant","bp_active_episode") or g != "CONTROL"):
                tab.append([k, n_g - k])
        arr = np.array(tab)
        if len(arr) >= 2 and arr.sum(0).min() > 0:
            chi2, p_val, _, _ = stats.chi2_contingency(arr)
            rec["Stat"] = f"χ²={chi2:.2f}"
            rec["p"] = float(p_val)
        t1_rows.append(rec)

    df_t1_stats = pd.DataFrame(t1_rows)
    df_t1_stats.to_csv(os.path.join(OUT_DIR, "v2_table1_stats.csv"), index=False)
    print(df_t1_stats[["Variable","CONTROL_val","ADHD_val","BP-only_val","BP+ADHD_val","SCHZ_val","Stat","p"]].head(12).to_string(index=False))

    # 4. Save clean Cell B projected scores + Global D68 projected scores + Y14 z-scores for Figure 1 & 4
    f1_pz = np.load(os.path.join(OUT_DIR, "v2_final_plot_cache.npz"), allow_pickle=True)
    # Build T1 N=72 LogDiff D68 (-D68 = BD > ADHD) exact projected scores across N=265
    yc72 = df72[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float)
    yc193 = df_pr193[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float)
    d68_72 = df72["D68"].to_numpy(float)[:, None]
    d68_193 = df_pr193["D68"].to_numpy(float)[:, None]
    # Note: -D68 matches G4_N72_lx_oof in v2_final_plot_cache.npz
    # Standardized 14 clinical means across patients (N=140)
    pat_df = df_t1[df_t1["scid_group5"] != "CONTROL"].copy()
    z14 = (pat_df[Y14_NAMES] - pat_df[Y14_NAMES].mean()) / pat_df[Y14_NAMES].std(ddof=1)
    grp_means_14 = z14.groupby(pat_df["scid_group5"]).mean().to_numpy(float)
    grp_ses_14 = (z14.groupby(pat_df["scid_group5"]).std(ddof=1) / np.sqrt(z14.groupby(pat_df["scid_group5"]).count())).to_numpy(float)
    grp_names_14 = z14.groupby(pat_df["scid_group5"]).mean().index.to_numpy()
    np.savez(
        os.path.join(OUT_DIR, "v2_paper_plot_cache.npz"),
        grp_names_14=grp_names_14,
        grp_means_14=grp_means_14,
        grp_ses_14=grp_ses_14,
        y14_names=np.array(Y14_NAMES),
        g265=df_t1["scid_group5"].to_numpy(),
        in_fmri=df_t1["in_fmri"].to_numpy(),
        adhd_status=df_t1["scid_adhd_status"].fillna("").astype(str).to_numpy(),
        status_pr193=df_pr193["scid_adhd_status"].fillna("").astype(str).to_numpy(),
        g72=g72,
        g_pr193=df_pr193["scid_group5"].to_numpy(),
        g4_oof=f1_pz["G4_N72_lx_oof"],
        g4_pr=f1_pz["G4_N72_lx_pr"],
        cellb_oof=f1_pz["N72_B_lx_oof"],
        cellb_pr=f1_pz["N72_B_lx_pr"],
        celld_lx=celld_lx,
        celld_ly=celld_ly,
        clr_lx=clr_lx,
        clr_ly=clr_ly,
        eTIV_265=df_t1["eTIV_L"].to_numpy(float),
        TotalSA_265=df_t1["global_tot_sa"].to_numpy(float),
        GlobalCT_265=df_t1["global_mean_ct"].to_numpy(float),
        CortexVol_265=df_t1["CortexVol"].to_numpy(float),
        D68_265=df_t1["D68"].to_numpy(float),
        S68_265=df_t1["S68"].to_numpy(float),
        yc_265=df_t1[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float),
    )
    print("\nSaved v2_freeze7_pcorr_and_dir_fix.csv, v2_table1_stats.csv, v2_paper_plot_cache.npz", flush=True)


if __name__ == "__main__":
    main()
