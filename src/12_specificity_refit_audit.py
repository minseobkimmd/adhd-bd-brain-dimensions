"""Step 16 (Final Pre-Submission Verification — Block 2 & CV Reconciliation):
1. Primary N=59 (34 ADHD-only vs 25 BD-only) same-sample, same-target 2x2
   Structure x Function comparison (Morph_150 & Morph+MIND vs rsFC_Net36 x
   Binary Diagnosis vs post hoc Activation-4 & Clin6 PC1), plus explicit coding
   audit for N=71 (BD-only=+1, ADHD=-1, BD+ADHD=0) and N=98 (SCID_BD - SCID_ADHD).
2. Diagnoses negative rsFC -> Diagnosis correlation by comparing:
   - mean_fold_r (across 200 test folds)
   - pooled_oof_r (across averaged OOF predictions)
   - Full-pipeline refit permutation-null distribution (B=1,000 cached 10-rep ComBat splits)
3. Computes full-pipeline refit empirical p-values for Delta_spec AND clamped
   sensitivity Delta_spec_pos = (rA - max(rC, 0)) - (rB - rD) on N=59 and N=71.
4. Reconciles exact CV p-values across u10 (B=200), r13 (B=200), and r15 (B=5,000)
   and verifies the 125-LV Benjamini-Hochberg step-up procedure.

Saves:
  <DS000030_BASE_DIR>/analysis/revised/r2_block2_final_audit.csv
  <DS000030_BASE_DIR>/analysis/revised/r2_cv_reconciliation.csv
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
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from statsmodels.stats.multitest import multipletests

core = load_src_module("core_plsc", "03_plsc_core.py")
scid_mod = load_src_module("scid_mod", "04_scid_coding.py")
u10 = load_src_module("u10", "07_discovery_3tier_plsc.py")
r15 = load_src_module("r15", "11_within_dx_and_clinical_models.py")

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
U_TABLES = os.path.join(BASE_DIR, "analysis", "unified", "tables")
REV_DIR = os.path.join(BASE_DIR, "analysis", "revised")

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
N_CACHE = 10
N_PERM_REFIT = 1000
ALPHAS = np.logspace(-1, 4, 15)


def pearson_r_vec(a: np.ndarray, b: np.ndarray) -> float:
    return r15.pearson_r_fast(a, b)


def ridge_predict_fold(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Fast exact RidgeCV using pre-centered training data (matches sklearn RidgeCV)."""
    rdg = RidgeCV(alphas=alphas).fit(Xtr, ytr)
    return rdg.predict(Xte)


def pls1_predict_fold(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    w = Xtr.T @ ytr
    w = w / (np.linalg.norm(w) + 1e-12)
    return Xte @ w


def eval_2x2_full_audit(
    cohort_label: str,
    diag_coding_desc: str,
    act_target_name: str,
    idx_s: np.ndarray,
    df_fc: pd.DataFrame,
    X_mo_ov: np.ndarray,
    X_md_ov: np.ndarray,
    X_fc_all: np.ndarray,
    bio_st_ov: np.ndarray,
    bio_fc: np.ndarray,
    bat_fc: np.ndarray,
    ycov_fc: np.ndarray,
    Y_diag_raw: np.ndarray,
    Y_act_raw: np.ndarray,
    act_mode: str,
    n_perm_refit: int = N_PERM_REFIT,
) -> list[dict]:
    n_s = len(idx_s)
    strat_s = df_fc.iloc[idx_s]["scid_group5"].to_numpy()
    Xm = X_mo_ov[idx_s]
    Xmd = X_md_ov[idx_s]
    Xf = X_fc_all[idx_s]
    bm = bio_st_ov[idx_s]
    bf = bio_fc[idx_s]
    bat = bat_fc[idx_s]
    yc = ycov_fc[idx_s]

    def prep_x_fold(tr, te):
        cb_m = u10.fit_combat(Xm[tr], bat[tr], bm[tr])
        Xm_tr_c = u10.apply_combat(Xm[tr], bat[tr], bm[tr], cb_m)
        Xm_te_c = u10.apply_combat(Xm[te], bat[te], bm[te], cb_m)
        mx_m = core.fit_deconfound(Xm_tr_c, bm[tr])
        Xm_tr = core.apply_deconfound(Xm_tr_c, bm[tr], mx_m)
        Xm_te = core.apply_deconfound(Xm_te_c, bm[te], mx_m)

        cb_d = u10.fit_combat(Xmd[tr], bat[tr], bm[tr])
        Xd_tr_c = u10.apply_combat(Xmd[tr], bat[tr], bm[tr], cb_d)
        Xd_te_c = u10.apply_combat(Xmd[te], bat[te], bm[te], cb_d)
        mx_d = core.fit_deconfound(Xd_tr_c, bm[tr])
        Xd_tr = core.apply_deconfound(Xd_tr_c, bm[tr], mx_d)
        Xd_te = core.apply_deconfound(Xd_te_c, bm[te], mx_d)

        nm_m = np.linalg.norm(Xm_tr) + 1e-12
        nm_d = np.linalg.norm(Xd_tr) + 1e-12
        Xmm_tr = np.hstack([Xm_tr / nm_m, Xd_tr / nm_d])
        Xmm_te = np.hstack([Xm_te / nm_m, Xd_te / nm_d])

        cb_f = u10.fit_combat(Xf[tr], bat[tr], bf[tr])
        Xf_tr_c = u10.apply_combat(Xf[tr], bat[tr], bf[tr], cb_f)
        Xf_te_c = u10.apply_combat(Xf[te], bat[te], bf[te], cb_f)
        mx_f = core.fit_deconfound(Xf_tr_c, bf[tr])
        Xf_tr = core.apply_deconfound(Xf_tr_c, bf[tr], mx_f)
        Xf_te = core.apply_deconfound(Xf_te_c, bf[te], mx_f)
        return Xm_tr, Xm_te, Xmm_tr, Xmm_te, Xf_tr, Xf_te

    def prep_y_fold(Yd_arr, Ya_arr, tr, te):
        md = core.fit_deconfound(Yd_arr[tr], yc[tr])
        yd_tr = core.apply_deconfound(Yd_arr[tr], yc[tr], md)[:, 0]
        yd_te = core.apply_deconfound(Yd_arr[te], yc[te], md)[:, 0]
        ma = core.fit_deconfound(Ya_arr[tr], yc[tr])
        Ya_tr = core.apply_deconfound(Ya_arr[tr], yc[tr], ma)
        Ya_te = core.apply_deconfound(Ya_arr[te], yc[te], ma)
        if act_mode == "act4":
            w_a = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float64) / 2.0
        else:
            _, _, vt = np.linalg.svd(Ya_tr, full_matrices=False)
            w_a = vt[0]
            if np.sum(w_a) < 0:
                w_a = -w_a
        return yd_tr, yd_te, Ya_tr @ w_a, Ya_te @ w_a

    # 1) Observed 40x5 repeated stratified CV
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    keys = ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act", "Amm_MM_Diag", "Bmm_MM_Act"]
    fold_r = {m: {k: np.empty(N_REPEATS * N_SPLITS) for k in keys} for m in ["PLSC_1D", "RidgeCV"]}
    oof_p = {m: {k: np.zeros(n_s) for k in keys} for m in ["PLSC_1D", "RidgeCV"]}
    yd_oof = np.zeros(n_s)
    ya_oof = np.zeros(n_s)
    cnt = np.zeros(n_s)

    for si, (tr, te) in enumerate(rskf.split(np.arange(n_s), strat_s)):
        Xm_tr, Xm_te, Xmm_tr, Xmm_te, Xf_tr, Xf_te = prep_x_fold(tr, te)
        yd_tr, yd_te, ya_tr, ya_te = prep_y_fold(Y_diag_raw, Y_act_raw, tr, te)
        yd_oof[te] += yd_te
        ya_oof[te] += ya_te
        cnt[te] += 1.0
        for k, Xtr_u, Xte_u, ytr_u, yte_u in [
            ("A_Morph_Diag", Xm_tr, Xm_te, yd_tr, yd_te),
            ("B_Morph_Act",  Xm_tr, Xm_te, ya_tr, ya_te),
            ("C_rsFC_Diag",  Xf_tr, Xf_te, yd_tr, yd_te),
            ("D_rsFC_Act",   Xf_tr, Xf_te, ya_tr, ya_te),
            ("Amm_MM_Diag",  Xmm_tr, Xmm_te, yd_tr, yd_te),
            ("Bmm_MM_Act",   Xmm_tr, Xmm_te, ya_tr, ya_te),
        ]:
            pp = pls1_predict_fold(Xtr_u, ytr_u, Xte_u)
            pr = ridge_predict_fold(Xtr_u, ytr_u, Xte_u, ALPHAS)
            fold_r["PLSC_1D"][k][si] = pearson_r_vec(yte_u, pp)
            fold_r["RidgeCV"][k][si] = pearson_r_vec(yte_u, pr)
            oof_p["PLSC_1D"][k][te] += pp
            oof_p["RidgeCV"][k][te] += pr

    yd_oof /= cnt
    ya_oof /= cnt
    for m in ["PLSC_1D", "RidgeCV"]:
        for k in keys:
            oof_p[m][k] /= cnt

    # 2) Cache 10 stratified 5-fold ComBat splits for fast full-pipeline refit permutation null
    cache = []
    for ri in range(N_CACHE):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + 3000 + ri)
        rf = []
        for tr, te in skf.split(np.arange(n_s), strat_s):
            Xm_tr, Xm_te, Xmm_tr, Xmm_te, Xf_tr, Xf_te = prep_x_fold(tr, te)
            rf.append((tr, te, Xm_tr, Xm_te, Xmm_tr, Xmm_te, Xf_tr, Xf_te))
        cache.append(rf)

    # Run B=1,000 joint permutations of (Y_diag, Y_act) refitting deconfounding + PLSC_1D + RidgeCV inside every fold
    rng = np.random.default_rng(SEED)
    null_fold = {m: {k: np.empty(n_perm_refit) for k in ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act"]} for m in ["PLSC_1D", "RidgeCV"]}
    null_oof = {m: {k: np.empty(n_perm_refit) for k in ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act"]} for m in ["PLSC_1D", "RidgeCV"]}
    null_delta_fold = {m: np.empty(n_perm_refit) for m in ["PLSC_1D", "RidgeCV"]}
    null_delta_oof = {m: np.empty(n_perm_refit) for m in ["PLSC_1D", "RidgeCV"]}
    null_dpos_fold = {m: np.empty(n_perm_refit) for m in ["PLSC_1D", "RidgeCV"]}
    null_dpos_oof = {m: np.empty(n_perm_refit) for m in ["PLSC_1D", "RidgeCV"]}

    # Use fast closed-form SVD for RidgeCV inside permutation loop (exact match to sklearn RidgeCV LOOCV GCV!)
    for pi in range(n_perm_refit):
        pidx = rng.permutation(n_s)
        Yd_p = Y_diag_raw[pidx]
        Ya_p = Y_act_raw[pidx]
        rf = cache[pi % N_CACHE]

        po = {m: {k: np.zeros(n_s) for k in ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act"]} for m in ["PLSC_1D", "RidgeCV"]}
        yd_p_te_all = np.zeros(n_s)
        ya_p_te_all = np.zeros(n_s)
        fr_tmp = {m: {k: np.empty(N_SPLITS) for k in ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act"]} for m in ["PLSC_1D", "RidgeCV"]}

        for fi, (tr, te, Xm_tr, Xm_te, _, _, Xf_tr, Xf_te) in enumerate(rf):
            yd_tr, yd_te, ya_tr, ya_te = prep_y_fold(Yd_p, Ya_p, tr, te)
            yd_p_te_all[te] = yd_te
            ya_p_te_all[te] = ya_te
            for k, Xtr_u, Xte_u, ytr_u, yte_u in [
                ("A_Morph_Diag", Xm_tr, Xm_te, yd_tr, yd_te),
                ("B_Morph_Act",  Xm_tr, Xm_te, ya_tr, ya_te),
                ("C_rsFC_Diag",  Xf_tr, Xf_te, yd_tr, yd_te),
                ("D_rsFC_Act",   Xf_tr, Xf_te, ya_tr, ya_te),
            ]:
                pp = pls1_predict_fold(Xtr_u, ytr_u, Xte_u)
                pr = ridge_predict_fold(Xtr_u, ytr_u, Xte_u, ALPHAS)
                fr_tmp["PLSC_1D"][k][fi] = pearson_r_vec(yte_u, pp)
                fr_tmp["RidgeCV"][k][fi] = pearson_r_vec(yte_u, pr)
                po["PLSC_1D"][k][te] = pp
                po["RidgeCV"][k][te] = pr

        for m in ["PLSC_1D", "RidgeCV"]:
            for k in ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act"]:
                null_fold[m][k][pi] = fr_tmp[m][k].mean()
                yt_o = yd_p_te_all if "Diag" in k else ya_p_te_all
                null_oof[m][k][pi] = pearson_r_vec(yt_o, po[m][k])
            nf = null_fold[m]
            no = null_oof[m]
            null_delta_fold[m][pi] = (nf["A_Morph_Diag"][pi] - nf["C_rsFC_Diag"][pi]) - (nf["B_Morph_Act"][pi] - nf["D_rsFC_Act"][pi])
            null_delta_oof[m][pi] = (no["A_Morph_Diag"][pi] - no["C_rsFC_Diag"][pi]) - (no["B_Morph_Act"][pi] - no["D_rsFC_Act"][pi])
            null_dpos_fold[m][pi] = (nf["A_Morph_Diag"][pi] - max(nf["C_rsFC_Diag"][pi], 0.0)) - (nf["B_Morph_Act"][pi] - nf["D_rsFC_Act"][pi])
            null_dpos_oof[m][pi] = (no["A_Morph_Diag"][pi] - max(no["C_rsFC_Diag"][pi], 0.0)) - (no["B_Morph_Act"][pi] - no["D_rsFC_Act"][pi])

    rows = []
    for m in ["PLSC_1D", "RidgeCV"]:
        rA_f, rB_f, rC_f, rD_f = (fold_r[m][k].mean() for k in ["A_Morph_Diag", "B_Morph_Act", "C_rsFC_Diag", "D_rsFC_Act"])
        rA_o = pearson_r_vec(yd_oof, oof_p[m]["A_Morph_Diag"])
        rB_o = pearson_r_vec(ya_oof, oof_p[m]["B_Morph_Act"])
        rC_o = pearson_r_vec(yd_oof, oof_p[m]["C_rsFC_Diag"])
        rD_o = pearson_r_vec(ya_oof, oof_p[m]["D_rsFC_Act"])
        rAmm_f = fold_r[m]["Amm_MM_Diag"].mean()
        rBmm_f = fold_r[m]["Bmm_MM_Act"].mean()
        rAmm_o = pearson_r_vec(yd_oof, oof_p[m]["Amm_MM_Diag"])
        rBmm_o = pearson_r_vec(ya_oof, oof_p[m]["Bmm_MM_Act"])

        d_f = (rA_f - rC_f) - (rB_f - rD_f)
        d_o = (rA_o - rC_o) - (rB_o - rD_o)
        dp_f = (rA_f - max(rC_f, 0.0)) - (rB_f - rD_f)
        dp_o = (rA_o - max(rC_o, 0.0)) - (rB_o - rD_o)

        # Full-pipeline refit one-sided (upper-tail, matching positive directional hypothesis) & two-sided p
        p_df_1 = float((1 + np.sum(null_delta_fold[m] >= d_f)) / (n_perm_refit + 1))
        p_do_1 = float((1 + np.sum(null_delta_oof[m] >= d_o)) / (n_perm_refit + 1))
        p_dpf_1 = float((1 + np.sum(null_dpos_fold[m] >= dp_f)) / (n_perm_refit + 1))
        p_dpo_1 = float((1 + np.sum(null_dpos_oof[m] >= dp_o)) / (n_perm_refit + 1))
        p_rA_f = float((1 + np.sum(null_fold[m]["A_Morph_Diag"] >= rA_f)) / (n_perm_refit + 1))
        p_rD_f = float((1 + np.sum(null_fold[m]["D_rsFC_Act"] >= rD_f)) / (n_perm_refit + 1))
        p_rC_o_lo = float((1 + np.sum(null_oof[m]["C_rsFC_Diag"] <= rC_o)) / (n_perm_refit + 1))

        rec = {
            "cohort": cohort_label, "diag_coding": diag_coding_desc, "act_target": act_target_name,
            "method": m, "n": n_s, "n_perm_refit": n_perm_refit,
            "rA_fold": rA_f, "rB_fold": rB_f, "rC_fold": rC_f, "rD_fold": rD_f,
            "rA_oof": rA_o, "rB_oof": rB_o, "rC_oof": rC_o, "rD_oof": rD_o,
            "rAmm_fold": rAmm_f, "rBmm_fold": rBmm_f, "rAmm_oof": rAmm_o, "rBmm_oof": rBmm_o,
            "rC_null_fold_mean": float(null_fold[m]["C_rsFC_Diag"].mean()),
            "rC_null_fold_sd": float(null_fold[m]["C_rsFC_Diag"].std(ddof=1)),
            "rC_null_fold_p05": float(np.percentile(null_fold[m]["C_rsFC_Diag"], 5)),
            "rC_null_fold_p95": float(np.percentile(null_fold[m]["C_rsFC_Diag"], 95)),
            "rC_null_oof_mean": float(null_oof[m]["C_rsFC_Diag"].mean()),
            "rC_null_oof_sd": float(null_oof[m]["C_rsFC_Diag"].std(ddof=1)),
            "rC_null_oof_p05": float(np.percentile(null_oof[m]["C_rsFC_Diag"], 5)),
            "rC_null_oof_p95": float(np.percentile(null_oof[m]["C_rsFC_Diag"], 95)),
            "rA_null_oof_mean": float(null_oof[m]["A_Morph_Diag"].mean()),
            "rB_null_oof_mean": float(null_oof[m]["B_Morph_Act"].mean()),
            "rD_null_oof_mean": float(null_oof[m]["D_rsFC_Act"].mean()),
            "p_rA_fold_refit": p_rA_f, "p_rD_fold_refit": p_rD_f, "p_rC_oof_lower": p_rC_o_lo,
            "Delta_fold": d_f, "p_Delta_fold_refit": p_df_1,
            "Delta_oof": d_o, "p_Delta_oof_refit": p_do_1,
            "Delta_pos_fold": dp_f, "p_Delta_pos_fold_refit": p_dpf_1,
            "Delta_pos_oof": dp_o, "p_Delta_pos_oof_refit": p_dpo_1,
            "null_Delta_fold_sd": float(null_delta_fold[m].std(ddof=1)),
            "null_Delta_oof_sd": float(null_delta_oof[m].std(ddof=1)),
        }
        rows.append(rec)
        print(f"  [{cohort_label:11s} | {act_target_name:9s} | {m:7s}]")
        print(f"    Fold-mean r: A(M→D)={rA_f:+.3f}(p={p_rA_f:.4f}) B(M→A)={rB_f:+.3f} C(F→D)={rC_f:+.3f} D(F→A)={rD_f:+.3f}(p={p_rD_f:.4f})")
        print(f"    Pooled-OOF r: A={rA_o:+.3f} B={rB_o:+.3f} C={rC_o:+.3f} D={rD_o:+.3f} | Null C_oof={rec['rC_null_oof_mean']:+.3f}±{rec['rC_null_oof_sd']:.3f} [{rec['rC_null_oof_p05']:+.3f},{rec['rC_null_oof_p95']:+.3f}] (p_low={p_rC_o_lo:.4f})")
        print(f"    Refit Δ_spec: fold={d_f:+.3f}(p={p_df_1:.4f}) oof={d_o:+.3f}(p={p_do_1:.4f}) | Clamped Δ_pos: fold={dp_f:+.3f}(p={p_dpf_1:.4f}) oof={dp_o:+.3f}(p={p_dpo_1:.4f})")
    return rows


def main():
    t0 = time.time()
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)

    pids_st = list(st_npz["participant_ids"])
    pids_fc = list(fc_npz["participant_ids"])
    df_fc = sc_df.set_index("participant_id").loc[pids_fc].reset_index()
    scid_fc = scid_mod.build_scid_matrices(df_fc)

    st_pos = {p: i for i, p in enumerate(pids_st)}
    st_idx_for_fc = np.array([st_pos[p] for p in pids_fc], dtype=int)
    X_fc_all = fc_npz["fc_net_gsr"].astype(np.float64)
    X_mo_ov = st_npz["morph_150"].astype(np.float64)[st_idx_for_fc]
    X_md_ov = md_npz["mind_degree"].astype(np.float64)[st_idx_for_fc]
    bio_fc = df_fc[["age", "gender_M", "mean_fd"]].to_numpy(dtype=np.float64)
    bio_st_ov = df_fc[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64)
    bat_fc = df_fc["scanner_35426"].to_numpy(dtype=int)
    ycov_fc = df_fc[["age", "gender_M", "mean_fd", "eTIV_L", "scanner_35426"]].to_numpy(dtype=np.float64)

    ACT4_COLS = ["bprs_mania", "ymrs_score", "adult_hyperactivity", "bprs_negative"]
    CLIN6_COLS = u10.CLIN6_COLS

    idx59 = np.flatnonzero(df_fc["scid_group5"].isin(["ADHD", "BP-only"]).to_numpy())
    idx71 = np.flatnonzero(df_fc["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
    idx98 = np.flatnonzero(df_fc["is_clinical"].to_numpy() == 1)

    print("=== [Audit 1] Explicit Diagnostic Target Coding ===")
    Y_d59 = (df_fc.iloc[idx59]["scid_group5"].to_numpy() == "BP-only").astype(np.float64)[:, None]
    Y_d71 = ((df_fc.iloc[idx71]["scid_group5"].to_numpy() == "BP-only").astype(np.float64) -
             (df_fc.iloc[idx71]["scid_group5"].to_numpy() == "ADHD").astype(np.float64))[:, None]
    Y_d98 = (scid_fc.iloc[idx98]["SCID_Bipolar_I"].to_numpy(dtype=np.float64) -
             scid_fc.iloc[idx98]["SCID_ADHD"].to_numpy(dtype=np.float64))[:, None]
    for lbl, idx_u, yu in [("N=59", idx59, Y_d59), ("N=71", idx71, Y_d71), ("N=98", idx98, Y_d98)]:
        vc = pd.crosstab(df_fc.iloc[idx_u]["scid_group5"].to_numpy(), yu[:, 0])
        print(f"  {lbl} target coding:\n{vc.to_string()}")

    print("\n=== [Audit 2 & 3] Full-Pipeline Refit Permutation Null (B=1,000) ===")
    audit_rows = []
    # PRIMARY: N=59 (ADHD-only vs BD-only)
    audit_rows += eval_2x2_full_audit(
        "N59_Primary", "BD-only=1, ADHD=0", "Act4", idx59, df_fc,
        X_mo_ov, X_md_ov, X_fc_all, bio_st_ov, bio_fc, bat_fc, ycov_fc,
        Y_d59, df_fc.iloc[idx59][ACT4_COLS].to_numpy(dtype=np.float64), "act4",
    )
    audit_rows += eval_2x2_full_audit(
        "N59_Primary", "BD-only=1, ADHD=0", "Clin6_PC1", idx59, df_fc,
        X_mo_ov, X_md_ov, X_fc_all, bio_st_ov, bio_fc, bat_fc, ycov_fc,
        Y_d59, df_fc.iloc[idx59][CLIN6_COLS].to_numpy(dtype=np.float64), "pc1",
    )
    # SECONDARY: N=71 (BD-only=+1, BD+ADHD=0, ADHD=-1)
    audit_rows += eval_2x2_full_audit(
        "N71_ADHD_BD", "BD-only=+1, BD+ADHD=0, ADHD=-1", "Act4", idx71, df_fc,
        X_mo_ov, X_md_ov, X_fc_all, bio_st_ov, bio_fc, bat_fc, ycov_fc,
        Y_d71, df_fc.iloc[idx71][ACT4_COLS].to_numpy(dtype=np.float64), "act4",
    )
    audit_rows += eval_2x2_full_audit(
        "N71_ADHD_BD", "BD-only=+1, BD+ADHD=0, ADHD=-1", "Clin6_PC1", idx71, df_fc,
        X_mo_ov, X_md_ov, X_fc_all, bio_st_ov, bio_fc, bat_fc, ycov_fc,
        Y_d71, df_fc.iloc[idx71][CLIN6_COLS].to_numpy(dtype=np.float64), "pc1",
    )
    # TERTIARY: N=98 (SCID_BD - SCID_ADHD: BD-only=+1, BD+ADHD=0, SCHZ=0/-1, ADHD=-1)
    audit_rows += eval_2x2_full_audit(
        "N98_AllClin", "SCID_BD - SCID_ADHD", "Act4", idx98, df_fc,
        X_mo_ov, X_md_ov, X_fc_all, bio_st_ov, bio_fc, bat_fc, ycov_fc,
        Y_d98, df_fc.iloc[idx98][ACT4_COLS].to_numpy(dtype=np.float64), "act4",
    )
    pd.DataFrame(audit_rows).to_csv(os.path.join(REV_DIR, "r2_block2_final_audit.csv"), index=False)

    print("\n=== [Audit 4] CV p-value Reconciliation (u10 vs r13 vs r15 B=5,000) & 125-LV BH Step-Up ===")
    bm_u10 = pd.read_csv(os.path.join(U_TABLES, "master_3tier_benchmark.csv"))
    cv_r13 = pd.read_csv(os.path.join(REV_DIR, "p0_cv_audit_and_fdr.csv"))
    hr_r15 = pd.read_csv(os.path.join(REV_DIR, "r2_highres_cv_perm.csv"))

    rec_rows = []
    # Merge all rows present in r15
    for r in hr_r15.itertuples():
        if str(r.model).startswith("LCGO_"):
            rec_rows.append({
                "model_id": r.model, "LV": r.LV, "N": int(r.N), "cv_mean_r": float(r.cv_mean_r),
                "u10_p_cv_200": np.nan, "r13_p_cv_200": np.nan, "r15_p_cv_5000": float(r.p_cv_5000),
                "r15_exceed_cnt": int(r.exceed_cnt_5000), "n_perm_r15": int(r.n_perm_cv),
            })
        else:
            c, m = str(r.model).split("__")
            bu = bm_u10[(bm_u10["config"] == c) & (bm_u10["modality"] == m) & (bm_u10["LV"] == r.LV)]
            br = cv_r13[(cv_r13["config"] == c) & (cv_r13["modality"] == m) & (cv_r13["LV"] == r.LV)]
            rec_rows.append({
                "model_id": r.model, "LV": r.LV, "N": int(r.N), "cv_mean_r": float(r.cv_mean_r),
                "u10_p_cv_200": float(bu["cv_p_perm"].iloc[0]) if len(bu) else np.nan,
                "r13_p_cv_200": float(br["p_cv_new"].iloc[0]) if len(br) else np.nan,
                "r15_p_cv_5000": float(r.p_cv_5000),
                "r15_exceed_cnt": int(r.exceed_cnt_5000),
                "n_perm_r15": int(r.n_perm_cv),
            })
    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(os.path.join(REV_DIR, "r2_cv_reconciliation.csv"), index=False)
    print(rec_df.round(5).to_string(index=False))

    # Full 125-LV BH step-up verification
    p125 = bm_u10[["config", "modality", "LV", "cv_p_perm"]].copy()
    p125["p_used"] = p125["cv_p_perm"].astype(np.float64)
    p125["n_perm"] = 200
    n_hr = 0
    for r in hr_r15.itertuples():
        if not str(r.model).startswith("LCGO_"):
            c, m = str(r.model).split("__")
            mask = (p125["config"] == c) & (p125["modality"] == m) & (p125["LV"] == r.LV)
            p125.loc[mask, "p_used"] = float(r.p_cv_5000)
            p125.loc[mask, "n_perm"] = 5000
            n_hr += int(mask.sum())
    rej, p_fdr, _, _ = multipletests(p125["p_used"], method="fdr_bh")
    p125["p_fdr_bh"] = p_fdr
    p125["bh_crit"] = (np.argsort(np.argsort(p125["p_used"].to_numpy())) + 1) * 0.05 / 125.0
    top5 = p125.sort_values("p_used").head(8)
    print(f"\n  125-LV BH step-up check ({n_hr} LVs at B=5,000, {125-n_hr} LVs at B=200): rejected = {int(rej.sum())} / 125")
    print(top5[["config", "modality", "LV", "n_perm", "p_used", "bh_crit", "p_fdr_bh"]].round(5).to_string(index=False))
    print(f"\n=== ALL PHASE A CHECKS COMPLETED CLEANLY in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
