"""Step 5: Systematic evaluation of SCID multi-diagnosis (comorbidity) matrix Behavioral PLSC
across ds000030 resting-state FC (Network +GSR, Parcel +GSR, Network no-GSR) and comparison
against our validated clinician-symptom Track B +GSR PLSC (Network LV1: p_perm=0.0026, CV r=+0.343).
"""
from __future__ import annotations

import sys as _sys
import os as _os
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import os
import time
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

core = load_src_module("core_plsc", "03_plsc_core.py")

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
TABLE_DIR = os.path.join(BASE_DIR, "analysis", "tables")
FIG_DIR = os.path.join(BASE_DIR, "analysis", "figures")
SEED = 42

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})


def build_scid_matrices(qc_df: pd.DataFrame) -> pd.DataFrame:
    scid = pd.read_csv(os.path.join(BASE_DIR, "phenotype", "scid.tsv"), sep="\t")
    m = qc_df[["participant_id", "diagnosis", "scid_group5"]].merge(scid, on="participant_id", how="left")

    rows = []
    for _, row in m.iterrows():
        adhd_any = 0
        adhd_inatt_w = 0
        adhd_comb_hyp_w = 0
        bp_i = 0
        bp_state = 0
        sza = 0
        pure_sz = 0
        uni_dep = 0
        uni_dep_state = 0
        alc_ud = 0
        can_ud = 0
        oth_sud = 0
        anx_ocd_eat = 0

        for i in range(1, 9):
            raw = row.get(f"scid_dx{i}")
            if pd.isna(raw):
                continue
            s = str(raw).strip()
            if not s or s.lower() == "n/a":
                continue
            sl = s.lower()
            alc = pd.to_numeric(row.get(f"scid_alc{i}"), errors="coerce")
            is_cur = pd.notna(alc) and float(alc) == 1.0
            w_cp = 2 if is_cur else 1

            # ADHD
            if s.startswith("314.") or "attention-deficit" in sl:
                adhd_any = 1
                if "314.00" in s or "inattentive" in sl:
                    adhd_inatt_w = max(adhd_inatt_w, w_cp)
                else:
                    adhd_comb_hyp_w = max(adhd_comb_hyp_w, w_cp)

            # Bipolar I
            if any(s.startswith(p) for p in ("296.0", "296.4", "296.5", "296.6", "296.7")) or "bipolar i" in sl:
                bp_i = 1
                is_rem_or_unspec = ("full remission" in sl) or ("partial remission" in sl) or ("unspecified" in sl)
                bp_state = max(bp_state, 1 if is_rem_or_unspec else 2)

            # Schizoaffective vs Pure Schizophrenia
            if s.startswith("295.70") or "schizoaffective" in sl:
                sza = 1
            elif s.startswith("295.") or "schizophrenia" in sl:
                pure_sz = 1

            # Unipolar depression / dysthymia / Dep NOS
            if any(s.startswith(p) for p in ("296.2", "296.3", "311", "300.4")) or \
               any(k in sl for k in ("major depressive", "depressive disorder", "dysthymic")):
                uni_dep = 1
                uni_dep_state = max(uni_dep_state, 1 if "full remission" in sl else 2)

            # Substance use disorders (distinct classes)
            if s.startswith("303.") or s.startswith("305.0") or "alcohol abuse" in sl or "alcohol dependence" in sl:
                alc_ud = 1
            elif s.startswith("304.3") or s.startswith("305.2") or "cannabis" in sl:
                can_ud = 1
            elif (s.startswith("304.") and not s.startswith("304.3")) or \
                 (s.startswith("305.") and not s.startswith("305.0") and not s.startswith("305.2")):
                oth_sud = 1

            # Anxiety / OCD / Eating (exclude substance-induced mood/psychotic)
            if any(s.startswith(p) for p in ("300.0", "300.2", "300.3", "309.81", "307.1", "307.5")):
                anx_ocd_eat = 1

        # If a subject has schizoaffective, keep pure_sz = 0
        if sza == 1:
            pure_sz = 0

        sud_count = alc_ud + can_ud + oth_sud
        rows.append({
            "participant_id": row["participant_id"],
            "SCID_ADHD": adhd_any,
            "SCID_Bipolar_I": bp_i,
            "SCID_Schizoaffective": sza,
            "SCID_Pure_SCHZ": pure_sz,
            "SCID_Unipolar_Dep": uni_dep,
            "SCID_Alcohol_UD": alc_ud,
            "SCID_Cannabis_UD": can_ud,
            "SCID_Other_SUD": oth_sud,
            "SCID_Anx_OCD_Eat": anx_ocd_eat,
            "ADHD_Inattentive_W": adhd_inatt_w,
            "ADHD_Comb_Hyp_W": adhd_comb_hyp_w,
            "BP_State_W": bp_state,
            "Unipolar_Dep_W": uni_dep_state,
            "SUD_Burden_Count": sud_count,
        })

    out = pd.DataFrame(rows)
    assert out.isna().sum().sum() == 0, "Unexpected NaNs in SCID matrix!"
    return out


def drop_constant_cols(Y_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    keep = [c for c in Y_df.columns if Y_df[c].std(ddof=1) > 1e-10]
    return Y_df[keep].to_numpy(dtype=np.float64), keep


def main():
    t0 = time.time()
    cohort = pd.read_csv(os.path.join(DATA_DIR, "cohort_master.csv"))
    fc_data = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    pids_fc = list(fc_data["participant_ids"])
    net_pair_labels = list(fc_data["net_pair_labels"])
    network_order = list(fc_data["network_order"])

    qc = cohort.set_index("participant_id").loc[pids_fc].reset_index()
    scid_mat_df = build_scid_matrices(qc)
    scid_cols_all = [c for c in scid_mat_df.columns if c != "participant_id"]

    # Verify non-zero counts in All N=199 & Clinical N=98
    idx_all = np.arange(len(qc))
    idx_clin = np.flatnonzero(qc["is_clinical"].to_numpy() == 1)
    idx_hab = np.flatnonzero(qc["diagnosis"].isin(["CONTROL", "ADHD", "BIPOLAR"]).to_numpy())
    idx_ab = np.flatnonzero(qc["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())

    print("=== SCID MULTI-DIAGNOSIS MATRIX NON-ZERO COUNTS ===")
    cnt_df = pd.DataFrame({
        "Column": scid_cols_all,
        "N_nonzero_All199": [(scid_mat_df[c] > 0).sum() for c in scid_cols_all],
        "N_nonzero_Clin98": [(scid_mat_df.iloc[idx_clin][c] > 0).sum() for c in scid_cols_all],
        "N_nonzero_HAB172": [(scid_mat_df.iloc[idx_hab][c] > 0).sum() for c in scid_cols_all],
        "N_nonzero_AB71": [(scid_mat_df.iloc[idx_ab][c] > 0).sum() for c in scid_cols_all],
        "Max_val": [int(scid_mat_df[c].max()) for c in scid_cols_all],
    })
    print(cnt_df.to_string(index=False))

    # Load Track B +GSR reference brain weights (for weight similarity comparison on Clinical N=98)
    with open(os.path.join(DATA_DIR, "plsc_results_gsr.pkl"), "rb") as f:
        trackb = pickle.load(f)
    U_ref_net = trackb["g1_res"]["U"][:, :3]
    U_ref_par = trackb["g2_res"]["U"][:, :3]

    # Matrix definitions
    MAT_A = ["SCID_ADHD", "SCID_Bipolar_I", "SCID_Schizoaffective", "SCID_Pure_SCHZ", "SCID_Unipolar_Dep"]
    MAT_A_AB = ["SCID_ADHD", "SCID_Bipolar_I"]
    MAT_B = MAT_A + ["SCID_Alcohol_UD", "SCID_Cannabis_UD", "SCID_Other_SUD", "SCID_Anx_OCD_Eat"]
    MAT_C = ["ADHD_Inattentive_W", "ADHD_Comb_Hyp_W", "BP_State_W", "SCID_Schizoaffective", "SCID_Pure_SCHZ", "Unipolar_Dep_W", "SUD_Burden_Count"]

    C_all = qc[core.COVARS].to_numpy(dtype=np.float64)
    dx_all = qc["diagnosis"].to_numpy()

    configs = [
        # (name, cols, idx, sample_label, fc_key, gran, n_perm_cv)
        # Matrix A (Core Psychiatric 5 cols)
        ("MatA_Core5_All199_NetGSR", MAT_A, idx_all, "All199", "fc_net_gsr", "Net", 300),
        ("MatA_Core5_All199_ParGSR", MAT_A, idx_all, "All199", "fc_parcel_gsr", "Par", 150),
        ("MatA_Core5_All199_NetNoGSR", MAT_A, idx_all, "All199", "fc_net_nogsr", "Net", 300),
        ("MatA_Core5_Clin98_NetGSR", MAT_A, idx_clin, "Clin98", "fc_net_gsr", "Net", 300),
        ("MatA_Core5_Clin98_ParGSR", MAT_A, idx_clin, "Clin98", "fc_parcel_gsr", "Par", 150),
        ("MatA_Core5_Clin98_NetNoGSR", MAT_A, idx_clin, "Clin98", "fc_net_nogsr", "Net", 300),
        # Matrix A_ADHD_BP (Direct 2-col test!)
        ("MatA_ADHDBP2_HAB172_NetGSR", MAT_A_AB, idx_hab, "HAB172", "fc_net_gsr", "Net", 300),
        ("MatA_ADHDBP2_HAB172_ParGSR", MAT_A_AB, idx_hab, "HAB172", "fc_parcel_gsr", "Par", 150),
        ("MatA_ADHDBP2_HAB172_NetNoGSR", MAT_A_AB, idx_hab, "HAB172", "fc_net_nogsr", "Net", 300),
        ("MatA_ADHDBP2_AB71_NetGSR", MAT_A_AB, idx_ab, "AB71", "fc_net_gsr", "Net", 300),
        ("MatA_ADHDBP2_AB71_ParGSR", MAT_A_AB, idx_ab, "AB71", "fc_parcel_gsr", "Par", 150),
        # Matrix B (Full Multi-Comorbidity 9 cols)
        ("MatB_Full9_All199_NetGSR", MAT_B, idx_all, "All199", "fc_net_gsr", "Net", 300),
        ("MatB_Full9_All199_ParGSR", MAT_B, idx_all, "All199", "fc_parcel_gsr", "Par", 150),
        ("MatB_Full9_All199_NetNoGSR", MAT_B, idx_all, "All199", "fc_net_nogsr", "Net", 300),
        ("MatB_Full9_Clin98_NetGSR", MAT_B, idx_clin, "Clin98", "fc_net_gsr", "Net", 300),
        ("MatB_Full9_Clin98_ParGSR", MAT_B, idx_clin, "Clin98", "fc_parcel_gsr", "Par", 150),
        # Matrix C (Subtype & State-Weighted 7 cols)
        ("MatC_State7_All199_NetGSR", MAT_C, idx_all, "All199", "fc_net_gsr", "Net", 300),
        ("MatC_State7_All199_ParGSR", MAT_C, idx_all, "All199", "fc_parcel_gsr", "Par", 150),
        ("MatC_State7_All199_NetNoGSR", MAT_C, idx_all, "All199", "fc_net_nogsr", "Net", 300),
        ("MatC_State7_Clin98_NetGSR", MAT_C, idx_clin, "Clin98", "fc_net_gsr", "Net", 300),
        ("MatC_State7_Clin98_ParGSR", MAT_C, idx_clin, "Clin98", "fc_parcel_gsr", "Par", 150),
        ("MatC_State7_Clin98_NetNoGSR", MAT_C, idx_clin, "Clin98", "fc_net_nogsr", "Net", 300),
    ]

    bench_rows = []
    load_rows = []
    bsr_rows = []
    stored = {}

    for name, cols, idx, slabel, fc_key, gran, n_perm_cv in configs:
        Y_raw, kept_cols = drop_constant_cols(scid_mat_df.iloc[idx][cols].copy())
        X_raw = fc_data[fc_key][idx].astype(np.float64)
        C_s = C_all[idx]
        dx_s = dx_all[idx]

        mx = core.fit_deconfound(X_raw, C_s)
        my = core.fit_deconfound(Y_raw, C_s)
        X_d = core.apply_deconfound(X_raw, C_s, mx)
        Y_d = core.apply_deconfound(Y_raw, C_s, my)

        res = core.run_plsc(X_d, Y_d, n_perm=5000, n_boot=1000, stratify_labels=dx_s, seed=SEED)
        cv = core.run_cv_plsc(X_raw, Y_raw, C_s, dx_s, n_splits=5, n_repeats=50, pca_var=None,
                              n_perm_cv=n_perm_cv, ref_V=res["V"], seed=SEED)

        # Correlation of brain weights with Track B +GSR reference (LV1..LV3)
        U_ref = U_ref_net if gran == "Net" else U_ref_par
        n_lv_show = min(res["n_lv"], 3)
        for k in range(n_lv_show):
            corrs_ref = [stats.pearsonr(res["U"][:, k], U_ref[:, j])[0] for j in range(3)]
            best_ref_j = int(np.argmax(np.abs(corrs_ref)))
            best_ref_r = abs(corrs_ref[best_ref_j])

            bench_rows.append({
                "model": name,
                "sample": slabel,
                "granularity": gran,
                "gsr": "noGSR" if "nogsr" in fc_key else "GSR",
                "n_subj": len(idx),
                "n_y": len(kept_cols),
                "LV": f"LV{k+1}",
                "cov_exp_pct": 100.0 * res["cov_exp"][k],
                "p_perm": res["p_perm"][k],
                "r_insample": res["r_in"][k],
                "cv_mean_r": cv["mean_r"][k],
                "cv_sd_r": cv["sd_r"][k],
                "cv_frac_pos": cv["frac_pos_folds"][k],
                "cv_p_perm": cv["p_cv"][k],
                "cv_v_sim": cv["v_sim_mean"][k],
                "match_TrackB_LV": f"LV{best_ref_j+1}",
                "abs_r_U_TrackB": best_ref_r,
            })

            for j, cname in enumerate(kept_cols):
                load_rows.append({
                    "model": name,
                    "LV": f"LV{k+1}",
                    "scid_col": cname,
                    "V": res["V"][j, k],
                    "r_Y_Lx": res["load_y_lx"][j, k],
                    "ci_lo": res["ci_load_y_lx_lo"][j, k],
                    "ci_hi": res["ci_load_y_lx_hi"][j, k],
                })

            if gran == "Net":
                for p_i, plab in enumerate(net_pair_labels):
                    bsr_rows.append({
                        "model": name,
                        "LV": f"LV{k+1}",
                        "network_pair": plab,
                        "U": res["U"][p_i, k],
                        "BSR": res["bsr_X"][p_i, k],
                    })

        stored[name] = {"res": res, "cv": cv, "kept_cols": kept_cols}
        # Quick live progress summary for LV1 & LV2
        s_lv = " | ".join([
            f"LV{k+1}: cov={100*res['cov_exp'][k]:.1f}%, p={res['p_perm'][k]:.4f}, cv={cv['mean_r'][k]:+.3f}(p={cv['p_cv'][k]:.3f})"
            for k in range(min(res["n_lv"], 2))
        ])
        print(f"  {name:30s} => {s_lv}")

    bench_df = pd.DataFrame(bench_rows)
    load_df = pd.DataFrame(load_rows)
    bsr_df = pd.DataFrame(bsr_rows)

    bench_df.to_csv(os.path.join(TABLE_DIR, "scid_plsc_benchmark.csv"), index=False)
    load_df.to_csv(os.path.join(TABLE_DIR, "scid_plsc_loadings.csv"), index=False)
    bsr_df.to_csv(os.path.join(TABLE_DIR, "scid_plsc_network_bsr.csv"), index=False)

    # Also save scid_mat_df merged with cohort IDs for transparency
    scid_mat_df.to_csv(os.path.join(DATA_DIR, "scid_comorbidity_matrices.csv"), index=False)

    # Print highlights: all LVs with p_perm < 0.10 or cv_p_perm < 0.10
    print("\n=== HIGHLIGHTS (p_perm < 0.10 OR cv_p_perm < 0.10) ===")
    hi = bench_df[(bench_df["p_perm"] < 0.10) | (bench_df["cv_p_perm"] < 0.10)].sort_values(["cv_p_perm", "p_perm"])
    if len(hi) > 0:
        print(hi[["model", "LV", "cov_exp_pct", "p_perm", "r_insample", "cv_mean_r", "cv_p_perm", "match_TrackB_LV", "abs_r_U_TrackB"]].round(4).to_string(index=False))
    else:
        print("None reached p < 0.10.")

    # Pick strongest SCID Network model (lowest cv_p_perm among Net GSR with p_perm < 0.10, else lowest cv_p_perm overall among Net)
    net_cand = bench_df[bench_df["granularity"] == "Net"].copy()
    sig_net = net_cand[(net_cand["p_perm"] < 0.10) & (net_cand["cv_mean_r"] > 0)]
    if len(sig_net) > 0:
        best_net_row = sig_net.sort_values(["cv_p_perm", "p_perm"]).iloc[0]
    else:
        best_net_row = net_cand.sort_values("cv_mean_r", ascending=False).iloc[0]
    best_model = best_net_row["model"]
    best_lv_idx = int(best_net_row["LV"].replace("LV", "")) - 1
    print(f"\nBest SCID Network model for spotlight: {best_model} {best_net_row['LV']} (p_perm={best_net_row['p_perm']:.4f}, cv_r={best_net_row['cv_mean_r']:+.3f}, cv_p={best_net_row['cv_p_perm']:.4f})")

    # Print loadings & top network BSRs for spotlight + top 3 highlights
    spotlights = [(best_model, best_lv_idx)]
    for _, r in hi.head(4).iterrows():
        pair = (r["model"], int(r["LV"].replace("LV", "")) - 1)
        if pair not in spotlights:
            spotlights.append(pair)

    for mname, k in spotlights:
        d = stored[mname]
        res = d["res"]
        cols = d["kept_cols"]
        print(f"\n-- Loadings: {mname} LV{k+1} (cov={100*res['cov_exp'][k]:.1f}%, p_perm={res['p_perm'][k]:.4f}) --")
        for j, cn in enumerate(cols):
            print(f"  {cn:24s}: r(Y,Lx)={res['load_y_lx'][j,k]:+.3f} [{res['ci_load_y_lx_lo'][j,k]:+.3f}, {res['ci_load_y_lx_hi'][j,k]:+.3f}]")
        if "_Net" in mname:
            bx = res["bsr_X"][:, k]
            top_i = np.argsort(np.abs(bx))[::-1][:8]
            print("  Top Network BSRs:")
            for i in top_i:
                if abs(bx[i]) >= 1.8:
                    print(f"    {net_pair_labels[i]:28s}: BSR={bx[i]:+.2f}")

    # Save pickle
    with open(os.path.join(DATA_DIR, "scid_plsc_results.pkl"), "wb") as f:
        pickle.dump({
            "bench_df": bench_df, "load_df": load_df, "bsr_df": bsr_df,
            "stored": stored, "best_model": best_model, "best_lv_idx": best_lv_idx,
            "network_order": network_order, "net_pair_labels": net_pair_labels,
            "trackb_net_lv1": {
                "cv_mean_r": float(trackb["g1_cv"]["mean_r"][0]),
                "cv_p_perm": float(trackb["g1_cv"]["p_cv"][0]),
                "p_perm": float(trackb["g1_res"]["p_perm"][0]),
            },
            "trackb_par_lv1": {
                "cv_mean_r": float(trackb["g2_cv"]["mean_r"][0]),
                "cv_p_perm": float(trackb["g2_cv"]["p_cv"][0]),
                "p_perm": float(trackb["g2_res"]["p_perm"][0]),
            },
            "trackb_par_lv2": {
                "cv_mean_r": float(trackb["g2_cv"]["mean_r"][1]),
                "cv_p_perm": float(trackb["g2_cv"]["p_cv"][1]),
                "p_perm": float(trackb["g2_res"]["p_perm"][1]),
            },
        }, f)

    # ------------------------------------------------------------------
    # Generate Figure 5: SCID Multi-Diagnosis PLSC Benchmark & Spotlight
    # ------------------------------------------------------------------
    make_fig5(bench_df, stored, best_model, best_lv_idx, trackb, network_order)
    print(f"\nSTEP 5 COMPLETE in {time.time()-t0:.1f}s.")


def make_fig5(bench_df, stored, best_model, best_lv_idx, trackb, network_order):
    # Focus Panel A/B on LV1 of each key +GSR model (plus ADHD+BP2) compared directly to Track B +GSR
    sel_models = [
        ("MatA_ADHDBP2_HAB172_NetGSR", "LV1", "Mat A2: [ADHD, BP] (HC+AB, N=172, Net)"),
        ("MatA_ADHDBP2_AB71_NetGSR", "LV1", "Mat A2: [ADHD, BP] LV1 (AB, N=71, Net)"),
        ("MatA_ADHDBP2_AB71_ParGSR", "LV2", "Mat A2: [ADHD, BP] LV2 Shared (AB, N=71, Par)"),
        ("MatA_Core5_All199_NetGSR", "LV1", "Mat A: Core 5 Dx (All, N=199, Net)"),
        ("MatA_Core5_Clin98_NetGSR", "LV1", "Mat A: Core 5 Dx (Clin, N=98, Net)"),
        ("MatB_Full9_All199_NetGSR", "LV1", "Mat B: Full 9 Dx (All, N=199, Net)"),
        ("MatB_Full9_Clin98_NetGSR", "LV1", "Mat B: Full 9 Dx (Clin, N=98, Net)"),
        ("MatC_State7_All199_NetGSR", "LV1", "Mat C: State 7 Dx (All, N=199, Net)"),
        ("MatC_State7_Clin98_NetGSR", "LV1", "Mat C: State 7 Dx (Clin, N=98, Net)"),
        ("MatA_Core5_All199_ParGSR", "LV1", "Mat A: Core 5 Dx (All, N=199, Par)"),
        ("MatC_State7_Clin98_ParGSR", "LV1", "Mat C: State 7 Dx (Clin, N=98, Par)"),
    ]

    labels, cv_rs, cv_ps, perm_ps, is_ref = [], [], [], [], []
    for m, lv, disp in sel_models:
        sub = bench_df[(bench_df["model"] == m) & (bench_df["LV"] == lv)]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        labels.append(disp)
        cv_rs.append(r["cv_mean_r"])
        cv_ps.append(r["cv_p_perm"])
        perm_ps.append(r["p_perm"])
        is_ref.append(False)

    # Add Track B +GSR reference bars
    labels.append("REF: Track B Symptoms (Clin, N=98, Net LV1)")
    cv_rs.append(float(trackb["g1_cv"]["mean_r"][0]))
    cv_ps.append(float(trackb["g1_cv"]["p_cv"][0]))
    perm_ps.append(float(trackb["g1_res"]["p_perm"][0]))
    is_ref.append(True)

    labels.append("REF: Track B Symptoms (Clin, N=98, Par LV2)")
    cv_rs.append(float(trackb["g2_cv"]["mean_r"][1]))
    cv_ps.append(float(trackb["g2_cv"]["p_cv"][1]))
    perm_ps.append(float(trackb["g2_res"]["p_perm"][1]))
    is_ref.append(True)

    fig = plt.figure(figsize=(15.4, 7.9))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.42, 1.0], height_ratios=[1.0, 1.08],
                           hspace=0.48, wspace=0.34, left=0.25, right=0.96, top=0.86, bottom=0.10)

    # Panel A (spanning left column): Out-of-sample CV r comparison
    ax_a = fig.add_subplot(gs[:, 0])
    y_pos = np.arange(len(labels))[::-1]
    colors = []
    for rv, pv, pp, ref in zip(cv_rs, cv_ps, perm_ps, is_ref):
        if ref:
            colors.append("#D55E00")
        elif pv < 0.05 or pp < 0.05:
            colors.append("#0072B2")
        else:
            colors.append("#B0BEC5")
    ax_a.barh(y_pos, cv_rs, color=colors, height=0.62, edgecolor="white")
    ax_a.axvline(0, color="#333333", lw=0.9, ls="--")
    for yp, rv, pv, pp in zip(y_pos, cv_rs, cv_ps, perm_ps):
        x_txt = (rv + 0.014) if rv >= 0 else 0.014
        ax_a.text(x_txt, yp, f"r={rv:+.2f} (p_perm={pp:.3f}, p_cv={pv:.3f})", va="center", ha="left", fontsize=6.9,
                  fontweight="bold" if (pv < 0.05 or pp < 0.05) else "normal")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontsize=8.0)
    ax_a.set_xlabel("Out-of-sample 50×5 CV correlation (r)")
    x_min = min(min(cv_rs) - 0.06, -0.34)
    x_max = max(max(cv_rs) + 0.42, 0.78)
    ax_a.set_xlim(x_min, x_max)
    ax_a.set_title("A. SCID Multi-Diagnosis Matrices vs Clinician Symptoms (+GSR)", loc="left", pad=10)

    # Panel B (top right): Spotlight SCID diagnosis loadings
    ax_b = fig.add_subplot(gs[0, 1])
    sp = stored[best_model]
    sp_res = sp["res"]
    sp_cols = sp["kept_cols"]
    vals = sp_res["load_y_lx"][:, best_lv_idx]
    lo = sp_res["ci_load_y_lx_lo"][:, best_lv_idx]
    hi = sp_res["ci_load_y_lx_hi"][:, best_lv_idx]
    ord_i = np.argsort(vals)
    yy = np.arange(len(sp_cols))
    bc = ["#0072B2" if v >= 0 else "#7B4EA3" for v in vals[ord_i]]
    ax_b.barh(yy, vals[ord_i], color=bc, height=0.62, edgecolor="white")
    ax_b.errorbar(vals[ord_i], yy, xerr=[vals[ord_i] - lo[ord_i], hi[ord_i] - vals[ord_i]],
                  fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2)
    ax_b.axvline(0, color="#444444", lw=0.8)
    ax_b.set_yticks(yy)
    ax_b.set_yticklabels([sp_cols[i].replace("SCID_", "").replace("_", " ") for i in ord_i], fontsize=7.9)
    ax_b.set_xlabel(f"corr(SCID Dx, Brain LV{best_lv_idx+1})")
    ax_b.set_title(f"B. Spotlight: {best_model} LV{best_lv_idx+1}\n(p_perm={sp_res['p_perm'][best_lv_idx]:.4f}, CV r={sp['cv']['mean_r'][best_lv_idx]:+.2f})",
                   loc="left", pad=6, fontsize=9.5)

    # Panel C (bottom right): Spotlight 8x8 Network BSR heatmap
    ax_c = fig.add_subplot(gs[1, 1])
    short_net = ["Vis", "SomMot", "DorsAttn", "SalVA", "Limbic", "Cont", "Default", "Subcort"]
    niu = np.triu_indices(8, k=0)
    mat = np.zeros((8, 8))
    bsr_v = sp_res["bsr_X"][:, best_lv_idx]
    for val, (a, b) in zip(bsr_v, zip(niu[0], niu[1])):
        mat[a, b] = val
        mat[b, a] = val
    im = ax_c.imshow(mat, cmap="RdBu_r", vmin=-4.0, vmax=4.0, aspect="equal")
    for a in range(8):
        for b in range(8):
            v = mat[a, b]
            if abs(v) >= 2.0:
                st = "*" if abs(v) >= 2.5 else ""
                ax_c.text(b, a, f"{v:+.1f}{st}", ha="center", va="center", fontsize=6.4,
                          color="white" if abs(v) > 2.5 else "#111111", fontweight="bold" if abs(v) >= 2.5 else "normal")
    ax_c.set_xticks(range(8))
    ax_c.set_xticklabels(short_net, rotation=40, ha="right", fontsize=7.9)
    ax_c.set_yticks(range(8))
    ax_c.set_yticklabels(short_net, fontsize=7.9)
    ax_c.set_title(f"C. Spotlight Network BSR (*|BSR|≥2.5)", loc="left", pad=6, fontsize=9.5)
    cb = fig.colorbar(im, ax=ax_c, fraction=0.044, pad=0.03)
    cb.set_label("BSR", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.4)

    fig.suptitle("Figure 5. SCID Multi-Diagnosis (Comorbidity) Matrix PLSC Benchmark vs Clinician Symptom PLSC",
                 fontsize=12.4, fontweight="bold", y=0.955)
    out = os.path.join(FIG_DIR, "fig5_scid_diagnosis_plsc.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    main()
