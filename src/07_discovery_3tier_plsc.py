"""Step 10 (Unified Framework): 3-Tier x 5-Modality Transdiagnostic PLSC with zero-leakage
parametric Empirical Bayes ComBat scanner harmonization, 5,000 permutations, 1,000 stratified
bootstraps, 40x5 repeated stratified CV (+ permutation null CV), out-of-sample CONTROL
projection, 5-group SCID stratification, medication/lithium sensitivity, and psychopathology
role classification (p-factor / Shared vs ADHD-Bipolar Differentiating vs Psychosis Axis).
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
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

core = load_src_module("core_plsc", "03_plsc_core.py")
scid_mod = load_src_module("scid_mod", "04_scid_coding.py")

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
U_DIR = os.path.join(BASE_DIR, "analysis", "unified")
U_DATA = os.path.join(U_DIR, "data")
U_TABLES = os.path.join(U_DIR, "tables")
U_FIGS = os.path.join(U_DIR, "figures")
for d in (U_DIR, U_DATA, U_TABLES, U_FIGS):
    os.makedirs(d, exist_ok=True)

SEED = 42
GROUP5_ORDER = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]

CLIN8_COLS = [
    "adult_attention", "adult_hyperactivity", "ymrs_score", "hamd_17",
    "bprs_positive", "bprs_negative", "bprs_mania", "bprs_depanx",
]
CLIN8_LABELS = [
    "ACDS Attention", "ACDS Hyperactivity", "YMRS Mania", "HAM-D 17",
    "BPRS Positive", "BPRS Negative", "BPRS Mania", "BPRS Dep/Anx",
]
CLIN6_COLS = ["adult_attention", "adult_hyperactivity", "ymrs_score", "hamd_17", "bprs_mania", "bprs_depanx"]
CLIN6_LABELS = ["ACDS Attention", "ACDS Hyperactivity", "YMRS Mania", "HAM-D 17", "BPRS Mania", "BPRS Dep/Anx"]

SR8_COLS = [
    "asrs_score", "bipollarii_mood", "bipollarii_energy", "chaphypo_total",
    "bis_2attimp", "bis_2motimp", "bis_2npimp", "hopkins_globalseverity",
]
SR8_LABELS = [
    "ASRS ADHD (SR)", "BP-II Mood (SR)", "BP-II Energy (SR)", "ChapHyp (SR)",
    "BIS Attent. (SR)", "BIS Motor (SR)", "BIS NonPlan (SR)", "Hopkins GSI (SR)",
]


# ---------------------------------------------------------------------------
# Fast Vectorized Parametric Empirical Bayes ComBat (Johnson et al., 2007)
# ---------------------------------------------------------------------------
def _it_sol(sdat_b: np.ndarray, g_hat: np.ndarray, d_hat: np.ndarray,
            g_bar: float, t2: float, a_prior: float, b_prior: float,
            conv: float = 1e-4, max_iter: int = 100):
    n = np.sum(~np.isnan(sdat_b), axis=0)
    g_old = g_hat.copy()
    d_old = d_hat.copy()
    for _ in range(max_iter):
        g_new = (t2 * n * g_hat + d_old * g_bar) / (t2 * n + d_old + 1e-12)
        sum2 = np.sum((sdat_b - g_new[None, :]) ** 2, axis=0)
        d_new = (0.5 * sum2 + b_prior) / (0.5 * n + a_prior - 1.0 + 1e-12)
        d_new = np.maximum(d_new, 1e-6)
        chg = max(
            np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-8)),
            np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-8)),
        )
        g_old, d_old = g_new, d_new
        if chg < conv:
            break
    return g_old, d_old


def fit_combat(M: np.ndarray, batch: np.ndarray, bio_cov: np.ndarray) -> dict:
    """Fit parametric EB ComBat on training data M (n, p) with batch (n,) in {0,1} and bio_cov (n, c)."""
    M = np.asarray(M, dtype=np.float64)
    batch = np.asarray(batch, dtype=int)
    bio_cov = np.asarray(bio_cov, dtype=np.float64)
    n, p = M.shape

    uniq_b = np.unique(batch)
    if len(uniq_b) < 2:
        return {"identity": True}

    # Standardize bio covariates on train
    bc_mu = bio_cov.mean(axis=0)
    bc_sd = np.where(bio_cov.std(axis=0, ddof=1) < 1e-10, 1.0, bio_cov.std(axis=0, ddof=1))
    bcz = (bio_cov - bc_mu) / bc_sd

    # One-hot batch indicators (no intercept because all batches included)
    B_des = np.column_stack([(batch == b).astype(np.float64) for b in uniq_b])
    n_batches = np.array([(batch == b).sum() for b in uniq_b], dtype=np.float64)
    X_des = np.hstack([B_des, bcz])

    beta, _, _, _ = np.linalg.lstsq(X_des, M, rcond=None)
    n_b = len(uniq_b)
    grand_mean = (n_batches / n) @ beta[:n_b, :]  # (p,)
    bio_beta = beta[n_b:, :]  # (c, p)

    var_pooled = np.mean((M - X_des @ beta) ** 2, axis=0)
    stand_sd = np.sqrt(np.maximum(var_pooled, 1e-8))
    good_var = var_pooled > 1e-8

    stand_mean = grand_mean[None, :] + bcz @ bio_beta
    s_data = (M - stand_mean) / stand_sd[None, :]

    gamma_star = np.zeros((n_b, p), dtype=np.float64)
    delta_star = np.ones((n_b, p), dtype=np.float64)

    for bi, b in enumerate(uniq_b):
        mask = batch == b
        sb = s_data[mask]
        if sb.shape[0] < 3:
            continue
        g_hat = sb.mean(axis=0)
        d_hat = sb.var(axis=0, ddof=1)
        d_hat = np.maximum(d_hat, 1e-6)

        if good_var.sum() >= 5:
            g_bar = float(np.mean(g_hat[good_var]))
            t2 = float(np.var(g_hat[good_var], ddof=1))
            t2 = max(t2, 1e-6)
            m_d = float(np.mean(d_hat[good_var]))
            s2_d = float(np.var(d_hat[good_var], ddof=1))
            if s2_d > 1e-10 and m_d > 1e-6:
                a_p = (2.0 * s2_d + m_d ** 2) / s2_d
                b_p = (m_d * s2_d + m_d ** 3) / s2_d
                if np.isfinite(a_p) and np.isfinite(b_p) and a_p > 1.05 and b_p > 0:
                    gs, ds = _it_sol(sb, g_hat, d_hat, g_bar, t2, a_p, b_p)
                    gamma_star[bi] = gs
                    delta_star[bi] = ds
                else:
                    gamma_star[bi] = g_hat
                    delta_star[bi] = 1.0
            else:
                gamma_star[bi] = g_hat
                delta_star[bi] = 1.0
        else:
            gamma_star[bi] = g_hat
            delta_star[bi] = 1.0

    return {
        "identity": False,
        "uniq_b": uniq_b,
        "bc_mu": bc_mu,
        "bc_sd": bc_sd,
        "grand_mean": grand_mean,
        "bio_beta": bio_beta,
        "stand_sd": stand_sd,
        "gamma_star": gamma_star,
        "delta_star": delta_star,
        "good_var": good_var,
    }


def apply_combat(M: np.ndarray, batch: np.ndarray, bio_cov: np.ndarray, model: dict) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    if model.get("identity", False):
        return M.copy()
    batch = np.asarray(batch, dtype=int)
    bcz = (np.asarray(bio_cov, dtype=np.float64) - model["bc_mu"]) / model["bc_sd"]
    stand_mean = model["grand_mean"][None, :] + bcz @ model["bio_beta"]
    stand_sd = model["stand_sd"][None, :]
    s_data = (M - stand_mean) / stand_sd
    s_adj = s_data.copy()
    for bi, b in enumerate(model["uniq_b"]):
        mask = batch == b
        if not mask.any():
            continue
        denom = np.sqrt(np.maximum(model["delta_star"][bi], 1e-6))[None, :]
        s_adj[mask] = (s_data[mask] - model["gamma_star"][bi][None, :]) / denom
    out = s_adj * stand_sd + stand_mean
    # Keep near-constant cols untouched
    bad = ~model["good_var"]
    if bad.any():
        out[:, bad] = M[:, bad]
    return out


# ---------------------------------------------------------------------------
# Zero-Leakage ComBat + Bio-OLS CV for PLSC
# ---------------------------------------------------------------------------
def run_cv_combat_plsc(X_raw: np.ndarray, Y_raw: np.ndarray, batch: np.ndarray,
                       bio_cov: np.ndarray, strat_labels: np.ndarray,
                       n_splits: int = 5, n_repeats: int = 40, n_perm_cv: int = 200,
                       ref_V: np.ndarray | None = None, seed: int = SEED) -> dict:
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

    rng = np.random.default_rng(seed)
    n_lv = min(X_raw.shape[1], Y_raw.shape[1])
    # Full covariate matrix for Y residualization (bio + batch)
    Y_cov = np.column_stack([bio_cov, batch.astype(np.float64)])

    def eval_splits(Yr, splits):
        rt = np.empty((len(splits), n_lv), dtype=np.float64)
        vs = np.empty((len(splits), n_lv), dtype=np.float64)
        for i, (tr, te) in enumerate(splits):
            cb = fit_combat(X_raw[tr], batch[tr], bio_cov[tr])
            Xtr_cb = apply_combat(X_raw[tr], batch[tr], bio_cov[tr], cb)
            Xte_cb = apply_combat(X_raw[te], batch[te], bio_cov[te], cb)

            mx = core.fit_deconfound(Xtr_cb, bio_cov[tr])
            Xtr = core.apply_deconfound(Xtr_cb, bio_cov[tr], mx)
            Xte = core.apply_deconfound(Xte_cb, bio_cov[te], mx)

            my = core.fit_deconfound(Yr[tr], Y_cov[tr])
            Ytr = core.apply_deconfound(Yr[tr], Y_cov[tr], my)
            Yte = core.apply_deconfound(Yr[te], Y_cov[te], my)

            R = (Xtr.T @ Ytr) / (len(tr) - 1)
            U, _, Vt = np.linalg.svd(R, full_matrices=False)
            V = Vt.T[:, :n_lv]
            U = U[:, :n_lv]
            lx_te = Xte @ U
            ly_te = Yte @ V
            for k in range(n_lv):
                if np.std(lx_te[:, k]) > 1e-12 and np.std(ly_te[:, k]) > 1e-12:
                    rt[i, k] = stats.pearsonr(lx_te[:, k], ly_te[:, k])[0]
                else:
                    rt[i, k] = 0.0
                if ref_V is not None:
                    vs[i, k] = abs(float(np.dot(V[:, k], ref_V[:, k])))
        return rt, vs

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    r_test, v_sim = eval_splits(Y_raw, list(rskf.split(X_raw, strat_labels)))
    r_rep = r_test.reshape(n_repeats, n_splits, n_lv).mean(axis=1)
    mean_r = r_rep.mean(axis=0)
    sd_r = r_rep.std(axis=0, ddof=1)
    frac_pos = (r_test > 0).mean(axis=0)

    # Permutation null CV
    null_means = np.empty((n_perm_cv, n_lv), dtype=np.float64)
    for pi in range(n_perm_cv):
        perm = rng.permutation(len(Y_raw))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(rng.integers(1_000_000)))
        rtp, _ = eval_splits(Y_raw[perm], list(skf.split(X_raw, strat_labels)))
        null_means[pi] = rtp.mean(axis=0)
    p_cv = (1.0 + np.sum(null_means >= mean_r[None, :], axis=0)) / (n_perm_cv + 1.0)

    return {
        "mean_r": mean_r, "sd_r": sd_r, "frac_pos_folds": frac_pos,
        "p_cv": p_cv, "null_mean_r": null_means.mean(axis=0),
        "v_sim_mean": v_sim.mean(axis=0) if ref_V is not None else None,
        "r_rep": r_rep,
    }


def classify_lv_role(y_labels: list[str], loads: np.ndarray, ci_lo: np.ndarray, ci_hi: np.ndarray) -> str:
    sig = (ci_lo > 0) | (ci_hi < 0)
    pos_l = [y_labels[i] for i in range(len(y_labels)) if sig[i] and loads[i] > 0]
    neg_l = [y_labels[i] for i in range(len(y_labels)) if sig[i] and loads[i] < 0]

    # Check SCID roles
    joined = " ".join(y_labels)
    if "SCID_" in joined:
        adhd_s = [i for i, l in enumerate(y_labels) if "ADHD" in l and sig[i]]
        bp_s = [i for i, l in enumerate(y_labels) if "Bipolar" in l and sig[i]]
        sz_s = [i for i, l in enumerate(y_labels) if "SCHZ" in l and sig[i]]
        if adhd_s and bp_s:
            if np.sign(loads[adhd_s[0]]) == np.sign(loads[bp_s[0]]):
                return "Shared ADHD+BP" if not sz_s else "Transdiag (Mixed)"
            return "ADHD vs Bipolar"
        if sz_s and (adhd_s or bp_s):
            return "Psychosis vs Aff/ADHD"
        return "Specific Dx"

    # Symptom roles
    n_pos, n_neg = len(pos_l), len(neg_l)
    if n_pos >= max(3, int(0.6 * len(y_labels))) and n_neg == 0:
        return "p-factor / Shared"
    if n_neg >= max(3, int(0.6 * len(y_labels))) and n_pos == 0:
        return "p-factor / Shared"
    adhd_v = [loads[i] for i, l in enumerate(y_labels) if any(k in l for k in ("ACDS", "ASRS")) and sig[i]]
    mood_v = [loads[i] for i, l in enumerate(y_labels) if any(k in l for k in ("HAM-D", "YMRS", "BP-II", "Dep/Anx", "Mania")) and sig[i]]
    psy_v = [loads[i] for i, l in enumerate(y_labels) if any(k in l for k in ("Positive", "Negative")) and sig[i]]
    if psy_v and (adhd_v or mood_v):
        if any(np.sign(p) != np.sign(m) for p in psy_v for m in (adhd_v + mood_v)):
            return "Psychosis vs Aff/ADHD"
    if adhd_v and mood_v:
        if np.mean(np.sign(adhd_v)) * np.mean(np.sign(mood_v)) > 0:
            return "Shared ADHD+Mood (p-like)"
        return "ADHD vs Mood/BP"
    if n_pos > 0 and n_neg > 0:
        return "Bipolarity / Diff"
    return "Mixed / Weak"


def main():
    t0 = time.time()
    # Load cohorts & 5 modalities
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    roi_meta_fc = pd.read_csv(os.path.join(DATA_DIR, "roi_metadata.csv"))

    # Align structural dataframe strictly to structural_features order
    pids_st = list(st_npz["participant_ids"])
    pids_md = list(md_npz["participant_ids"])
    assert pids_st == pids_md, "Structural & MIND ID order mismatch!"
    df_st = sc_df.set_index("participant_id").loc[pids_st].reset_index()

    # Align rs-fMRI dataframe strictly to fc_matrices order (merge eTIV/med_lithium too!)
    pids_fc = list(fc_npz["participant_ids"])
    df_fc = sc_df.set_index("participant_id").loc[pids_fc].reset_index()

    # Build extended SCID matrices for both cohorts
    def add_ext_scid(df_in: pd.DataFrame) -> pd.DataFrame:
        sm_df = scid_mod.build_scid_matrices(df_in)
        sm_df["SCID_Cannabis_Other_SUD"] = ((sm_df["SCID_Cannabis_UD"] > 0) | (sm_df["SCID_Other_SUD"] > 0)).astype(int)
        return sm_df

    scid_st = add_ext_scid(df_st)
    scid_fc = add_ext_scid(df_fc)

    # Check zero NaNs in SR8 + CLIN8 for clinical cohorts
    modalities = {
        "rsFC_Net36": {
            "X": fc_npz["fc_net_gsr"].astype(np.float64),
            "df": df_fc, "scid": scid_fc,
            "bio_cols": ["age", "gender_M", "mean_fd"],
            "feat_labels": list(fc_npz["net_pair_labels"]),
            "n_perm_cv": 200, "type": "fmri",
        },
        "rsFC_Par6216": {
            "X": fc_npz["fc_parcel_gsr"].astype(np.float64),
            "df": df_fc, "scid": scid_fc,
            "bio_cols": ["age", "gender_M", "mean_fd"],
            "feat_labels": None,
            "n_perm_cv": 150, "type": "fmri",
        },
        "Morph_150": {
            "X": st_npz["morph_150"].astype(np.float64),
            "df": df_st, "scid": scid_st,
            "bio_cols": ["age", "gender_M", "eTIV_L"],
            "feat_labels": list(st_npz["morph_150_labels"]),
            "n_perm_cv": 200, "type": "t1",
        },
        "MIND_Deg68": {
            "X": md_npz["mind_degree"].astype(np.float64),
            "df": df_st, "scid": scid_st,
            "bio_cols": ["age", "gender_M", "eTIV_L"],
            "feat_labels": [f"MIND_{x}" for x in md_npz["roi_68_labels"]],
            "n_perm_cv": 200, "type": "t1",
        },
        "MIND_Edge2278": {
            "X": md_npz["mind_edges"].astype(np.float64),
            "df": df_st, "scid": scid_st,
            "bio_cols": ["age", "gender_M", "eTIV_L"],
            "feat_labels": None,
            "n_perm_cv": 150, "type": "t1",
        },
    }

    CORE4 = ["SCID_ADHD", "SCID_Bipolar_I", "SCID_Schizoaffective", "SCID_Pure_SCHZ"]
    AB2 = ["SCID_ADHD", "SCID_Bipolar_I"]
    EXT7 = CORE4 + ["SCID_Unipolar_Dep", "SCID_Alcohol_UD", "SCID_Cannabis_Other_SUD"]

    tiers = [
        # (tier_id, tier_name, y_source, y_cols, y_labels, cohort_filter, do_hc_proj)
        ("T1_Core4_All", "Tier1_SCID", "scid", CORE4, ["SCID ADHD", "SCID Bipolar I", "SCID Schizoaff.", "SCID Pure SCHZ"], "all", False),
        ("T1_Core4_Clin", "Tier1_SCID", "scid", CORE4, ["SCID ADHD", "SCID Bipolar I", "SCID Schizoaff.", "SCID Pure SCHZ"], "clin", True),
        ("T1_AB2_HAB", "Tier1_SCID", "scid", AB2, ["SCID ADHD", "SCID Bipolar I"], "hab", False),
        ("T1_AB2_AB", "Tier1_SCID", "scid", AB2, ["SCID ADHD", "SCID Bipolar I"], "ab", True),
        ("T1_Ext7_All", "Tier1_SCID", "scid", EXT7, ["SCID ADHD", "SCID Bipolar I", "SCID Schizoaff.", "SCID Pure SCHZ", "Unipolar Dep", "Alcohol UD", "Cann/Oth SUD"], "all", False),
        ("T2_Clin8", "Tier2_Clinician", "df", CLIN8_COLS, CLIN8_LABELS, "clin", True),
        ("T2_AB6", "Tier2_Clinician", "df", CLIN6_COLS, CLIN6_LABELS, "ab", True),
        ("T3_Clin16", "Tier3_Clin+SR", "df", CLIN8_COLS + SR8_COLS, CLIN8_LABELS + SR8_LABELS, "clin", True),
        ("T3_AB14", "Tier3_Clin+SR", "df", CLIN6_COLS + SR8_COLS, CLIN6_LABELS + SR8_LABELS, "ab", True),
    ]

    bench_rows = []
    load_rows = []
    grp_omni_rows = []
    grp_pair_rows = []
    sens_rows = []
    brain_rows = []
    stored = {}

    for t_id, t_name, y_src, y_cols, y_labels, coh_f, do_hc_proj in tiers:
        print(f"\n==================== {t_id} ({t_name}) ====================")
        for m_name, m_info in modalities.items():
            df_m = m_info["df"]
            scid_m = m_info["scid"]
            X_all = m_info["X"]
            bio_all = df_m[m_info["bio_cols"]].to_numpy(dtype=np.float64)
            batch_all = df_m["scanner_35426"].to_numpy(dtype=int)
            dx_all = df_m["diagnosis"].to_numpy()

            Y_src_df = scid_m if y_src == "scid" else df_m
            Y_all = Y_src_df[y_cols].to_numpy(dtype=np.float64)
            valid_y = ~np.isnan(Y_all).any(axis=1)

            if coh_f == "all":
                mask = valid_y
            elif coh_f == "clin":
                mask = (df_m["is_clinical"].to_numpy() == 1) & valid_y
            elif coh_f == "hab":
                mask = df_m["diagnosis"].isin(["CONTROL", "ADHD", "BIPOLAR"]).to_numpy() & valid_y
            elif coh_f == "ab":
                mask = df_m["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy() & valid_y
            else:
                raise ValueError(coh_f)

            idx = np.flatnonzero(mask)
            idx_hc = np.flatnonzero(df_m["diagnosis"].to_numpy() == "CONTROL")
            X_sub = X_all[idx]
            Y_sub = Y_all[idx]
            bio_sub = bio_all[idx]
            bat_sub = batch_all[idx]
            dx_sub = dx_all[idx]

            # Fit ComBat + bio OLS on full discovery sample
            cb_mod = fit_combat(X_sub, bat_sub, bio_sub)
            X_cb = apply_combat(X_sub, bat_sub, bio_sub, cb_mod)
            mx = core.fit_deconfound(X_cb, bio_sub)
            X_d = core.apply_deconfound(X_cb, bio_sub, mx)

            Y_cov = np.column_stack([bio_sub, bat_sub.astype(np.float64)])
            my = core.fit_deconfound(Y_sub, Y_cov)
            Y_d = core.apply_deconfound(Y_sub, Y_cov, my)

            res = core.run_plsc(X_d, Y_d, n_perm=5000, n_boot=1000, stratify_labels=dx_sub, seed=SEED)
            cv = run_cv_combat_plsc(
                X_sub, Y_sub, bat_sub, bio_sub, dx_sub,
                n_splits=5, n_repeats=40, n_perm_cv=m_info["n_perm_cv"],
                ref_V=res["V"], seed=SEED,
            )

            # Out-of-sample CONTROL projection if applicable
            X_hc_d = None
            if do_hc_proj:
                X_hc_cb = apply_combat(X_all[idx_hc], batch_all[idx_hc], bio_all[idx_hc], cb_mod)
                X_hc_d = core.apply_deconfound(X_hc_cb, bio_all[idx_hc], mx)

            key = f"{t_id}__{m_name}"
            n_show = min(res["n_lv"], 3)
            lv_msgs = []
            for k in range(n_show):
                role = classify_lv_role(y_labels, res["load_y_lx"][:, k],
                                        res["ci_load_y_lx_lo"][:, k], res["ci_load_y_lx_hi"][:, k])
                bench_rows.append({
                    "tier": t_name, "config": t_id, "modality": m_name,
                    "n_subj": len(idx), "n_x": X_sub.shape[1], "n_y": len(y_cols),
                    "LV": f"LV{k+1}", "cov_exp_pct": 100.0 * res["cov_exp"][k],
                    "p_perm": res["p_perm"][k], "r_insample": res["r_in"][k],
                    "cv_mean_r": cv["mean_r"][k], "cv_sd_r": cv["sd_r"][k],
                    "cv_frac_pos": cv["frac_pos_folds"][k], "cv_p_perm": cv["p_cv"][k],
                    "role": role,
                })
                if k < 2:
                    lv_msgs.append(f"LV{k+1}: p={res['p_perm'][k]:.3f}, cv={cv['mean_r'][k]:+.2f}(p={cv['p_cv'][k]:.3f}) [{role}]")

                # Detailed diagnostics for significant or trend-significant LVs (p_perm < 0.05 or cv_p_perm < 0.05)
                if res["p_perm"][k] < 0.05 or cv["p_cv"][k] < 0.05:
                    for j, yl in enumerate(y_labels):
                        load_rows.append({
                            "tier": t_name, "config": t_id, "modality": m_name, "LV": f"LV{k+1}",
                            "y_label": yl, "V": res["V"][j, k],
                            "r_Y_Lx": res["load_y_lx"][j, k],
                            "ci_lo": res["ci_load_y_lx_lo"][j, k],
                            "ci_hi": res["ci_load_y_lx_hi"][j, k],
                        })

                    # 5-group SCID comparison (incl. HC projection when clinical-only)
                    if do_hc_proj and X_hc_d is not None:
                        comb_df = pd.concat([df_m.iloc[idx], df_m.iloc[idx_hc]], ignore_index=True)
                        lx_comb = np.concatenate([res["Lx"][:, k], X_hc_d @ res["U"][:, k]])
                    else:
                        comb_df = df_m.iloc[idx].reset_index(drop=True)
                        lx_comb = res["Lx"][:, k].copy()
                    comb_df["lx_z"] = lx_comb / (np.std(res["Lx"][:, k], ddof=1) + 1e-12)

                    present_g = [g for g in GROUP5_ORDER if (comb_df["scid_group5"] == g).sum() >= 3]
                    gvals = [comb_df.loc[comb_df["scid_group5"] == g, "lx_z"].to_numpy() for g in present_g]
                    f_st, p_an = stats.f_oneway(*gvals)
                    omni = {"config": t_id, "modality": m_name, "LV": f"LV{k+1}", "anova_F": f_st, "anova_p": p_an}
                    for g in GROUP5_ORDER:
                        sub_g = comb_df.loc[comb_df["scid_group5"] == g, "lx_z"]
                        omni[f"{g}_mean"] = float(sub_g.mean()) if len(sub_g) > 0 else np.nan
                        omni[f"{g}_sd"] = float(sub_g.std(ddof=1)) if len(sub_g) > 1 else np.nan
                    grp_omni_rows.append(omni)

                    tmp_p, pvs = [], []
                    for gi in range(len(present_g)):
                        for gj in range(gi + 1, len(present_g)):
                            g1, g2 = present_g[gi], present_g[gj]
                            v1, v2 = gvals[gi], gvals[gj]
                            ts, pv = stats.ttest_ind(v1, v2, equal_var=False)
                            tmp_p.append({
                                "config": t_id, "modality": m_name, "LV": f"LV{k+1}",
                                "group1": g1, "group2": g2,
                                "cohens_d": core.cohens_d(v2, v1), "t": float(ts), "p_uncorr": float(pv),
                            })
                            pvs.append(pv)
                    if pvs:
                        _, pfdr, _, _ = multipletests(pvs, method="fdr_bh")
                        for rp, pf in zip(tmp_p, pfdr):
                            rp["p_fdr"] = float(pf)
                            grp_pair_rows.append(rp)

                    # Scanner check in CONTROL + Medication/Lithium + Unmedicated sensitivity
                    hc_sub = comb_df[comb_df["diagnosis"] == "CONTROL"]
                    hc_scan_p = np.nan
                    if len(hc_sub) >= 10 and hc_sub["scanner_35426"].nunique() == 2:
                        _, hc_scan_p = stats.ttest_ind(
                            hc_sub.loc[hc_sub["scanner_35426"] == 0, "lx_z"],
                            hc_sub.loc[hc_sub["scanner_35426"] == 1, "lx_z"],
                            equal_var=False,
                        )
                    sub_d = df_m.iloc[idx].reset_index(drop=True)
                    sub_d["lx"] = res["Lx"][:, k]
                    sub_d["ly"] = res["Ly"][:, k]
                    med_cols = ["med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "med_stimulant", "med_lithium"]
                    rm_x = sm.OLS(sub_d["ly"].to_numpy(), sm.add_constant(sub_d[med_cols].to_numpy())).fit().resid
                    rm_y = sm.OLS(sub_d["lx"].to_numpy(), sm.add_constant(sub_d[med_cols].to_numpy())).fit().resid
                    pr_m, pp_m = stats.pearsonr(rm_x, rm_y)
                    unm = sub_d[sub_d["med_any_psychotropic"] == 0]
                    r_unm, p_unm = stats.pearsonr(unm["ly"], unm["lx"]) if len(unm) >= 10 else (np.nan, np.nan)
                    s0 = sub_d[sub_d["scanner_35426"] == 0]
                    s1 = sub_d[sub_d["scanner_35426"] == 1]
                    r_s0 = stats.pearsonr(s0["ly"], s0["lx"])[0] if len(s0) >= 10 else np.nan
                    r_s1 = stats.pearsonr(s1["ly"], s1["lx"])[0] if len(s1) >= 10 else np.nan
                    sens_rows.append({
                        "config": t_id, "modality": m_name, "LV": f"LV{k+1}",
                        "r_raw": res["r_in"][k], "partial_r_med_li": pr_m, "partial_p_med_li": pp_m,
                        "unmed_N": len(unm), "unmed_r": r_unm, "unmed_p": p_unm,
                        "r_scan35343": r_s0, "r_scan35426": r_s1, "hc_scanner_p": hc_scan_p,
                    })

                    # Save top brain features (BSR)
                    bx = res["bsr_X"][:, k]
                    flabs = m_info["feat_labels"]
                    top_i = np.argsort(np.abs(bx))[::-1][:20]
                    for rk, fi in enumerate(top_i, start=1):
                        if flabs is not None:
                            fname_s = flabs[fi]
                        elif m_name == "MIND_Edge2278":
                            r68 = md_npz["roi_68_labels"]
                            fname_s = f"{r68[md_npz['edge_i'][fi]]}--{r68[md_npz['edge_j'][fi]]}"
                        else:
                            iu = np.triu_indices(112, k=1)
                            fname_s = f"{roi_meta_fc.loc[iu[0][fi], 'roi_name']}--{roi_meta_fc.loc[iu[1][fi], 'roi_name']}"
                        brain_rows.append({
                            "config": t_id, "modality": m_name, "LV": f"LV{k+1}",
                            "rank": rk, "feature": fname_s, "U": float(res["U"][fi, k]), "BSR": float(bx[fi]),
                        })

            print(f"  {m_name:14s} (N={len(idx):3d}) | " + " || ".join(lv_msgs))
            # Store compact results (drop huge boot arrays; keep U, V, Lx, Ly, bsr_X, loadings, CIs, cv)
            stored[key] = {
                "tier": t_name, "config": t_id, "modality": m_name,
                "y_labels": y_labels, "idx": idx, "idx_hc": idx_hc if do_hc_proj else None,
                "p_perm": res["p_perm"], "cov_exp": res["cov_exp"], "r_in": res["r_in"],
                "U": res["U"][:, :3].astype(np.float32), "V": res["V"][:, :3],
                "bsr_X": res["bsr_X"][:, :3].astype(np.float32),
                "Lx": res["Lx"][:, :3], "Ly": res["Ly"][:, :3],
                "Lx_hc": (X_hc_d @ res["U"][:, :3]) if (do_hc_proj and X_hc_d is not None) else None,
                "load_y_lx": res["load_y_lx"][:, :3],
                "ci_lo": res["ci_load_y_lx_lo"][:, :3],
                "ci_hi": res["ci_load_y_lx_hi"][:, :3],
                "cv_mean_r": cv["mean_r"][:3], "cv_sd_r": cv["sd_r"][:3],
                "cv_frac_pos": cv["frac_pos_folds"][:3], "cv_p_perm": cv["p_cv"][:3],
                "cv_r_rep": cv["r_rep"][:, :3],
            }

    bench_df = pd.DataFrame(bench_rows)
    load_df = pd.DataFrame(load_rows)
    omni_df = pd.DataFrame(grp_omni_rows)
    pair_df = pd.DataFrame(grp_pair_rows)
    sens_df = pd.DataFrame(sens_rows)
    brain_df = pd.DataFrame(brain_rows)

    bench_df.to_csv(os.path.join(U_TABLES, "master_3tier_benchmark.csv"), index=False)
    load_df.to_csv(os.path.join(U_TABLES, "significant_lv_loadings.csv"), index=False)
    omni_df.to_csv(os.path.join(U_TABLES, "significant_lv_group5_stats.csv"), index=False)
    pair_df.to_csv(os.path.join(U_TABLES, "significant_lv_group5_pairwise_fdr.csv"), index=False)
    sens_df.to_csv(os.path.join(U_TABLES, "significant_lv_sensitivity.csv"), index=False)
    brain_df.to_csv(os.path.join(U_TABLES, "significant_lv_brain_regions.csv"), index=False)

    with open(os.path.join(U_DATA, "unified_3tier_results.pkl"), "wb") as f:
        pickle.dump({
            "stored": stored, "bench_df": bench_df, "load_df": load_df,
            "omni_df": omni_df, "pair_df": pair_df, "sens_df": sens_df, "brain_df": brain_df,
        }, f)

    print("\n================ GOLD HITS (p_perm < 0.05 AND cv_p_perm < 0.05) ================")
    gold = bench_df[(bench_df["p_perm"] < 0.05) & (bench_df["cv_p_perm"] < 0.05)].sort_values(["tier", "cv_p_perm", "p_perm"])
    print(f"Total GOLD LVs passing BOTH permutation & 40x5 CV (p<0.05): {len(gold)}")
    print(gold[["tier", "config", "modality", "LV", "cov_exp_pct", "p_perm", "cv_mean_r", "cv_p_perm", "role"]].round(4).to_string(index=False))

    print("\n================ ComBat CONTROL SCANNER CHECK (ALL SIG LVs) ================")
    if len(sens_df) > 0:
        n_clean = int((sens_df["hc_scanner_p"].dropna() > 0.05).sum())
        n_tot = int(sens_df["hc_scanner_p"].notna().sum())
        print(f"CONTROL residual scanner p>0.05 after ComBat: {n_clean}/{n_tot}")
        bad = sens_df[sens_df["hc_scanner_p"] <= 0.05]
        if len(bad) > 0:
            print("Remaining HC scanner p<=0.05:\n", bad[["config", "modality", "LV", "hc_scanner_p"]].round(4).to_string(index=False))

    print(f"\nUNIFIED 3-TIER x 5-MODALITY PIPELINE COMPLETE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
