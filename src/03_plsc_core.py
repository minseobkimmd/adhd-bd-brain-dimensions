"""Step 3: Behavioral PLSC (Network-level & Parcel-level) on Clinical Discovery Cohort
(ADHD + BIPOLAR + SCHZ, N=98) with 5,000 permutations, 1,000 stratified bootstraps,
50x5 repeated stratified CV (+ permutation null CV), out-of-sample CONTROL projection
(N=101) with 5-group SCID stratification, and 5 mandatory sensitivity/benchmark analyses:
  S1: Medication classes & unmedicated subgroup check
  S2: Global Signal Regression (+GSR) sensitivity
  S3: ADHD + BIPOLAR only (excluding SCHZ)
  S4: Comorbidity / clinical state (MDD lifetime, SUD lifetime, BP active episode)
  S5: Track A Benchmark (all 4 groups N=199 & CONTROL+ADHD+BIPOLAR N=172 with self-reports)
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
from scipy import stats, linalg
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
TABLE_DIR = os.path.join(BASE_DIR, "analysis", "tables")

SEED = 42
COVARS = ["age", "gender_M", "scanner_35426", "mean_fd"]

PRIMARY_Y_COLS = [
    "adult_attention",
    "adult_hyperactivity",
    "ymrs_score",
    "hamd_17",
    "bprs_positive",
    "bprs_negative",
    "bprs_mania",
    "bprs_depanx",
]

PRIMARY_Y_LABELS = [
    "ACDS Attention",
    "ACDS Hyperactivity",
    "YMRS Mania",
    "HAM-D 17 Depression",
    "BPRS Positive",
    "BPRS Negative",
    "BPRS Mania",
    "BPRS Dep/Anx",
]

TRACKA_Y_COLS = [
    "asrs_score",
    "bipollarii_mood",
    "bipollarii_energy",
    "chaphypo_total",
    "bis_2attimp",
    "bis_2motimp",
    "bis_2npimp",
    "hopkins_depression",
    "hopkins_anxiety",
    "hopkins_globalseverity",
]

TRACKA_Y_LABELS = [
    "ASRS ADHD",
    "Bipolar-II Mood",
    "Bipolar-II Energy",
    "ChapHyp Hypomania",
    "BIS Attentional",
    "BIS Motor",
    "BIS Non-planning",
    "Hopkins Depression",
    "Hopkins Anxiety",
    "Hopkins GSI",
]

GROUP5_ORDER = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]


# ---------------------------------------------------------------------------
# Core Linear Algebra Helpers
# ---------------------------------------------------------------------------
def fit_deconfound(M: np.ndarray, C: np.ndarray) -> dict:
    """Fit OLS nuisance regression (with intercept) and z-scoring on training data."""
    M = np.asarray(M, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    # Standardize covariates using train mean/std for numerical stability
    c_mean = C.mean(axis=0)
    c_std = C.std(axis=0, ddof=1)
    c_std = np.where(c_std < 1e-10, 1.0, c_std)
    Cz = (C - c_mean) / c_std
    X_des = np.column_stack([np.ones(len(Cz)), Cz])
    beta, _, _, _ = np.linalg.lstsq(X_des, M, rcond=None)
    resid = M - X_des @ beta
    r_mean = resid.mean(axis=0)
    r_std = resid.std(axis=0, ddof=1)
    r_std = np.where(r_std < 1e-10, 1.0, r_std)
    return {
        "c_mean": c_mean,
        "c_std": c_std,
        "beta": beta,
        "r_mean": r_mean,
        "r_std": r_std,
    }


def apply_deconfound(M: np.ndarray, C: np.ndarray, model: dict) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    Cz = (C - model["c_mean"]) / model["c_std"]
    X_des = np.column_stack([np.ones(len(Cz)), Cz])
    resid = M - X_des @ model["beta"]
    return (resid - model["r_mean"]) / model["r_std"]


def col_corr(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    Ac = A - A.mean(axis=0, keepdims=True)
    bc = b - b.mean()
    denom = np.sqrt(np.sum(Ac ** 2, axis=0) * np.sum(bc ** 2))
    return np.divide(bc @ Ac, denom, out=np.zeros(A.shape[1]), where=denom > 1e-12)


def mat_corr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Correlation of each column of A (n, pa) with each column of B (n, pb) -> (pa, pb)."""
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)
    An = np.linalg.norm(Ac, axis=0, keepdims=True)
    Bn = np.linalg.norm(Bc, axis=0, keepdims=True)
    An = np.where(An < 1e-12, 1.0, An)
    Bn = np.where(Bn < 1e-12, 1.0, Bn)
    return (Ac / An).T @ (Bc / Bn)


def orient_svd(U: np.ndarray, V: np.ndarray, X: np.ndarray, Y: np.ndarray):
    """Orient each LV so its maximum-magnitude Y-loading is positive."""
    Ly = Y @ V
    n_lv = V.shape[1]
    for k in range(n_lv):
        load = col_corr(Y, Ly[:, k])
        idx_max = int(np.argmax(np.abs(load)))
        if load[idx_max] < 0:
            U[:, k] = -U[:, k]
            V[:, k] = -V[:, k]
    return U, V


def run_plsc(
    X: np.ndarray,
    Y: np.ndarray,
    n_perm: int = 5000,
    n_boot: int = 1000,
    stratify_labels: np.ndarray | None = None,
    seed: int = SEED,
) -> dict:
    """Behavioral PLSC with permutation test (singular values) and stratified Procrustes bootstrap."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    q = Y.shape[1]
    n_lv = min(n - 1, p, q)

    R = (X.T @ Y) / (n - 1)  # (p, q)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    V = Vt.T
    U, V = orient_svd(U[:, :n_lv].copy(), V[:, :n_lv].copy(), X, Y)
    s = s[:n_lv]

    cov_exp = (s ** 2) / np.sum(s ** 2)
    Lx = X @ U
    Ly = Y @ V
    r_in = np.array([stats.pearsonr(Lx[:, k], Ly[:, k])[0] for k in range(n_lv)])
    load_y_lx = mat_corr(Y, Lx)  # (q, n_lv)
    load_y_ly = mat_corr(Y, Ly)  # (q, n_lv)

    # Fast exact permutation test via eigenvalues of R_perm^T R_perm (q x q)
    s_perm = np.empty((n_perm, n_lv), dtype=np.float64)
    # Pre-scale X once so R_perm = (X^T @ Y_perm) / (n-1)
    Xt = X.T / (n - 1)  # (p, n)
    # Note: for large p, use XXt = (X @ X.T) / (n-1)^2 (n x n)! Exact & much faster when p >> n!
    use_gram = p > n
    if use_gram:
        K = (X @ X.T) / ((n - 1) ** 2)  # (n, n)
        for i in range(n_perm):
            Yp = Y[rng.permutation(n)]
            G = Yp.T @ (K @ Yp)  # (q, q)
            evals = np.linalg.eigvalsh(G)[::-1][:n_lv]
            s_perm[i] = np.sqrt(np.maximum(evals, 0.0))
    else:
        for i in range(n_perm):
            Yp = Y[rng.permutation(n)]
            Rp = Xt @ Yp
            G = Rp.T @ Rp
            evals = np.linalg.eigvalsh(G)[::-1][:n_lv]
            s_perm[i] = np.sqrt(np.maximum(evals, 0.0))

    p_perm = (1.0 + np.sum(s_perm >= s[None, :], axis=0)) / (n_perm + 1.0)

    # Stratified bootstrap with orthogonal Procrustes alignment on V
    if stratify_labels is not None:
        uniq = np.unique(stratify_labels)
        strata = [np.flatnonzero(stratify_labels == u) for u in uniq]
    else:
        strata = [np.arange(n)]

    U_boot = np.empty((n_boot, p, n_lv), dtype=np.float32) if p <= 7000 else None
    V_boot = np.empty((n_boot, q, n_lv), dtype=np.float64)
    Ly_lx_boot = np.empty((n_boot, q, n_lv), dtype=np.float64)
    Ly_ly_boot = np.empty((n_boot, q, n_lv), dtype=np.float64)

    for b in range(n_boot):
        idx = np.concatenate([rng.choice(st, size=len(st), replace=True) for st in strata])
        Xb = X[idx]
        Yb = Y[idx]
        # Re-center inside bootstrap sample (keeps scale stable)
        Xb = Xb - Xb.mean(axis=0, keepdims=True)
        Yb = Yb - Yb.mean(axis=0, keepdims=True)
        Rb = (Xb.T @ Yb) / (n - 1)
        Ub, _, Vtb = np.linalg.svd(Rb, full_matrices=False)
        Vb = Vtb.T[:, :n_lv]
        Ub = Ub[:, :n_lv]
        rot, _ = linalg.orthogonal_procrustes(Vb, V)
        Vb_al = Vb @ rot
        Ub_al = Ub @ rot

        if U_boot is not None:
            U_boot[b] = Ub_al.astype(np.float32)
        V_boot[b] = Vb_al
        Lx_b = Xb @ Ub_al
        Ly_b = Yb @ Vb_al
        Ly_lx_boot[b] = mat_corr(Yb, Lx_b)
        Ly_ly_boot[b] = mat_corr(Yb, Ly_b)

    se_U = U_boot.std(axis=0, ddof=1).astype(np.float64)
    bsr_X = np.divide(U, se_U, out=np.zeros_like(U), where=se_U > 1e-12)
    se_V = V_boot.std(axis=0, ddof=1)
    bsr_Y = np.divide(V, se_V, out=np.zeros_like(V), where=se_V > 1e-12)

    ci_V = np.percentile(V_boot, [2.5, 97.5], axis=0)
    ci_load_y_lx = np.percentile(Ly_lx_boot, [2.5, 97.5], axis=0)
    ci_load_y_ly = np.percentile(Ly_ly_boot, [2.5, 97.5], axis=0)

    # Also compute p_perm_null_mean for reporting
    return {
        "n_subj": n,
        "n_x": p,
        "n_y": q,
        "n_lv": n_lv,
        "s": s,
        "cov_exp": cov_exp,
        "p_perm": p_perm,
        "s_perm_95": np.percentile(s_perm, 95, axis=0),
        "r_in": r_in,
        "U": U,
        "V": V,
        "Lx": Lx,
        "Ly": Ly,
        "bsr_X": bsr_X,
        "bsr_Y": bsr_Y,
        "se_U": se_U,
        "ci_V_lo": ci_V[0],
        "ci_V_hi": ci_V[1],
        "load_y_lx": load_y_lx,
        "ci_load_y_lx_lo": ci_load_y_lx[0],
        "ci_load_y_lx_hi": ci_load_y_lx[1],
        "load_y_ly": load_y_ly,
        "ci_load_y_ly_lo": ci_load_y_ly[0],
        "ci_load_y_ly_hi": ci_load_y_ly[1],
    }


def _cv_single_pass(
    X_raw: np.ndarray,
    Y_raw: np.ndarray,
    C: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_lv: int,
    pca_var: float | None = None,
    ref_V: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CV across given splits; returns test-fold r (n_splits, n_lv) and sign-aligned V stability."""
    n_splits = len(splits)
    r_test = np.empty((n_splits, n_lv), dtype=np.float64)
    v_sim = np.empty((n_splits, n_lv), dtype=np.float64) if ref_V is not None else np.zeros((n_splits, n_lv))

    for i, (tr, te) in enumerate(splits):
        mx = fit_deconfound(X_raw[tr], C[tr])
        my = fit_deconfound(Y_raw[tr], C[tr])
        Xtr = apply_deconfound(X_raw[tr], C[tr], mx)
        Xte = apply_deconfound(X_raw[te], C[te], mx)
        Ytr = apply_deconfound(Y_raw[tr], C[tr], my)
        Yte = apply_deconfound(Y_raw[te], C[te], my)

        if pca_var is not None:
            pca = PCA(n_components=pca_var, svd_solver="full")
            Xtr_m = pca.fit_transform(Xtr)
            Xte_m = pca.transform(Xte)
        else:
            Xtr_m, Xte_m = Xtr, Xte

        R = (Xtr_m.T @ Ytr) / (len(tr) - 1)
        U, _, Vt = np.linalg.svd(R, full_matrices=False)
        V = Vt.T[:, :n_lv]
        U = U[:, :n_lv]

        lx_te = Xte_m @ U
        ly_te = Yte @ V
        for k in range(n_lv):
            if np.std(lx_te[:, k]) > 1e-12 and np.std(ly_te[:, k]) > 1e-12:
                r_test[i, k] = stats.pearsonr(lx_te[:, k], ly_te[:, k])[0]
            else:
                r_test[i, k] = 0.0
            if ref_V is not None:
                v_sim[i, k] = abs(float(np.dot(V[:, k], ref_V[:, k])))
    return r_test, v_sim


def run_cv_plsc(
    X_raw: np.ndarray,
    Y_raw: np.ndarray,
    C: np.ndarray,
    stratify_labels: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 50,
    pca_var: float | None = None,
    n_perm_cv: int = 250,
    ref_V: np.ndarray | None = None,
    seed: int = SEED,
) -> dict:
    """Repeated stratified k-fold CV strictly fitting deconfounding (+optional PCA) inside train folds."""
    rng = np.random.default_rng(seed)
    n_lv = min(X_raw.shape[1], Y_raw.shape[1])

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = list(rskf.split(X_raw, stratify_labels))
    r_test, v_sim = _cv_single_pass(X_raw, Y_raw, C, splits, n_lv, pca_var=pca_var, ref_V=ref_V)

    # Reshape to (n_repeats, n_splits, n_lv) and average per repeat
    r_rep = r_test.reshape(n_repeats, n_splits, n_lv).mean(axis=1)
    mean_r = r_rep.mean(axis=0)
    sd_r = r_rep.std(axis=0, ddof=1)
    median_r = np.median(r_rep, axis=0)
    frac_pos = (r_test > 0).mean(axis=0)

    # Permutation null CV (one 5-fold CV per permutation, faster & unbiased for mean r across folds)
    null_means = np.empty((n_perm_cv, n_lv), dtype=np.float64)
    for p_i in range(n_perm_cv):
        perm = rng.permutation(len(Y_raw))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(rng.integers(1_000_000)))
        sp = list(skf.split(X_raw, stratify_labels))
        rt_p, _ = _cv_single_pass(X_raw, Y_raw[perm], C, sp, n_lv, pca_var=pca_var, ref_V=None)
        null_means[p_i] = rt_p.mean(axis=0)

    p_cv = (1.0 + np.sum(null_means >= mean_r[None, :], axis=0)) / (n_perm_cv + 1.0)
    # Also one-sample t-test across folds just for reference? Keep permutation p_cv as primary!
    return {
        "mean_r": mean_r,
        "sd_r": sd_r,
        "median_r": median_r,
        "frac_pos_folds": frac_pos,
        "null_mean_r": null_means.mean(axis=0),
        "null_95_r": np.percentile(null_means, 95, axis=0),
        "p_cv": p_cv,
        "v_sim_mean": v_sim.mean(axis=0) if ref_V is not None else None,
        "r_rep": r_rep,
        "pca_var": pca_var,
    }


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sa, sb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = np.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / sp) if sp > 1e-12 else 0.0


def analyze_group_scores(scores_df: pd.DataFrame, score_cols: list[str], label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Omnibus ANOVA/Kruskal + all pairwise Welch t-tests with BH-FDR across 5 SCID groups."""
    omni_rows = []
    pair_rows = []
    for sc in score_cols:
        groups_vals = [scores_df.loc[scores_df["scid_group5"] == g, sc].to_numpy() for g in GROUP5_ORDER]
        f_stat, p_anova = stats.f_oneway(*groups_vals)
        h_stat, p_kw = stats.kruskal(*groups_vals)
        row = {
            "model": label,
            "lv": sc,
            "anova_F": f_stat,
            "anova_p": p_anova,
            "kruskal_H": h_stat,
            "kruskal_p": p_kw,
        }
        for g, vals in zip(GROUP5_ORDER, groups_vals):
            row[f"{g}_mean"] = float(np.mean(vals))
            row[f"{g}_sd"] = float(np.std(vals, ddof=1))
        omni_rows.append(row)

        pvals = []
        tmp = []
        for i in range(len(GROUP5_ORDER)):
            for j in range(i + 1, len(GROUP5_ORDER)):
                g1, g2 = GROUP5_ORDER[i], GROUP5_ORDER[j]
                v1, v2 = groups_vals[i], groups_vals[j]
                t_stat, p_val = stats.ttest_ind(v1, v2, equal_var=False)
                d_val = cohens_d(v2, v1)  # g2 - g1
                tmp.append({
                    "model": label,
                    "lv": sc,
                    "group1": g1,
                    "group2": g2,
                    "diff_mean": float(np.mean(v2) - np.mean(v1)),
                    "cohens_d": d_val,
                    "t_welch": float(t_stat),
                    "p_uncorr": float(p_val),
                })
                pvals.append(p_val)
        _, p_fdr, _, _ = multipletests(pvals, method="fdr_bh")
        for r, pf in zip(tmp, p_fdr):
            r["p_fdr"] = float(pf)
            pair_rows.append(r)

    return pd.DataFrame(omni_rows), pd.DataFrame(pair_rows)


def summary_table(plsc_res: dict, cv_res: dict, model_name: str, cv_pca_res: dict | None = None) -> pd.DataFrame:
    rows = []
    for k in range(plsc_res["n_lv"]):
        r = {
            "model": model_name,
            "LV": f"LV{k+1}",
            "singular_value": plsc_res["s"][k],
            "cov_exp_pct": 100.0 * plsc_res["cov_exp"][k],
            "p_perm": plsc_res["p_perm"][k],
            "r_insample": plsc_res["r_in"][k],
            "cv_mean_r": cv_res["mean_r"][k],
            "cv_sd_r": cv_res["sd_r"][k],
            "cv_frac_pos": cv_res["frac_pos_folds"][k],
            "cv_p_perm": cv_res["p_cv"][k],
            "cv_v_sim": cv_res["v_sim_mean"][k] if cv_res["v_sim_mean"] is not None else np.nan,
        }
        if cv_pca_res is not None:
            r["cv_pca_mean_r"] = cv_pca_res["mean_r"][k]
            r["cv_pca_p_perm"] = cv_pca_res["p_cv"][k]
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    cohort = pd.read_csv(os.path.join(DATA_DIR, "cohort_master.csv"))
    fc_data = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    pids_fc = list(fc_data["participant_ids"])
    net_pair_labels = list(fc_data["net_pair_labels"])
    network_order = list(fc_data["network_order"])
    roi_meta = pd.read_csv(os.path.join(DATA_DIR, "roi_metadata.csv"))

    # Align cohort strictly to FC participant order
    qc = cohort.set_index("participant_id").loc[pids_fc].reset_index()
    assert len(qc) == len(pids_fc)
    assert qc["qc_pass"].all()

    idx_clin = np.flatnonzero(qc["is_clinical"].to_numpy() == 1)
    idx_hc = np.flatnonzero(qc["diagnosis"].to_numpy() == "CONTROL")
    idx_ab = np.flatnonzero(qc["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy())
    idx_hab = np.flatnonzero(qc["diagnosis"].isin(["CONTROL", "ADHD", "BIPOLAR"]).to_numpy())

    print(f"Loaded FC for N={len(qc)} | Clinical={len(idx_clin)} | CONTROL={len(idx_hc)} | ADHD+BP={len(idx_ab)} | HC+ADHD+BP={len(idx_hab)}")

    C_all = qc[COVARS].to_numpy(dtype=np.float64)
    dx_all = qc["diagnosis"].to_numpy()

    # Clinical matrices
    C_clin = C_all[idx_clin]
    dx_clin = dx_all[idx_clin]
    Y_clin_raw = qc.iloc[idx_clin][PRIMARY_Y_COLS].to_numpy(dtype=np.float64)
    X_net_clin_raw = fc_data["fc_net_nogsr"][idx_clin].astype(np.float64)
    X_par_clin_raw = fc_data["fc_parcel_nogsr"][idx_clin].astype(np.float64)

    # Fit deconfounding strictly on clinical sample & apply to clinical + CONTROL
    mx_net = fit_deconfound(X_net_clin_raw, C_clin)
    mx_par = fit_deconfound(X_par_clin_raw, C_clin)
    my_clin = fit_deconfound(Y_clin_raw, C_clin)

    X_net_clin = apply_deconfound(X_net_clin_raw, C_clin, mx_net)
    X_par_clin = apply_deconfound(X_par_clin_raw, C_clin, mx_par)
    Y_clin = apply_deconfound(Y_clin_raw, C_clin, my_clin)

    X_net_hc_proj = apply_deconfound(fc_data["fc_net_nogsr"][idx_hc].astype(np.float64), C_all[idx_hc], mx_net)
    X_par_hc_proj = apply_deconfound(fc_data["fc_parcel_nogsr"][idx_hc].astype(np.float64), C_all[idx_hc], mx_par)

    # ------------------------------------------------------------------
    # MODEL 1: Network-level PLSC (36 FC x 8 clinical symptoms, N=98)
    # ------------------------------------------------------------------
    print("\n=== MODEL 1: Network-level PLSC (Clinical N=98, 36 x 8) ===")
    m1_res = run_plsc(X_net_clin, Y_clin, n_perm=5000, n_boot=1000, stratify_labels=dx_clin, seed=SEED)
    m1_cv = run_cv_plsc(X_net_clin_raw, Y_clin_raw, C_clin, dx_clin, n_splits=5, n_repeats=50, pca_var=None, n_perm_cv=300, ref_V=m1_res["V"], seed=SEED)
    m1_sum = summary_table(m1_res, m1_cv, "TrackB_Network")
    print(m1_sum.to_string(index=False))

    # ------------------------------------------------------------------
    # MODEL 2: Parcel-level PLSC (6216 FC x 8 clinical symptoms, N=98)
    # ------------------------------------------------------------------
    print("\n=== MODEL 2: Parcel-level PLSC (Clinical N=98, 6216 x 8) ===")
    m2_res = run_plsc(X_par_clin, Y_clin, n_perm=5000, n_boot=1000, stratify_labels=dx_clin, seed=SEED)
    m2_cv = run_cv_plsc(X_par_clin_raw, Y_clin_raw, C_clin, dx_clin, n_splits=5, n_repeats=50, pca_var=None, n_perm_cv=200, ref_V=m2_res["V"], seed=SEED)
    m2_cv_pca = run_cv_plsc(X_par_clin_raw, Y_clin_raw, C_clin, dx_clin, n_splits=5, n_repeats=50, pca_var=0.80, n_perm_cv=200, ref_V=m2_res["V"], seed=SEED)
    m2_sum = summary_table(m2_res, m2_cv, "TrackB_Parcel", cv_pca_res=m2_cv_pca)
    print(m2_sum.to_string(index=False))

    # Also print top reliable Y loadings for LV1..LV3 in both models
    for name, res in [("Model1_Network", m1_res), ("Model2_Parcel", m2_res)]:
        print(f"\n-- {name} Symptom Loadings corr(Y, Lx) & p_perm --")
        for k in range(3):
            print(f"  LV{k+1} (cov={100*res['cov_exp'][k]:.1f}%, p_perm={res['p_perm'][k]:.4f}, r_in={res['r_in'][k]:.3f}):")
            for j, lab in enumerate(PRIMARY_Y_LABELS):
                print(f"    {lab:22s}: r={res['load_y_lx'][j,k]:+.3f} [{res['ci_load_y_lx_lo'][j,k]:+.3f}, {res['ci_load_y_lx_hi'][j,k]:+.3f}] | V={res['V'][j,k]:+.3f} (BSR={res['bsr_Y'][j,k]:+.2f})")

    # ------------------------------------------------------------------
    # Out-of-sample CONTROL Projection & 5-group SCID comparison
    # ------------------------------------------------------------------
    n_show = 4
    scores_all = qc.iloc[np.concatenate([idx_clin, idx_hc])].copy().reset_index(drop=True)
    # Build aligned score columns (z-scored relative to CONTROL mean/sd for easy normative interpretation? Wait: keep raw and z_vs_HC!)
    lx_m1_all = np.vstack([m1_res["Lx"][:, :n_show], X_net_hc_proj @ m1_res["U"][:, :n_show]])
    lx_m2_all = np.vstack([m2_res["Lx"][:, :n_show], X_par_hc_proj @ m2_res["U"][:, :n_show]])
    ly_m1_clin = m1_res["Ly"][:, :n_show]
    ly_m2_clin = m2_res["Ly"][:, :n_show]

    # Standardize Brain LV scores by full pooled SD (or clinical SD) so effect sizes & plots are intuitive
    for k in range(n_show):
        # Standardize relative to clinical SD (keeps unit scale meaningful)
        scores_all[f"m1_Lx_LV{k+1}"] = lx_m1_all[:, k] / np.std(m1_res["Lx"][:, k], ddof=1)
        scores_all[f"m2_Lx_LV{k+1}"] = lx_m2_all[:, k] / np.std(m2_res["Lx"][:, k], ddof=1)
        scores_all[f"m1_Ly_LV{k+1}"] = np.nan
        scores_all.loc[:len(idx_clin)-1, f"m1_Ly_LV{k+1}"] = ly_m1_clin[:, k] / np.std(ly_m1_clin[:, k], ddof=1)
        scores_all[f"m2_Ly_LV{k+1}"] = np.nan
        scores_all.loc[:len(idx_clin)-1, f"m2_Ly_LV{k+1}"] = ly_m2_clin[:, k] / np.std(ly_m2_clin[:, k], ddof=1)

    m1_omni, m1_pair = analyze_group_scores(scores_all, [f"m1_Lx_LV{k+1}" for k in range(n_show)], "TrackB_Network")
    m2_omni, m2_pair = analyze_group_scores(scores_all, [f"m2_Lx_LV{k+1}" for k in range(n_show)], "TrackB_Parcel")
    omni_df = pd.concat([m1_omni, m2_omni], ignore_index=True)
    pair_df = pd.concat([m1_pair, m2_pair], ignore_index=True)
    omni_df.to_csv(os.path.join(TABLE_DIR, "group5_omnibus.csv"), index=False)
    pair_df.to_csv(os.path.join(TABLE_DIR, "group5_pairwise_fdr.csv"), index=False)

    print("\n=== 5-GROUP SCID OMNIBUS (OUT-OF-SAMPLE CONTROL PROJECTION) ===")
    print(omni_df[["model", "lv", "anova_F", "anova_p", "CONTROL_mean", "ADHD_mean", "BP-only_mean", "BP+ADHD_mean", "SCHZ_mean"]].round(4).to_string(index=False))

    # Scanner residual check inside CONTROL projected scores
    hc_sc = scores_all[scores_all["diagnosis"] == "CONTROL"]
    print("\n=== CONTROL SCANNER RESIDUAL CHECK (35343 vs 35426) ===")
    scanner_rows = []
    for col in ["m1_Lx_LV1", "m1_Lx_LV2", "m1_Lx_LV3", "m2_Lx_LV1", "m2_Lx_LV2", "m2_Lx_LV3"]:
        v0 = hc_sc.loc[hc_sc["scanner_35426"] == 0, col]
        v1 = hc_sc.loc[hc_sc["scanner_35426"] == 1, col]
        t_s, p_s = stats.ttest_ind(v0, v1, equal_var=False)
        scanner_rows.append({"score": col, "mean_35343": v0.mean(), "mean_35426": v1.mean(), "t": t_s, "p": p_s})
    scanner_df = pd.DataFrame(scanner_rows)
    print(scanner_df.round(4).to_string(index=False))
    scanner_df.to_csv(os.path.join(TABLE_DIR, "hc_scanner_check.csv"), index=False)

    # External convergent check inside CONTROL with self-report scales
    print("\n=== CONTROL EXTERNAL CORRELATION WITH SELF-REPORTS (N=101) ===")
    hc_ext_rows = []
    for col in ["m1_Lx_LV1", "m1_Lx_LV2", "m1_Lx_LV3", "m2_Lx_LV1", "m2_Lx_LV2", "m2_Lx_LV3"]:
        for sc in ["asrs_score", "bipollarii_mood", "chaphypo_total", "bis_total", "hopkins_globalseverity"]:
            r_v, p_v = stats.pearsonr(hc_sc[col], hc_sc[sc])
            hc_ext_rows.append({"brain_score": col, "scale": sc, "r": r_v, "p": p_v})
    hc_ext_df = pd.DataFrame(hc_ext_rows)
    hc_ext_df.to_csv(os.path.join(TABLE_DIR, "hc_external_selfreport_corr.csv"), index=False)
    print(hc_ext_df[hc_ext_df["p"] < 0.10].round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # SENSITIVITY S1: Medication & S4: Comorbidity/State
    # ------------------------------------------------------------------
    print("\n=== SENSITIVITY S1 (MEDICATION) & S4 (COMORBIDITY/STATE) ===")
    clin_sc = scores_all[scores_all["is_clinical"] == 1].copy()
    med_cols = ["med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "med_stimulant"]
    sens_rows = []
    for m_tag, prefix in [("TrackB_Network", "m1"), ("TrackB_Parcel", "m2")]:
        for k in range(3):
            lx_col, ly_col = f"{prefix}_Lx_LV{k+1}", f"{prefix}_Ly_LV{k+1}"
            y_v = clin_sc[lx_col].to_numpy()
            x_v = clin_sc[ly_col].to_numpy()
            r_raw, p_raw = stats.pearsonr(x_v, y_v)
            # OLS Lx ~ Ly + 4 med classes
            X_ols = sm.add_constant(np.column_stack([x_v, clin_sc[med_cols].to_numpy()]))
            ols_med = sm.OLS(y_v, X_ols).fit()
            # OLS Lx ~ Ly + med_any_psychotropic
            X_any = sm.add_constant(np.column_stack([x_v, clin_sc["med_any_psychotropic"].to_numpy()]))
            ols_any = sm.OLS(y_v, X_any).fit()
            # OLS Lx ~ Ly + mdd_life + sud_life
            X_com = sm.add_constant(np.column_stack([x_v, clin_sc[["scid_mdd_lifetime", "scid_sud_lifetime"]].to_numpy()]))
            ols_com = sm.OLS(y_v, X_com).fit()
            # Partial correlation controlling for 4 med classes
            rm_y = sm.OLS(y_v, sm.add_constant(clin_sc[med_cols].to_numpy())).fit().resid
            rm_x = sm.OLS(x_v, sm.add_constant(clin_sc[med_cols].to_numpy())).fit().resid
            pr_med, pp_med = stats.pearsonr(rm_x, rm_y)
            # Within Bipolar: active episode vs remitted
            bp_sub = clin_sc[clin_sc["diagnosis"] == "BIPOLAR"]
            t_ep, p_ep = stats.ttest_ind(
                bp_sub.loc[bp_sub["bp_active_episode"] == 1, lx_col],
                bp_sub.loc[bp_sub["bp_active_episode"] == 0, lx_col],
                equal_var=False,
            )
            # Within ADHD: medicated vs unmedicated
            ad_sub = clin_sc[clin_sc["diagnosis"] == "ADHD"]
            t_am, p_am = stats.ttest_ind(
                ad_sub.loc[ad_sub["med_any_psychotropic"] == 1, lx_col],
                ad_sub.loc[ad_sub["med_any_psychotropic"] == 0, lx_col],
                equal_var=False,
            )
            sens_rows.append({
                "model": m_tag, "LV": f"LV{k+1}",
                "r_raw": r_raw, "p_raw": p_raw,
                "beta_Ly_adj4med": ols_med.params[1], "p_Ly_adj4med": ols_med.pvalues[1],
                "partial_r_adj4med": pr_med, "partial_p_adj4med": pp_med,
                "beta_Ly_adjAnyMed": ols_any.params[1], "p_Ly_adjAnyMed": ols_any.pvalues[1],
                "beta_Ly_adjComorb": ols_com.params[1], "p_Ly_adjComorb": ols_com.pvalues[1],
                "bp_active_vs_remit_p": p_ep, "adhd_med_vs_unmed_p": p_am,
            })
    sens_med_df = pd.DataFrame(sens_rows)
    print(sens_med_df.round(4).to_string(index=False))
    sens_med_df.to_csv(os.path.join(TABLE_DIR, "sensitivity_med_comorb_state.csv"), index=False)

    # ------------------------------------------------------------------
    # SENSITIVITY S2: Global Signal Regression (+GSR)
    # ------------------------------------------------------------------
    print("\n=== SENSITIVITY S2: +GSR COMPARISON ===")
    X_net_gsr_raw = fc_data["fc_net_gsr"][idx_clin].astype(np.float64)
    X_par_gsr_raw = fc_data["fc_parcel_gsr"][idx_clin].astype(np.float64)
    X_net_gsr = apply_deconfound(X_net_gsr_raw, C_clin, fit_deconfound(X_net_gsr_raw, C_clin))
    X_par_gsr = apply_deconfound(X_par_gsr_raw, C_clin, fit_deconfound(X_par_gsr_raw, C_clin))

    m1_gsr = run_plsc(X_net_gsr, Y_clin, n_perm=2000, n_boot=300, stratify_labels=dx_clin, seed=SEED)
    m2_gsr = run_plsc(X_par_gsr, Y_clin, n_perm=2000, n_boot=300, stratify_labels=dx_clin, seed=SEED)
    gsr_rows = []
    for tag, r_base, r_gsr in [("TrackB_Network", m1_res, m1_gsr), ("TrackB_Parcel", m2_res, m2_gsr)]:
        for k in range(3):
            ru = stats.pearsonr(r_base["U"][:, k], r_gsr["U"][:, k])[0]
            rv = stats.pearsonr(r_base["V"][:, k], r_gsr["V"][:, k])[0]
            # flip sign if rv negative
            if rv < 0:
                ru, rv = -ru, -rv
            gsr_rows.append({
                "model": tag, "LV": f"LV{k+1}",
                "nogsr_cov_pct": 100 * r_base["cov_exp"][k], "nogsr_p_perm": r_base["p_perm"][k],
                "gsr_cov_pct": 100 * r_gsr["cov_exp"][k], "gsr_p_perm": r_gsr["p_perm"][k],
                "r_U_nogsr_vs_gsr": ru, "r_V_nogsr_vs_gsr": rv,
            })
    gsr_df = pd.DataFrame(gsr_rows)
    print(gsr_df.round(4).to_string(index=False))
    gsr_df.to_csv(os.path.join(TABLE_DIR, "sensitivity_gsr.csv"), index=False)

    # ------------------------------------------------------------------
    # SENSITIVITY S3: ADHD + BIPOLAR Only (excluding SCHZ, N=71)
    # ------------------------------------------------------------------
    print("\n=== SENSITIVITY S3: ADHD + BIPOLAR ONLY (N=71) ===")
    C_ab = C_all[idx_ab]
    dx_ab = dx_all[idx_ab]
    Y_ab_raw = qc.iloc[idx_ab][PRIMARY_Y_COLS].to_numpy(dtype=np.float64)
    X_net_ab_raw = fc_data["fc_net_nogsr"][idx_ab].astype(np.float64)
    X_par_ab_raw = fc_data["fc_parcel_nogsr"][idx_ab].astype(np.float64)
    X_net_ab = apply_deconfound(X_net_ab_raw, C_ab, fit_deconfound(X_net_ab_raw, C_ab))
    X_par_ab = apply_deconfound(X_par_ab_raw, C_ab, fit_deconfound(X_par_ab_raw, C_ab))
    Y_ab = apply_deconfound(Y_ab_raw, C_ab, fit_deconfound(Y_ab_raw, C_ab))

    m1_ab = run_plsc(X_net_ab, Y_ab, n_perm=3000, n_boot=500, stratify_labels=dx_ab, seed=SEED)
    m2_ab = run_plsc(X_par_ab, Y_ab, n_perm=3000, n_boot=500, stratify_labels=dx_ab, seed=SEED)
    m1_ab_cv = run_cv_plsc(X_net_ab_raw, Y_ab_raw, C_ab, dx_ab, n_splits=5, n_repeats=50, pca_var=None, n_perm_cv=200, ref_V=m1_ab["V"], seed=SEED)
    m2_ab_cv = run_cv_plsc(X_par_ab_raw, Y_ab_raw, C_ab, dx_ab, n_splits=5, n_repeats=50, pca_var=None, n_perm_cv=150, ref_V=m2_ab["V"], seed=SEED)

    ab_rows = []
    for tag, r_full, r_ab, cv_ab in [
        ("ADHD+BP_Network", m1_res, m1_ab, m1_ab_cv),
        ("ADHD+BP_Parcel", m2_res, m2_ab, m2_ab_cv),
    ]:
        for k in range(3):
            # Best-matching LV in full clinical model by |corr(V_ab, V_full)|
            v_corrs = [stats.pearsonr(r_ab["V"][:, k], r_full["V"][:, j])[0] for j in range(4)]
            best_j = int(np.argmax(np.abs(v_corrs)))
            rv = v_corrs[best_j]
            ru = stats.pearsonr(r_ab["U"][:, k], r_full["U"][:, best_j])[0]
            if rv < 0:
                rv, ru = -rv, -ru
            ab_rows.append({
                "model": tag, "LV_ab": f"LV{k+1}",
                "cov_pct": 100 * r_ab["cov_exp"][k], "p_perm": r_ab["p_perm"][k],
                "r_in": r_ab["r_in"][k], "cv_mean_r": cv_ab["mean_r"][k], "cv_p_perm": cv_ab["p_cv"][k],
                "best_match_full": f"LV{best_j+1}", "r_V_match": rv, "r_U_match": ru,
            })
    ab_df = pd.DataFrame(ab_rows)
    print(ab_df.round(4).to_string(index=False))
    ab_df.to_csv(os.path.join(TABLE_DIR, "sensitivity_adhd_bp_only.csv"), index=False)

    # ------------------------------------------------------------------
    # SENSITIVITY S5: TRACK A BENCHMARK (All 4 groups N=199 & HC+ADHD+BP N=172)
    # ------------------------------------------------------------------
    print("\n=== BENCHMARK S5: TRACK A (SELF-REPORT SCALES) ===")
    tracka_sums = []
    tracka_results = {}
    for sname, sidx in [("TrackA_All4_N199", np.arange(len(qc))), ("TrackA_NoSCHZ_N172", idx_hab)]:
        Cs = C_all[sidx]
        dxs = dx_all[sidx]
        Ys_raw = qc.iloc[sidx][TRACKA_Y_COLS].to_numpy(dtype=np.float64)
        Xn_raw = fc_data["fc_net_nogsr"][sidx].astype(np.float64)
        Xp_raw = fc_data["fc_parcel_nogsr"][sidx].astype(np.float64)
        Xn = apply_deconfound(Xn_raw, Cs, fit_deconfound(Xn_raw, Cs))
        Xp = apply_deconfound(Xp_raw, Cs, fit_deconfound(Xp_raw, Cs))
        Ys = apply_deconfound(Ys_raw, Cs, fit_deconfound(Ys_raw, Cs))

        rn = run_plsc(Xn, Ys, n_perm=3000, n_boot=500, stratify_labels=dxs, seed=SEED)
        cn = run_cv_plsc(Xn_raw, Ys_raw, Cs, dxs, n_splits=5, n_repeats=50, pca_var=None, n_perm_cv=200, ref_V=rn["V"], seed=SEED)
        sn = summary_table(rn, cn, f"{sname}_Network")

        rp = run_plsc(Xp, Ys, n_perm=3000, n_boot=500, stratify_labels=dxs, seed=SEED)
        cp = run_cv_plsc(Xp_raw, Ys_raw, Cs, dxs, n_splits=5, n_repeats=50, pca_var=None, n_perm_cv=150, ref_V=rp["V"], seed=SEED)
        cp_pca = run_cv_plsc(Xp_raw, Ys_raw, Cs, dxs, n_splits=5, n_repeats=50, pca_var=0.80, n_perm_cv=150, ref_V=rp["V"], seed=SEED)
        sp = summary_table(rp, cp, f"{sname}_Parcel", cv_pca_res=cp_pca)

        tracka_sums.extend([sn.head(4), sp.head(4)])
        tracka_results[f"{sname}_Network"] = (rn, cn)
        tracka_results[f"{sname}_Parcel"] = (rp, cp, cp_pca)

    tracka_df = pd.concat(tracka_sums, ignore_index=True)
    print(tracka_df.round(4).to_string(index=False))
    tracka_df.to_csv(os.path.join(TABLE_DIR, "benchmark_trackA_summary.csv"), index=False)

    # Save primary summary tables
    all_sum = pd.concat([m1_sum, m2_sum], ignore_index=True)
    all_sum.to_csv(os.path.join(TABLE_DIR, "trackB_plsc_summary.csv"), index=False)
    scores_all.to_csv(os.path.join(DATA_DIR, "subject_lv_scores.csv"), index=False)

    # Save symptom loadings table for Track B
    load_rows = []
    for tag, res in [("TrackB_Network", m1_res), ("TrackB_Parcel", m2_res)]:
        for k in range(res["n_lv"]):
            for j, (col, lab) in enumerate(zip(PRIMARY_Y_COLS, PRIMARY_Y_LABELS)):
                load_rows.append({
                    "model": tag, "LV": f"LV{k+1}", "scale_col": col, "scale_label": lab,
                    "V": res["V"][j, k], "V_ci_lo": res["ci_V_lo"][j, k], "V_ci_hi": res["ci_V_hi"][j, k],
                    "bsr_Y": res["bsr_Y"][j, k],
                    "r_Y_Lx": res["load_y_lx"][j, k], "r_Y_Lx_ci_lo": res["ci_load_y_lx_lo"][j, k], "r_Y_Lx_ci_hi": res["ci_load_y_lx_hi"][j, k],
                    "r_Y_Ly": res["load_y_ly"][j, k], "r_Y_Ly_ci_lo": res["ci_load_y_ly_lo"][j, k], "r_Y_Ly_ci_hi": res["ci_load_y_ly_hi"][j, k],
                })
    pd.DataFrame(load_rows).to_csv(os.path.join(TABLE_DIR, "trackB_symptom_loadings.csv"), index=False)

    # Save network-level BSR table
    net_rows = []
    for k in range(4):
        for i, plab in enumerate(net_pair_labels):
            net_rows.append({
                "LV": f"LV{k+1}", "network_pair": plab,
                "U": m1_res["U"][i, k], "BSR": m1_res["bsr_X"][i, k],
            })
    pd.DataFrame(net_rows).to_csv(os.path.join(TABLE_DIR, "trackB_network_bsr.csv"), index=False)

    # Save top parcel-level edges (|BSR| >= 2.5 or top 30) for LV1..LV3
    iu = np.triu_indices(112, k=1)
    edge_rows = []
    for k in range(3):
        bsr_vec = m2_res["bsr_X"][:, k]
        top_idx = np.argsort(np.abs(bsr_vec))[::-1][:40]
        for rank, ei in enumerate(top_idx, start=1):
            a, b = int(iu[0][ei]), int(iu[1][ei])
            edge_rows.append({
                "LV": f"LV{k+1}", "rank": rank,
                "roi1": roi_meta.loc[a, "roi_name"], "net1": roi_meta.loc[a, "network8"],
                "roi2": roi_meta.loc[b, "roi_name"], "net2": roi_meta.loc[b, "network8"],
                "U": float(m2_res["U"][ei, k]), "BSR": float(bsr_vec[ei]),
            })
    pd.DataFrame(edge_rows).to_csv(os.path.join(TABLE_DIR, "trackB_parcel_top_edges.csv"), index=False)

    # Also save Track A All4 symptom loadings for inspection
    rn_a4, cn_a4 = tracka_results["TrackA_All4_N199_Network"]
    rp_a4, cp_a4, _ = tracka_results["TrackA_All4_N199_Parcel"]
    ta_load = []
    for tag, res in [("TrackA_All4_Network", rn_a4), ("TrackA_All4_Parcel", rp_a4)]:
        for k in range(3):
            for j, lab in enumerate(TRACKA_Y_LABELS):
                ta_load.append({
                    "model": tag, "LV": f"LV{k+1}", "scale_label": lab,
                    "r_Y_Lx": res["load_y_lx"][j, k], "r_Y_Ly": res["load_y_ly"][j, k],
                    "ci_lo": res["ci_load_y_lx_lo"][j, k], "ci_hi": res["ci_load_y_lx_hi"][j, k],
                })
    pd.DataFrame(ta_load).to_csv(os.path.join(TABLE_DIR, "benchmark_trackA_loadings.csv"), index=False)

    # Save full pickle for plotting script
    payload = {
        "m1_res": m1_res,
        "m1_cv": m1_cv,
        "m2_res": m2_res,
        "m2_cv": m2_cv,
        "m2_cv_pca": m2_cv_pca,
        "m1_gsr": m1_gsr,
        "m2_gsr": m2_gsr,
        "m1_ab": m1_ab,
        "m2_ab": m2_ab,
        "tracka_results": tracka_results,
        "scores_all": scores_all,
        "omni_df": omni_df,
        "pair_df": pair_df,
        "sens_med_df": sens_med_df,
        "gsr_df": gsr_df,
        "ab_df": ab_df,
        "tracka_df": tracka_df,
        "net_pair_labels": net_pair_labels,
        "network_order": network_order,
        "primary_y_cols": PRIMARY_Y_COLS,
        "primary_y_labels": PRIMARY_Y_LABELS,
        "tracka_y_cols": TRACKA_Y_COLS,
        "tracka_y_labels": TRACKA_Y_LABELS,
    }
    with open(os.path.join(DATA_DIR, "plsc_results.pkl"), "wb") as f:
        pickle.dump(payload, f)

    print(f"\nALL PLSC ANALYSES COMPLETE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
