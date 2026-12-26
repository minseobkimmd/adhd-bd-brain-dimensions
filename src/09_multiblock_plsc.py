"""Step 12 (Exploratory Brainstorming): Omnibus Multiblock PLSC combining ALL imaging
modalities (rsFC_Net36, Morph_150, MIND_Deg68, plus full 5-block models adding rsFC_Par6216
and MIND_Edge2278) with ALL phenotypic tiers (SCID multi-diagnosis, clinician-rated scales,
and self-report scales) simultaneously under zero-leakage Empirical Bayes ComBat CV.

Saves all outputs cleanly under: <DS000030_BASE_DIR>/analysis/unified/omnibus/
Does NOT modify existing unified/tables/ or MANUSCRIPT_DRAFT.md.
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
from scipy import linalg, stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

core = load_src_module("core_plsc", "03_plsc_core.py")
scid_mod = load_src_module("scid_mod", "04_scid_coding.py")
u10 = load_src_module("u10", "07_discovery_3tier_plsc.py")

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
U_DATA = os.path.join(BASE_DIR, "analysis", "unified", "data")
OMNI_DIR = os.path.join(BASE_DIR, "analysis", "unified", "omnibus")
os.makedirs(OMNI_DIR, exist_ok=True)

SEED = 42
GROUP5_ORDER = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]

CORE4 = ["SCID_ADHD", "SCID_Bipolar_I", "SCID_Schizoaffective", "SCID_Pure_SCHZ"]
CORE4_LABELS = ["SCID ADHD", "SCID Bipolar I", "SCID Schizoaff.", "SCID Pure SCHZ"]
AB2 = ["SCID_ADHD", "SCID_Bipolar_I"]
AB2_LABELS = ["SCID ADHD", "SCID Bipolar I"]

CLIN8_COLS = u10.CLIN8_COLS
CLIN8_LABELS = u10.CLIN8_LABELS
CLIN6_COLS = u10.CLIN6_COLS
CLIN6_LABELS = u10.CLIN6_LABELS
SR8_COLS = u10.SR8_COLS
SR8_LABELS = u10.SR8_LABELS

Y_COV_COLS = ["age", "gender_M", "mean_fd", "eTIV_L", "scanner_35426"]


# ---------------------------------------------------------------------------
# Feature label builders for high-dimensional edge matrices
# ---------------------------------------------------------------------------
def build_parcel_edge_labels(roi_meta: pd.DataFrame) -> list[str]:
    names = roi_meta["roi_name"].tolist() if "roi_name" in roi_meta.columns else (
        roi_meta["label"].tolist() if "label" in roi_meta.columns else (
            roi_meta["name"].tolist() if "name" in roi_meta.columns else [f"ROI_{i}" for i in range(len(roi_meta))]
        )
    )
    iu, ju = np.triu_indices(len(names), k=1)
    return [f"{names[i]}--{names[j]}" for i, j in zip(iu, ju)]


def build_mind_edge_labels(md_npz) -> list[str]:
    rois = list(md_npz["roi_68_labels"])
    ei = md_npz["edge_i"]
    ej = md_npz["edge_j"]
    return [f"{rois[i]}--{rois[j]}" for i, j in zip(ei, ej)]


# ---------------------------------------------------------------------------
# Zero-leakage Multiblock Fit / Transform
# ---------------------------------------------------------------------------
def fit_transform_x_blocks(blocks_raw: dict[str, np.ndarray], bio_map: dict[str, np.ndarray],
                           batch: np.ndarray, tr_idx: np.ndarray, mod_names: list[str]):
    """Fit ComBat + bio OLS + Frobenius norm scaling strictly on tr_idx."""
    models = {}
    Xtr_list = []
    slices = {}
    cursor = 0
    for m in mod_names:
        X_m = blocks_raw[m][tr_idx]
        bio_m = bio_map[m][tr_idx]
        bat = batch[tr_idx]
        cb = u10.fit_combat(X_m, bat, bio_m)
        X_cb = u10.apply_combat(X_m, bat, bio_m, cb)
        mx = core.fit_deconfound(X_cb, bio_m)
        X_z = core.apply_deconfound(X_cb, bio_m, mx)
        frob = float(np.linalg.norm(X_z, "fro"))
        if not np.isfinite(frob) or frob < 1e-10:
            frob = 1.0
        X_sc = X_z / frob
        models[m] = {"cb": cb, "mx": mx, "frob": frob}
        Xtr_list.append(X_sc)
        p = X_sc.shape[1]
        slices[m] = (cursor, cursor + p)
        cursor += p
    return np.hstack(Xtr_list), models, slices


def transform_x_blocks(blocks_raw: dict[str, np.ndarray], bio_map: dict[str, np.ndarray],
                       batch: np.ndarray, idx: np.ndarray, mod_names: list[str], models: dict):
    X_list = []
    for m in mod_names:
        md = models[m]
        X_m = blocks_raw[m][idx]
        bio_m = bio_map[m][idx]
        bat = batch[idx]
        X_cb = u10.apply_combat(X_m, bat, bio_m, md["cb"])
        X_z = core.apply_deconfound(X_cb, bio_m, md["mx"])
        X_list.append(X_z / md["frob"])
    return np.hstack(X_list)


def fit_transform_y(Y_raw: np.ndarray, y_cov: np.ndarray, tr_idx: np.ndarray,
                    y_tier_slices: dict[str, tuple[int, int]], y_mode: str):
    my = core.fit_deconfound(Y_raw[tr_idx], y_cov[tr_idx])
    Y_z = core.apply_deconfound(Y_raw[tr_idx], y_cov[tr_idx], my)
    frobs = {}
    if y_mode == "blk":
        Y_sc = Y_z.copy()
        for tname, (s, e) in y_tier_slices.items():
            f = float(np.linalg.norm(Y_z[:, s:e], "fro"))
            if not np.isfinite(f) or f < 1e-10:
                f = 1.0
            frobs[tname] = f
            Y_sc[:, s:e] = Y_z[:, s:e] / f
    else:
        Y_sc = Y_z
    return Y_sc, {"my": my, "frobs": frobs, "y_mode": y_mode, "slices": y_tier_slices}


def transform_y(Y_raw: np.ndarray, y_cov: np.ndarray, idx: np.ndarray, ymod: dict):
    Y_z = core.apply_deconfound(Y_raw[idx], y_cov[idx], ymod["my"])
    if ymod["y_mode"] == "blk":
        Y_sc = Y_z.copy()
        for tname, (s, e) in ymod["slices"].items():
            Y_sc[:, s:e] = Y_z[:, s:e] / ymod["frobs"][tname]
        return Y_sc
    return Y_z


# ---------------------------------------------------------------------------
# Fast Zero-Leakage Multiblock CV + Permutation Null CV
# ---------------------------------------------------------------------------
def run_cv_multiblock(blocks_sub: dict[str, np.ndarray], bio_sub: dict[str, np.ndarray],
                      batch_sub: np.ndarray, Y_sub: np.ndarray, y_cov_sub: np.ndarray,
                      dx_sub: np.ndarray, mod_names: list[str],
                      y_tier_slices: dict[str, tuple[int, int]], y_mode: str,
                      n_lv_eval: int = 4, n_splits: int = 5, n_repeats: int = 40,
                      n_perm_cv: int = 200, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n_subj = len(Y_sub)
    all_idx = np.arange(n_subj)
    n_lv = min(n_lv_eval, Y_sub.shape[1])

    # Real 40x5 repeated stratified CV (fresh ComBat + OLS + block norm inside EVERY fold)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits_real = list(rskf.split(all_idx, dx_sub))
    r_test = np.empty((len(splits_real), n_lv), dtype=np.float64)

    for si, (tr, te) in enumerate(splits_real):
        Xtr, xmods, _ = fit_transform_x_blocks(blocks_sub, bio_sub, batch_sub, tr, mod_names)
        Xte = transform_x_blocks(blocks_sub, bio_sub, batch_sub, te, mod_names, xmods)
        Ytr, ymod = fit_transform_y(Y_sub, y_cov_sub, tr, y_tier_slices, y_mode)
        Yte = transform_y(Y_sub, y_cov_sub, te, ymod)

        R = (Xtr.T @ Ytr) / (len(tr) - 1)
        U, _, Vt = np.linalg.svd(R, full_matrices=False)
        U_k = U[:, :n_lv]
        V_k = Vt.T[:, :n_lv]
        lx_te = Xte @ U_k
        ly_te = Yte @ V_k
        for k in range(n_lv):
            if np.std(lx_te[:, k]) > 1e-12 and np.std(ly_te[:, k]) > 1e-12:
                r_test[si, k] = stats.pearsonr(lx_te[:, k], ly_te[:, k])[0]
            else:
                r_test[si, k] = 0.0

    r_rep = r_test.reshape(n_repeats, n_splits, n_lv).mean(axis=1)
    mean_r = r_rep.mean(axis=0)
    sd_r = r_rep.std(axis=0, ddof=1)
    frac_pos = (r_test > 0).mean(axis=0)

    # Exact fast permutation null CV:
    # For each Y permutation, we cycle through precomputed ComBat+OLS+block-norm splits
    # (10 independent stratified 5-fold partitions = 50 cached folds). Since X is NEVER permuted,
    # ComBat/OLS/Frobenius scaling of X depends solely on (tr, te) and is 100% invariant to Y perm.
    n_cache_reps = 10
    cache_folds = []
    for ri in range(n_cache_reps):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 1000 + ri)
        rep_folds = []
        for tr, te in skf.split(all_idx, dx_sub):
            Xtr, xmods, _ = fit_transform_x_blocks(blocks_sub, bio_sub, batch_sub, tr, mod_names)
            Xte = transform_x_blocks(blocks_sub, bio_sub, batch_sub, te, mod_names, xmods)
            rep_folds.append((tr, te, Xtr, Xte))
        cache_folds.append(rep_folds)

    null_means = np.empty((n_perm_cv, n_lv), dtype=np.float64)
    for pi in range(n_perm_cv):
        perm = rng.permutation(n_subj)
        Yp = Y_sub[perm]
        rep_folds = cache_folds[pi % n_cache_reps]
        rtp = np.empty((n_splits, n_lv), dtype=np.float64)
        for fi, (tr, te, Xtr, Xte) in enumerate(rep_folds):
            Ytr, ymod = fit_transform_y(Yp, y_cov_sub, tr, y_tier_slices, y_mode)
            Yte = transform_y(Yp, y_cov_sub, te, ymod)
            R = (Xtr.T @ Ytr) / (len(tr) - 1)
            U, _, Vt = np.linalg.svd(R, full_matrices=False)
            lx_te = Xte @ U[:, :n_lv]
            ly_te = Yte @ Vt.T[:, :n_lv]
            for k in range(n_lv):
                if np.std(lx_te[:, k]) > 1e-12 and np.std(ly_te[:, k]) > 1e-12:
                    rtp[fi, k] = stats.pearsonr(lx_te[:, k], ly_te[:, k])[0]
                else:
                    rtp[fi, k] = 0.0
        null_means[pi] = rtp.mean(axis=0)

    p_cv = (1.0 + np.sum(null_means >= mean_r[None, :], axis=0)) / (n_perm_cv + 1.0)
    return {
        "mean_r": mean_r, "sd_r": sd_r, "frac_pos": frac_pos,
        "p_cv": p_cv, "null_mean_r": null_means.mean(axis=0), "r_rep": r_rep,
    }


def run_plsc_any_p(X: np.ndarray, Y: np.ndarray, n_perm: int = 5000, n_boot: int = 1000,
                   stratify_labels=None, seed: int = SEED) -> dict:
    """Exact replica of core.run_plsc using streaming variance for U_boot so p > 7000 works cleanly."""
    if X.shape[1] <= 7000:
        return core.run_plsc(X, Y, n_perm=n_perm, n_boot=n_boot, stratify_labels=stratify_labels, seed=seed)

    rng = np.random.default_rng(seed)
    n, p = X.shape
    q = Y.shape[1]
    R = (X.T @ Y) / (n - 1)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    V = Vt.T
    n_lv = len(s)
    cov_exp = (s ** 2) / np.sum(s ** 2)
    Lx = X @ U
    Ly = Y @ V
    r_in = np.array([stats.pearsonr(Lx[:, k], Ly[:, k])[0] for k in range(n_lv)])
    load_y_lx = core.mat_corr(Y, Lx)

    # Exact fast Gram permutation test
    s_perm = np.empty((n_perm, n_lv), dtype=np.float64)
    K = (X @ X.T) / ((n - 1) ** 2)
    for i in range(n_perm):
        Yp = Y[rng.permutation(n)]
        G = Yp.T @ (K @ Yp)
        evals = np.linalg.eigvalsh(G)[::-1][:n_lv]
        s_perm[i] = np.sqrt(np.maximum(evals, 0.0))
    p_perm = (1.0 + np.sum(s_perm >= s[None, :], axis=0)) / (n_perm + 1.0)

    # Stratified bootstrap with Welford online variance on U_al (tiny RAM even at p=8748!)
    if stratify_labels is not None:
        uniq = np.unique(stratify_labels)
        strata = [np.flatnonzero(stratify_labels == u) for u in uniq]
    else:
        strata = [np.arange(n)]

    mean_U = np.zeros((p, n_lv), dtype=np.float64)
    m2_U = np.zeros((p, n_lv), dtype=np.float64)
    Ly_lx_boot = np.empty((n_boot, q, n_lv), dtype=np.float64)

    for b in range(n_boot):
        idx = np.concatenate([rng.choice(st, size=len(st), replace=True) for st in strata])
        Xb = X[idx]
        Yb = Y[idx]
        Xb = Xb - Xb.mean(axis=0, keepdims=True)
        Yb = Yb - Yb.mean(axis=0, keepdims=True)
        Rb = (Xb.T @ Yb) / (n - 1)
        Ub, _, Vtb = np.linalg.svd(Rb, full_matrices=False)
        Vb = Vtb.T[:, :n_lv]
        Ub = Ub[:, :n_lv]
        rot, _ = linalg.orthogonal_procrustes(Vb, V)
        Vb_al = Vb @ rot
        Ub_al = Ub @ rot
        # Welford update
        delta = Ub_al - mean_U
        mean_U += delta / (b + 1)
        delta2 = Ub_al - mean_U
        m2_U += delta * delta2
        Lx_b = Xb @ Ub_al
        Ly_lx_boot[b] = core.mat_corr(Yb, Lx_b)

    se_U = np.sqrt(np.maximum(m2_U / max(n_boot - 1, 1), 0.0))
    bsr_X = np.divide(U, se_U, out=np.zeros_like(U), where=se_U > 1e-12)
    ci_load_y_lx = np.percentile(Ly_lx_boot, [2.5, 97.5], axis=0)
    return {
        "n_subj": n, "n_x": p, "n_y": q, "n_lv": n_lv,
        "s": s, "cov_exp": cov_exp, "p_perm": p_perm,
        "U": U, "V": V, "Lx": Lx, "Ly": Ly, "r_in": r_in,
        "bsr_X": bsr_X, "load_y_lx": load_y_lx,
        "ci_load_y_lx_lo": ci_load_y_lx[0], "ci_load_y_lx_hi": ci_load_y_lx[1],
    }


def main():
    t0 = time.time()
    print("=== Loading cohorts and all 5 imaging modalities ===")
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    roi_meta_fc = pd.read_csv(os.path.join(DATA_DIR, "roi_metadata.csv"))

    pids_fc = list(fc_npz["participant_ids"])
    pids_st = list(st_npz["participant_ids"])
    pids_md = list(md_npz["participant_ids"])
    assert pids_st == pids_md, "Structural vs MIND ID mismatch!"

    st_pos = {p: i for i, p in enumerate(pids_st)}
    assert all(p in st_pos for p in pids_fc), "Not all rs-fMRI QC subjects present in T1w!"
    st_idx_for_fc = np.array([st_pos[p] for p in pids_fc], dtype=int)

    df_ov = sc_df.set_index("participant_id").loc[pids_fc].reset_index()
    scid_ov = scid_mod.build_scid_matrices(df_ov)
    print(f"Exact overlap N = {len(df_ov)} | Groups: {df_ov['scid_group5'].value_counts().to_dict()}")

    # Align all 5 imaging blocks strictly to pids_fc (N=199)
    blocks_raw = {
        "rsFC_Net36": fc_npz["fc_net_gsr"].astype(np.float64),
        "rsFC_Par6216": fc_npz["fc_parcel_gsr"].astype(np.float64),
        "Morph_150": st_npz["morph_150"][st_idx_for_fc].astype(np.float64),
        "MIND_Deg68": md_npz["mind_degree"][st_idx_for_fc].astype(np.float64),
        "MIND_Edge2278": md_npz["mind_edges"][st_idx_for_fc].astype(np.float64),
    }
    for m, arr in blocks_raw.items():
        assert arr.shape[0] == len(df_ov), f"Row mismatch in {m}"
        assert np.isfinite(arr).all(), f"Non-finite values in {m}"
        print(f"  Block {m:14s}: shape={arr.shape}")

    feat_labels_map = {
        "rsFC_Net36": list(fc_npz["net_pair_labels"]),
        "rsFC_Par6216": build_parcel_edge_labels(roi_meta_fc),
        "Morph_150": list(st_npz["morph_150_labels"]),
        "MIND_Deg68": [f"MIND_{x}" for x in md_npz["roi_68_labels"]],
        "MIND_Edge2278": build_mind_edge_labels(md_npz),
    }

    bio_fmri = df_ov[["age", "gender_M", "mean_fd"]].to_numpy(dtype=np.float64)
    bio_t1 = df_ov[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64)
    bio_map_all = {
        "rsFC_Net36": bio_fmri,
        "rsFC_Par6216": bio_fmri,
        "Morph_150": bio_t1,
        "MIND_Deg68": bio_t1,
        "MIND_Edge2278": bio_t1,
    }
    batch_all = df_ov["scanner_35426"].to_numpy(dtype=int)
    y_cov_all = df_ov[Y_COV_COLS].to_numpy(dtype=np.float64)
    assert np.isfinite(y_cov_all).all(), "NaN in Y covariates!"
    dx_all = df_ov["diagnosis"].to_numpy()
    grp5_all = df_ov["scid_group5"].to_numpy()
    idx_hc_all = np.flatnonzero(dx_all == "CONTROL")

    # Load single-modality GOLD LV scores for correspondence check
    with open(os.path.join(U_DATA, "unified_3tier_results.pkl"), "rb") as f:
        u_stored = pickle.load(f)["stored"]
    sc_full = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    fc_full = pd.read_csv(os.path.join(DATA_DIR, "cohort_master.csv"))
    fc_qc_full = fc_full[fc_full["qc_pass"] == 1].reset_index(drop=True)
    # Match ordering used in 10_run_unified_3tier_plsc.py (st_npz / fc_npz)
    ref_st_pids = np.array(pids_st)
    ref_fc_pids = np.array(pids_fc)
    single_specs = [
        ("T3_AB14__Morph_150", 1, "T3_Morph_LV2", ref_st_pids),
        ("T3_AB14__MIND_Deg68", 1, "T3_MIND_LV2", ref_st_pids),
        ("T2_Clin8__rsFC_Net36", 0, "T2_rsFC_LV1", ref_fc_pids),
        ("T1_AB2_AB__rsFC_Par6216", 1, "T1_rsFCPar_LV2", ref_fc_pids),
        ("T1_AB2_AB__Morph_150", 0, "T1_Morph_LV1", ref_st_pids),
        ("T2_AB6__MIND_Edge2278", 1, "T2_MINDEdge_LV2", ref_st_pids),
    ]
    single_series = {}
    for skey, lvi, slab, ref_pids in single_specs:
        sm_res = u_stored[skey]
        spids = ref_pids[sm_res["idx"]]
        single_series[slab] = pd.Series(sm_res["Lx"][:, lvi], index=spids, name=slab)

    # Schizoaffective lookup from scid.tsv
    scid_raw = pd.read_csv(os.path.join(BASE_DIR, "phenotype", "scid.tsv"), sep="\t")
    sa_set = set(scid_raw.loc[scid_raw["scid_dx1"].astype(str).str.contains("295.70", na=False), "participant_id"])

    # 9 Omnibus Multiblock Model Definitions
    MOD3 = ["rsFC_Net36", "Morph_150", "MIND_Deg68"]
    MOD5 = ["rsFC_Net36", "rsFC_Par6216", "Morph_150", "MIND_Deg68", "MIND_Edge2278"]

    def build_y_bundle(cohort_filter: str):
        if cohort_filter == "clin":
            mask = df_ov["is_clinical"].to_numpy() == 1
            y_scid = scid_ov[CORE4].to_numpy(dtype=np.float64)
            y_clin = df_ov[CLIN8_COLS].to_numpy(dtype=np.float64)
            y_sr = df_ov[SR8_COLS].to_numpy(dtype=np.float64)
            Y_all = np.hstack([y_scid, y_clin, y_sr])
            y_labels = CORE4_LABELS + CLIN8_LABELS + SR8_LABELS
            y_tiers = ["SCID"] * len(CORE4) + ["Clinician"] * len(CLIN8_COLS) + ["Self-Report"] * len(SR8_COLS)
            y_slices = {"SCID": (0, 4), "Clinician": (4, 12), "Self-Report": (12, 20)}
            do_hc_proj = True
        elif cohort_filter == "ab":
            mask = df_ov["diagnosis"].isin(["ADHD", "BIPOLAR"]).to_numpy()
            y_scid = scid_ov[AB2].to_numpy(dtype=np.float64)
            y_clin = df_ov[CLIN6_COLS].to_numpy(dtype=np.float64)
            y_sr = df_ov[SR8_COLS].to_numpy(dtype=np.float64)
            Y_all = np.hstack([y_scid, y_clin, y_sr])
            y_labels = AB2_LABELS + CLIN6_LABELS + SR8_LABELS
            y_tiers = ["SCID"] * len(AB2) + ["Clinician"] * len(CLIN6_COLS) + ["Self-Report"] * len(SR8_COLS)
            y_slices = {"SCID": (0, 2), "Clinician": (2, 8), "Self-Report": (8, 16)}
            do_hc_proj = True
        elif cohort_filter == "all199":
            mask = np.ones(len(df_ov), dtype=bool)
            y_scid = scid_ov[CORE4].to_numpy(dtype=np.float64)
            y_sr = df_ov[SR8_COLS].to_numpy(dtype=np.float64)
            Y_all = np.hstack([y_scid, y_sr])
            y_labels = CORE4_LABELS + SR8_LABELS
            y_tiers = ["SCID"] * len(CORE4) + ["Self-Report"] * len(SR8_COLS)
            y_slices = {"SCID": (0, 4), "Self-Report": (4, 12)}
            do_hc_proj = False
        else:
            raise ValueError(cohort_filter)
        assert np.isfinite(Y_all[mask]).all(), f"NaN in Y for {cohort_filter}"
        return np.flatnonzero(mask), Y_all, y_labels, y_tiers, y_slices, do_hc_proj

    model_defs = [
        # (model_id, mod_names, cohort_filter, y_mode, n_perm_cv)
        ("Omni3_Clin_Ystd",   MOD3, "clin",   "std", 200),
        ("Omni3_Clin_Yblk",   MOD3, "clin",   "blk", 200),
        ("Omni3_AB_Ystd",     MOD3, "ab",     "std", 200),
        ("Omni3_AB_Yblk",     MOD3, "ab",     "blk", 200),
        ("Omni3_All199_Ystd", MOD3, "all199", "std", 200),
        ("Omni3_All199_Yblk", MOD3, "all199", "blk", 200),
        ("Omni5_Clin_Yblk",   MOD5, "clin",   "blk", 150),
        ("Omni5_AB_Yblk",     MOD5, "ab",     "blk", 150),
        ("Omni5_All199_Yblk", MOD5, "all199", "blk", 150),
    ]

    bench_rows = []
    contrib_rows = []
    load_rows = []
    brain_rows = []
    grp_rows = []
    sens_rows = []
    vs_single_rows = []
    stored = {}

    for mid, mod_names, coh_f, y_mode, n_perm_cv in model_defs:
        tm = time.time()
        idx, Y_all, y_labels, y_tiers, y_slices, do_hc_proj = build_y_bundle(coh_f)
        blocks_sub = {m: blocks_raw[m][idx] for m in mod_names}
        bio_sub = {m: bio_map_all[m][idx] for m in mod_names}
        bat_sub = batch_all[idx]
        Y_sub = Y_all[idx]
        ycov_sub = y_cov_all[idx]
        dx_sub = dx_all[idx]
        sub_pids = df_ov.iloc[idx]["participant_id"].to_numpy()
        n_all = np.arange(len(idx))

        # Full-sample zero-leakage fit
        X_d, xmods, x_slices = fit_transform_x_blocks(blocks_sub, bio_sub, bat_sub, n_all, mod_names)
        Y_d, ymod = fit_transform_y(Y_sub, ycov_sub, n_all, y_slices, y_mode)

        res = run_plsc_any_p(X_d, Y_d, n_perm=5000, n_boot=1000, stratify_labels=dx_sub, seed=SEED)
        cv = run_cv_multiblock(
            blocks_sub, bio_sub, bat_sub, Y_sub, ycov_sub, dx_sub,
            mod_names, y_slices, y_mode,
            n_lv_eval=4, n_splits=5, n_repeats=40, n_perm_cv=n_perm_cv, seed=SEED,
        )

        # Out-of-sample CONTROL projection if clinical-only
        Lx_hc = None
        if do_hc_proj:
            X_hc_d = transform_x_blocks(blocks_raw, bio_map_all, batch_all, idx_hc_all, mod_names, xmods)
            Lx_hc = X_hc_d @ res["U"]

        n_eval = min(4, res["n_lv"])
        print(f"\n=== {mid} (N={len(idx)}, p={X_d.shape[1]}, q={Y_d.shape[1]}, {len(mod_names)} blks, y={y_mode}) ===")

        # Compute per-modality energy & partial brain-behavior r(Lx_m, Ly)
        U = res["U"]
        V = res["V"]
        Lx = res["Lx"]
        Ly = res["Ly"]
        bsr_X = res["bsr_X"]

        for k in range(n_eval):
            p_perm = float(res["p_perm"][k])
            cv_r = float(cv["mean_r"][k])
            cv_sd = float(cv["sd_r"][k])
            cv_pos = float(cv["frac_pos"][k])
            cv_p = float(cv["p_cv"][k])
            cov_pct = float(res["cov_exp"][k] * 100.0)
            r_in = float(stats.pearsonr(Lx[:, k], Ly[:, k])[0])
            is_gold = (p_perm < 0.05) and (cv_p < 0.05)

            # Modality shares & partial r(Lx_m, Ly)
            mod_pct = {}
            mod_r = {}
            mod_p = {}
            for m in mod_names:
                s, e = x_slices[m]
                mod_pct[m] = 100.0 * float(np.sum(U[s:e, k] ** 2))
                lx_m = X_d[:, s:e] @ U[s:e, k]
                if np.std(lx_m) > 1e-12 and np.std(Ly[:, k]) > 1e-12:
                    rr, pp = stats.pearsonr(lx_m, Ly[:, k])
                else:
                    rr, pp = 0.0, 1.0
                mod_r[m] = float(rr)
                mod_p[m] = float(pp)

            # Phenotype tier shares
            tier_pct = {}
            for tn, (s, e) in y_slices.items():
                tier_pct[tn] = 100.0 * float(np.sum(V[s:e, k] ** 2))

            c_row = {
                "model": mid, "LV": f"LV{k+1}", "is_gold": is_gold,
                "p_perm": p_perm, "cv_mean_r": cv_r, "cv_p_perm": cv_p,
            }
            for m in MOD5:
                c_row[f"pct_{m}"] = mod_pct.get(m, np.nan)
                c_row[f"r_{m}"] = mod_r.get(m, np.nan)
                c_row[f"p_{m}"] = mod_p.get(m, np.nan)
            for tn in ("SCID", "Clinician", "Self-Report"):
                c_row[f"tier_pct_{tn}"] = tier_pct.get(tn, np.nan)
            contrib_rows.append(c_row)

            # Benchmark row
            dom_mod = max(mod_pct.items(), key=lambda kv: kv[1])[0]
            dom_tier = max(tier_pct.items(), key=lambda kv: kv[1])[0]
            n_sig_mods = sum(1 for m in mod_names if mod_p[m] < 0.05)
            bench_rows.append({
                "model": mid, "n_blocks": len(mod_names), "cohort": coh_f, "y_mode": y_mode,
                "n_subj": len(idx), "n_x": X_d.shape[1], "n_y": Y_d.shape[1],
                "LV": f"LV{k+1}", "cov_exp_pct": cov_pct, "p_perm": p_perm,
                "r_insample": r_in, "cv_mean_r": cv_r, "cv_sd_r": cv_sd,
                "cv_frac_pos": cv_pos, "cv_p_perm": cv_p, "is_gold": is_gold,
                "dom_mod": dom_mod, "dom_mod_pct": mod_pct[dom_mod],
                "n_sig_mods_p05": n_sig_mods, "dom_tier": dom_tier, "dom_tier_pct": tier_pct[dom_tier],
            })

            flag = "GOLD ★" if is_gold else ("perm*" if p_perm < 0.05 else "")
            m_str = " | ".join([f"{m.split('_')[0]}{m.split('_')[1][:1]}:{mod_pct[m]:.0f}%(r={mod_r[m]:+.2f})" for m in mod_names])
            t_str = " ".join([f"{t[:4]}:{tier_pct[t]:.0f}%" for t in tier_pct])
            print(f"  LV{k+1} cov={cov_pct:4.1f}% p={p_perm:.4f} r_in={r_in:.3f} CV={cv_r:+.3f}±{cv_sd:.3f}(p={cv_p:.4f}) {flag}")
            print(f"       X=[{m_str}]  Y=[{t_str}]")

            if p_perm < 0.05:
                # Save loadings
                for j, yl in enumerate(y_labels):
                    load_rows.append({
                        "model": mid, "LV": f"LV{k+1}", "y_tier": y_tiers[j], "y_label": yl,
                        "V": float(V[j, k]), "r_Y_Lx": float(res["load_y_lx"][j, k]),
                        "ci_lo": float(res["ci_load_y_lx_lo"][j, k]), "ci_hi": float(res["ci_load_y_lx_hi"][j, k]),
                    })

                # Save top 5 |BSR| features per modality block
                for m in mod_names:
                    s, e = x_slices[m]
                    bsr_m = bsr_X[s:e, k]
                    u_m = U[s:e, k]
                    order = np.argsort(np.abs(bsr_m))[::-1][:5]
                    labels_m = feat_labels_map[m]
                    for rk, fi in enumerate(order, 1):
                        brain_rows.append({
                            "model": mid, "LV": f"LV{k+1}", "modality": m, "rank": rk,
                            "feature": labels_m[fi], "U": float(u_m[fi]), "BSR": float(bsr_m[fi]),
                        })

                # 5-group SCID comparison (with CONTROL projected if clinical-only)
                if do_hc_proj:
                    lx_comb = np.concatenate([Lx[:, k], Lx_hc[:, k]])
                    g5_comb = np.concatenate([grp5_all[idx], grp5_all[idx_hc_all]])
                    pids_comb = np.concatenate([sub_pids, df_ov.iloc[idx_hc_all]["participant_id"].to_numpy()])
                else:
                    lx_comb = Lx[:, k]
                    g5_comb = grp5_all[idx]
                    pids_comb = sub_pids
                z_comb = (lx_comb - lx_comb.mean()) / (lx_comb.std(ddof=0) + 1e-12)
                present_g = [g for g in GROUP5_ORDER if np.sum(g5_comb == g) > 0]
                g_arrs = [z_comb[g5_comb == g] for g in present_g]
                f_stat, p_omni = stats.f_oneway(*g_arrs)

                grow = {"model": mid, "LV": f"LV{k+1}", "is_gold": is_gold, "anova_F": float(f_stat), "anova_p": float(p_omni)}
                for g in GROUP5_ORDER:
                    vals = z_comb[g5_comb == g]
                    grow[f"{g}_mean"] = float(vals.mean()) if len(vals) else np.nan
                    grow[f"{g}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
                # Pure SCHZ vs Schizoaffective check if SCHZ present
                sz_mask = g5_comb == "SCHZ"
                if sz_mask.sum() >= 6:
                    sz_is_sa = np.array([p in sa_set for p in pids_comb[sz_mask]])
                    if sz_is_sa.sum() >= 2 and (~sz_is_sa).sum() >= 2:
                        t_sa, p_sa = stats.ttest_ind(z_comb[sz_mask][sz_is_sa], z_comb[sz_mask][~sz_is_sa], equal_var=False)
                        grow["PureSCHZ_mean"] = float(z_comb[sz_mask][~sz_is_sa].mean())
                        grow["Schizoaff_mean"] = float(z_comb[sz_mask][sz_is_sa].mean())
                        grow["Schizoaff_p"] = float(p_sa)
                grp_rows.append(grow)

                # Sensitivity checks (meds+Li, unmedicated, within-scanner, HC scanner residual)
                df_sub = df_ov.iloc[idx].reset_index(drop=True)
                med_cols = ["med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "med_stimulant", "med_lithium"]
                M_cov = sm.add_constant(df_sub[med_cols].to_numpy(dtype=np.float64))
                rx = sm.OLS(Lx[:, k], M_cov).fit().resid
                ry = sm.OLS(Ly[:, k], M_cov).fit().resid
                part_r, part_p = stats.pearsonr(rx, ry)

                unmed_mask = (df_sub["med_any_psychotropic"].to_numpy() == 0)
                if unmed_mask.sum() >= 10:
                    u_r, u_p = stats.pearsonr(Lx[unmed_mask, k], Ly[unmed_mask, k])
                else:
                    u_r, u_p = np.nan, np.nan

                # Strictly unmedicated CLINICAL subset too (relevant for all199)
                unmed_clin_mask = (df_sub["is_clinical"].to_numpy() == 1) & (df_sub["med_any_psychotropic"].to_numpy() == 0)
                uc_r, uc_p = (stats.pearsonr(Lx[unmed_clin_mask, k], Ly[unmed_clin_mask, k])
                              if unmed_clin_mask.sum() >= 10 else (np.nan, np.nan))

                s0 = bat_sub == 0
                s1 = bat_sub == 1
                r_s0 = float(stats.pearsonr(Lx[s0, k], Ly[s0, k])[0]) if s0.sum() >= 10 else np.nan
                r_s1 = float(stats.pearsonr(Lx[s1, k], Ly[s1, k])[0]) if s1.sum() >= 10 else np.nan

                if do_hc_proj:
                    hc_bat = batch_all[idx_hc_all]
                    _, p_hc_sc = stats.ttest_ind(Lx_hc[hc_bat == 0, k], Lx_hc[hc_bat == 1, k], equal_var=False)
                else:
                    hc_m = dx_sub == "CONTROL"
                    _, p_hc_sc = stats.ttest_ind(Lx[hc_m & (bat_sub == 0), k], Lx[hc_m & (bat_sub == 1), k], equal_var=False)

                sens_rows.append({
                    "model": mid, "LV": f"LV{k+1}", "is_gold": is_gold, "r_raw": r_in,
                    "partial_r_med_li": float(part_r), "partial_p_med_li": float(part_p),
                    "unmed_N": int(unmed_mask.sum()), "unmed_r": float(u_r), "unmed_p": float(u_p),
                    "unmed_clin_N": int(unmed_clin_mask.sum()), "unmed_clin_r": float(uc_r), "unmed_clin_p": float(uc_p),
                    "r_scan35343": r_s0, "r_scan35426": r_s1, "hc_scanner_p": float(p_hc_sc),
                })

                # Correlation vs 6 single-modality headline GOLD LVs
                s_omni = pd.Series(Lx[:, k], index=sub_pids)
                vrow = {"model": mid, "LV": f"LV{k+1}", "is_gold": is_gold}
                for slab, ss in single_series.items():
                    ov_df = pd.concat([s_omni.rename("o"), ss.rename("s")], axis=1).dropna()
                    if len(ov_df) >= 15:
                        rr, pp = stats.pearsonr(ov_df["o"], ov_df["s"])
                        vrow[slab] = float(rr)
                        vrow[f"{slab}_p"] = float(pp)
                        vrow[f"{slab}_N"] = len(ov_df)
                    else:
                        vrow[slab] = np.nan
                vs_single_rows.append(vrow)

        stored[mid] = {
            "mod_names": mod_names, "cohort": coh_f, "y_mode": y_mode,
            "idx": idx, "pids": sub_pids, "y_labels": y_labels, "y_tiers": y_tiers,
            "x_slices": x_slices, "y_slices": y_slices,
            "p_perm": res["p_perm"][:n_eval], "cov_exp": res["cov_exp"][:n_eval],
            "Lx": Lx[:, :n_eval], "Ly": Ly[:, :n_eval],
            "Lx_hc": Lx_hc[:, :n_eval] if Lx_hc is not None else None,
            "load_y_lx": res["load_y_lx"][:, :n_eval],
            "ci_lo": res["ci_load_y_lx_lo"][:, :n_eval], "ci_hi": res["ci_load_y_lx_hi"][:, :n_eval],
            "cv": cv,
        }
        print(f"  [elapsed {time.time() - tm:.1f}s]")

    # Save CSVs & pickle
    bench_df = pd.DataFrame(bench_rows)
    contrib_df = pd.DataFrame(contrib_rows)
    load_df = pd.DataFrame(load_rows)
    brain_df = pd.DataFrame(brain_rows)
    grp_df = pd.DataFrame(grp_rows)
    sens_df = pd.DataFrame(sens_rows)
    vs_df = pd.DataFrame(vs_single_rows)

    bench_df.to_csv(os.path.join(OMNI_DIR, "omnibus_benchmark.csv"), index=False)
    contrib_df.to_csv(os.path.join(OMNI_DIR, "omnibus_contributions.csv"), index=False)
    load_df.to_csv(os.path.join(OMNI_DIR, "omnibus_loadings.csv"), index=False)
    brain_df.to_csv(os.path.join(OMNI_DIR, "omnibus_brain_top.csv"), index=False)
    grp_df.to_csv(os.path.join(OMNI_DIR, "omnibus_group5.csv"), index=False)
    sens_df.to_csv(os.path.join(OMNI_DIR, "omnibus_sensitivity.csv"), index=False)
    vs_df.to_csv(os.path.join(OMNI_DIR, "omnibus_vs_singlemod.csv"), index=False)

    with open(os.path.join(OMNI_DIR, "omnibus_results.pkl"), "wb") as f:
        pickle.dump({
            "stored": stored, "bench_df": bench_df, "contrib_df": contrib_df,
            "load_df": load_df, "brain_df": brain_df, "grp_df": grp_df,
            "sens_df": sens_df, "vs_df": vs_df,
        }, f)

    # -----------------------------------------------------------------------
    # Generate 4-Panel Brainstorming Dashboard: figU5_omnibus_multiblock.png
    # -----------------------------------------------------------------------
    plot_omnibus_dashboard(bench_df, contrib_df, load_df, grp_df, vs_df, stored, df_ov, idx_hc_all)
    print(f"\n=== ALL DONE in {time.time() - t0:.1f}s | GOLD LVs: {int(bench_df['is_gold'].sum())} / {len(bench_df)} ===")


def plot_omnibus_dashboard(bench_df, contrib_df, load_df, grp_df, vs_df, stored, df_ov, idx_hc_all):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(19, 13.5), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.05, 1.15],
                           hspace=0.38, wspace=0.30, left=0.10, right=0.97, top=0.92, bottom=0.07)

    fig.suptitle("Omnibus Multiblock PLSC Brainstorming Dashboard (All Imaging × All Phenotypic Tiers, Zero-Leakage ComBat CV)",
                 fontsize=13.5, fontweight="bold", y=0.965)

    # --- Panel A: CV r Heatmap (9 models × LV1–LV4) ---
    axA = fig.add_subplot(gs[0, 0])
    models = list(bench_df["model"].unique())
    lvs = ["LV1", "LV2", "LV3", "LV4"]
    mat = np.full((len(models), len(lvs)), np.nan)
    gold_m = np.zeros_like(mat, dtype=bool)
    perm_m = np.zeros_like(mat, dtype=bool)
    for i, md in enumerate(models):
        for j, lv in enumerate(lvs):
            r = bench_df[(bench_df["model"] == md) & (bench_df["LV"] == lv)]
            if len(r):
                mat[i, j] = float(r["cv_mean_r"].iloc[0])
                gold_m[i, j] = bool(r["is_gold"].iloc[0])
                perm_m[i, j] = float(r["p_perm"].iloc[0]) < 0.05

    im = axA.imshow(mat, cmap="RdBu_r", vmin=-0.30, vmax=0.45, aspect="auto")
    axA.set_xticks(range(len(lvs)))
    axA.set_xticklabels(lvs)
    axA.set_yticks(range(len(models)))
    axA.set_yticklabels(models, fontsize=8.5)
    for i in range(len(models)):
        for j in range(len(lvs)):
            if np.isfinite(mat[i, j]):
                tag = "★" if gold_m[i, j] else ("•" if perm_m[i, j] else "")
                txt_col = "white" if abs(mat[i, j]) > 0.27 else "black"
                axA.text(j, i, f"{mat[i, j]:+.3f}{tag}", ha="center", va="center",
                         fontsize=8, fontweight="bold" if gold_m[i, j] else "normal", color=txt_col)
    cbar = plt.colorbar(im, ax=axA, fraction=0.04, pad=0.02)
    cbar.set_label("40×5 CV mean r")
    axA.set_title("A. Zero-Leakage ComBat CV r (★ = GOLD, • = perm p<0.05)")
    axA.axhline(5.5, color="black", lw=1.2, ls="--", alpha=0.6)

    # --- Select GOLD LVs (fallback to top 8 by CV r if too many/few) ---
    gold_c = contrib_df[contrib_df["is_gold"]].sort_values("cv_mean_r", ascending=False)
    if len(gold_c) == 0:
        sel_c = contrib_df.sort_values("cv_mean_r", ascending=False).head(8)
        b_title = "B. Top 8 Omnibus LVs — Modality Energy % (No GOLD)"
    else:
        sel_c = gold_c.head(10)
        b_title = f"B. GOLD Omnibus LVs (showing {len(sel_c)}/{len(gold_c)}) — Imaging & Phenotype Share %"

    # --- Panel B: Dual stacked horizontal bar (Imaging blocks | Phenotype tiers) ---
    gsB = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.08)
    axB1 = fig.add_subplot(gsB[0, 0])
    axB2 = fig.add_subplot(gsB[0, 1], sharey=axB1)

    y_pos = np.arange(len(sel_c))[::-1]
    lbls_b = [f"{r['model']}\n{r['LV']} (CV {r['cv_mean_r']:+.2f})" for _, r in sel_c.iterrows()]
    mod_colors = {
        "rsFC_Net36": "#d62728", "rsFC_Par6216": "#ff7f0e",
        "Morph_150": "#1f77b4", "MIND_Deg68": "#2ca02c", "MIND_Edge2278": "#9467bd",
    }
    left = np.zeros(len(sel_c))
    for m in ["rsFC_Net36", "rsFC_Par6216", "Morph_150", "MIND_Deg68", "MIND_Edge2278"]:
        vals = sel_c[f"pct_{m}"].fillna(0.0).to_numpy()
        if vals.sum() > 0:
            axB1.barh(y_pos, vals, left=left, color=mod_colors[m], edgecolor="white", height=0.68, label=m)
            for idx_r, (yy, lv_val, lf) in enumerate(zip(y_pos, vals, left)):
                if lv_val >= 16:
                    axB1.text(lf + lv_val / 2, yy, f"{lv_val:.0f}%", ha="center", va="center",
                              color="white", fontsize=7.0, fontweight="bold")
            left += vals
    axB1.set_yticks(y_pos)
    axB1.set_yticklabels(lbls_b, fontsize=7.2)
    axB1.set_xlim(0, 100)
    axB1.set_xlabel("Imaging Weight Energy (%)")
    axB1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.0, frameon=False)
    axB1.set_title("Imaging Modality Share")

    tier_colors = {"SCID": "#444444", "Clinician": "#e377c2", "Self-Report": "#17becf"}
    left_t = np.zeros(len(sel_c))
    for tn in ["SCID", "Clinician", "Self-Report"]:
        vals = sel_c[f"tier_pct_{tn}"].fillna(0.0).to_numpy()
        if vals.sum() > 0:
            axB2.barh(y_pos, vals, left=left_t, color=tier_colors[tn], edgecolor="white", height=0.68, label=tn)
            for yy, lv_val, lf in zip(y_pos, vals, left_t):
                if lv_val >= 16:
                    axB2.text(lf + lv_val / 2, yy, f"{lv_val:.0f}%", ha="center", va="center",
                              color="white", fontsize=7.2, fontweight="bold")
            left_t += vals
    axB2.set_xlim(0, 100)
    axB2.set_xlabel("Phenotype Weight Energy (%)")
    axB2.tick_params(axis="y", left=False, labelleft=False)
    axB2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.5, frameon=False)
    axB2.set_title("Phenotype Tier Share")
    # Put panel label over both
    fig.text(0.73, 0.925, b_title, ha="center", fontsize=10.2, fontweight="bold")

    # --- Panel C: Top 2 GOLD (or best) LVs — loadings + 5-group SCID distribution ---
    gsC = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.52)
    top_picks = gold_c.head(2) if len(gold_c) >= 2 else contrib_df.sort_values("cv_mean_r", ascending=False).head(2)
    t_col_map = {"SCID": "#444444", "Clinician": "#d62728", "Self-Report": "#1f77b4"}
    for pi_ax, (_, rr) in enumerate(top_picks.iterrows()):
        ax_l = fig.add_subplot(gsC[0, pi_ax])
        md, lvs_n = rr["model"], rr["LV"]
        sub_l = load_df[(load_df["model"] == md) & (load_df["LV"] == lvs_n)]
        if len(sub_l) == 0:
            # Show raw load_y_lx from stored
            st = stored[md]
            k_i = int(lvs_n.replace("LV", "")) - 1
            sub_l = pd.DataFrame({
                "y_label": st["y_labels"], "y_tier": st["y_tiers"],
                "r_Y_Lx": st["load_y_lx"][:, k_i],
                "ci_lo": st["ci_lo"][:, k_i], "ci_hi": st["ci_hi"][:, k_i],
            })
        sub_l = sub_l.sort_values("r_Y_Lx", ascending=True)
        yp = np.arange(len(sub_l))
        cols = [t_col_map.get(t, "#777777") for t in sub_l["y_tier"]]
        vals = sub_l["r_Y_Lx"].to_numpy()
        err_lo = np.maximum(0.0, vals - sub_l["ci_lo"].to_numpy())
        err_hi = np.maximum(0.0, sub_l["ci_hi"].to_numpy() - vals)
        ax_l.barh(yp, vals, color=cols, alpha=0.88, height=0.72)
        ax_l.errorbar(vals, yp, xerr=[err_lo, err_hi], fmt="none", ecolor="black", elinewidth=0.8, capsize=1.5)
        ax_l.axvline(0, color="black", lw=0.8)
        ax_l.set_yticks(yp)
        ax_l.set_yticklabels(sub_l["y_label"], fontsize=6.9)
        ax_l.set_xlabel("r(Y, Brain LV)")
        ax_l.set_title(f"C{pi_ax+1}. {md} {lvs_n}\n(CV r={rr['cv_mean_r']:+.3f}, p_cv={rr['cv_p_perm']:.3f})", fontsize=9.0)
        if pi_ax == 0:
            from matplotlib.patches import Patch
            ax_l.legend(handles=[Patch(color=t_col_map[k], label=k) for k in ("SCID", "Clinician", "Self-Report")],
                        fontsize=6.8, loc="lower right", frameon=True)

    # --- Panel D: Correspondence Heatmap vs. 6 Headline Single-Modality GOLD LVs ---
    axD = fig.add_subplot(gs[1, 1])
    vs_show = vs_df[vs_df["is_gold"]].copy()
    if len(vs_show) == 0:
        vs_show = vs_df.copy()
    vs_show = vs_show.head(12)
    single_cols = ["T3_Morph_LV2", "T3_MIND_LV2", "T2_rsFC_LV1", "T1_rsFCPar_LV2", "T1_Morph_LV1", "T2_MINDEdge_LV2"]
    if len(vs_show) > 0:
        cmat = vs_show[single_cols].to_numpy(dtype=np.float64)
        imD = axD.imshow(cmat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        axD.set_xticks(range(len(single_cols)))
        axD.set_xticklabels(["T3\nMorph\nLV2", "T3\nMIND\nLV2", "T2\nrsFC\nLV1", "T1\nrsFCPar\nLV2", "T1\nMorph\nLV1", "T2\nMIND-E\nLV2"], fontsize=8.0)
        axD.set_yticks(range(len(vs_show)))
        axD.set_yticklabels([f"{r['model']} {r['LV']}" for _, r in vs_show.iterrows()], fontsize=7.8)
        for i in range(cmat.shape[0]):
            for j in range(cmat.shape[1]):
                v = cmat[i, j]
                if np.isfinite(v):
                    axD.text(j, i, f"{v:+.2f}", ha="center", va="center",
                             fontsize=7.6, color="white" if abs(v) > 0.52 else "black",
                             fontweight="bold" if abs(v) >= 0.45 else "normal")
        cbD = plt.colorbar(imD, ax=axD, fraction=0.04, pad=0.02)
        cbD.set_label("Pearson r (Brain LV scores)")
    axD.set_title("D. Omnibus Brain LV vs. Single-Modality GOLD LVs")

    out_fig = os.path.join(OMNI_DIR, "figU5_omnibus_multiblock.png")
    fig.savefig(out_fig, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved figure: {out_fig}")


if __name__ == "__main__":
    main()
