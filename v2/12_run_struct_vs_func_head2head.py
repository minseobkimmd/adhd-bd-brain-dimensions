"""Step 12: Head-to-Head Same-Sample Structure vs. Function PLSC Comparison (Parallel).

Strictly isolated inside d:/project/ds000030/analysis/unified_v2/.
Does NOT modify analysis/submission/, analysis/submission_v2/, or GitHub.

Compares cortical morphology and resting-state functional connectivity on the
EXACT SAME participants, EXACT SAME clinical blocks, and EXACT SAME 40x5
stratified CV folds (seed=42, B=5,000 matched permutations).
Parallelized cleanly across CPU cores with 1 BLAS thread per worker for exact
float64 arithmetic and ~8x wall-time speedup.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.machinery import SourceFileLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")

m03 = SourceFileLoader(
    "m03_h2h",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_run_unified_v2_rank2_diagnostics.py"),
).load_module()
m05 = SourceFileLoader(
    "m05_h2h",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "05_run_final_5_verifications.py"),
).load_module()
m18 = m03.m18
u10 = m03.u10

BASE_DIR = os.environ.get("DS000030_BASE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "unified_v2")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
TOTAL_FOLDS = N_SPLITS * N_REPEATS
N_PERM = 5000
N_PERM_RANK = 2000
N_BOOT_COS = 1000
CHUNK = 1000
N_WORKERS = min(8, max(2, (os.cpu_count() or 4) - 2))

CLIN6 = [
    "adult_attention", "adult_hyperactivity", "ymrs_score",
    "hamd_17", "bprs_mania", "bprs_depanx",
]
CLIN8 = CLIN6 + ["bprs_positive", "bprs_negative"]
SR8 = [
    "asrs_score", "bipollarii_mood", "bipollarii_energy", "chaphypo_total",
    "bis_2attimp", "bis_2motimp", "bis_2npimp", "hopkins_globalseverity",
]
Y_FULL16_COLS = ["SCID_ADHD", "SCID_BD"] + CLIN6 + SR8
Y_SYM14_COLS = CLIN6 + SR8
Y_CLIN8_COLS = CLIN8
Y_SYM16_COLS = CLIN8 + SR8

SHORT_LABELS = {
    "SCID_ADHD": "Dx: ADHD",
    "SCID_BD": "Dx: BD",
    "adult_attention": "ACDS Attn",
    "adult_hyperactivity": "ACDS Hyp",
    "ymrs_score": "YMRS",
    "hamd_17": "HAM-D 17",
    "bprs_mania": "BPRS Mania",
    "bprs_depanx": "BPRS Dep/Anx",
    "bprs_positive": "BPRS Pos",
    "bprs_negative": "BPRS Neg",
    "asrs_score": "ASRS",
    "bipollarii_mood": "Bip-II Mood",
    "bipollarii_energy": "Bip-II Energy",
    "chaphypo_total": "Chapman Hypo",
    "bis_2attimp": "BIS Attn",
    "bis_2motimp": "BIS Motor",
    "bis_2npimp": "BIS NonPlan",
    "hopkins_globalseverity": "HSCL GSI",
}

BLOCK_DEFS = {
    "CT": ("CT", "Raw_Z"),
    "SA": ("SA", "Raw_Z"),
    "FC_GSR": ("FC_GSR", "Raw_Z"),
    "FC_NoGSR_RC": ("FC_NoGSR_RC", "Raw_Z"),
    "CT+SA": ("CT+SA", "Raw_Z"),
    "GlobAdj_CT+SA": ("GlobAdj_CT+SA", "Raw_Z"),
    "SA_CLR": ("SA_CLR", "Raw_Z"),
    "CT+SA+FC_3Blk": ("CT+SA+FC", "3Block_Eq"),
    "CT+SA+FC_2Mod": ("CT+SA+FC", "2Mod_Eq"),
    "CT+SA+FC_RawZ": ("CT+SA+FC", "Raw_Z"),
}

# Worker-local cache so we only build fold caches once per worker per (cohort, dx_rm)
_W_STATE: dict = {}


def make_dx_dummies(g_vec: np.ndarray, ref: str = "ADHD") -> np.ndarray:
    groups = sorted(np.unique(g_vec).tolist())
    assert ref in groups, f"Reference group {ref} not in {groups}"
    non_ref = [g for g in groups if g != ref]
    return np.column_stack([(g_vec == g).astype(np.float64) for g in non_ref])


def make_unres_perms(n: int, n_perm: int, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(n) for _ in range(n_perm)], dtype=np.int32)


def make_wd_perms(g_vec: np.ndarray, n_perm: int, seed: int = SEED) -> np.ndarray:
    return m05.make_wd_perms(g_vec, n_perm, seed=seed)


def zscore_train_test(tr_mat: np.ndarray, te_mat: np.ndarray | None = None):
    mu = tr_mat.mean(axis=0, keepdims=True)
    sd = tr_mat.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(sd < 1e-10, 1.0, sd)
    tr_z = (tr_mat - mu) / sd
    if te_mat is None:
        return tr_z
    return tr_z, (te_mat - mu) / sd


def get_block_matrix(cache_item: dict, base_name: str, split: str) -> tuple[np.ndarray, list[slice]]:
    if base_name == "CT":
        return cache_item[f"CT_{split}"], [slice(0, 68)]
    if base_name == "SA":
        return cache_item[f"SA_{split}"], [slice(0, 68)]
    if base_name == "FC_GSR":
        return cache_item[f"FC_{split}"], [slice(0, 36)]
    if base_name == "FC_NoGSR_RC":
        return cache_item[f"FC_RC_{split}"], [slice(0, 36)]
    if base_name == "CT+SA":
        X = np.concatenate([cache_item[f"CT_{split}"], cache_item[f"SA_{split}"]], axis=1)
        return X, [slice(0, 68), slice(68, 136)]
    if base_name == "GlobAdj_CT+SA":
        return cache_item[f"GA_{split}"], [slice(0, 68), slice(68, 136)]
    if base_name == "SA_CLR":
        return cache_item[f"CLR_{split}"], [slice(0, 68)]
    if base_name == "CT+SA+FC":
        X = np.concatenate([cache_item[f"CT_{split}"], cache_item[f"SA_{split}"], cache_item[f"FC_{split}"]], axis=1)
        return X, [slice(0, 68), slice(68, 136), slice(136, 172)]
    raise ValueError(f"Unknown base_name={base_name}")


def get_x_slices(base_name: str, x_mode: str) -> list[slice]:
    if base_name == "CT+SA+FC":
        if x_mode == "3Block_Eq":
            return [slice(0, 68), slice(68, 136), slice(136, 172)]
        if x_mode == "2Mod_Eq":
            return [slice(0, 136), slice(136, 172)]
        return [slice(0, 172)]
    if base_name in ("CT+SA", "GlobAdj_CT+SA"):
        return [slice(0, 136)]
    if base_name in ("CT", "SA", "SA_CLR"):
        return [slice(0, 68)]
    if base_name in ("FC_GSR", "FC_NoGSR_RC"):
        return [slice(0, 36)]
    raise ValueError(base_name)


def orient_sign_vector(v: np.ndarray, y_cols: list[str], y_block: str,
                       lx_oof: np.ndarray | None = None, g_vec: np.ndarray | None = None) -> float:
    if y_block == "Y_Full16" and lx_oof is not None and g_vec is not None:
        m_ad = g_vec == "ADHD"
        m_bd = g_vec == "BP-only"
        return -1.0 if float(lx_oof[m_bd].mean()) < float(lx_oof[m_ad].mean()) else 1.0
    act_idx = [i for i, c in enumerate(y_cols) if c in ("ymrs_score", "bprs_mania")]
    if act_idx:
        s = float(np.mean(v[act_idx]))
        if abs(s) > 1e-8:
            return -1.0 if s < 0.0 else 1.0
    return -1.0 if float(np.mean(v)) < 0.0 else 1.0


def build_cohort_data(df_all: pd.DataFrame, sf: dict, fc: dict, groups: list[str]) -> dict:
    sf_idx = {str(p): i for i, p in enumerate(sf["participant_ids"])}
    fc_idx = {str(p): i for i, p in enumerate(fc["participant_ids"])}
    sub = df_all[
        df_all["scid_group5"].isin(groups)
        & df_all["participant_id"].isin(fc_idx)
        & df_all["participant_id"].isin(sf_idx)
    ].copy().reset_index(drop=True)

    assert sub[CLIN8 + SR8].isna().sum().sum() == 0, "Missing clinical values!"
    assert sub[["age", "gender_M", "scanner_35426", "eTIV_L", "mean_fd", "global_mean_ct", "global_tot_sa"]].isna().sum().sum() == 0

    pids = sub["participant_id"].astype(str).tolist()
    si = [sf_idx[p] for p in pids]
    fi = [fc_idx[p] for p in pids]

    ct = sf["ct_68"][si].astype(np.float64)
    sa = sf["sa_68"][si].astype(np.float64)
    fc_gsr = fc["fc_net_gsr"][fi].astype(np.float64)
    fc_nogsr = fc["fc_net_nogsr"][fi].astype(np.float64)
    fc_rc = fc_nogsr - fc_nogsr.mean(axis=1, keepdims=True)
    log_sa = np.log(np.maximum(sa, 1e-12))
    sa_clr = log_sa - log_sa.mean(axis=1, keepdims=True)

    sub["SCID_ADHD"] = sub["scid_group5"].isin(["ADHD", "BP+ADHD"]).astype(np.float64)
    sub["SCID_BD"] = sub["scid_group5"].isin(["BP-only", "BP+ADHD"]).astype(np.float64)

    g_vec = sub["scid_group5"].to_numpy()
    bat = sub["scanner_35426"].to_numpy(dtype=np.float64)
    bio_st = sub[["age", "gender_M", "eTIV_L"]].to_numpy(dtype=np.float64)
    bio_fc = sub[["age", "gender_M", "mean_fd"]].to_numpy(dtype=np.float64)
    ycov = sub[["age", "gender_M", "scanner_35426"]].to_numpy(dtype=np.float64)
    g_glob = sub[["global_mean_ct", "global_tot_sa"]].to_numpy(dtype=np.float64)
    dx_dum = make_dx_dummies(g_vec, ref="ADHD")
    assert np.linalg.matrix_rank(np.column_stack([np.ones(len(sub)), dx_dum])) == 1 + dx_dum.shape[1]

    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(rskf.split(np.zeros((len(sub), 1)), g_vec))
    for tr, _ in splits:
        assert np.all(dx_dum[tr].sum(axis=0) >= 5), "Training fold has too few subjects in a group!"

    return {
        "df": sub, "pids": pids, "g_vec": g_vec, "n": len(sub),
        "ct": ct, "sa": sa, "sa_clr": sa_clr,
        "fc_gsr": fc_gsr, "fc_rc": fc_rc,
        "bat": bat, "bio_st": bio_st, "bio_fc": bio_fc,
        "ycov": ycov, "g_glob": g_glob, "dx_dum": dx_dum, "splits": splits,
    }


def build_h2h_cache(coh: dict, dx_remove: bool) -> tuple[list[dict], dict]:
    dx = coh["dx_dum"] if dx_remove else None
    st_raw = np.concatenate([coh["ct"], coh["sa"]], axis=1)
    clr_pair = np.concatenate([coh["ct"], coh["sa_clr"]], axis=1)
    bat = coh["bat"]
    bio_st = coh["bio_st"]
    bio_fc = coh["bio_fc"]
    g_glob = coh["g_glob"]
    fc_gsr = coh["fc_gsr"]
    fc_rc = coh["fc_rc"]

    cache = []
    for tr, te in coh["splits"]:
        cb_s = u10.fit_combat(st_raw[tr], bat[tr], bio_st[tr])
        str_c = u10.apply_combat(st_raw[tr], bat[tr], bio_st[tr], cb_s)
        ste_c = u10.apply_combat(st_raw[te], bat[te], bio_st[te], cb_s)
        cst_tr = np.column_stack([bio_st[tr], dx[tr]]) if dx_remove else bio_st[tr]
        cst_te = np.column_stack([bio_st[te], dx[te]]) if dx_remove else bio_st[te]
        Zst_tr, Zst_te = m03.resid_zscore(str_c, cst_tr, ste_c, cst_te)

        cga_tr = np.column_stack([cst_tr, g_glob[tr]])
        cga_te = np.column_stack([cst_te, g_glob[te]])
        Zga_tr, Zga_te = m03.resid_zscore(str_c, cga_tr, ste_c, cga_te)

        cb_clr = u10.fit_combat(clr_pair[tr], bat[tr], bio_st[tr])
        clr_tr_c = u10.apply_combat(clr_pair[tr], bat[tr], bio_st[tr], cb_clr)
        clr_te_c = u10.apply_combat(clr_pair[te], bat[te], bio_st[te], cb_clr)
        Zclr_tr, Zclr_te = m03.resid_zscore(clr_tr_c[:, 68:], cst_tr, clr_te_c[:, 68:], cst_te)

        cb_f = u10.fit_combat(fc_gsr[tr], bat[tr], bio_fc[tr])
        ftr_c = u10.apply_combat(fc_gsr[tr], bat[tr], bio_fc[tr], cb_f)
        fte_c = u10.apply_combat(fc_gsr[te], bat[te], bio_fc[te], cb_f)
        cfc_tr = np.column_stack([bio_fc[tr], dx[tr]]) if dx_remove else bio_fc[tr]
        cfc_te = np.column_stack([bio_fc[te], dx[te]]) if dx_remove else bio_fc[te]
        Zfc_tr, Zfc_te = m03.resid_zscore(ftr_c, cfc_tr, fte_c, cfc_te)

        cb_fr = u10.fit_combat(fc_rc[tr], bat[tr], bio_fc[tr])
        frtr_c = u10.apply_combat(fc_rc[tr], bat[tr], bio_fc[tr], cb_fr)
        frte_c = u10.apply_combat(fc_rc[te], bat[te], bio_fc[te], cb_fr)
        Zfrc_tr, Zfrc_te = m03.resid_zscore(frtr_c, cfc_tr, frte_c, cfc_te)

        cache.append({
            "tr": tr, "te": te,
            "CT_tr": Zst_tr[:, :68], "SA_tr": Zst_tr[:, 68:],
            "CT_te": Zst_te[:, :68], "SA_te": Zst_te[:, 68:],
            "GA_tr": Zga_tr, "GA_te": Zga_te,
            "CLR_tr": Zclr_tr, "CLR_te": Zclr_te,
            "FC_tr": Zfc_tr, "FC_te": Zfc_te,
            "FC_RC_tr": Zfrc_tr, "FC_RC_te": Zfrc_te,
        })

    cb_sf = u10.fit_combat(st_raw, bat, bio_st)
    st_f = u10.apply_combat(st_raw, bat, bio_st, cb_sf)
    cst_f = np.column_stack([bio_st, dx]) if dx_remove else bio_st
    Zst_f = m03.resid_zscore(st_f, cst_f)
    Zga_f = m03.resid_zscore(st_f, np.column_stack([cst_f, g_glob]))

    cb_cf = u10.fit_combat(clr_pair, bat, bio_st)
    clr_f = u10.apply_combat(clr_pair, bat, bio_st, cb_cf)
    Zclr_f = m03.resid_zscore(clr_f[:, 68:], cst_f)

    cb_ff = u10.fit_combat(fc_gsr, bat, bio_fc)
    fc_f = u10.apply_combat(fc_gsr, bat, bio_fc, cb_ff)
    cfc_f = np.column_stack([bio_fc, dx]) if dx_remove else bio_fc
    Zfc_f = m03.resid_zscore(fc_f, cfc_f)

    cb_frf = u10.fit_combat(fc_rc, bat, bio_fc)
    frc_f = u10.apply_combat(fc_rc, bat, bio_fc, cb_frf)
    Zfrc_f = m03.resid_zscore(frc_f, cfc_f)

    full_x = {
        "CT": Zst_f[:, :68], "SA": Zst_f[:, 68:], "CT+SA": Zst_f,
        "GlobAdj_CT+SA": Zga_f, "SA_CLR": Zclr_f,
        "FC_GSR": Zfc_f, "FC_NoGSR_RC": Zfrc_f,
        "CT+SA+FC": np.concatenate([Zst_f, Zfc_f], axis=1),
    }
    return cache, full_x


def _init_worker():
    df_all = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    sf = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    fc = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    _W_STATE["df_all"] = df_all
    _W_STATE["sf"] = {k: sf[k] for k in sf.keys()}
    _W_STATE["fc"] = {k: fc[k] for k in fc.keys()}
    _W_STATE["cohs"] = {}
    _W_STATE["caches"] = {}


def _get_worker_data(coh_key: str, dx_rm: bool):
    grp_map = {
        "N71": ["ADHD", "BP-only", "BP+ADHD"],
        "N98": ["ADHD", "BP-only", "BP+ADHD", "SCHZ"],
        "N59": ["ADHD", "BP-only"],
    }
    if coh_key not in _W_STATE["cohs"]:
        _W_STATE["cohs"][coh_key] = build_cohort_data(
            _W_STATE["df_all"], _W_STATE["sf"], _W_STATE["fc"], grp_map[coh_key]
        )
    ck = (coh_key, dx_rm)
    if ck not in _W_STATE["caches"]:
        _W_STATE["caches"][ck] = build_h2h_cache(_W_STATE["cohs"][coh_key], dx_remove=dx_rm)
    return _W_STATE["cohs"][coh_key], _W_STATE["caches"][ck][0], _W_STATE["caches"][ck][1]


def boot_abs_cos_ci(Xf_a: np.ndarray, Xf_b: np.ndarray, Yf: np.ndarray,
                    g_vec: np.ndarray, n_boot: int = N_BOOT_COS, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    g_idxs = [np.flatnonzero(g_vec == g) for g in sorted(np.unique(g_vec))]
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(gi, size=len(gi), replace=True) for gi in g_idxs])
        Yb = Yf[idx]
        denom = float(len(idx) - 1)
        _, _, Vta = np.linalg.svd((Xf_a[idx].T @ Yb) / denom, full_matrices=False)
        _, _, Vtb = np.linalg.svd((Xf_b[idx].T @ Yb) / denom, full_matrices=False)
        vals[b] = abs(float(np.dot(Vta[0], Vtb[0])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run_shared_y_plsc_suite(
    coh: dict, cache: list[dict], full_x: dict,
    y_block: str, y_cols: list[str], y_mode: str, y_slices: list[slice],
    dx_remove: bool, block_names: list[str], P_idx: np.ndarray,
    n_lv_eval: int = 2, transfer_pairs: list[tuple[str, str]] | None = None,
) -> tuple[list[dict], dict]:
    n = coh["n"]
    q = len(y_cols)
    g_vec = coh["g_vec"]
    groups = sorted(np.unique(g_vec).tolist())
    Y_raw = coh["df"][y_cols].to_numpy(dtype=np.float64)
    ycov = np.column_stack([coh["ycov"], coh["dx_dum"]]) if dx_remove else coh["ycov"]
    n_perm = P_idx.shape[0]
    n_folds = len(cache)
    n_lv = min(n_lv_eval, q)

    Yz_full = m03.resid_zscore(Y_raw, ycov)
    y_sc_f = m03.block_scales(Yz_full, y_slices, y_mode)
    Yf_b = m03.apply_blk(Yz_full, y_slices, y_sc_f)

    full_models = {}
    for bn in block_names:
        base_name, x_mode = BLOCK_DEFS[bn]
        x_sls = get_x_slices(base_name, x_mode)
        Xf_raw = full_x[base_name]
        x_sc_f = m03.block_scales(Xf_raw, x_sls, x_mode)
        Xf_b = m03.apply_blk(Xf_raw, x_sls, x_sc_f)
        S_f = (Xf_b.T @ Yf_b) / float(n - 1)
        Uf, sf_val, Vtf = np.linalg.svd(S_f, full_matrices=False)
        full_models[bn] = {
            "U": Uf[:, :n_lv].copy(),
            "V": Vtf[:n_lv].T.copy(),
            "s": sf_val[:n_lv].copy(),
            "cov_pct": (sf_val ** 2) / max(float(np.sum(sf_val ** 2)), 1e-18) * 100.0,
            "Xf_b": Xf_b,
            "base_name": base_name,
        }

    obs_r_sum = {bn: np.zeros(n_lv, dtype=np.float64) for bn in block_names}
    null_r_sum = {bn: np.zeros((n_perm, n_lv), dtype=np.float64) for bn in block_names}
    lx_oof_sum = {bn: np.zeros((n, n_lv), dtype=np.float64) for bn in block_names}
    ly_oof_sum = {bn: np.zeros((n, n_lv), dtype=np.float64) for bn in block_names}
    cnt_oof = np.zeros(n, dtype=np.float64)
    v_anchor = {}

    transfer_pairs = transfer_pairs or []
    xm_obs_sum = {(s, t): 0.0 for (s, t) in transfer_pairs}
    xm_null_sum = {(s, t): np.zeros(n_perm, dtype=np.float64) for (s, t) in transfer_pairs}
    xm_oof_x_sum = {(s, t): np.zeros(n, dtype=np.float64) for (s, t) in transfer_pairs}
    xm_oof_y_sum = {(s, t): np.zeros(n, dtype=np.float64) for (s, t) in transfer_pairs}
    xm_anchor = {}

    for fi, f in enumerate(cache):
        tr, te = f["tr"], f["te"]
        n_tr, n_te = len(tr), len(te)
        denom = float(n_tr - 1)
        M_tr, A_te = m18.build_resid_ops(ycov[tr], ycov[te])

        Ytr_r = M_tr @ Y_raw[tr]
        Yte_r = Y_raw[te] - A_te @ Y_raw[tr]
        Ytr_z, Yte_z = zscore_train_test(Ytr_r, Yte_r)
        y_sc = m03.block_scales(Ytr_z, y_slices, y_mode)
        Ytr_b = m03.apply_blk(Ytr_z, y_slices, y_sc)
        Yte_b = m03.apply_blk(Yte_z, y_slices, y_sc)

        fold_x = {}
        for bn in block_names:
            base_name, x_mode = BLOCK_DEFS[bn]
            x_sls = get_x_slices(base_name, x_mode)
            Xtr_raw, _ = get_block_matrix(f, base_name, "tr")
            Xte_raw, _ = get_block_matrix(f, base_name, "te")
            x_sc = m03.block_scales(Xtr_raw, x_sls, x_mode)
            Xtr_b = m03.apply_blk(Xtr_raw, x_sls, x_sc)
            Xte_b = m03.apply_blk(Xte_raw, x_sls, x_sc)

            U, _, Vt = np.linalg.svd((Xtr_b.T @ Ytr_b) / denom, full_matrices=False)
            Uk, Vk = U[:, :n_lv].copy(), Vt[:n_lv].T.copy()
            if fi == 0:
                v_anchor[bn] = Vk.copy()
            else:
                for k in range(n_lv):
                    if float(np.dot(Vk[:, k], v_anchor[bn][:, k])) < 0.0:
                        Uk[:, k] = -Uk[:, k]
                        Vk[:, k] = -Vk[:, k]

            lxt = Xte_b @ Uk
            lyt = Yte_b @ Vk
            for k in range(n_lv):
                r_k = float(np.corrcoef(lxt[:, k], lyt[:, k])[0, 1])
                obs_r_sum[bn][k] += r_k if np.isfinite(r_k) else 0.0
            lx_oof_sum[bn][te] += lxt
            ly_oof_sum[bn][te] += lyt
            fold_x[bn] = {
                "Xtr_b": Xtr_b, "Xte_b": Xte_b,
                "K_tr": (Xtr_b @ Xtr_b.T) / (denom * denom),
                "K_te": (Xte_b @ Xtr_b.T) / denom,
                "V1": Vk[:, 0].copy(),
            }
        cnt_oof[te] += 1.0

        xm_fold_data = {}
        y_sd_r = np.where(Ytr_r.std(axis=0, ddof=1) < 1e-10, 1.0, Ytr_r.std(axis=0, ddof=1))
        for (src, tgt) in transfer_pairs:
            v_src = fold_x[src]["V1"]
            if fi == 0:
                xm_anchor[(src, tgt)] = v_src.copy()
            elif float(np.dot(v_src, xm_anchor[(src, tgt)])) < 0.0:
                v_src = -v_src
            y_tr_1 = Ytr_b @ v_src
            y_te_1 = Yte_b @ v_src
            Xt_tr = fold_x[tgt]["Xtr_b"]
            Xt_te = fold_x[tgt]["Xte_b"]
            u_tgt = Xt_tr.T @ y_tr_1
            un = float(np.linalg.norm(u_tgt))
            if un > 1e-12:
                u_tgt = u_tgt / un
            tx_te = Xt_te @ u_tgt
            r_xm = float(np.corrcoef(tx_te, y_te_1)[0, 1])
            xm_obs_sum[(src, tgt)] += r_xm if np.isfinite(r_xm) else 0.0
            xm_oof_x_sum[(src, tgt)][te] += tx_te
            xm_oof_y_sum[(src, tgt)][te] += y_te_1

            w_raw = v_src / y_sd_r
            for sl, sc in zip(y_slices, y_sc):
                w_raw[sl] = w_raw[sl] / sc
            xm_fold_data[(src, tgt)] = (Y_raw @ w_raw, Xt_te @ Xt_tr.T)

        for st in range(0, n_perm, CHUNK):
            en = min(st + CHUNK, n_perm)
            C = en - st
            Pc = P_idx[st:en]

            Yt_raw = Y_raw[Pc[:, tr]].transpose(1, 0, 2).reshape(n_tr, C * q)
            Ye_raw = Y_raw[Pc[:, te]].transpose(1, 0, 2).reshape(n_te, C * q)
            Yt = (M_tr @ Yt_raw).reshape(n_tr, C, q)
            Ye = (Ye_raw - A_te @ Yt_raw).reshape(n_te, C, q)
            rm = Yt.mean(axis=0, keepdims=True)
            rs = np.where(Yt.std(axis=0, ddof=1, keepdims=True) < 1e-10, 1.0, Yt.std(axis=0, ddof=1, keepdims=True))
            Yt = (Yt - rm) / rs
            Ye = (Ye - rm) / rs
            if y_mode != "Raw_Z":
                for sl in y_slices:
                    bn_norm = np.sqrt(np.maximum(np.sum(Yt[:, :, sl] ** 2, axis=(0, 2), keepdims=True), 1e-18))
                    Yt[:, :, sl] /= bn_norm
                    Ye[:, :, sl] /= bn_norm
            Y2d = Yt.reshape(n_tr, C * q)
            Yt_T = Yt.transpose(1, 2, 0)
            Ye_C = Ye.transpose(1, 0, 2)

            for bn in block_names:
                fx = fold_x[bn]
                KY = (fx["K_tr"] @ Y2d).reshape(n_tr, C, q).transpose(1, 0, 2)
                Kte_Y = (fx["K_te"] @ Y2d).reshape(n_te, C, q).transpose(1, 0, 2)
                G = np.matmul(Yt_T, KY)
                _, evec = np.linalg.eigh(G)
                Vtop = evec[:, :, -n_lv:][:, :, ::-1]
                null_r_sum[bn][st:en] += m18.batched_pearson_r(np.matmul(Kte_Y, Vtop), np.matmul(Ye_C, Vtop))

            for (src, tgt) in transfer_pairs:
                y1_all, Kt_te_raw = xm_fold_data[(src, tgt)]
                y1_tr = M_tr @ y1_all[Pc[:, tr]].T
                y1_te = y1_all[Pc[:, te]].T - A_te @ y1_all[Pc[:, tr]].T
                tx_p = Kt_te_raw @ y1_tr
                tx_c = tx_p - tx_p.mean(axis=0, keepdims=True)
                y_c = y1_te - y1_te.mean(axis=0, keepdims=True)
                num = np.sum(tx_c * y_c, axis=0)
                den = np.sqrt(np.maximum(np.sum(tx_c ** 2, axis=0) * np.sum(y_c ** 2, axis=0), 1e-24))
                xm_null_sum[(src, tgt)][st:en] += num / den

    rows = []
    artifacts = {"y_cols": y_cols, "full_models": {}, "lx_oof": {}, "ly_oof": {}, "transfer": {}, "Yf_b": Yf_b}
    for bn in block_names:
        fm = full_models[bn]
        lx_oof = lx_oof_sum[bn] / cnt_oof[:, None]
        ly_oof = ly_oof_sum[bn] / cnt_oof[:, None]
        U_f, V_f = fm["U"].copy(), fm["V"].copy()
        for k in range(n_lv):
            sgn_oof = orient_sign_vector(v_anchor[bn][:, k], y_cols, y_block, lx_oof[:, k], g_vec)
            lx_oof[:, k] *= sgn_oof
            ly_oof[:, k] *= sgn_oof
            sgn_f = orient_sign_vector(V_f[:, k], y_cols, y_block, fm["Xf_b"] @ U_f[:, k], g_vec)
            U_f[:, k] *= sgn_f
            V_f[:, k] *= sgn_f

            cv_r = float(obs_r_sum[bn][k] / n_folds)
            null_r = null_r_sum[bn][:, k] / n_folds
            p_cv = float((1 + np.sum(null_r >= cv_r)) / (n_perm + 1))
            r_oof = float(stats.pearsonr(lx_oof[:, k], ly_oof[:, k])[0])

            lx_wd, ly_wd = lx_oof[:, k].copy(), ly_oof[:, k].copy()
            for g in groups:
                mg = g_vec == g
                lx_wd[mg] -= lx_wd[mg].mean()
                ly_wd[mg] -= ly_wd[mg].mean()
            r_wd = float(stats.pearsonr(lx_wd, ly_wd)[0])
            c_tot = float(np.cov(lx_oof[:, k], ly_oof[:, k], ddof=1)[0, 1])
            c_win = float(np.sum(lx_wd * ly_wd) / float(n - 1))
            wd_cov_pct = 100.0 * c_win / c_tot if abs(c_tot) > 1e-12 else np.nan
            lx_z = (lx_oof[:, k] - lx_oof[:, k].mean()) / max(lx_oof[:, k].std(ddof=1), 1e-12)

            row = {
                "Cohort": f"N{n}", "Y_Block": y_block, "Y_Mode": y_mode,
                "Dx_Mode": "WithinDx" if dx_remove else "DxRet",
                "Non_LCGO": int(y_block == "Y_Full16"),
                "X_Block": bn, "LV": f"LV{k + 1}",
                "Cov_Pct": float(fm["cov_pct"][k]),
                "CV_r": cv_r, "p_cv": p_cv,
                "r_OOF": r_oof, "r_OOF_WD": r_wd, "WD_Cov_Pct": wd_cov_pct,
                "Full_s": float(fm["s"][k]),
            }
            for g in groups:
                mg = g_vec == g
                row[f"r_{g}"] = float(stats.pearsonr(lx_oof[mg, k], ly_oof[mg, k])[0])
                row[f"mBrain_{g}"] = float(lx_z[mg].mean())

            u_sq = U_f[:, k] ** 2
            u_tot = max(float(u_sq.sum()), 1e-18)
            base_name = fm["base_name"]
            if base_name == "CT":
                row["wE_CT"], row["wE_SA"], row["wE_FC"] = 100.0, 0.0, 0.0
            elif base_name in ("SA", "SA_CLR"):
                row["wE_CT"], row["wE_SA"], row["wE_FC"] = 0.0, 100.0, 0.0
            elif base_name in ("FC_GSR", "FC_NoGSR_RC"):
                row["wE_CT"], row["wE_SA"], row["wE_FC"] = 0.0, 0.0, 100.0
            elif base_name in ("CT+SA", "GlobAdj_CT+SA"):
                row["wE_CT"] = 100.0 * float(u_sq[:68].sum()) / u_tot
                row["wE_SA"] = 100.0 * float(u_sq[68:136].sum()) / u_tot
                row["wE_FC"] = 0.0
            elif base_name == "CT+SA+FC":
                row["wE_CT"] = 100.0 * float(u_sq[:68].sum()) / u_tot
                row["wE_SA"] = 100.0 * float(u_sq[68:136].sum()) / u_tot
                row["wE_FC"] = 100.0 * float(u_sq[136:172].sum()) / u_tot

            v_sq = V_f[:, k] ** 2
            v_tot = max(float(v_sq.sum()), 1e-18)
            idx_dx = [i for i, c in enumerate(y_cols) if c.startswith("SCID_")]
            idx_cl = [i for i, c in enumerate(y_cols) if c in CLIN8]
            idx_sr = [i for i, c in enumerate(y_cols) if c in SR8]
            row["wE_Dx"] = 100.0 * float(v_sq[idx_dx].sum()) / v_tot if idx_dx else 0.0
            row["wE_Clin"] = 100.0 * float(v_sq[idx_cl].sum()) / v_tot if idx_cl else 0.0
            row["wE_SR"] = 100.0 * float(v_sq[idx_sr].sum()) / v_tot if idx_sr else 0.0
            rows.append(row)

        artifacts["full_models"][bn] = {"U": U_f, "V": V_f, "Xf_b": fm["Xf_b"]}
        artifacts["lx_oof"][bn] = lx_oof
        artifacts["ly_oof"][bn] = ly_oof

    for (src, tgt) in transfer_pairs:
        cv_xm = float(xm_obs_sum[(src, tgt)] / n_folds)
        null_xm = xm_null_sum[(src, tgt)] / n_folds
        p_xm = float((1 + np.sum(null_xm >= cv_xm)) / (n_perm + 1))
        tx_oof = xm_oof_x_sum[(src, tgt)] / cnt_oof
        ty_oof = xm_oof_y_sum[(src, tgt)] / cnt_oof
        artifacts["transfer"][(src, tgt)] = {
            "CV_r": cv_xm, "p_perm": p_xm, "r_OOF": float(stats.pearsonr(tx_oof, ty_oof)[0]),
        }
    return rows, artifacts


def compare_struct_vs_func(
    coh: dict, y_block: str, y_mode: str, dx_remove: bool,
    artifacts: dict, summary_rows: list[dict],
    struct_blocks: list[str], fc_block: str,
    v_ref_act_n98_clin8: np.ndarray | None = None,
) -> list[dict]:
    g_vec = coh["g_vec"]
    groups = sorted(np.unique(g_vec).tolist())
    y_cols = artifacts["y_cols"]
    q = len(y_cols)
    v_eq = np.ones(q, dtype=np.float64) / np.sqrt(float(q))
    sum_map = {(r["X_Block"], r["LV"]): r for r in summary_rows}
    Vf_fc = artifacts["full_models"][fc_block]["V"][:, 0]
    Xf_fc = artifacts["full_models"][fc_block]["Xf_b"]
    t_fc_oof = artifacts["lx_oof"][fc_block][:, 0]
    Yf_b = artifacts["Yf_b"]

    out_rows = []
    for sb in struct_blocks:
        Vf_st = artifacts["full_models"][sb]["V"][:, 0]
        Xf_st = artifacts["full_models"][sb]["Xf_b"]
        t_st_oof = artifacts["lx_oof"][sb][:, 0]
        cos_signed = float(np.dot(Vf_st, Vf_fc))
        r_v, p_v = stats.pearsonr(Vf_st, Vf_fc)
        ci_lo, ci_hi = boot_abs_cos_ci(Xf_st, Xf_fc, Yf_b, g_vec)

        clin8_idx = [y_cols.index(c) for c in CLIN8 if c in y_cols]
        if v_ref_act_n98_clin8 is not None and len(clin8_idx) == len(CLIN8):
            vst_c8 = Vf_st[clin8_idx]
            vfc_c8 = Vf_fc[clin8_idx]
            cos_act_st = abs(float(np.dot(vst_c8 / max(np.linalg.norm(vst_c8), 1e-12), v_ref_act_n98_clin8)))
            cos_act_fc = abs(float(np.dot(vfc_c8 / max(np.linalg.norm(vfc_c8), 1e-12), v_ref_act_n98_clin8)))
        else:
            cos_act_st, cos_act_fc = np.nan, np.nan

        r_tt, p_tt = stats.pearsonr(t_st_oof, t_fc_oof)
        ts_wd, tf_wd = t_st_oof.copy(), t_fc_oof.copy()
        for g in groups:
            mg = g_vec == g
            ts_wd[mg] -= ts_wd[mg].mean()
            tf_wd[mg] -= tf_wd[mg].mean()
        r_tt_wd, p_tt_wd = stats.pearsonr(ts_wd, tf_wd)

        tr_m2f = artifacts["transfer"].get((sb, fc_block), {})
        tr_f2m = artifacts["transfer"].get((fc_block, sb), {})
        r_st = sum_map[(sb, "LV1")]
        r_fc = sum_map[(fc_block, "LV1")]

        row = {
            "Cohort": f"N{coh['n']}", "Y_Block": y_block, "Y_Mode": y_mode,
            "Dx_Mode": "WithinDx" if dx_remove else "DxRet",
            "Struct_Block": sb, "FC_Block": fc_block,
            "CV_r_Struct": r_st["CV_r"], "p_Struct": r_st["p_cv"],
            "CV_r_FC": r_fc["CV_r"], "p_FC": r_fc["p_cv"],
            "abs_cos_V": abs(cos_signed), "signed_cos_V": cos_signed,
            "cos_CI_lo": ci_lo, "cos_CI_hi": ci_hi,
            "r_V_items": float(r_v), "p_V_items": float(p_v),
            "abs_cos_Veq_Struct": abs(float(np.dot(Vf_st, v_eq))),
            "abs_cos_Veq_FC": abs(float(np.dot(Vf_fc, v_eq))),
            "abs_cos_Act98_Struct": cos_act_st, "abs_cos_Act98_FC": cos_act_fc,
            "r_tOOF_All": float(r_tt), "p_tOOF_All": float(p_tt),
            "r_tOOF_WD": float(r_tt_wd), "p_tOOF_WD": float(p_tt_wd),
            "Transfer_M2F_CV_r": tr_m2f.get("CV_r", np.nan), "Transfer_M2F_p": tr_m2f.get("p_perm", np.nan),
            "Transfer_M2F_OOF_r": tr_m2f.get("r_OOF", np.nan),
            "Transfer_F2M_CV_r": tr_f2m.get("CV_r", np.nan), "Transfer_F2M_p": tr_f2m.get("p_perm", np.nan),
            "Transfer_F2M_OOF_r": tr_f2m.get("r_OOF", np.nan),
        }
        for g in groups:
            mg = g_vec == g
            row[f"r_tOOF_{g}"] = float(stats.pearsonr(t_st_oof[mg], t_fc_oof[mg])[0])
        out_rows.append(row)
    return out_rows


def _run_suite_job(job: dict) -> dict:
    ts = time.time()
    coh_key = job["coh_key"]
    dx_rm = job["dx_rm"]
    coh, cache, full_x = _get_worker_data(coh_key, dx_rm)
    P_idx = make_wd_perms(coh["g_vec"], N_PERM, SEED) if dx_rm else make_unres_perms(coh["n"], N_PERM, SEED)

    rows, art = run_shared_y_plsc_suite(
        coh, cache, full_x,
        job["y_block"], job["y_cols"], job["y_mode"], job["y_slices"],
        dx_rm, job["blocks"], P_idx, n_lv_eval=2, transfer_pairs=job["transfer_pairs"],
    )

    weights = []
    n_lv_w = 2 if job["y_block"] == "Y_Full16" else 1
    for bn in job["blocks"]:
        V = art["full_models"][bn]["V"]
        for k in range(min(n_lv_w, V.shape[1])):
            for i, col in enumerate(job["y_cols"]):
                weights.append({
                    "Cohort": coh_key, "Y_Block": job["y_block"], "Y_Mode": job["y_mode"],
                    "Dx_Mode": "WithinDx" if dx_rm else "DxRet",
                    "X_Block": bn, "LV": f"LV{k + 1}",
                    "Item": col, "Short": SHORT_LABELS[col], "Weight": float(V[i, k]),
                })

    xm_rows = compare_struct_vs_func(
        coh, job["y_block"], job["y_mode"], dx_rm, art, rows,
        ["CT+SA", "GlobAdj_CT+SA", "SA_CLR"], "FC_GSR", job["v_ref_act_n98"],
    )
    if job["add_nogsr_rc"]:
        xm_rows.extend(compare_struct_vs_func(
            coh, job["y_block"], job["y_mode"], dx_rm, art, rows,
            ["GlobAdj_CT+SA"], "FC_NoGSR_RC", job["v_ref_act_n98"],
        ))

    extra = {}
    if coh_key == "N71" and job["y_block"] == "Y_Sym16" and dx_rm:
        extra["N71_Sym16_WD_t_morph"] = art["lx_oof"]["GlobAdj_CT+SA"][:, 0].copy()
        extra["N71_Sym16_WD_t_fc"] = art["lx_oof"]["FC_GSR"][:, 0].copy()
        extra["N71_g_vec"] = coh["g_vec"].copy()

    return {
        "label": f"{coh_key} | {job['y_block']} ({job['y_mode']}) | {'WithinDx' if dx_rm else 'DxRet'}",
        "elapsed": time.time() - ts,
        "summary": rows,
        "xm": xm_rows,
        "weights": weights,
        "extra": extra,
    }


def _run_n59_rank1_job(_: int) -> list[dict]:
    coh59, cache59, full_x59 = _get_worker_data("N59", False)
    n = coh59["n"]
    y_cols = ["SCID_BD"] + CLIN6 + SR8
    Y_raw = coh59["df"][y_cols].to_numpy(dtype=np.float64)
    q = Y_raw.shape[1]
    ycov = coh59["ycov"]
    X_full = full_x59["CT+SA+FC"]
    rng = np.random.default_rng(SEED)
    P = np.array([rng.permutation(n) for _ in range(N_PERM_RANK)], dtype=np.int32)
    n_folds = len(cache59)

    models = [
        ("3Block_EqxTier_Eq", "3Block_Eq", "Tier_Eq", [slice(0, 68), slice(68, 136), slice(136, 172)], [slice(0, 1), slice(1, 7), slice(7, 15)]),
        ("3Block_EqxRaw_Z",   "3Block_Eq", "Raw_Z",   [slice(0, 68), slice(68, 136), slice(136, 172)], [slice(0, 15)]),
        ("2Mod_EqxRaw_Z",     "2Mod_Eq",   "Raw_Z",   [slice(0, 136), slice(136, 172)],                [slice(0, 15)]),
        ("Raw_ZxRaw_Z",       "Raw_Z",     "Raw_Z",   [slice(0, 172)],                                 [slice(0, 15)]),
    ]
    rows = []
    Yz_full = m03.resid_zscore(Y_raw, ycov)
    for mnm, xm, ym, x_sls, y_sls in models:
        x_sc_f = m03.block_scales(X_full, x_sls, xm)
        y_sc_f = m03.block_scales(Yz_full, y_sls, ym)
        Xf_b = m03.apply_blk(X_full, x_sls, x_sc_f)
        Yf_b = m03.apply_blk(Yz_full, y_sls, y_sc_f)
        Uf, _, _ = np.linalg.svd((Xf_b.T @ Yf_b) / float(n - 1), full_matrices=False)
        t1_f = Xf_b @ Uf[:, 0]
        beta1_f = (t1_f @ Yf_b) / max(float(t1_f @ t1_f), 1e-12)
        Yhat1_res = np.outer(t1_f, beta1_f)
        E_Y_res = Yf_b - Yhat1_res

        obs_lv2_r = obs_dcov2 = obs_defl_r = 0.0
        null_lv2_unres = np.zeros(N_PERM_RANK, dtype=np.float64)
        null_dcov2_unres = np.zeros(N_PERM_RANK, dtype=np.float64)
        null_defl = np.zeros(N_PERM_RANK, dtype=np.float64)
        null_fl_lv2 = np.zeros(N_PERM_RANK, dtype=np.float64)
        null_fl_dcov2 = np.zeros(N_PERM_RANK, dtype=np.float64)

        for f in cache59:
            tr, te = f["tr"], f["te"]
            n_tr, n_te = len(tr), len(te)
            denom = float(n_tr - 1)
            M_tr, A_te = m18.build_resid_ops(ycov[tr], ycov[te])

            Xtr = np.concatenate([f["CT_tr"], f["SA_tr"], f["FC_tr"]], axis=1)
            Xte = np.concatenate([f["CT_te"], f["SA_te"], f["FC_te"]], axis=1)
            x_sc = m03.block_scales(Xtr, x_sls, xm)
            Xtr_b = m03.apply_blk(Xtr, x_sls, x_sc)
            Xte_b = m03.apply_blk(Xte, x_sls, x_sc)

            Ytr_r = M_tr @ Y_raw[tr]
            Yte_r = Y_raw[te] - A_te @ Y_raw[tr]
            Ytr_z, Yte_z = zscore_train_test(Ytr_r, Yte_r)
            y_sc = m03.block_scales(Ytr_z, y_sls, ym)
            Ytr_b = m03.apply_blk(Ytr_z, y_sls, y_sc)
            Yte_b = m03.apply_blk(Yte_z, y_sls, y_sc)

            U, _, Vt = np.linalg.svd((Xtr_b.T @ Ytr_b) / denom, full_matrices=False)
            U2, V2 = U[:, :2], Vt[:2].T
            lxt, lyt = Xte_b @ U2, Yte_b @ V2
            obs_lv2_r += float(stats.pearsonr(lxt[:, 1], lyt[:, 1])[0])
            lc2 = lxt[:, 1] - lxt[:, 1].mean()
            yc2 = lyt[:, 1] - lyt[:, 1].mean()
            obs_dcov2 += float((lc2 @ yc2) / float(n_te - 1))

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

            K_tr = (Xtr_b @ Xtr_b.T) / (denom * denom)
            K_te = (Xte_b @ Xtr_b.T) / denom
            Xte_c_K = ((Xte_b - Xte_b.mean(0, keepdims=True)) @ Xtr_b.T) / denom
            Kd_tr = (Xd_tr @ Xd_tr.T) / (denom * denom)
            Kd_te = (Xd_te @ Xd_tr.T) / denom
            Yd_all = np.zeros((n, q), dtype=np.float64)
            Yd_all[tr], Yd_all[te] = Yd_tr, Yd_te

            for st in range(0, N_PERM_RANK, CHUNK):
                en = min(st + CHUNK, N_PERM_RANK)
                C = en - st
                Pc = P[st:en]

                Yt_raw = Y_raw[Pc[:, tr]].transpose(1, 0, 2).reshape(n_tr, C * q)
                Ye_raw = Y_raw[Pc[:, te]].transpose(1, 0, 2).reshape(n_te, C * q)
                Yt = (M_tr @ Yt_raw).reshape(n_tr, C, q)
                Ye = (Ye_raw - A_te @ Yt_raw).reshape(n_te, C, q)
                rm = Yt.mean(0, keepdims=True)
                rs = np.where(Yt.std(0, ddof=1, keepdims=True) < 1e-10, 1.0, Yt.std(0, ddof=1, keepdims=True))
                Yt, Ye = (Yt - rm) / rs, (Ye - rm) / rs
                if ym != "Raw_Z":
                    for sl in y_sls:
                        bn_n = np.sqrt(np.maximum(np.sum(Yt[:, :, sl] ** 2, axis=(0, 2), keepdims=True), 1e-18))
                        Yt[:, :, sl] /= bn_n
                        Ye[:, :, sl] /= bn_n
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

                Ydt = Yd_all[Pc[:, tr]].transpose(1, 0, 2)
                Yde = Yd_all[Pc[:, te]].transpose(1, 0, 2)
                rmd = Ydt.mean(0, keepdims=True)
                Ydt, Yde = Ydt - rmd, Yde - rmd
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

                Yft_0 = (Yhat1_res[tr][:, None, :] + E_Y_res[Pc[:, tr]].transpose(1, 0, 2)).reshape(n_tr, C * q)
                Yfe_0 = (Yhat1_res[te][:, None, :] + E_Y_res[Pc[:, te]].transpose(1, 0, 2)).reshape(n_te, C * q)
                Yft = (M_tr @ Yft_0).reshape(n_tr, C, q)
                Yfe = (Yfe_0 - A_te @ Yft_0).reshape(n_te, C, q)
                rmf = Yft.mean(0, keepdims=True)
                Yft, Yfe = Yft - rmf, Yfe - rmf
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
        rows.append({
            "Model": mnm, "X_Mode": xm, "Y_Mode": ym, "B_Perm": N_PERM_RANK,
            "obs_LV2_r": obs_lv2_r, "obs_dCov2": obs_dcov2, "obs_Defl_r": obs_defl_r,
            "p_LV2_unres": float((1 + np.sum(null_lv2_unres / n_folds >= obs_lv2_r)) / (N_PERM_RANK + 1)),
            "p_dCov2_unres": float((1 + np.sum(null_dcov2_unres / n_folds >= obs_dcov2)) / (N_PERM_RANK + 1)),
            "p_Defl_Rank1": float((1 + np.sum(null_defl / n_folds >= obs_defl_r)) / (N_PERM_RANK + 1)),
            "p_FL_Rank1_LV2": float((1 + np.sum(null_fl_lv2 / n_folds >= obs_lv2_r)) / (N_PERM_RANK + 1)),
            "p_FL_Rank1_dCov2": float((1 + np.sum(null_fl_dcov2 / n_folds >= obs_dcov2)) / (N_PERM_RANK + 1)),
        })
    return rows


def make_diagnostic_figure(df_sum, df_xm, df_w, plot_cache, out_path):
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A
    ax = axes[0, 0]
    blocks_show = ["CT+SA", "GlobAdj_CT+SA", "SA_CLR", "FC_GSR", "FC_NoGSR_RC", "CT+SA+FC_3Blk"]
    blk_lbls = ["CT+SA", "GlobAdj\nCT+SA", "SA CLR", "FC\n(GSR)", "FC\n(NoGSR RC)", "CT+SA+FC\n(3Blk)"]
    x = np.arange(len(blocks_show))
    w = 0.21
    series = [
        ("N71", "Y_Sym14", "WithinDx", "N=71 Sym14 (WD)", "#1f77b4"),
        ("N71", "Y_Sym16", "WithinDx", "N=71 Sym16 (WD)", "#4ea5d9"),
        ("N71", "Y_Clin8", "WithinDx", "N=71 Clin8 (WD)", "#ff7f0e"),
        ("N98", "Y_Clin8", "WithinDx", "N=98 Clin8 (WD)", "#d62728"),
    ]
    for si, (coh_s, yb, dm, lbl, col) in enumerate(series):
        vals, ps = [], []
        for b in blocks_show:
            m = df_sum[(df_sum["Cohort"] == coh_s) & (df_sum["Y_Block"] == yb) & (df_sum["Dx_Mode"] == dm) & (df_sum["X_Block"] == b) & (df_sum["LV"] == "LV1")]
            vals.append(float(m["CV_r"].iloc[0]) if len(m) else 0.0)
            ps.append(float(m["p_cv"].iloc[0]) if len(m) else 1.0)
        bars = ax.bar(x + (si - 1.5) * w, vals, width=w, color=col, alpha=0.88, label=lbl, edgecolor="white", linewidth=0.4)
        for bar, pv, val in zip(bars, ps, vals):
            if pv < 0.05:
                star = "**" if pv < 0.01 else "*"
                yp = val + 0.010 if val >= 0 else val - 0.030
                ax.text(bar.get_x() + bar.get_width() / 2, yp, star, ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(blk_lbls, fontsize=8.5)
    ax.set_ylim(-0.22, 0.50); ax.set_ylabel("Cross-validated r (200 splits)")
    ax.set_title("A. Same-Sample Within-Dx PLSC (LV1, *p<.05, **p<.01)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left", ncol=2)

    # Panel B
    ax = axes[0, 1]
    w71 = df_w[(df_w["Cohort"] == "N71") & (df_w["Y_Block"] == "Y_Sym16") & (df_w["Dx_Mode"] == "WithinDx") & (df_w["LV"] == "LV1")]
    w98 = df_w[(df_w["Cohort"] == "N98") & (df_w["Y_Block"] == "Y_Sym16") & (df_w["Dx_Mode"] == "WithinDx") & (df_w["LV"] == "LV1")]
    y_order = CLIN8 + SR8
    y_pos = np.arange(len(y_order))[::-1]
    w_ga71 = w71[w71["X_Block"] == "GlobAdj_CT+SA"].set_index("Item").loc[y_order, "Weight"].to_numpy()
    w_fc71 = w71[w71["X_Block"] == "FC_GSR"].set_index("Item").loc[y_order, "Weight"].to_numpy()
    w_fc98 = w98[w98["X_Block"] == "FC_GSR"].set_index("Item").loc[y_order, "Weight"].to_numpy()
    if np.dot(w_fc71, w_ga71) < 0: w_fc71 = -w_fc71
    if np.dot(w_fc98, w_ga71) < 0: w_fc98 = -w_fc98
    bh = 0.27
    ax.barh(y_pos + bh, w_ga71, height=bh, color="#1f77b4", alpha=0.88, label="N=71 GlobAdj CT+SA")
    ax.barh(y_pos, w_fc71, height=bh, color="#ff7f0e", alpha=0.88, label="N=71 FC (GSR)")
    ax.barh(y_pos - bh, w_fc98, height=bh, color="#d62728", alpha=0.85, label="N=98 FC (GSR)")
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(y_pos); ax.set_yticklabels([SHORT_LABELS[c] for c in y_order], fontsize=7.8)
    ax.set_xlabel("Normalized Clinical Weight (v)")
    ax.set_title("B. Clinical Loadings: Sym16 Within-Dx (LV1)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel C
    ax = axes[1, 0]
    ts = plot_cache["N71_Sym16_WD_t_morph"]
    tf = plot_cache["N71_Sym16_WD_t_fc"]
    gv = plot_cache["N71_g_vec"]
    ts_z = (ts - ts.mean()) / max(ts.std(ddof=1), 1e-12)
    tf_z = (tf - tf.mean()) / max(tf.std(ddof=1), 1e-12)
    for g, col in [("ADHD", "#1f77b4"), ("BP-only", "#d62728"), ("BP+ADHD", "#7b2cbf")]:
        mg = gv == g
        ax.scatter(ts_z[mg], tf_z[mg], c=col, s=42, alpha=0.82, edgecolors="white", linewidth=0.5, label=f"{g} (n={mg.sum()})")
    r_all, p_all = stats.pearsonr(ts_z, tf_z)
    sl, ic = np.polyfit(ts_z, tf_z, 1)
    xs = np.linspace(ts_z.min() - 0.2, ts_z.max() + 0.2, 50)
    ax.plot(xs, sl * xs + ic, color="#333333", ls="--", lw=1.2)
    ax.axhline(0, color="#aaaaaa", lw=0.6); ax.axvline(0, color="#aaaaaa", lw=0.6)
    ax.set_xlabel("Morphology OOF Score (GlobAdj CT+SA, z)")
    ax.set_ylabel("rsFC OOF Score (GSR, z)")
    ax.set_title(f"C. Subject-Level Score Concordance (N=71 Sym16 WD)\nr = {r_all:+.3f}, p = {p_all:.3f}")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")

    # Panel D
    ax = axes[1, 1]
    specs = [
        ("N71", "Y_Sym14", "WithinDx", "GlobAdj_CT+SA", "N71 Sym14\nWD"),
        ("N71", "Y_Sym16", "WithinDx", "GlobAdj_CT+SA", "N71 Sym16\nWD"),
        ("N71", "Y_Clin8", "WithinDx", "GlobAdj_CT+SA", "N71 Clin8\nWD"),
        ("N98", "Y_Clin8", "WithinDx", "GlobAdj_CT+SA", "N98 Clin8\nWD"),
        ("N98", "Y_Sym16", "WithinDx", "GlobAdj_CT+SA", "N98 Sym16\nWD"),
    ]
    x2 = np.arange(len(specs)); bw = 0.19
    series_d = [
        ("CV_r_Struct", "p_Struct", "Morph → Morph", "#1f77b4"),
        ("Transfer_M2F_CV_r", "Transfer_M2F_p", "Morph → FC (xfer)", "#6baed6"),
        ("CV_r_FC", "p_FC", "FC → FC", "#d62728"),
        ("Transfer_F2M_CV_r", "Transfer_F2M_p", "FC → Morph (xfer)", "#fc9272"),
    ]
    for si, (vk, pk, lbl, col) in enumerate(series_d):
        vals, ps = [], []
        for coh_s, yb, dm, sb, _ in specs:
            r = df_xm[(df_xm["Cohort"] == coh_s) & (df_xm["Y_Block"] == yb) & (df_xm["Dx_Mode"] == dm) & (df_xm["Struct_Block"] == sb) & (df_xm["FC_Block"] == "FC_GSR")].iloc[0]
            vals.append(float(r[vk])); ps.append(float(r[pk]))
        bars = ax.bar(x2 + (si - 1.5) * bw, vals, width=bw, color=col, alpha=0.90, label=lbl, edgecolor="white", linewidth=0.4)
        for bar, pv, val in zip(bars, ps, vals):
            if pv < 0.05:
                star = "**" if pv < 0.01 else "*"
                yp = val + 0.010 if val >= 0 else val - 0.030
                ax.text(bar.get_x() + bar.get_width() / 2, yp, star, ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks(x2); ax.set_xticklabels([s[4] for s in specs], fontsize=8.0)
    ax.set_ylim(-0.22, 0.50); ax.set_ylabel("Cross-validated r (200 splits)")
    ax.set_title("D. In-Fold Cross-Modal Transfer (*p<.05, **p<.01)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2)

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved diagnostic figure: {out_path}", flush=True)


def main():
    t0 = time.time()
    print(f"=== Step 12 (Parallel, {N_WORKERS} workers, 1 BLAS thread/worker, B={N_PERM}) ===", flush=True)

    # Pre-compute canonical N=98 FC_GSR x Y_Clin8 WithinDx activation-retardation reference vector
    df_all = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    sf = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    fc = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    coh98_ref = build_cohort_data(df_all, sf, fc, ["ADHD", "BP-only", "BP+ADHD", "SCHZ"])
    cb_f = u10.fit_combat(coh98_ref["fc_gsr"], coh98_ref["bat"], coh98_ref["bio_fc"])
    fc_c = u10.apply_combat(coh98_ref["fc_gsr"], coh98_ref["bat"], coh98_ref["bio_fc"], cb_f)
    Zfc98 = m03.resid_zscore(fc_c, np.column_stack([coh98_ref["bio_fc"], coh98_ref["dx_dum"]]))
    Y98_c8 = m03.resid_zscore(coh98_ref["df"][Y_CLIN8_COLS].to_numpy(dtype=np.float64), np.column_stack([coh98_ref["ycov"], coh98_ref["dx_dum"]]))
    _, _, Vt_ref = np.linalg.svd((Zfc98.T @ Y98_c8) / float(coh98_ref["n"] - 1), full_matrices=False)
    v_ref_act = Vt_ref[0].copy()
    v_ref_act *= orient_sign_vector(v_ref_act, Y_CLIN8_COLS, "Y_Clin8")
    v_ref_act /= max(np.linalg.norm(v_ref_act), 1e-12)

    tp_std = [
        ("CT+SA", "FC_GSR"), ("FC_GSR", "CT+SA"),
        ("GlobAdj_CT+SA", "FC_GSR"), ("FC_GSR", "GlobAdj_CT+SA"),
        ("SA_CLR", "FC_GSR"), ("FC_GSR", "SA_CLR"),
        ("GlobAdj_CT+SA", "FC_NoGSR_RC"), ("FC_NoGSR_RC", "GlobAdj_CT+SA"),
    ]
    b98 = ["CT+SA", "GlobAdj_CT+SA", "SA_CLR", "FC_GSR", "FC_NoGSR_RC", "CT+SA+FC_3Blk"]
    b71_full = ["CT", "SA", "FC_GSR", "CT+SA", "GlobAdj_CT+SA", "SA_CLR", "CT+SA+FC_3Blk", "CT+SA+FC_2Mod", "CT+SA+FC_RawZ"]
    b71_sym = ["CT", "SA", "FC_GSR", "FC_NoGSR_RC", "CT+SA", "GlobAdj_CT+SA", "SA_CLR", "CT+SA+FC_3Blk", "CT+SA+FC_2Mod"]
    b71_s16 = ["CT+SA", "GlobAdj_CT+SA", "SA_CLR", "FC_GSR", "FC_NoGSR_RC", "CT+SA+FC_3Blk"]
    b59 = ["CT+SA", "GlobAdj_CT+SA", "SA_CLR", "FC_GSR", "FC_NoGSR_RC", "CT+SA+FC_3Blk"]

    jobs = []
    # N=71 primary
    for ym, y_sls in [("Tier_Eq", [slice(0, 2), slice(2, 8), slice(8, 16)]), ("Raw_Z", [slice(0, 16)])]:
        jobs.append({"coh_key": "N71", "y_block": "Y_Full16", "y_cols": Y_FULL16_COLS, "y_mode": ym, "y_slices": y_sls,
                     "dx_rm": False, "blocks": b71_full, "transfer_pairs": tp_std[:6], "add_nogsr_rc": False, "v_ref_act_n98": v_ref_act})
    for yb, ycols, bu in [("Y_Sym14", Y_SYM14_COLS, b71_sym), ("Y_Clin8", Y_CLIN8_COLS, b71_sym), ("Y_Sym16", Y_SYM16_COLS, b71_s16)]:
        for dx_rm in (False, True):
            jobs.append({"coh_key": "N71", "y_block": yb, "y_cols": ycols, "y_mode": "Raw_Z", "y_slices": [slice(0, len(ycols))],
                         "dx_rm": dx_rm, "blocks": bu, "transfer_pairs": tp_std, "add_nogsr_rc": dx_rm, "v_ref_act_n98": v_ref_act})
    # N=98
    for yb, ycols in [("Y_Clin8", Y_CLIN8_COLS), ("Y_Sym14", Y_SYM14_COLS), ("Y_Sym16", Y_SYM16_COLS)]:
        for dx_rm in (False, True):
            jobs.append({"coh_key": "N98", "y_block": yb, "y_cols": ycols, "y_mode": "Raw_Z", "y_slices": [slice(0, len(ycols))],
                         "dx_rm": dx_rm, "blocks": b98, "transfer_pairs": tp_std, "add_nogsr_rc": (dx_rm and yb in ("Y_Clin8", "Y_Sym16")), "v_ref_act_n98": v_ref_act})
    # N=59
    for yb, ycols in [("Y_Clin8", Y_CLIN8_COLS), ("Y_Sym14", Y_SYM14_COLS)]:
        for dx_rm in (False, True):
            jobs.append({"coh_key": "N59", "y_block": yb, "y_cols": ycols, "y_mode": "Raw_Z", "y_slices": [slice(0, len(ycols))],
                         "dx_rm": dx_rm, "blocks": b59, "transfer_pairs": tp_std[:6], "add_nogsr_rc": False, "v_ref_act_n98": v_ref_act})

    print(f"Dispatching {len(jobs)} PLSC suites + 1 leak-free N=59 rank-1 audit...", flush=True)
    all_summary, all_xm, all_weights = [], [], []
    plot_cache = {}
    rank1_rows = []

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as ex:
        fut_map = {ex.submit(_run_suite_job, j): j["coh_key"] + "_" + j["y_block"] for j in jobs}
        fut_r1 = ex.submit(_run_n59_rank1_job, 0)
        done_cnt = 0
        for fut in as_completed(list(fut_map.keys()) + [fut_r1]):
            if fut is fut_r1:
                rank1_rows = fut.result()
                print(f"  [DONE RANK1] Leak-free in-fold N=59 H0: rank<=1 complete ({len(rank1_rows)} models)", flush=True)
                continue
            res = fut.result()
            done_cnt += 1
            all_summary.extend(res["summary"])
            all_xm.extend(res["xm"])
            all_weights.extend(res["weights"])
            plot_cache.update(res["extra"])
            print(f"  [{done_cnt:2d}/{len(jobs)}] {res['label']:36s} ({res['elapsed']:.1f}s)", flush=True)

    # Sort deterministically
    df_sum = pd.DataFrame(all_summary).sort_values(["Cohort", "Y_Block", "Y_Mode", "Dx_Mode", "X_Block", "LV"]).reset_index(drop=True)
    df_xm = pd.DataFrame(all_xm).sort_values(["Cohort", "Y_Block", "Y_Mode", "Dx_Mode", "Struct_Block", "FC_Block"]).reset_index(drop=True)
    df_w = pd.DataFrame(all_weights).sort_values(["Cohort", "Y_Block", "Y_Mode", "Dx_Mode", "X_Block", "LV", "Item"]).reset_index(drop=True)
    df_r1 = pd.DataFrame(rank1_rows)

    df_sum.to_csv(os.path.join(OUT_DIR, "v2_h2h_n71_n98_summary.csv"), index=False)
    df_xm.to_csv(os.path.join(OUT_DIR, "v2_h2h_crossmodal_transfer.csv"), index=False)
    df_w.to_csv(os.path.join(OUT_DIR, "v2_h2h_clinical_weights.csv"), index=False)
    df_r1.to_csv(os.path.join(OUT_DIR, "v2_h2h_n59_rank1_infold_fixed.csv"), index=False)

    fig_path = os.path.join(OUT_DIR, "unified_v2_struct_vs_func_head2head.png")
    make_diagnostic_figure(df_sum, df_xm, df_w, plot_cache, fig_path)

    print("\n=== LEAK-FREE IN-FOLD N=59 H0: rank <= 1 (B=2,000) ===", flush=True)
    print(df_r1.to_string(index=False), flush=True)

    print("\n=== HEADLINE STRUCTURE VS FUNCTION (GlobAdj_CT+SA vs FC_GSR, LV1) ===", flush=True)
    sub_xm = df_xm[(df_xm["Struct_Block"] == "GlobAdj_CT+SA") & (df_xm["FC_Block"] == "FC_GSR")]
    cols_p = [
        "Cohort", "Y_Block", "Y_Mode", "Dx_Mode",
        "CV_r_Struct", "p_Struct", "CV_r_FC", "p_FC",
        "abs_cos_V", "cos_CI_lo", "cos_CI_hi",
        "r_tOOF_All", "r_tOOF_WD",
        "Transfer_M2F_CV_r", "Transfer_M2F_p", "Transfer_F2M_CV_r", "Transfer_F2M_p",
    ]
    print(sub_xm[cols_p].to_string(index=False), flush=True)
    print(f"\n=== STEP 12 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
