"""Final 6-Item Analysis-Freeze Bundle for Unified Cortical Morphology Study.

Isolated strictly inside <DS000030_BASE_DIR>/analysis/unified_v2/.
Does NOT touch analysis/submission/ or any GitHub repository.

Freeze Items:
  1. 14-var clinical loadings, subgroup OOF r, & sign-only bootstrap BSR anatomy
  2. eTIV allometric scaling sensitivity (Linear, Log-Log, Isometric 2/3, No-eTIV)
  3. Native FreeSurfer CortexVol & TotalGrayVol vs LogDiff D68 (DeLong + Williams + Boot)
  4. BD vs ADHD variance/range-restriction, Thorndike Case II, FL interaction,
     full-refit bootstrap (B=500), & BD-only confounder sensitivity
  5. Formal statistical audit (strictly directional BD>ADHD AUC, NO max(auc,1-auc))
  6. Compositional SA CLR vs SA LogProp vs Cell D concordance

Outputs:
  - v2_freeze1_clinical_loadings.csv
  - v2_freeze1_regional_anatomy.csv
  - v2_freeze2_allometric_scaling.csv
  - v2_freeze3_cortexvol_comparison.csv
  - v2_freeze4_bd_vs_adhd_slopes.csv
  - v2_freeze5_statistical_audit.csv
  - v2_freeze6_sa_clr_agreement.csv
  - v2_freeze_plot_cache.npz
"""
from __future__ import annotations

import os
import re
import time
import warnings
from importlib.machinery import SourceFileLoader

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

m05 = SourceFileLoader(
    "m05_frz",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "05_run_final_5_verifications.py"),
).load_module()
m03 = m05.m03
m18 = m05.m18
u10 = m05.u10

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("DS000030_BASE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
FS_DIR = os.path.join(BASE_DIR, "freesurfer")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "unified_v2")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 40
TOTAL_FOLDS = N_SPLITS * N_REPEATS
N_PERM = 5000
CHUNK = 1000
CLIN6 = m03.CLIN6
SR8 = m03.SR8
Y14_NAMES = CLIN6 + SR8
SEV_ANCHOR_14 = [Y14_NAMES.index(c) for c in ["hamd_17", "hopkins_globalseverity", "ymrs_score", "bprs_depanx"]]


# ---------------------------------------------------------------------------
# FreeSurfer aseg.stats parser
# ---------------------------------------------------------------------------
def parse_aseg_volumes(pids: list[str]) -> pd.DataFrame:
    rows = []
    pat = re.compile(r"# Measure\s+\S+,\s*(lhCortexVol|rhCortexVol|CortexVol|TotalGrayVol),\s*[^,]+,\s*([0-9.eE+\-]+)")
    for pid in pids:
        fp = os.path.join(FS_DIR, pid, "stats", "aseg.stats")
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Missing aseg.stats: {fp}")
        d = {"participant_id": pid}
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = pat.match(line.strip())
                if m:
                    d[m.group(1)] = float(m.group(2))
        for req in ("lhCortexVol", "rhCortexVol", "CortexVol", "TotalGrayVol"):
            if req not in d:
                raise ValueError(f"Missing {req} in {fp}")
        rows.append(d)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Exact DeLong test & paired bootstrap ΔAUC
# ---------------------------------------------------------------------------
def delong_two_sided(y_bin: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> dict:
    """Exact DeLong (1988) paired test comparing AUC(s_a) vs AUC(s_b) on binary y."""
    y = np.asarray(y_bin, dtype=int)
    pos = y == 1
    neg = y == 0
    m, n = int(pos.sum()), int(neg.sum())
    def placement(s):
        sp, sn = s[pos], s[neg]
        diff = sp[:, None] - sn[None, :]
        I = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
        return I.mean(axis=1), I.mean(axis=0)  # V10 (m,), V01 (n,)
    v10_a, v01_a = placement(s_a)
    v10_b, v01_b = placement(s_b)
    auc_a, auc_b = float(v10_a.mean()), float(v10_b.mean())
    S10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    S01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    S = S10 / m + S01 / n
    var_d = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    if var_d <= 1e-18:
        return {"AUC_A": auc_a, "AUC_B": auc_b, "dAUC": auc_a - auc_b, "z_DeLong": 0.0, "p_DeLong": 1.0}
    z = (auc_a - auc_b) / np.sqrt(var_d)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {"AUC_A": auc_a, "AUC_B": auc_b, "dAUC": auc_a - auc_b, "z_DeLong": float(z), "p_DeLong": p}


def boot_delta_auc(y_bin: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, B: int = 5000, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx_p = np.flatnonzero(y_bin == 1)
    idx_n = np.flatnonzero(y_bin == 0)
    diffs = np.empty(B, dtype=float)
    for b in range(B):
        bi = np.concatenate([rng.choice(idx_p, len(idx_p), True), rng.choice(idx_n, len(idx_n), True)])
        yb = y_bin[bi]
        diffs[b] = roc_auc_score(yb, s_a[bi]) - roc_auc_score(yb, s_b[bi])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min((np.sum(diffs <= 0) + 1) / (B + 1), (np.sum(diffs >= 0) + 1) / (B + 1)))
    return float(lo), float(hi), min(p_two, 1.0)


# ---------------------------------------------------------------------------
# Strictly directional binary CV evaluator (NO max(auc, 1 - auc)!)
# ---------------------------------------------------------------------------
def eval_binary_directional(
    X_feat: np.ndarray, y_bin: np.ndarray, cov_mat: np.ndarray,
    splits: list, P_idx: np.ndarray,
    X_pr: np.ndarray | None = None, cov_pr: np.ndarray | None = None,
    fixed_sign: float = 1.0,  # +1.0 keeps feature as-is, -1.0 flips feature so a priori BD > ADHD
) -> dict:
    """Strictly directional 40x5 leak-free CV (zero post-hoc AUC flipping)."""
    n, p = X_feat.shape
    Xf = X_feat * fixed_sign if p == 1 else X_feat
    Xp = (X_pr * fixed_sign if (p == 1 and X_pr is not None) else X_pr)
    y_col = y_bin.astype(np.float64)[:, None]
    n_perm = P_idx.shape[0]

    obs_r = np.empty(TOTAL_FOLDS, dtype=float)
    obs_auc = np.empty(TOTAL_FOLDS, dtype=float)
    null_sum = np.zeros(n_perm, dtype=float)
    lx_oof = np.zeros(n, dtype=float)
    cnt = np.zeros(n, dtype=float)
    lx_pr = np.zeros(len(Xp), dtype=float) if Xp is not None else None

    for si, (tr, te) in enumerate(splits):
        n_tr, n_te = len(tr), len(te)
        Mtr = np.column_stack([np.ones(n_tr), cov_mat[tr]])
        beta = np.linalg.pinv(Mtr) @ Xf[tr]
        rtr = Xf[tr] - Mtr @ beta
        mu = rtr.mean(0, keepdims=True)
        sd = np.where(rtr.std(0, ddof=1, keepdims=True) < 1e-9, 1.0, rtr.std(0, ddof=1, keepdims=True))
        Xtr_z = (rtr - mu) / sd
        Xte_z = ((Xf[te] - np.column_stack([np.ones(n_te), cov_mat[te]]) @ beta) - mu) / sd
        if Xp is not None:
            Xpr_z = ((Xp - np.column_stack([np.ones(len(Xp)), cov_pr]) @ beta) - mu) / sd

        M_tr, A_te = m18.build_resid_ops(cov_mat[tr], cov_mat[te])
        ytr_r = M_tr @ y_col[tr]
        yte_r = y_col[te] - A_te @ y_col[tr]
        ym = ytr_r.mean()
        ys = max(float(ytr_r.std(ddof=1)), 1e-10)
        ytr_z = (ytr_r - ym) / ys
        yte_z = (yte_r - ym) / ys

        if p == 1:
            u = np.array([1.0])
        else:
            # 1D PLSC weight automatically points toward BD > ADHD inside training fold
            u = (Xtr_z.T @ ytr_z)[:, 0]
            un = float(np.linalg.norm(u))
            u = u / un if un > 1e-12 else u

        t_te = Xte_z @ u
        lx_oof[te] += t_te
        cnt[te] += 1.0
        if Xp is not None:
            lx_pr += Xpr_z @ u
        obs_r[si] = float(stats.pearsonr(t_te, yte_z[:, 0])[0])
        obs_auc[si] = float(roc_auc_score(y_bin[te], t_te))  # strictly directional BD > ADHD!

        K_te = (Xte_z @ Xtr_z.T) / float(n_tr - 1)
        for st in range(0, n_perm, CHUNK):
            en = min(st + CHUNK, n_perm)
            Pc = P_idx[st:en]
            Yt = y_col[Pc[:, tr], 0].T
            Ye = y_col[Pc[:, te], 0].T
            Ytr_p = M_tr @ Yt
            Yte_p = Ye - A_te @ Yt
            rm = Ytr_p.mean(0, keepdims=True)
            rs = np.where(Ytr_p.std(0, ddof=1, keepdims=True) < 1e-10, 1.0, Ytr_p.std(0, ddof=1, keepdims=True))
            Ytr_pz = (Ytr_p - rm) / rs
            Yte_pz = (Yte_p - rm) / rs
            # For fixed scalar (p=1), null correlation preserves fixed sign (+1) -> Xte_z @ 1 vs Yte_pz
            if p == 1:
                lc = t_te[:, None] - t_te.mean()
                yc = Yte_pz - Yte_pz.mean(0, keepdims=True)
                num = np.sum(lc * yc, axis=0)
                den = np.sqrt(np.maximum(np.sum(lc * lc) * np.sum(yc * yc, axis=0), 1e-24))
            else:
                lxt_p = K_te @ Ytr_pz
                lc = lxt_p - lxt_p.mean(0, keepdims=True)
                yc = Yte_pz - Yte_pz.mean(0, keepdims=True)
                num = np.sum(lc * yc, axis=0)
                den = np.sqrt(np.maximum(np.sum(lc * lc, axis=0) * np.sum(yc * yc, axis=0), 1e-24))
            null_sum[st:en] += num / den

    lx_oof /= cnt
    if lx_pr is not None:
        lx_pr /= float(TOTAL_FOLDS)
    y_full_r = m03.resid_zscore(y_col, cov_mat)[:, 0]
    r_oof, p_oof = stats.pearsonr(lx_oof, y_full_r)
    auc_oof = float(roc_auc_score(y_bin, lx_oof))  # strictly directional BD > ADHD!
    auc_cv = float(obs_auc.mean())
    d_oof = m03.cohens_d(lx_oof[y_bin == 1], lx_oof[y_bin == 0])
    t_obs = float(obs_r.mean())
    null_r = null_sum / float(TOTAL_FOLDS)
    p_cv_1s = float((1.0 + np.sum(null_r >= t_obs)) / (n_perm + 1.0))
    p_cv_2s = float((1.0 + np.sum(np.abs(null_r) >= abs(t_obs))) / (n_perm + 1.0))
    return {
        "CV_r": t_obs, "Fold_SD": float(obs_r.std(ddof=1)),
        "p_cv": p_cv_2s if p == 1 else p_cv_1s,
        "r_OOF": float(r_oof), "p_OOF": float(p_oof),
        "AUC_OOF": auc_oof, "AUC_CV_mean": auc_cv, "Cohen_d_OOF": d_oof,
        "lx_oof": lx_oof, "lx_pr": lx_pr,
    }


def eval_binary_reg136_directional(cc, xf, y_bin, cov_mat, g_vec, Pm):
    """Strictly directional 136D regional PLSC (BD > ADHD in training fold, NO AUC flipping)."""
    rr = m03.eval_plsc_cv(cc, xf, y_bin.astype(float)[:, None], cov_mat, g_vec, ["CT", "SA"], "3Block_Eq", "Raw_Z", n_lv_eval=1, P_idx=Pm)
    # Use training-fold scores WITHOUT post-hoc flip (eval_plsc_cv flips lx_oof so BD>=ADHD! So recompute raw direction!)
    n = len(y_bin)
    y_col = y_bin.astype(float)[:, None]
    lx_raw = np.zeros(n, dtype=float)
    cnt = np.zeros(n, dtype=float)
    obs_auc = []
    obs_r = []
    for f in cc:
        tr, te = f["tr"], f["te"]
        Xtr = np.concatenate([f["Z_ct_tr"], f["Z_sa_tr"]], axis=1)
        Xte = np.concatenate([f["Z_ct_te"], f["Z_sa_te"]], axis=1)
        x_sls = [slice(0, 68), slice(68, 136)]
        x_sc = m03.block_scales(Xtr, x_sls, "Block")
        Xtr_b = m03.apply_blk(Xtr, x_sls, x_sc)
        Xte_b = m03.apply_blk(Xte, x_sls, x_sc)
        M_tr, A_te = m18.build_resid_ops(cov_mat[tr], cov_mat[te])
        ytr_r = M_tr @ y_col[tr]
        yte_r = y_col[te] - A_te @ y_col[tr]
        ym, ys = ytr_r.mean(), max(float(ytr_r.std(ddof=1)), 1e-10)
        ytr_z, yte_z = (ytr_r - ym) / ys, (yte_r - ym) / ys
        u = m03.unit_vec((Xtr_b.T @ ytr_z)[:, 0])  # points BD > ADHD strictly from train!
        t_te = Xte_b @ u
        lx_raw[te] += t_te
        cnt[te] += 1.0
        obs_auc.append(float(roc_auc_score(y_bin[te], t_te)))
        obs_r.append(float(stats.pearsonr(t_te, yte_z[:, 0])[0]))
    lx_raw /= cnt
    y_full_r = m03.resid_zscore(y_col, cov_mat)[:, 0]
    r_oof, p_oof = stats.pearsonr(lx_raw, y_full_r)
    return {
        "CV_r": float(np.mean(obs_r)), "Fold_SD": float(np.std(obs_r, ddof=1)),
        "p_cv": float(rr["lvs"][0]["p_cv"]),
        "r_OOF": float(r_oof), "p_OOF": float(p_oof),
        "AUC_OOF": float(roc_auc_score(y_bin, lx_raw)),  # strictly directional!
        "AUC_CV_mean": float(np.mean(obs_auc)),
        "Cohen_d_OOF": m03.cohens_d(lx_raw[y_bin == 1], lx_raw[y_bin == 0]),
        "lx_oof": lx_raw,
    }


def orient_sev(res: dict, y_names: list[str], y_is_15: bool = False) -> dict:
    """Orient LV1/LV2 consistently so higher = higher severity on [HAM-D, Hopkins, YMRS, BPRS dep/anx]."""
    idx = [y_names.index(c) for c in ["hamd_17", "hopkins_globalseverity", "ymrs_score", "bprs_depanx"]]
    k_use = 1 if y_is_15 else 0
    if float(res["V_full"][idx, k_use].mean()) < 0.0:
        res["U_full"][:, k_use] = -res["U_full"][:, k_use]
        res["V_full"][:, k_use] = -res["V_full"][:, k_use]
        res["U_comm"][:, k_use] = -res["U_comm"][:, k_use]
        res["V_comm"][:, k_use] = -res["V_comm"][:, k_use]
        res["lx_oof"][:, k_use] = -res["lx_oof"][:, k_use]
        res["ly_oof"][:, k_use] = -res["ly_oof"][:, k_use]
    return res


def sign_only_bsr(Xfull_b: np.ndarray, Yfull_b: np.ndarray, u0: np.ndarray, v0: np.ndarray, g_vec: np.ndarray, B: int = 1000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    n = len(g_vec)
    gidxs = [np.flatnonzero(g_vec == g) for g in np.unique(g_vec)]
    U_b = np.empty((B, Xfull_b.shape[1]), dtype=float)
    for b in range(B):
        bi = np.concatenate([rng.choice(gi, len(gi), True) for gi in gidxs])
        Sb = (Xfull_b[bi].T @ Yfull_b[bi]) / float(n - 1)
        Ub, _, Vtb = np.linalg.svd(Sb, full_matrices=False)
        ub, vb = Ub[:, 0], Vtb[0]
        if float(np.dot(vb, v0)) < 0.0:
            ub = -ub
        U_b[b] = ub
    se = np.where(U_b.std(axis=0, ddof=1) < 1e-12, 1.0, U_b.std(axis=0, ddof=1))
    bsr = u0 / se
    p_boot = 2.0 * stats.norm.sf(np.abs(bsr))
    return bsr, p_boot


def fl_ols_interaction(x: np.ndarray, y: np.ndarray, grp_bin: np.ndarray, B: int = 5000, seed: int = SEED) -> tuple[float, float, float]:
    """Freedman-Lane permutation test for y ~ 1 + x + g + x*g (interaction term)."""
    n = len(x)
    xc = x - x.mean()
    Xf = np.column_stack([np.ones(n), xc, grp_bin, xc * grp_bin])
    Xr = np.column_stack([np.ones(n), xc, grp_bin])
    bf = np.linalg.pinv(Xf) @ y
    beta_int = float(bf[3])
    rss_f = float(np.sum((y - Xf @ bf) ** 2))
    df_f = n - 4
    s2 = rss_f / max(df_f, 1)
    cov_b = s2 * np.linalg.pinv(Xf.T @ Xf)
    t_obs = beta_int / max(np.sqrt(cov_b[3, 3]), 1e-12)
    # Reduced residualization
    Qr, _ = np.linalg.qr(Xr)
    yhat_r = Qr @ (Qr.T @ y)
    e_r = y - yhat_r
    rng = np.random.default_rng(seed)
    pf = np.linalg.pinv(Xf)
    M_proj = np.eye(n) - Xf @ pf
    c_vec = pf[3]
    cc_norm = float(np.sum(c_vec ** 2))
    t_null = np.empty(B, dtype=float)
    for b in range(B):
        yb = yhat_r + e_r[rng.permutation(n)]
        bi = float(c_vec @ yb)
        res_b = M_proj @ yb
        s2b = float(np.sum(res_b ** 2)) / max(df_f, 1)
        t_null[b] = bi / max(np.sqrt(s2b * cc_norm), 1e-12)
    p_perm = float((1.0 + np.sum(np.abs(t_null) >= abs(t_obs))) / (B + 1.0))
    return beta_int, float(t_obs), p_perm


def full_refit_subgroup_boot(X_c: np.ndarray, Y_c: np.ndarray, cov_x: np.ndarray, cov_y: np.ndarray,
                             g_bin: np.ndarray, x_sls: list[slice], x_mode: str, B: int = 500, seed: int = SEED) -> dict:
    """Full-pipeline stratified subject-level bootstrap refitting 5-fold leak-free PLSC per resample."""
    rng = np.random.default_rng(seed)
    idx_ad = np.flatnonzero(g_bin == 0)
    idx_bd = np.flatnonzero(g_bin == 1)
    dr_list, db_yx_list, db_xy_list = [], [], []
    for b in range(B):
        bi = np.concatenate([rng.choice(idx_ad, len(idx_ad), True), rng.choice(idx_bd, len(idx_bd), True)])
        Xb, Yb, cxb, cyb, gb = X_c[bi], Y_c[bi], cov_x[bi], cov_y[bi], g_bin[bi]
        # 5-fold stratified CV inside bootstrap sample
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + b)
        lx, ly = np.zeros(len(bi)), np.zeros(len(bi))
        v_anc = None
        for tr, te in skf.split(np.zeros((len(bi), 1)), gb):
            Xtr_z, Xte_z = m03.resid_zscore(Xb[tr], cxb[tr], Xb[te], cxb[te])
            Ytr_z, Yte_z = m03.resid_zscore(Yb[tr], cyb[tr], Yb[te], cyb[te])
            x_sc = m03.block_scales(Xtr_z, x_sls, x_mode)
            Xtr_b, Xte_b = m03.apply_blk(Xtr_z, x_sls, x_sc), m03.apply_blk(Xte_z, x_sls, x_sc)
            U, _, Vt = np.linalg.svd((Xtr_b.T @ Ytr_z) / float(len(tr) - 1), full_matrices=False)
            u1, v1 = U[:, 0], Vt[0]
            if v_anc is None:
                v_anc = v1.copy()
            elif float(np.dot(v1, v_anc)) < 0.0:
                u1, v1 = -u1, -v1
            lx[te] = Xte_b @ u1
            ly[te] = Yte_z @ v1
        m0, m1 = (gb == 0), (gb == 1)
        # Skip degenerate fold
        if lx[m0].std() < 1e-9 or lx[m1].std() < 1e-9 or ly[m0].std() < 1e-9 or ly[m1].std() < 1e-9:
            continue
        r0 = float(stats.pearsonr(lx[m0], ly[m0])[0])
        r1 = float(stats.pearsonr(lx[m1], ly[m1])[0])
        b_yx0 = float(np.cov(lx[m0], ly[m0], ddof=1)[0, 1] / np.var(lx[m0], ddof=1))
        b_yx1 = float(np.cov(lx[m1], ly[m1], ddof=1)[0, 1] / np.var(lx[m1], ddof=1))
        b_xy0 = float(np.cov(lx[m0], ly[m0], ddof=1)[0, 1] / np.var(ly[m0], ddof=1))
        b_xy1 = float(np.cov(lx[m1], ly[m1], ddof=1)[0, 1] / np.var(ly[m1], ddof=1))
        dr_list.append(r1 - r0)
        db_yx_list.append(b_yx1 - b_yx0)
        db_xy_list.append(b_xy1 - b_xy0)
    def summ(arr):
        a = np.asarray(arr)
        p = float(2.0 * min((np.sum(a <= 0) + 1) / (len(a) + 1), (np.sum(a >= 0) + 1) / (len(a) + 1)))
        return float(np.mean(a)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), min(p, 1.0)
    mr, rlo, rhi, rp = summ(dr_list)
    myx, yxlo, yxhi, yxp = summ(db_yx_list)
    mxy, xylo, xyhi, xyp = summ(db_xy_list)
    return {
        "boot_dr_mean": mr, "boot_dr_lo": rlo, "boot_dr_hi": rhi, "boot_dr_p": rp,
        "boot_dbyx_mean": myx, "boot_dbyx_lo": yxlo, "boot_dbyx_hi": yxhi, "boot_dbyx_p": yxp,
        "boot_dbxy_mean": mxy, "boot_dbxy_lo": xylo, "boot_dbxy_hi": xyhi, "boot_dbxy_p": xyp,
        "n_valid_boot": len(dr_list),
    }


def partial_corr(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    M = np.column_stack([np.ones(len(x)), cov])
    pm = np.linalg.pinv(M)
    rx = x - M @ (pm @ x)
    ry = y - M @ (pm @ y)
    r, _ = stats.pearsonr(rx, ry)
    rank_M = int(np.linalg.matrix_rank(M))
    df = max(len(x) - rank_M - 1, 1)
    t_stat = r * np.sqrt(df / max(1.0 - r * r, 1e-12))
    p = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    return float(r), p


def main():
    t0 = time.time()
    print("=== Final 6-Item Analysis-Freeze Bundle ===", flush=True)

    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    roi_68 = [str(x) for x in st_npz["roi_68_labels"]]
    pids_st = list(st_npz["participant_ids"])
    pids_fc = list(fc_npz["participant_ids"])
    st_pos = {p: i for i, p in enumerate(pids_st)}
    st_idx_fc = np.array([st_pos[p] for p in pids_fc], dtype=int)

    # Parse native FreeSurfer CortexVol & TotalGrayVol for all 265 participants
    aseg_df = parse_aseg_volumes(pids_st)
    print(f"[FreeSurfer] Parsed aseg.stats for {len(aseg_df)}/265 participants (0 missing).", flush=True)
    df_t1 = sc_df.set_index("participant_id").loc[pids_st].reset_index().merge(aseg_df, on="participant_id", how="left")
    assert df_t1["CortexVol"].notna().all() and df_t1["TotalGrayVol"].notna().all()
    df_fc = df_t1.set_index("participant_id").loc[pids_fc].reset_index()

    # Cohorts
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
    yb90 = np.isin(g90, ["BP-only", "BP+ADHD"]).astype(int)  # All BD recruited vs ADHD-only
    yb59 = (g59 == "BP-only").astype(int)
    dx72 = yb72.astype(float)[:, None]
    dx59 = yb59.astype(float)[:, None]

    ct72, sa72 = st_npz["ct_68"].astype(float)[idx72], st_npz["sa_68"].astype(float)[idx72]
    ct90, sa90 = st_npz["ct_68"].astype(float)[idx90], st_npz["sa_68"].astype(float)[idx90]
    ct_p193, sa_p193 = st_npz["ct_68"].astype(float)[idx_pr193], st_npz["sa_68"].astype(float)[idx_pr193]
    ct59 = st_npz["ct_68"].astype(float)[st_idx_fc][idx59]
    sa59 = st_npz["sa_68"].astype(float)[st_idx_fc][idx59]
    fc59 = fc_npz["fc_net_gsr"].astype(float)[idx59]

    G72 = df72[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    G59 = df59[["global_mean_ct", "global_tot_sa"]].to_numpy(float)
    bio_st72 = df72[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_st90 = df90[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_st59 = df59[["age", "gender_M", "eTIV_L"]].to_numpy(float)
    bio_fc59 = df59[["age", "gender_M", "mean_fd"]].to_numpy(float)
    bat72, bat90, bat59 = df72["scanner_35426"].to_numpy(int), df90["scanner_35426"].to_numpy(int), df59["scanner_35426"].to_numpy(int)

    yc72 = df72[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float)
    yc72_wd = np.column_stack([yc72, dx72])
    yc90 = df90[["age", "gender_M", "eTIV_L", "scanner_35426"]].to_numpy(float)
    yc59 = df59[["age", "gender_M", "eTIV_L", "mean_fd", "scanner_35426"]].to_numpy(float)
    yc59_wd = np.column_stack([yc59, dx59])

    Y14_72 = df72[Y14_NAMES].to_numpy(float)
    Y15_72 = np.column_stack([yb72.astype(float), Y14_72])
    Y14_59 = df59[Y14_NAMES].to_numpy(float)
    Y15_59 = np.column_stack([yb59.astype(float), Y14_59])

    sp72 = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros((72, 1)), g72))
    sp90 = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros((90, 1)), g90))
    sp59 = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros((59, 1)), g59))

    P72_u = np.array([np.random.default_rng(SEED).permutation(72) for _ in range(0)], dtype=np.int32)
    r72, r90, r59 = np.random.default_rng(SEED), np.random.default_rng(SEED), np.random.default_rng(SEED)
    P72_u = np.array([r72.permutation(72) for _ in range(N_PERM)], dtype=np.int32)
    P90_u = np.array([r90.permutation(90) for _ in range(N_PERM)], dtype=np.int32)
    P59_u = np.array([r59.permutation(59) for _ in range(N_PERM)], dtype=np.int32)
    P72_w = m05.make_wd_perms(g72, N_PERM, SEED)
    P59_w = m05.make_wd_perms(g59, N_PERM, SEED)

    # Compositional SA matrices (log-proportion & CLR)
    sa_lp72 = np.log(np.maximum(sa72 / sa72.sum(1, keepdims=True), 1e-12))
    sa_clr72 = np.log(np.maximum(sa72, 1e-12))
    sa_clr72 = sa_clr72 - sa_clr72.mean(axis=1, keepdims=True)
    sa_lp59 = np.log(np.maximum(sa59 / sa59.sum(1, keepdims=True), 1e-12))
    sa_clr59 = np.log(np.maximum(sa59, 1e-12))
    sa_clr59 = sa_clr59 - sa_clr59.mean(axis=1, keepdims=True)

    # Build caches
    print("[Cache] Building fold caches...", flush=True)
    c72_b    = m05.build_cache_flex(sp72, ct72, sa72, bat72, bio_st72)
    c72_ng   = m05.build_cache_flex(sp72, ct72, sa72, bat72, bio_st72, extra_glob=G72)
    c72_ngdx = m05.build_cache_flex(sp72, ct72, sa72, bat72, bio_st72, extra_glob=G72, extra_dx=dx72)
    c72_lp   = m05.build_cache_flex(sp72, ct72, sa_lp72, bat72, bio_st72)
    c72_lpdx = m05.build_cache_flex(sp72, ct72, sa_lp72, bat72, bio_st72, extra_dx=dx72)
    c72_clr  = m05.build_cache_flex(sp72, ct72, sa_clr72, bat72, bio_st72)
    c72_clrdx= m05.build_cache_flex(sp72, ct72, sa_clr72, bat72, bio_st72, extra_dx=dx72)
    c90_b    = m05.build_cache_flex(sp90, ct90, sa90, bat90, bio_st90)
    c90_ng   = m05.build_cache_flex(sp90, ct90, sa90, bat90, bio_st90, extra_glob=df90[["global_mean_ct","global_tot_sa"]].to_numpy(float))
    c59_b    = m05.build_cache_flex(sp59, ct59, sa59, bat59, bio_st59, fc59, bio_fc59)
    c59_ng   = m05.build_cache_flex(sp59, ct59, sa59, bat59, bio_st59, fc59, bio_fc59, extra_glob=G59)
    c59_ngdx = m05.build_cache_flex(sp59, ct59, sa59, bat59, bio_st59, fc59, bio_fc59, extra_glob=G59, extra_dx=dx59)

    def mk_full(ct, sa, bat, bio_st, fc=None, bio_fc=None, ex_g=None, ex_d=None):
        st = np.concatenate([ct, sa], axis=1)
        cb_s = u10.fit_combat(st, bat, bio_st)
        stc = u10.apply_combat(st, bat, bio_st, cb_s)
        cs = bio_st
        if ex_g is not None: cs = np.column_stack([cs, ex_g])
        if ex_d is not None: cs = np.column_stack([cs, ex_d])
        zst = m03.resid_zscore(stc, cs)
        d = {"CT": zst[:, :68], "SA": zst[:, 68:]}
        if fc is not None:
            cb_f = u10.fit_combat(fc, bat, bio_fc)
            fcc = u10.apply_combat(fc, bat, bio_fc, cb_f)
            cf = np.column_stack([bio_fc, ex_d]) if ex_d is not None else bio_fc
            d["FC"] = m03.resid_zscore(fcc, cf)
        return d

    xf72_b, xf72_ng, xf72_ngdx = mk_full(ct72, sa72, bat72, bio_st72), mk_full(ct72, sa72, bat72, bio_st72, ex_g=G72), mk_full(ct72, sa72, bat72, bio_st72, ex_g=G72, ex_d=dx72)
    xf72_lp, xf72_lpdx = mk_full(ct72, sa_lp72, bat72, bio_st72), mk_full(ct72, sa_lp72, bat72, bio_st72, ex_d=dx72)
    xf72_clr, xf72_clrdx = mk_full(ct72, sa_clr72, bat72, bio_st72), mk_full(ct72, sa_clr72, bat72, bio_st72, ex_d=dx72)
    xf90_b, xf90_ng = mk_full(ct90, sa90, bat90, bio_st90), mk_full(ct90, sa90, bat90, bio_st90, ex_g=df90[["global_mean_ct","global_tot_sa"]].to_numpy(float))
    xf59_b, xf59_ng, xf59_ngdx = mk_full(ct59, sa59, bat59, bio_st59, fc59, bio_fc59), mk_full(ct59, sa59, bat59, bio_st59, fc59, bio_fc59, ex_g=G59), mk_full(ct59, sa59, bat59, bio_st59, fc59, bio_fc59, ex_g=G59, ex_d=dx59)

    # =========================================================================
    # ITEM 1 + ITEM 6: Fit key regional symptom models & extract 14 loadings + BSR
    # =========================================================================
    print("\n=== [Items 1 & 6] Regional Symptom Loadings, Subgroup r, SA CLR/LogProp & Anatomy ===", flush=True)
    m_specs = [
        ("N59_RawZ_LV2",        c59_b,    xf59_b,    Y15_59, yc59,    g59, ["CT","SA","FC"], "3Block_Eq", P59_u, True),
        ("T1_N72_CellB",        c72_ng,   xf72_ng,   Y14_72, yc72,    g72, ["CT","SA"],      "3Block_Eq", P72_u, False),
        ("T1_N72_CellD",        c72_ngdx, xf72_ngdx, Y14_72, yc72_wd, g72, ["CT","SA"],      "3Block_Eq", P72_w, False),
        ("T1_N72_SA_LogProp_B", c72_lp,   xf72_lp,   Y14_72, yc72,    g72, ["SA"],           "Raw_Z",     P72_u, False),
        ("T1_N72_SA_LogProp_D", c72_lpdx, xf72_lpdx, Y14_72, yc72_wd, g72, ["SA"],           "Raw_Z",     P72_w, False),
        ("T1_N72_SA_CLR_B",     c72_clr,  xf72_clr,  Y14_72, yc72,    g72, ["SA"],           "Raw_Z",     P72_u, False),
        ("T1_N72_SA_CLR_D",     c72_clrdx,xf72_clrdx,Y14_72, yc72_wd, g72, ["SA"],           "Raw_Z",     P72_w, False),
        ("N59_Full_CellD",      c59_ngdx, xf59_ngdx, Y14_59, yc59_wd, g59, ["CT","SA","FC"], "3Block_Eq", P59_w, False),
    ]
    fitted = {}
    load_rows = []
    f6_summary = []
    for nm, cc, xf, Yd, ycm, gv, xks, xm, Pm, is15 in m_specs:
        n_lv_e = 2 if is15 else 1
        res = m03.eval_plsc_cv(cc, xf, Yd, ycm, gv, xks, xm, "Raw_Z", n_lv_eval=n_lv_e, P_idx=Pm)
        res = orient_sev(res, (["Diag"] + Y14_NAMES) if is15 else Y14_NAMES, y_is_15=is15)
        k_use = 1 if is15 else 0
        fitted[nm] = (res, k_use)
        lr = res["lvs"][k_use]
        print(f"  [{nm:21s}] CV_r={lr['CV_r']:+.3f}(p={lr['p_cv']:.4f}) | wd={lr['r_Within_Demeaned']:+.3f} (AD={lr['r_Within_ADHD']:+.3f}, BD={lr['r_Within_BD']:+.3f})", flush=True)
        f6_summary.append({"Section": "6A_Perf", "Model_A": nm, "Model_B": "", "CV_r": lr["CV_r"], "p_cv": lr["p_cv"], "r_All_OOF": lr["r_OOF"], "r_WD": lr["r_Within_Demeaned"], "r_ADHD": lr["r_Within_ADHD"], "r_BD": lr["r_Within_BD"]})

        # 14 clinical variable loadings & subgroup correlations (both raw & cov-residualized!)
        tx = res["lx_oof"][:, k_use]
        Y14_use = Y14_59 if len(gv) == 59 else Y14_72
        Y14_res = m03.resid_zscore(Y14_use, ycm)
        ad_m, bd_m = (gv == "ADHD"), (gv == "BP-only")
        v_col = res["V_comm"][1:, k_use] if is15 else res["V_comm"][:, k_use]
        v_col = m03.unit_vec(v_col)
        for j, ynm in enumerate(Y14_NAMES):
            yr = Y14_use[:, j]; yc_j = Y14_res[:, j]
            ra, pa = stats.pearsonr(tx, yr); r_ad, p_ad = stats.pearsonr(tx[ad_m], yr[ad_m]); r_bd, p_bd = stats.pearsonr(tx[bd_m], yr[bd_m])
            rac, _ = stats.pearsonr(tx, yc_j); radc, _ = stats.pearsonr(tx[ad_m], yc_j[ad_m]); rbdc, _ = stats.pearsonr(tx[bd_m], yc_j[bd_m])
            load_rows.append({
                "Model": nm, "Y_Var": ynm, "V_weight14": float(v_col[j]),
                "r_All_raw": float(ra), "p_All_raw": float(pa),
                "r_ADHD_raw": float(r_ad), "p_ADHD_raw": float(p_ad),
                "r_BD_raw": float(r_bd), "p_BD_raw": float(p_bd),
                "r_All_resid": float(rac), "r_ADHD_resid": float(radc), "r_BD_resid": float(rbdc),
            })
    df_load = pd.DataFrame(load_rows)
    df_load.to_csv(os.path.join(OUT_DIR, "v2_freeze1_clinical_loadings.csv"), index=False)

    # Item 1 Regional Anatomy (Sign-only stratified bootstrap BSR, B=1,000)
    anat_rows = []
    for anm, lbls, mod_tag in [
        ("T1_N72_CellD",    [f"CT_{r}" for r in roi_68] + [f"SA_{r}" for r in roi_68], ["CT"]*68 + ["SA"]*68),
        ("T1_N72_SA_CLR_D", [f"SA_{r}" for r in roi_68], ["SA"]*68),
        ("T1_N72_SA_CLR_B", [f"SA_{r}" for r in roi_68], ["SA"]*68),
    ]:
        res_a, ka = fitted[anm]
        bsr, pb = sign_only_bsr(res_a["Xfull_b"], res_a["Yfull_b"], res_a["U_full"][:, ka], res_a["V_full"][:, ka], g72, B=1000, seed=SEED)
        for j, (rl, mt) in enumerate(zip(lbls, mod_tag)):
            anat_rows.append({"Model": anm, "Modality": mt, "ROI": rl, "U_full": float(res_a["U_full"][j, ka]), "BSR": float(bsr[j]), "p_boot": float(pb[j])})
        n_bsr2 = int(np.sum(np.abs(bsr) >= 2.0))
        top_idx = np.argsort(-np.abs(bsr))[:5]
        tops = ", ".join([f"{lbls[i]}({bsr[i]:+.2f})" for i in top_idx])
        print(f"  [Anatomy {anm:15s}] |BSR|>=2: {n_bsr2}/{len(lbls)} | Top5: {tops}", flush=True)
    pd.DataFrame(anat_rows).to_csv(os.path.join(OUT_DIR, "v2_freeze1_regional_anatomy.csv"), index=False)

    # Item 6 Pairwise Concordance on T1 N=72
    con_models = ["T1_N72_CellD", "T1_N72_CellB", "T1_N72_SA_LogProp_B", "T1_N72_SA_LogProp_D", "T1_N72_SA_CLR_B", "T1_N72_SA_CLR_D"]
    ad72, bd72 = (g72 == "ADHD"), (g72 == "BP-only")
    for i in range(len(con_models)):
        for j in range(i + 1, len(con_models)):
            ma, mb = con_models[i], con_models[j]
            ra, ka = fitted[ma]; rb, kb = fitted[mb]
            ta, tb = ra["lx_oof"][:, ka], rb["lx_oof"][:, kb]
            va, vb = m03.unit_vec(ra["V_comm"][:, ka]), m03.unit_vec(rb["V_comm"][:, kb])
            pa_bd = df_load[df_load["Model"] == ma].sort_values("Y_Var")["r_BD_raw"].to_numpy()
            pb_bd = df_load[df_load["Model"] == mb].sort_values("Y_Var")["r_BD_raw"].to_numpy()
            row = {
                "Section": "6B_Concordance", "Model_A": ma, "Model_B": mb,
                "r_All_OOF": float(stats.pearsonr(ta, tb)[0]),
                "r_BD": float(stats.pearsonr(ta[bd72], tb[bd72])[0]),
                "r_ADHD": float(stats.pearsonr(ta[ad72], tb[ad72])[0]),
                "cos_V14": float(va @ vb),
                "r_BD_profile14": float(stats.pearsonr(pa_bd, pb_bd)[0]),
            }
            f6_summary.append(row)
            if (ma, mb) in [("T1_N72_CellD", "T1_N72_SA_LogProp_D"), ("T1_N72_CellD", "T1_N72_SA_CLR_D"), ("T1_N72_SA_LogProp_D", "T1_N72_SA_CLR_D"), ("T1_N72_SA_LogProp_B", "T1_N72_SA_CLR_B")]:
                print(f"  [Concordance] {ma} vs {mb}: r_All={row['r_All_OOF']:+.3f} | r_BD={row['r_BD']:+.3f} | cosV={row['cos_V14']:.3f} | r_profBD={row['r_BD_profile14']:+.3f}", flush=True)
    pd.DataFrame(f6_summary).to_csv(os.path.join(OUT_DIR, "v2_freeze6_sa_clr_agreement.csv"), index=False)

    # =========================================================================
    # ITEMS 2, 3, 5: Allometric Scaling, Native CortexVol, & Strict Directional Audit
    # =========================================================================
    print("\n=== [Items 2, 3 & 5] Allometric Scaling, Native CortexVol & Directional AUC Audit ===", flush=True)
    # 2A: Empirical allometric scaling exponent beta in log(SA) = a + b log(eTIV) + g C
    allo_rows = []
    for gnm_s, sub in [("All_N265", df_t1), ("HC_n125", df_t1[df_t1["scid_group5"]=="CONTROL"]),
                       ("ADHD_n41", df_t1[df_t1["scid_group5"]=="ADHD"]), ("BD_n31", df_t1[df_t1["scid_group5"]=="BP-only"]),
                       ("T1_N72", df72)]:
        y_ls = np.log(sub["global_tot_sa"].to_numpy(float))
        x_le = np.log(sub["eTIV_L"].to_numpy(float))
        X_ols = np.column_stack([np.ones(len(sub)), x_le, sub[["age","gender_M","scanner_35426"]].to_numpy(float)])
        b_ols = np.linalg.pinv(X_ols) @ y_ls
        rss = float(np.sum((y_ls - X_ols @ b_ols) ** 2))
        s2 = rss / max(len(sub) - X_ols.shape[1], 1)
        se_b = float(np.sqrt(s2 * np.linalg.pinv(X_ols.T @ X_ols)[1, 1]))
        r2 = 1.0 - rss / float(np.sum((y_ls - y_ls.mean()) ** 2))
        allo_rows.append({"Section": "2A_Exponent", "Cohort": gnm_s, "Feature": "log_SA~log_eTIV", "Scaling": "OLS", "beta_allom": float(b_ols[1]), "SE_beta": se_b, "R2": r2})
        print(f"  [Allom β {gnm_s:8s}] β={b_ols[1]:.3f} ± {se_b:.3f} (R²={r2:.3f})", flush=True)

    # Group x log(eTIV) interaction on T1_N72
    _, t_int_e, p_int_e = fl_ols_interaction(np.log(df72["eTIV_L"].to_numpy(float)), np.log(df72["global_tot_sa"].to_numpy(float)), yb72.astype(float), B=5000, seed=SEED)
    print(f"  [Allom Interaction T1_N72 BD vs ADHD]: t={t_int_e:+.2f}, p_FL={p_int_e:.4f}", flush=True)
    allo_rows.append({"Section": "2A_GroupInt", "Cohort": "T1_N72", "Feature": "Group*log_eTIV", "Scaling": "FL_5000", "beta_allom": t_int_e, "p_cv": p_int_e})

    # Helper to build feature & covariate matrices across 4 eTIV schemes
    f3_rows = []
    audit_rows = []
    oof_store_72 = {}

    for coh, df_c, ct_c, sa_c, yb, sp, Pm, cc_b, cc_n, xf_b, xf_n, gv_c, is_pr in [
        ("T1_N72", df72, ct72, sa72, yb72, sp72, P72_u, c72_b, c72_ng, xf72_b, xf72_ng, g72, True),
        ("N59",    df59, ct59, sa59, yb59, sp59, P59_u, c59_b, c59_ng, xf59_b, xf59_ng, g59, False),
        ("T1_N90", df90, ct90, sa90, yb90, sp90, P90_u, c90_b, c90_ng, xf90_b, xf90_ng, g90, False),
    ]:
        base_c = df_c[["age", "gender_M", "scanner_35426"]].to_numpy(float)
        if coh == "N59":
            base_c = df_c[["age", "gender_M", "scanner_35426", "mean_fd"]].to_numpy(float)
        etiv = df_c["eTIV_L"].to_numpy(float)
        gct = df_c["global_mean_ct"].to_numpy(float)
        gsa = df_c["global_tot_sa"].to_numpy(float)
        cvol = df_c["CortexVol"].to_numpy(float)
        tgray = df_c["TotalGrayVol"].to_numpy(float)

        if is_pr:
            pr_base = df_pr193[["age", "gender_M", "scanner_35426"]].to_numpy(float)
            pr_etiv = df_pr193["eTIV_L"].to_numpy(float)
            pr_gct = df_pr193["global_mean_ct"].to_numpy(float)
            pr_gsa = df_pr193["global_tot_sa"].to_numpy(float)
            pr_cvol = df_pr193["CortexVol"].to_numpy(float)
            pr_tgray = df_pr193["TotalGrayVol"].to_numpy(float)
            g_pr = df_pr193["scid_group5"].to_numpy()

        for scheme in ["Linear_eTIV", "LogLog_Allom", "Isometric_2_3", "No_eTIV"]:
            if scheme == "Linear_eTIV":
                cov_s = np.column_stack([base_c, etiv])
                pr_cov = np.column_stack([pr_base, pr_etiv]) if is_pr else None
                feats = [
                    ("neg_Global_CT",      gct[:, None],      pr_gct[:, None] if is_pr else None, -1.0),
                    ("Total_SA",           gsa[:, None],      pr_gsa[:, None] if is_pr else None, +1.0),
                    ("Global_CT+SA_2D",    np.column_stack([gct, gsa]), np.column_stack([pr_gct, pr_gsa]) if is_pr else None, +1.0),
                    ("neg_LogDiff_D68",    (np.log(ct_c)-np.log(sa_c)).mean(1, keepdims=True), (np.log(ct_p193)-np.log(sa_p193)).mean(1, keepdims=True) if is_pr else None, -1.0),
                    ("neg_Glob_LogDiff2",  (np.log(gct)-np.log(gsa))[:, None], (np.log(pr_gct)-np.log(pr_gsa))[:, None] if is_pr else None, -1.0),
                    ("LogVol_S68_proxy",   (np.log(ct_c)+np.log(sa_c)).mean(1, keepdims=True), (np.log(ct_p193)+np.log(sa_p193)).mean(1, keepdims=True) if is_pr else None, +1.0),
                    ("CortexVol",          cvol[:, None],     pr_cvol[:, None] if is_pr else None, +1.0),
                    ("log_CortexVol",      np.log(cvol)[:, None], np.log(pr_cvol)[:, None] if is_pr else None, +1.0),
                    ("log_TotalGrayVol",   np.log(tgray)[:, None], np.log(pr_tgray)[:, None] if is_pr else None, +1.0),
                ]
            elif scheme == "LogLog_Allom":
                cov_s = np.column_stack([base_c, np.log(etiv)])
                pr_cov = np.column_stack([pr_base, np.log(pr_etiv)]) if is_pr else None
                feats = [
                    ("neg_Global_CT",      np.log(gct)[:, None], np.log(pr_gct)[:, None] if is_pr else None, -1.0),
                    ("Total_SA",           np.log(gsa)[:, None], np.log(pr_gsa)[:, None] if is_pr else None, +1.0),
                    ("Global_CT+SA_2D",    np.column_stack([np.log(gct), np.log(gsa)]), np.column_stack([np.log(pr_gct), np.log(pr_gsa)]) if is_pr else None, +1.0),
                    ("neg_LogDiff_D68",    (np.log(ct_c)-np.log(sa_c)).mean(1, keepdims=True), (np.log(ct_p193)-np.log(sa_p193)).mean(1, keepdims=True) if is_pr else None, -1.0),
                    ("neg_Glob_LogDiff2",  (np.log(gct)-np.log(gsa))[:, None], (np.log(pr_gct)-np.log(pr_gsa))[:, None] if is_pr else None, -1.0),
                    ("LogVol_S68_proxy",   (np.log(ct_c)+np.log(sa_c)).mean(1, keepdims=True), (np.log(ct_p193)+np.log(sa_p193)).mean(1, keepdims=True) if is_pr else None, +1.0),
                    ("log_CortexVol",      np.log(cvol)[:, None], np.log(pr_cvol)[:, None] if is_pr else None, +1.0),
                    ("log_TotalGrayVol",   np.log(tgray)[:, None], np.log(pr_tgray)[:, None] if is_pr else None, +1.0),
                ]
            elif scheme == "Isometric_2_3":
                cov_s = base_c
                pr_cov = pr_base if is_pr else None
                sa_iso = gsa / (etiv ** (2.0 / 3.0))
                sa68_iso = sa_c / (etiv[:, None] ** (2.0 / 3.0))
                cv_iso = cvol / etiv
                tg_iso = tgray / etiv
                if is_pr:
                    p_sa_iso = pr_gsa / (pr_etiv ** (2.0 / 3.0))
                    p_sa68_iso = sa_p193 / (pr_etiv[:, None] ** (2.0 / 3.0))
                    p_cv_iso = pr_cvol / pr_etiv
                    p_tg_iso = pr_tgray / pr_etiv
                feats = [
                    ("neg_Global_CT",      gct[:, None],      pr_gct[:, None] if is_pr else None, -1.0),
                    ("Total_SA",           sa_iso[:, None],   p_sa_iso[:, None] if is_pr else None, +1.0),
                    ("Global_CT+SA_2D",    np.column_stack([gct, sa_iso]), np.column_stack([pr_gct, p_sa_iso]) if is_pr else None, +1.0),
                    ("neg_LogDiff_D68",    (np.log(ct_c)-np.log(sa68_iso)).mean(1, keepdims=True), (np.log(ct_p193)-np.log(p_sa68_iso)).mean(1, keepdims=True) if is_pr else None, -1.0),
                    ("neg_Glob_LogDiff2",  (np.log(gct)-np.log(sa_iso))[:, None], (np.log(pr_gct)-np.log(p_sa_iso))[:, None] if is_pr else None, -1.0),
                    ("LogVol_S68_proxy",   (np.log(ct_c)+np.log(sa68_iso)).mean(1, keepdims=True), (np.log(ct_p193)+np.log(p_sa68_iso)).mean(1, keepdims=True) if is_pr else None, +1.0),
                    ("log_CortexVol",      np.log(cv_iso)[:, None], np.log(p_cv_iso)[:, None] if is_pr else None, +1.0),
                    ("log_TotalGrayVol",   np.log(tg_iso)[:, None], np.log(p_tg_iso)[:, None] if is_pr else None, +1.0),
                ]
            else:  # No_eTIV
                cov_s = base_c
                pr_cov = pr_base if is_pr else None
                feats = [
                    ("neg_Global_CT",      gct[:, None],      pr_gct[:, None] if is_pr else None, -1.0),
                    ("Total_SA",           gsa[:, None],      pr_gsa[:, None] if is_pr else None, +1.0),
                    ("Global_CT+SA_2D",    np.column_stack([gct, gsa]), np.column_stack([pr_gct, pr_gsa]) if is_pr else None, +1.0),
                    ("neg_LogDiff_D68",    (np.log(ct_c)-np.log(sa_c)).mean(1, keepdims=True), (np.log(ct_p193)-np.log(sa_p193)).mean(1, keepdims=True) if is_pr else None, -1.0),
                    ("neg_Glob_LogDiff2",  (np.log(gct)-np.log(gsa))[:, None], (np.log(pr_gct)-np.log(pr_gsa))[:, None] if is_pr else None, -1.0),
                    ("LogVol_S68_proxy",   (np.log(ct_c)+np.log(sa_c)).mean(1, keepdims=True), (np.log(ct_p193)+np.log(sa_p193)).mean(1, keepdims=True) if is_pr else None, +1.0),
                    ("log_CortexVol",      np.log(cvol)[:, None], np.log(pr_cvol)[:, None] if is_pr else None, +1.0),
                    ("log_TotalGrayVol",   np.log(tgray)[:, None], np.log(pr_tgray)[:, None] if is_pr else None, +1.0),
                ]

            for fnm, Xf, Xp, sgn in feats:
                rr = eval_binary_directional(Xf, yb, cov_s, sp, Pm, X_pr=Xp, cov_pr=pr_cov, fixed_sign=sgn)
                row = {
                    "Section": "2B_Allom", "Cohort": coh, "Feature": fnm, "Scaling": scheme,
                    "CV_r": rr["CV_r"], "Fold_SD": rr["Fold_SD"], "p_cv": rr["p_cv"],
                    "r_OOF": rr["r_OOF"], "AUC_OOF": rr["AUC_OOF"], "AUC_CV_mean": rr["AUC_CV_mean"],
                    "Cohen_d_OOF": rr["Cohen_d_OOF"],
                }
                if is_pr:
                    hc, co, sz = rr["lx_pr"][g_pr == "CONTROL"], rr["lx_pr"][g_pr == "BP+ADHD"], rr["lx_pr"][g_pr == "SCHZ"]
                    ad, bd = rr["lx_oof"][yb == 0], rr["lx_oof"][yb == 1]
                    row["d_ADHD_vs_HC"] = m03.cohens_d(ad, hc)
                    row["d_BD_vs_HC"] = m03.cohens_d(bd, hc)
                    row["BD+ADHD_RelPos_Pct"] = 100.0 * (co.mean() - ad.mean()) / (bd.mean() - ad.mean()) if abs(bd.mean() - ad.mean()) > 1e-9 else np.nan
                allo_rows.append(row)
                if fnm in ("CortexVol", "log_CortexVol", "log_TotalGrayVol", "LogVol_S68_proxy", "neg_LogDiff_D68"):
                    f3_rows.append(row)
                if coh == "T1_N72" and scheme == "Linear_eTIV":
                    oof_store_72[fnm] = rr["lx_oof"]
                    audit_rows.append({"Section": "5A_DirAUC", "Cohort": coh, "Dx_Def": "BD-only(31) vs ADHD-only(41)", "Model": fnm, **row})
                elif coh in ("N59", "T1_N90") and scheme == "Linear_eTIV":
                    ddef = "BD-only(25) vs ADHD-only(34)" if coh == "N59" else "All_BD_recruited(49: 31 BD-only + 18 BD+ADHD) vs ADHD-only(41)"
                    audit_rows.append({"Section": "5A_DirAUC", "Cohort": coh, "Dx_Def": ddef, "Model": fnm, **row})
                if coh == "T1_N72" and fnm in ("neg_LogDiff_D68", "Total_SA", "log_CortexVol", "LogVol_S68_proxy"):
                    print(f"  [T1_N72 | {scheme:13s} | {fnm:17s}] CV_r={rr['CV_r']:+.3f}(p={rr['p_cv']:.4f}) AUC={rr['AUC_OOF']:.3f} d={rr['Cohen_d_OOF']:+.2f}", flush=True)

        # Strictly directional G6 (136) and G7 (NoGlob 136) — fix the max(auc,1-auc) bug!
        cov_lin = np.column_stack([base_c, etiv])
        for gnm, cc_u, xf_u in [("G6_Reg_CT+SA_136", cc_b, xf_b), ("G7_Reg_NoGlob_136", cc_n, xf_n)]:
            rr = eval_binary_reg136_directional(cc_u, xf_u, yb, cov_lin, gv_c, Pm)
            ddef = "BD-only(31) vs ADHD-only(41)" if coh == "T1_N72" else ("BD-only(25) vs ADHD-only(34)" if coh == "N59" else "All_BD_recruited(49) vs ADHD-only(41)")
            audit_rows.append({"Section": "5A_DirAUC", "Cohort": coh, "Dx_Def": ddef, "Model": gnm, "CV_r": rr["CV_r"], "p_cv": rr["p_cv"], "r_OOF": rr["r_OOF"], "AUC_OOF": rr["AUC_OOF"], "AUC_CV_mean": rr["AUC_CV_mean"], "Cohen_d_OOF": rr["Cohen_d_OOF"]})
            if coh == "T1_N72":
                oof_store_72[gnm] = rr["lx_oof"]
            print(f"  [{coh:6s} | DIR-FIXED     | {gnm:17s}] CV_r={rr['CV_r']:+.3f}(p={rr['p_cv']:.4f}) TRUE_AUC={rr['AUC_OOF']:.3f} d={rr['Cohen_d_OOF']:+.2f}", flush=True)

    pd.DataFrame(allo_rows).to_csv(os.path.join(OUT_DIR, "v2_freeze2_allometric_scaling.csv"), index=False)

    # Pairwise Williams + Exact DeLong + Paired Bootstrap ΔAUC on T1_N72 (all aligned BD > ADHD!)
    y_res72 = m03.resid_zscore(yb72.astype(float)[:, None], yc72)[:, 0]
    pairs_cmp = [
        ("neg_LogDiff_D68",  "log_CortexVol"),
        ("neg_LogDiff_D68",  "LogVol_S68_proxy"),
        ("neg_LogDiff_D68",  "log_TotalGrayVol"),
        ("neg_LogDiff_D68",  "neg_Global_CT"),
        ("neg_LogDiff_D68",  "Total_SA"),
        ("neg_LogDiff_D68",  "G6_Reg_CT+SA_136"),
        ("Global_CT+SA_2D",  "neg_Global_CT"),
        ("Global_CT+SA_2D",  "Total_SA"),
        ("Global_CT+SA_2D",  "log_CortexVol"),
        ("LogVol_S68_proxy", "log_CortexVol"),
    ]
    for ma, mb in pairs_cmp:
        sa, sb = oof_store_72[ma], oof_store_72[mb]
        ra, rb = float(stats.pearsonr(sa, y_res72)[0]), float(stats.pearsonr(sb, y_res72)[0])
        r23 = float(stats.pearsonr(sa, sb)[0])
        tw, pw = m03.williams_test(ra, rb, r23, len(yb72))
        dl = delong_two_sided(yb72, sa, sb)
        blo, bhi, bp = boot_delta_auc(yb72, sa, sb, B=5000, seed=SEED)
        row_c = {
            "Section": "5B_Pairwise_T1N72", "Model_A": ma, "Model_B": mb,
            "r_A": ra, "r_B": rb, "r_AB": r23, "t_Williams": tw, "p_Williams": pw,
            **dl, "boot_dAUC_lo": blo, "boot_dAUC_hi": bhi, "p_boot_dAUC": bp,
        }
        audit_rows.append(row_c)
        f3_rows.append(row_c)
        print(f"  [Cmp T1_N72] {ma:16s} vs {mb:16s}: r={ra:+.3f} vs {rb:+.3f} (Will p={pw:.4f}) | AUC={dl['AUC_A']:.3f} vs {dl['AUC_B']:.3f} (Δ={dl['dAUC']:+.3f}, DeLong p={dl['p_DeLong']:.4f}, Boot p={bp:.4f})", flush=True)

    pd.DataFrame(f3_rows).to_csv(os.path.join(OUT_DIR, "v2_freeze3_cortexvol_comparison.csv"), index=False)
    pd.DataFrame(audit_rows).to_csv(os.path.join(OUT_DIR, "v2_freeze5_statistical_audit.csv"), index=False)

    # =========================================================================
    # ITEM 4: BD vs ADHD Variance, Range Restriction, Slopes, Boot, Confounders
    # =========================================================================
    print("\n=== [Item 4] BD vs ADHD Variance, Slopes, Full-Refit Boot & Confounders ===", flush=True)
    f4_rows = []
    # 4A: 14 clinical scales SD / Variance Ratio / Levene
    ad72, bd72 = (g72 == "ADHD"), (g72 == "BP-only")
    for ynm in Y14_NAMES:
        va, vb = df72.loc[ad72, ynm].to_numpy(float), df72.loc[bd72, ynm].to_numpy(float)
        lev_f, lev_p = stats.levene(va, vb)
        f4_rows.append({
            "Section": "4A_Scale_Var", "Model": ynm,
            "SD_ADHD": float(va.std(ddof=1)), "SD_BD": float(vb.std(ddof=1)),
            "Var_Ratio_BD_over_AD": float(vb.var(ddof=1) / max(va.var(ddof=1), 1e-12)),
            "Levene_F": float(lev_f), "Levene_p": float(lev_p),
        })

    # 4B: Formal subgroup tests on 4 focal models
    boot_configs = [
        ("T1_N72_CellD",        c72_ngdx, xf72_ngdx, Y14_72, yc72_wd, yb72, np.column_stack([bio_st72, G72, dx72]), yc72_wd, [slice(0,68),slice(68,136)], "Block"),
        ("T1_N72_SA_LogProp_D", c72_lpdx, xf72_lpdx, Y14_72, yc72_wd, yb72, np.column_stack([bio_st72, dx72]),      yc72_wd, [slice(0,68)], "Raw_Z"),
        ("T1_N72_SA_CLR_D",     c72_clrdx,xf72_clrdx,Y14_72, yc72_wd, yb72, np.column_stack([bio_st72, dx72]),      yc72_wd, [slice(0,68)], "Raw_Z"),
        ("N59_Full_CellD",      c59_ngdx, xf59_ngdx, Y14_59, yc59_wd, yb59, None,                                   yc59_wd, [slice(0,68),slice(68,136),slice(136,172)], "Block"),
    ]
    for mnm, cc, xf, Yd, ycm, yb, cx_raw, cy_raw, x_sls, x_md in boot_configs:
        res_m, km = fitted[mnm]
        tx, ty = res_m["lx_oof"][:, km], res_m["ly_oof"][:, km]
        m0, m1 = (yb == 0), (yb == 1)
        r0, r1 = float(stats.pearsonr(tx[m0], ty[m0])[0]), float(stats.pearsonr(tx[m1], ty[m1])[0])
        # Fisher Z reference
        z_f = (np.arctanh(r1) - np.arctanh(r0)) / np.sqrt(1.0 / (m1.sum() - 3) + 1.0 / (m0.sum() - 3))
        p_f = float(2.0 * stats.norm.sf(abs(z_f)))
        # Unstandardized slopes both directions
        byx0 = float(np.cov(tx[m0], ty[m0], ddof=1)[0, 1] / np.var(tx[m0], ddof=1))
        byx1 = float(np.cov(tx[m1], ty[m1], ddof=1)[0, 1] / np.var(tx[m1], ddof=1))
        bxy0 = float(np.cov(tx[m0], ty[m0], ddof=1)[0, 1] / np.var(ty[m0], ddof=1))
        bxy1 = float(np.cov(tx[m1], ty[m1], ddof=1)[0, 1] / np.var(ty[m1], ddof=1))
        # Thorndike Case II disattenuation of r_ADHD to BD's ly_oof SD
        u_sd = float(ty[m1].std(ddof=1) / max(ty[m0].std(ddof=1), 1e-12))
        r0_adj = float((u_sd * r0) / np.sqrt(max(1.0 - r0**2 + (u_sd**2) * (r0**2), 1e-12)))
        # Freedman-Lane interaction p-values (both directions!)
        _, t_iyx, p_iyx = fl_ols_interaction(tx, ty, yb.astype(float), B=5000, seed=SEED)
        _, t_ixy, p_ixy = fl_ols_interaction(ty, tx, yb.astype(float), B=5000, seed=SEED)

        row_m = {
            "Section": "4B_Subgroup_Slopes", "Model": mnm,
            "SD_ADHD": float(ty[m0].std(ddof=1)), "SD_BD": float(ty[m1].std(ddof=1)),
            "Var_Ratio_BD_over_AD": float(ty[m1].var(ddof=1) / max(ty[m0].var(ddof=1), 1e-12)),
            "r_ADHD": r0, "r_BD": r1, "r_diff": r1 - r0, "Fisher_Z": float(z_f), "Fisher_p": p_f,
            "r_ADHD_Thorndike_adj": r0_adj,
            "beta_YX_AD": byx0, "beta_YX_BD": byx1, "t_int_YX": t_iyx, "p_FL_int_YX": p_iyx,
            "beta_XY_AD": bxy0, "beta_XY_BD": bxy1, "t_int_XY": t_ixy, "p_FL_int_XY": p_ixy,
        }
        # Full-pipeline stratified bootstrap (B=500) using ComBat-harmonized cohort + in-fold OLS refit
        if mnm != "N59_Full_CellD":
            Xb_mat = np.concatenate([xf["CT"], xf["SA"]], axis=1) if mnm == "T1_N72_CellD" else xf["SA"]
            bt = full_refit_subgroup_boot(Xb_mat, Yd, cx_raw, cy_raw, yb, x_sls, x_md, B=500, seed=SEED)
        else:
            Xb_mat = np.concatenate([xf["CT"], xf["SA"], xf["FC"]], axis=1)
            # For N59_Full_CellD use pooled covariate matrix with scanner already ComBat-removed
            cx59_pool = np.column_stack([bio_st59, df59["mean_fd"].to_numpy(float), G59, dx59])
            bt = full_refit_subgroup_boot(Xb_mat, Yd, cx59_pool, cy_raw, yb, x_sls, x_md, B=500, seed=SEED)
        row_m.update(bt)
        f4_rows.append(row_m)
        print(f"  [{mnm:20s}] VarBD/AD={row_m['Var_Ratio_BD_over_AD']:.2f} | rAD={r0:+.3f}(adj={r0_adj:+.3f}) rBD={r1:+.3f} (Fish p={p_f:.4f}) | β(X|Y) AD={bxy0:+.3f} BD={bxy1:+.3f} (FL p={p_ixy:.4f}) | Boot Δr={bt['boot_dr_mean']:+.3f}[{bt['boot_dr_lo']:+.2f},{bt['boot_dr_hi']:+.2f}] p={bt['boot_dr_p']:.4f}", flush=True)

    # 4C: BD-only (n=31) confounder sensitivity on T1_N72_CellD & T1_N72_SA_CLR_D
    conf_cols = ["med_lithium", "med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "med_any_psychotropic", "bp_active_episode", "scid_mdd_lifetime"]
    for mnm in ["T1_N72_CellD", "T1_N72_SA_CLR_D"]:
        res_m, km = fitted[mnm]
        tx_bd, ty_bd = res_m["lx_oof"][bd72, km], res_m["ly_oof"][bd72, km]
        for cc_col in conf_cols + ["ALL_MEDS_AND_STATE"]:
            if cc_col == "ALL_MEDS_AND_STATE":
                cmat = df72.loc[bd72, ["med_lithium", "med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "bp_active_episode", "scid_mdd_lifetime"]].to_numpy(float)
            else:
                cmat = df72.loc[bd72, [cc_col]].to_numpy(float)
            if np.all(cmat.std(axis=0) < 1e-12):
                continue
            rc, pc = partial_corr(tx_bd, ty_bd, cmat)
            f4_rows.append({"Section": "4C_BD_Confounders", "Model": f"{mnm}|{cc_col}", "r_BD": rc, "Fisher_p": pc})
        rc_all, pc_all = partial_corr(tx_bd, ty_bd, df72.loc[bd72, ["med_lithium","med_antipsychotic","med_mood_stabilizer","med_antidepressant","bp_active_episode","scid_mdd_lifetime"]].to_numpy(float))
        print(f"  [BD-only Confounders {mnm}] unadj r={stats.pearsonr(tx_bd,ty_bd)[0]:+.3f} -> ALL meds+episode+MDD r={rc_all:+.3f} (p={pc_all:.4f})", flush=True)
    pd.DataFrame(f4_rows).to_csv(os.path.join(OUT_DIR, "v2_freeze4_bd_vs_adhd_slopes.csv"), index=False)

    # Save plot cache
    np.savez(
        os.path.join(OUT_DIR, "v2_freeze_plot_cache.npz"),
        g265=df_t1["scid_group5"].to_numpy(),
        eTIV_265=df_t1["eTIV_L"].to_numpy(float),
        TotalSA_265=df_t1["global_tot_sa"].to_numpy(float),
        GlobalCT_265=df_t1["global_mean_ct"].to_numpy(float),
        CortexVol_265=df_t1["CortexVol"].to_numpy(float),
        g72=g72,
        yb72=yb72,
        celld_lx=fitted["T1_N72_CellD"][0]["lx_oof"][:, 0],
        celld_ly=fitted["T1_N72_CellD"][0]["ly_oof"][:, 0],
        clr_lx=fitted["T1_N72_SA_CLR_D"][0]["lx_oof"][:, 0],
        clr_ly=fitted["T1_N72_SA_CLR_D"][0]["ly_oof"][:, 0],
    )
    print(f"\n=== FINAL 6-ITEM FREEZE COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
