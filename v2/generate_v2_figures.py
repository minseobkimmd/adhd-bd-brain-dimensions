"""Generate 4 publication-grade 300-DPI main figures for BP:CNNI v2.

Outputs under <DS000030_BASE_DIR>/analysis/submission_v2/:
  - Figure1_v2.png : Cohort, comorbidity, 14-scale clinical profiles, study design
  - Figure2_v2.png : eTIV-SA scaling, log(CT)-log(SA) S/D plane, directional AUCs, scaling sensitivity
  - Figure3_v2.png : Global x Diagnosis 2x2, fsaverage5 SA CLR BSR surface maps + lollipop, 14-scale profile
  - Figure4_v2.png : Within-group slopes (BD vs ADHD), withheld projections (D & Cell B), 2D morphology space
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from nilearn import plotting

_BASE = Path(os.environ.get("DS000030_BASE_DIR", str(Path(__file__).resolve().parents[1])))
V2_DIR = _BASE / "analysis" / "unified_v2"
FS5_DIR = _BASE / "freesurfer" / "fsaverage5"
OUT_DIR = _BASE / "analysis" / "submission_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "legend.fontsize": 7.0,
})

# Palette (colorblind-friendly, consistent across all 4 figures)
C_HC = "#64748B"
C_AD = "#2563EB"
C_BD = "#DC2626"
C_CO = "#7C2D12"
C_SZ = "#7C3AED"
C_NV = "#1F4E79"
C_TC = "#C85A32"
C_TL = "#0F766E"
C_GR = "#94A3B8"

# Clean anatomical names for Desikan-Killiany ROIs
DK_MAP = {
    "bankssts": "banks STS", "caudalanteriorcingulate": "caudal ACC",
    "caudalmiddlefrontal": "caudal MFG", "cuneus": "cuneus",
    "entorhinal": "entorhinal", "fusiform": "fusiform",
    "inferiorparietal": "inferior parietal", "inferiortemporal": "inferior temporal",
    "isthmuscingulate": "isthmus cingulate", "lateraloccipital": "lateral occipital",
    "lateralorbitofrontal": "lateral OFC", "lingual": "lingual",
    "medialorbitofrontal": "medial OFC", "middletemporal": "middle temporal",
    "parahippocampal": "parahippocampal", "paracentral": "paracentral",
    "parsopercularis": "pars opercularis", "parsorbitalis": "pars orbitalis",
    "parstriangularis": "pars triangularis", "pericalcarine": "pericalcarine",
    "postcentral": "postcentral", "posteriorcingulate": "posterior cingulate",
    "precentral": "precentral", "precuneus": "precuneus",
    "rostralanteriorcingulate": "rostral ACC", "rostralmiddlefrontal": "rostral MFG",
    "superiorfrontal": "superior frontal", "superiorparietal": "superior parietal",
    "superiortemporal": "superior temporal", "supramarginal": "supramarginal",
    "frontalpole": "frontal pole", "temporalpole": "temporal pole",
    "transversetemporal": "transverse temporal", "insula": "insula",
}

def nice_roi(raw: str) -> str:
    # raw like "SA_lh_parsorbitalis" or "SA_L_parsorbitalis"
    parts = raw.split("_")
    hemi = "L" if parts[1].lower() in ("l", "lh") else "R"
    reg = parts[-1].lower()
    return f"{hemi} {DK_MAP.get(reg, reg)}"

def boot_ci(vals, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, float)
    bs = rng.choice(vals, size=(B, len(vals)), replace=True).mean(axis=1)
    return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def draw_cov_ellipse(ax, x, y, color, lw=1.4, ls="-", alpha=0.10, scale=1.96):
    # 95% CI of mean? Use 1 SD ellipse (scale=1.0) for crisp visual separation
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-12))
    ell = Ellipse((x.mean(), y.mean()), width=w, height=h, angle=theta,
                  facecolor=color, edgecolor=color, lw=lw, ls=ls, alpha=alpha, zorder=2)
    ax.add_patch(ell)
    ell_b = Ellipse((x.mean(), y.mean()), width=w, height=h, angle=theta,
                    facecolor="none", edgecolor=color, lw=lw, ls=ls, alpha=0.85, zorder=2)
    ax.add_patch(ell_b)

# Load shared caches & tables
pz = np.load(V2_DIR / "v2_paper_plot_cache.npz", allow_pickle=True)
ld = pd.read_csv(V2_DIR / "v2_freeze1_clinical_loadings.csv")
anat = pd.read_csv(V2_DIR / "v2_freeze1_regional_anatomy.csv")
f1_2x2 = pd.read_csv(V2_DIR / "v2_final1_global_x_dx_2x2.csv")
f2_allom = pd.read_csv(V2_DIR / "v2_freeze2_allometric_scaling.csv")
f4_slp = pd.read_csv(V2_DIR / "v2_freeze4_bd_vs_adhd_slopes.csv")
f5_aud = pd.read_csv(V2_DIR / "v2_freeze5_statistical_audit.csv")
f6_con = pd.read_csv(V2_DIR / "v2_freeze6_sa_clr_agreement.csv")

# =====================================================================
# FIGURE 1: PLSC Discovery Architecture, LV1-LV3 Performance & V Weights
# =====================================================================
fp1 = np.load(V2_DIR / "v2_fig1_plsc_cache.npz", allow_pickle=True)
fig1 = plt.figure(figsize=(16.8, 6.6), facecolor="white")
gs1 = gridspec.GridSpec(1, 3, figure=fig1, width_ratios=[0.96, 1.18, 1.24],
                        wspace=0.29, left=0.025, right=0.985, top=0.89, bottom=0.145)

# Panel A: Data-Driven PLSC Discovery -> Anatomical Decomposition Framework
ax1A = fig1.add_subplot(gs1[0, 0])
ax1A.set_xlim(0, 10); ax1A.set_ylim(0, 10); ax1A.axis("off")
ax1A.set_title("A. PLSC Discovery & Decomposition Framework", loc="left", pad=10)

def box(ax, x, y, w, h, text, fc, ec, tc="#111827", fs=6.8, fw="bold"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.22",
                       facecolor=fc, edgecolor=ec, lw=1.25, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=fw, color=tc, linespacing=1.26, zorder=4)

def arrow(ax, x0, y0, x1, y1, col="#475569"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5,head_width=3",
                                 color=col, lw=1.25, zorder=2))

box(ax1A, 0.45, 7.95, 9.1, 1.50,
    "Primary Single-Disorder Sample: T1w N = 72\nX (136): 68 CT + 68 SA   ×   Y (15): Dx + 6 Clin + 8 Self-Report\nWithheld: BD+ADHD (n=18), HC (n=125), SCHZ (n=50)",
    "#F1F5F9", "#475569", fs=6.5)
arrow(ax1A, 5.0, 7.88, 5.0, 7.05)
box(ax1A, 1.0, 5.75, 8.0, 1.25,
    "Data-Driven PLSC:  C_XY = XᵀY / (n−1) = U Σ Vᵀ\n40×5 Stratified CV, In-Fold ComBat/OLS & B = 5,000 Perms\n(Rank-2 subspace Sim_X = 0.968 across Tier_Eq vs. Raw_Z)",
    "#EEF2FF", "#4338CA", tc="#312E81", fs=6.5)
arrow(ax1A, 2.75, 5.68, 2.75, 4.72)
arrow(ax1A, 7.25, 5.68, 7.25, 4.72)
box(ax1A, 0.35, 3.05, 4.45, 1.60,
    "LV1: Diagnostic Axis\nGlobal log(SA) − log(CT)\n(r = 0.433 → D₆₈ AUC = 0.766;\nCortexVol AUC = 0.573)",
    "#DBEAFE", C_NV, tc=C_NV, fs=6.4)
box(ax1A, 5.20, 3.05, 4.45, 1.60,
    "LV2 / Regional Axis\nGlobal-Adj. CT+SA & SA CLR\n(Dx-rm r = 0.342, q = 0.020;\nSA-only LV2 r = 0.356**)",
    "#FFEDD5", C_TC, tc=C_TC, fs=6.4)
arrow(ax1A, 2.57, 2.98, 4.05, 2.02)
arrow(ax1A, 7.42, 2.98, 5.95, 2.02)
box(ax1A, 0.85, 0.42, 8.3, 1.50,
    "Out-of-Sample Projection & Multimodal Extension\nBD+ADHD (n=18): 72.5% toward BD on D₆₈ (fMRI n=12: 40.6%)\nMultimodal N = 59 (CT+SA+rsFC): rsFC adds no gain (p = 0.30)",
    "#F5F3FF", C_SZ, tc="#4C1D95", fs=6.3, fw="normal")

# Panel B: T1w N=72 PLSC Cross-Validated Generalization (LV1-LV3)
gs1B = gs1[0, 1].subgridspec(2, 1, height_ratios=[1.25, 0.85], hspace=0.40)
ax1B = fig1.add_subplot(gs1B[0, 0])
x_lv = np.arange(3)
wb = 0.255
for mi, (key, col, off, lbl) in enumerate([
    ("TierEq", C_NV, -wb, "CT+SA (136) × Tier_Eq"),
    ("RawZ",   C_AD, 0.0, "CT+SA (136) × Raw_Z"),
    ("SAonly", C_TL, wb,  "SA-only (68) × Tier_Eq*"),
]):
    vals = fp1[f"{key}_CV_r"]
    pvs = fp1[f"{key}_p_cv"]
    bars = ax1B.bar(x_lv + off, vals, width=wb * 0.90, color=col, label=lbl, zorder=3)
    for b, v, p in zip(bars, vals, pvs):
        if p < 0.05:
            b.set_edgecolor("#111827"); b.set_linewidth(0.95)
        st = "**" if p < 0.01 else ("*" if p < 0.05 else "")
        ax1B.text(b.get_x() + b.get_width() / 2, v + (0.014 if v >= 0 else -0.018),
                  f"{v:+.2f}{st}", ha="center", va="bottom" if v >= 0 else "top",
                  fontsize=5.9, fontweight="bold" if p < 0.05 else "normal")
ax1B.axhline(0, color="#374151", lw=0.85)
ax1B.set_xticks(x_lv)
ax1B.set_xticklabels(["LV1", "LV2", "LV3"], fontsize=8.0, fontweight="bold")
ax1B.set_ylim(-0.18, 0.56)
ax1B.set_ylabel("CV Correlation (r, 40×5)")
ax1B.set_title("B. T1w N = 72 PLSC Latent Dimensions (LV1–LV3)", loc="left", pad=10)
ax1B.legend(loc="upper right", fontsize=6.0)
ax1B.grid(axis="y", color="#E5E7EB", lw=0.5, zorder=0)

# Sub-panel B2: Phenotype tier squared-weight shares for LV1 & LV2
ax1B2 = fig1.add_subplot(gs1B[1, 0])
tier_lbls = ["TierEq\nLV1", "TierEq\nLV2", "RawZ\nLV1", "RawZ\nLV2", "SA-only\nLV1", "SA-only\nLV2"]
t_diag = np.array([fp1["TierEq_v_Diag"][0], fp1["TierEq_v_Diag"][1], fp1["RawZ_v_Diag"][0], fp1["RawZ_v_Diag"][1], fp1["SAonly_v_Diag"][0], fp1["SAonly_v_Diag"][1]])
t_clin = np.array([fp1["TierEq_v_Clin6"][0], fp1["TierEq_v_Clin6"][1], fp1["RawZ_v_Clin6"][0], fp1["RawZ_v_Clin6"][1], fp1["SAonly_v_Clin6"][0], fp1["SAonly_v_Clin6"][1]])
t_sr   = np.array([fp1["TierEq_v_SR8"][0], fp1["TierEq_v_SR8"][1], fp1["RawZ_v_SR8"][0], fp1["RawZ_v_SR8"][1], fp1["SAonly_v_SR8"][0], fp1["SAonly_v_SR8"][1]])
xt = np.arange(6)
ax1B2.bar(xt, t_diag, width=0.62, color=C_NV, label="Diagnosis (1)", zorder=3)
ax1B2.bar(xt, t_clin, width=0.62, bottom=t_diag, color=C_TC, label="Clinician (6)", zorder=3)
ax1B2.bar(xt, t_sr, width=0.62, bottom=t_diag + t_clin, color="#F59E0B", label="Self-Report (8)", zorder=3)
for xi, vd, vc in zip(xt, t_diag, t_clin):
    if vd >= 14:
        ax1B2.text(xi, vd / 2, f"{vd:.0f}%", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
    if vc >= 16:
        ax1B2.text(xi, vd + vc / 2, f"{vc:.0f}%", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
ax1B2.set_xticks(xt)
ax1B2.set_xticklabels(tier_lbls, fontsize=6.5)
ax1B2.set_ylim(0, 108)
ax1B2.set_ylabel("Phenotype ||v||² (%)")
ax1B2.set_title("Phenotype Tier Contributions (V²)", loc="left", fontsize=8.4, pad=5)
ax1B2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), ncol=3, fontsize=5.8, frameon=False)
ax1B2.grid(axis="y", color="#E5E7EB", lw=0.45, zorder=0)

# Panel C: Phenotype Singular Weights (V) — All 15 Variables
ax1C = fig1.add_subplot(gs1[0, 2])
y15_labels = [
    ("Diag_BD_vs_ADHD", "Dx: BD vs. ADHD"),
    ("adult_attention", "ACDS Attention"), ("adult_hyperactivity", "ACDS Hyperactivity"),
    ("ymrs_score", "YMRS"), ("hamd_17", "HAM-D 17"),
    ("bprs_mania", "BPRS Mania"), ("bprs_depanx", "BPRS Dep/Anx"),
    ("asrs_score", "ASRS"), ("bipollarii_energy", "Bipolar II Energy"),
    ("bipollarii_mood", "Bipolar II Mood"), ("chaphypo_total", "Chapman Hypomania"),
    ("bis_2attimp", "BIS-11 Attentional"), ("bis_2motimp", "BIS-11 Motor"),
    ("bis_2npimp", "BIS-11 Non-planning"), ("hopkins_globalseverity", "Hopkins GSI"),
]
yn15 = list(fp1["Y15_names"].astype(str))
idx15 = [yn15.index(k) for k, _ in y15_labels][::-1]
lbl15 = [l for _, l in y15_labels][::-1]
v_lv1 = fp1["V_TierEq_LV1"][idx15]
v_reg = np.concatenate([fp1["V_RegDxRm_LV1"], [0.0]])  # pad Dx=0 at index 0 of raw Y14+Dx
v_reg_map = {"Diag_BD_vs_ADHD": 0.0}
for nm, val in zip(yn15[1:], fp1["V_RegDxRm_LV1"]):
    v_reg_map[nm] = float(val)
v_reg_ord = np.array([v_reg_map[k] for k, _ in y15_labels][::-1])

yc15 = np.arange(15)
ax1C.barh(yc15 + 0.19, v_lv1, height=0.35, color=C_NV, label="PLSC Tier_Eq LV1 (Diagnostic)", zorder=3)
ax1C.barh(yc15 - 0.19, v_reg_ord, height=0.35, color=C_TC, label="Regional CT+SA (Glob.+Dx-rm)", zorder=3)
ax1C.axvline(0, color="#374151", lw=0.85, zorder=4)
ax1C.axhline(13.5, color="#94A3B8", ls=":", lw=0.85)
ax1C.axhline(7.5, color="#94A3B8", ls=":", lw=0.85)
ax1C.set_yticks(yc15)
ax1C.set_yticklabels(lbl15, fontsize=6.9)
ax1C.set_xlim(-0.42, 0.92)
ax1C.set_xlabel("Phenotype Singular Weight (V)")
ax1C.set_title("C. Phenotype Weights: Diagnostic vs. Symptom Axes", loc="left", pad=10)
ax1C.legend(loc="lower right", fontsize=6.2)
ax1C.grid(axis="x", color="#E5E7EB", lw=0.5, zorder=0)

fig1.savefig(OUT_DIR / "Figure1_v2.png", dpi=300, facecolor="white")
plt.close(fig1)

# =====================================================================
# FIGURE 2: Global CT-SA Opposition, S/D Plane, Directional AUCs, Scaling
# =====================================================================
fig2 = plt.figure(figsize=(16.4, 10.6), facecolor="white")
gs2 = gridspec.GridSpec(2, 2, figure=fig2, hspace=0.35, wspace=0.25,
                        left=0.115, right=0.97, top=0.94, bottom=0.075)

g265 = pz["g265"].astype(str)
etiv = pz["eTIV_265"]
tsa = pz["TotalSA_265"] / 1000.0
gct = pz["GlobalCT_265"]

# Panel A: eTIV vs Total SA scatter + regression lines
ax2A = fig2.add_subplot(gs2[0, 0])
for gk, col, lbl, al, sz in [
    ("CONTROL", C_HC, "HC (n=125)",     0.30, 16),
    ("ADHD",    C_AD, "ADHD-only (41)", 0.80, 26),
    ("BP-only", C_BD, "BD-only (31)",   0.80, 26),
    ("BP+ADHD", C_CO, "BD+ADHD (18)",   0.80, 26),
]:
    m = g265 == gk
    mk = "D" if gk == "BP+ADHD" else "o"
    ax2A.scatter(etiv[m], tsa[m], s=sz, marker=mk, color=col, alpha=al, edgecolor="none", label=lbl, zorder=2 if gk == "CONTROL" else 3)
    if gk in ("CONTROL", "ADHD", "BP-only"):
        coef = np.polyfit(etiv[m], tsa[m], 1)
        xx = np.linspace(etiv[m].min(), etiv[m].max(), 30)
        ax2A.plot(xx, coef[0] * xx + coef[1], color=col, lw=1.9 if gk != "CONTROL" else 1.2, ls="--" if gk == "CONTROL" else "-", zorder=4)
ax2A.set_xlabel("Estimated Total Intracranial Volume, eTIV (L)")
ax2A.set_ylabel("Total Cortical Surface Area (×10³ mm²)")
ax2A.set_title("A. Intracranial Volume–Surface Area Scaling", loc="left", pad=10)
ax2A.legend(loc="upper left", fontsize=7.0)
ax2A.grid(color="#E5E7EB", lw=0.55, zorder=0)
ax2A.text(0.98, 0.04, "T1w N = 72 log–log β = 0.692 ± 0.087 (R² = 0.661)\nIsometric expectation: 2/3 = 0.667\nGroup × log(eTIV) interaction: p = 0.172",
          transform=ax2A.transAxes, ha="right", va="bottom", fontsize=6.8,
          bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75))

# Panel B: Covariate-adjusted log(Global CT) vs log(Total SA) plane with S & D axes
ax2B = fig2.add_subplot(gs2[0, 1])
yc_265 = pz["yc_265"]
M_cov = np.column_stack([np.ones(len(yc_265)), yc_265])
def res_z(v):
    r = v - M_cov @ (np.linalg.pinv(M_cov) @ v)
    return (r - r.mean()) / r.std(ddof=1)
zx_sa = res_z(np.log(pz["TotalSA_265"]))
zy_ct = res_z(np.log(gct))
# Orthogonal diagonal reference lines for S (y = x) and D (y = -x)
ax2B.plot([-2.8, 2.8], [-2.8, 2.8], color=C_GR, ls="--", lw=1.2, zorder=1)
ax2B.plot([-2.8, 2.8], [2.8, -2.8], color=C_NV, ls="-.", lw=1.3, zorder=1)
ax2B.text(2.05, 2.28, "S: log(SA)+log(CT)\n(volume proxy)", fontsize=6.9, color="#475569", ha="center", fontweight="bold")
ax2B.text(-1.90, 2.22, "D: log(SA)−log(CT)\n(← ADHD | BD →)", fontsize=6.8, color=C_NV, ha="center", fontweight="bold")

for gk, col, lbl, mk, sz in [
    ("CONTROL", C_HC, "HC (n=125)",     "o", 12),
    ("ADHD",    C_AD, "ADHD-only (41)", "o", 24),
    ("BP-only", C_BD, "BD-only (31)",   "s", 24),
    ("BP+ADHD", C_CO, "BD+ADHD (18)",   "D", 24),
]:
    m = g265 == gk
    ax2B.scatter(zx_sa[m], zy_ct[m], s=sz, marker=mk, color=col, alpha=0.22 if gk == "CONTROL" else 0.52, edgecolor="none", zorder=2)
    if gk in ("ADHD", "BP-only", "CONTROL"):
        draw_cov_ellipse(ax2B, zx_sa[m], zy_ct[m], col, lw=1.6 if gk != "CONTROL" else 1.0, ls="-" if gk != "CONTROL" else ":", alpha=0.06, scale=1.0)
    ax2B.scatter([zx_sa[m].mean()], [zy_ct[m].mean()], s=78, marker=mk, color=col, edgecolor="#111827", lw=1.0, label=lbl, zorder=6)

ax2B.set_xlim(-2.95, 2.95); ax2B.set_ylim(-2.95, 2.95)
ax2B.set_xlabel("Covariate-Adjusted log(Total SA) (z)")
ax2B.set_ylabel("Covariate-Adjusted log(Global CT) (z)")
ax2B.set_title("B. Orthogonal Volume (S) and Contrast (D) Axes", loc="left", pad=10)
ax2B.legend(loc="lower right", fontsize=6.9)
ax2B.grid(color="#E5E7EB", lw=0.5, zorder=0)

# Panel C: Strictly training-fold directional OOF AUCs (T1 N=72)
ax2C = fig2.add_subplot(gs2[1, 0])
f2_lin72 = f2_allom[(f2_allom["Cohort"] == "T1_N72") & (f2_allom["Scaling"] == "Linear_eTIV")].set_index("Feature")
f5_reg72 = f5_aud[(f5_aud["Section"] == "5A_DirAUC") & (f5_aud["Cohort"] == "T1_N72")].set_index("Model")
auc_items = [
    ("G7_Reg_NoGlob_136", "Global-adjusted\nregional (136)"),
    ("log_TotalGrayVol",  "FreeSurfer\nlog(TotalGrayVol)"),
    ("log_CortexVol",     "FreeSurfer\nlog(CortexVol)"),
    ("LogVol_S68_proxy",  "Log volume proxy\n(S68)"),
    ("neg_Global_CT",     "Global mean CT (1)"),
    ("Total_SA",          "Total SA (1)"),
    ("G6_Reg_CT+SA_136",  "Full regional\nCT + SA (136)"),
    ("Global_CT+SA_2D",   "Global CT + SA (2)"),
    ("neg_Glob_LogDiff2", "Global log(SA)−log(CT)"),
    ("neg_LogDiff_D68",   "Parcel mean\nlog(SA)−log(CT) (1)"),
]
yc = np.arange(len(auc_items))
aucs = [float(f5_reg72.loc[k, "AUC_OOF"]) if k in f5_reg72.index else float(f2_lin72.loc[k, "AUC_OOF"]) for k, _ in auc_items]
cols_c = [C_NV if ("LogDiff" in k or "2D" in k) else (C_TL if k in ("Total_SA", "neg_Global_CT", "G6_Reg_CT+SA_136") else (C_BD if a < 0.5 else C_GR)) for (k, _), a in zip(auc_items, aucs)]
bars_c = ax2C.barh(yc, aucs, height=0.66, color=cols_c, edgecolor="#111827", lw=0.45, zorder=3)
ax2C.axvline(0.50, color="#DC2626", ls="--", lw=1.0, zorder=4)
for b, a in zip(bars_c, aucs):
    ax2C.text(a + 0.008, b.get_y() + b.get_height() / 2, f"{a:.3f}", va="center", ha="left",
              fontsize=7.0, fontweight="bold" if a >= 0.72 else "normal", color="#111827")
ax2C.set_yticks(yc)
ax2C.set_yticklabels([l for _, l in auc_items], fontsize=7.4)
ax2C.set_xlim(0.28, 0.87)
ax2C.set_xlabel("Out-of-Fold AUC (Training-Fold Direction, T1w N = 72)")
ax2C.set_title("C. Diagnostic Discrimination vs. Cortical Volume", loc="left", pad=10)
ax2C.grid(axis="x", color="#E5E7EB", lw=0.55, zorder=0)
ax2C.text(0.985, 0.04, "DeLong vs. parcel SA−CT contrast:\n  vs. log(CortexVol): Δ = +0.193, p = 0.010\n  vs. log(TotalGrayVol): Δ = +0.207, p = 0.009\n  vs. log-volume proxy: Δ = +0.172, p = 0.012",
          transform=ax2C.transAxes, ha="right", va="bottom", fontsize=6.4,
          bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F9FF", edgecolor="#BAE6FD", lw=0.75))

# Panel D: eTIV scaling invariance across 4 schemes (AUC, T1 N=72)
ax2D = fig2.add_subplot(gs2[1, 1])
schemes = [("Linear_eTIV", "Linear\neTIV"), ("LogLog_Allom", "Log–Log\nAllometric"), ("Isometric_2_3", "Isometric\nSA / eTIV²ᐟ³"), ("No_eTIV", "Unadjusted\n(No eTIV)")]
xd = np.arange(len(schemes))
wd = 0.19
for fi, (fnm, col, lbl) in enumerate([
    ("neg_LogDiff_D68",  C_NV, "log(SA)−log(CT) (D₆₈)"),
    ("Total_SA",         C_TL, "Total SA"),
    ("neg_Global_CT",    C_AD, "Global mean CT"),
    ("log_CortexVol",    C_GR, "log(CortexVol)"),
]):
    vals = [float(f2_allom[(f2_allom["Cohort"] == "T1_N72") & (f2_allom["Scaling"] == sc) & (f2_allom["Feature"] == fnm)]["AUC_OOF"].iloc[0]) for sc, _ in schemes]
    bars = ax2D.bar(xd + (fi - 1.5) * wd, vals, width=wd * 0.90, color=col, edgecolor="#111827", lw=0.35, label=lbl, zorder=3)
    for b, v in zip(bars, vals):
        if fi in (0, 3):
            if 0.455 <= v <= 0.505:
                ax2D.text(b.get_x() + b.get_width() / 2, v - 0.012, f"{v:.2f}", ha="center", va="top", fontsize=6.0, color="white", fontweight="bold")
            else:
                ax2D.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, color="#111827", fontweight="bold" if fi == 0 else "normal")
ax2D.axhline(0.50, color="#DC2626", ls="--", lw=1.0, zorder=4)
ax2D.set_xticks(xd)
ax2D.set_xticklabels([l for _, l in schemes], fontsize=7.6)
ax2D.set_ylim(0.40, 0.87)
ax2D.set_ylabel("Out-of-Fold AUC (T1w N = 72)")
ax2D.set_title("D. Sensitivity to Intracranial Volume Scaling", loc="left", pad=10)
ax2D.legend(loc="upper right", ncol=2, fontsize=6.6)
ax2D.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)

fig2.savefig(OUT_DIR / "Figure2_v2.png", dpi=300, facecolor="white")
plt.close(fig2)

# =====================================================================
# FIGURE 3: Global x Diagnosis 2x2, fsaverage5 SA CLR BSR Maps, 14 Loadings
# =====================================================================
# Map SA CLR D BSRs (68 DK regions) onto fsaverage5 vertices
clr_anat = anat[anat["Model"] == "T1_N72_SA_CLR_D"].copy()
lh_labels, _, lh_names = nib.freesurfer.read_annot(str(FS5_DIR / "label" / "lh.aparc.annot"))
rh_labels, _, rh_names = nib.freesurfer.read_annot(str(FS5_DIR / "label" / "rh.aparc.annot"))
lh_names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in lh_names]
rh_names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in rh_names]

# Build dict (hemi, region_lower) -> BSR
bsr_map = {}
for _, r in clr_anat.iterrows():
    parts = r["ROI"].split("_")
    h = "lh" if parts[1].lower() in ("l", "lh") else "rh"
    bsr_map[(h, parts[-1].lower())] = float(r["BSR"])

def map_to_fs5(labels, names, hemi):
    data = np.zeros(len(labels), dtype=np.float32)
    for idx, nm in enumerate(names):
        if nm.lower() in ("unknown", "corpuscallosum"):
            continue
        if (hemi, nm.lower()) in bsr_map:
            data[labels == idx] = bsr_map[(hemi, nm.lower())]
    return data

lh_bsr_v = map_to_fs5(lh_labels, lh_names, "lh")
rh_bsr_v = map_to_fs5(rh_labels, rh_names, "rh")
lh_mesh = str(FS5_DIR / "surf" / "lh.inflated")
rh_mesh = str(FS5_DIR / "surf" / "rh.inflated")
lh_sulc = str(FS5_DIR / "surf" / "lh.sulc")
rh_sulc = str(FS5_DIR / "surf" / "rh.sulc")

fig3 = plt.figure(figsize=(16.8, 10.6), facecolor="white")
gs3 = gridspec.GridSpec(2, 2, figure=fig3, height_ratios=[0.96, 1.08], width_ratios=[1.02, 1.15],
                        hspace=0.33, wspace=0.26, left=0.105, right=0.97, top=0.94, bottom=0.07)

# Panel A: Global x Diagnosis 2x2 (fixed Y14)
ax3A = fig3.add_subplot(gs3[0, 0])
cells_3 = [
    ("A_NoGlob_NoDx", "No global rm.\nDx retained"),
    ("B_GlobRm_NoDx", "Global rm.\nDx retained"),
    ("C_NoGlob_DxRm", "No global rm.\nDx removed"),
    ("D_GlobRm_DxRm", "Global rm.\nDx removed"),
]
x3 = np.arange(4)
w3 = 0.255
for mi, (ms, col, off, lbl) in enumerate([
    ("T1_N72_CTSA_136", C_NV, -w3, "T1w N=72 CT+SA (136)"),
    ("N59_CTSA_136",    C_AD, 0.0, "fMRI N=59 CT+SA (136)"),
    ("N59_Full_172",    C_TC, w3,  "fMRI N=59 CT+SA+rsFC (172)"),
]):
    vals = [float(f1_2x2[(f1_2x2["Model_Set"] == ms) & (f1_2x2["Cell"] == ck) & (f1_2x2["LV"] == "LV1")]["CV_r"].iloc[0]) for ck, _ in cells_3]
    pvs = [float(f1_2x2[(f1_2x2["Model_Set"] == ms) & (f1_2x2["Cell"] == ck) & (f1_2x2["LV"] == "LV1")]["p_cv"].iloc[0]) for ck, _ in cells_3]
    bars = ax3A.bar(x3 + off, vals, width=w3 * 0.90, color=col, label=lbl, zorder=3)
    for b, v, p in zip(bars, vals, pvs):
        if p < 0.05:
            b.set_edgecolor("#111827"); b.set_linewidth(1.0)
        st = "**" if p < 0.01 else ("*" if p < 0.05 else "")
        ax3A.text(b.get_x() + b.get_width() / 2, v + (0.012 if v >= 0 else -0.015), f"{v:+.2f}{st}",
                  ha="center", va="bottom" if v >= 0 else "top", fontsize=6.0, fontweight="bold" if p < 0.05 else "normal")
ax3A.axhline(0, color="#374151", lw=0.85)
ax3A.set_xticks(x3)
ax3A.set_xticklabels([l for _, l in cells_3], fontsize=7.4)
ax3A.set_ylim(-0.09, 0.48)
ax3A.set_ylabel("LV1 Cross-Validated Correlation (r)")
ax3A.set_title("A. Global × Diagnosis Removal (Fixed 14 Symptom Scales)", loc="left", pad=10)
ax3A.legend(loc="upper left", fontsize=6.4)
ax3A.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)
ax3A.text(0.99, 0.96, "Primary T1w N=72:\nGlob. + Dx rm.: r = +0.342, p = 0.010, q = 0.020\nOutlined bars: p_cv < 0.05",
          transform=ax3A.transAxes, ha="right", va="top", fontsize=6.0,
          bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0F9FF", edgecolor="#BAE6FD", lw=0.7))

# Panel B (top right): 2x2 fsaverage5 inflated cortical surface maps of SA CLR BSRs
gs3B = gs3[0, 1].subgridspec(2, 2, wspace=0.01, hspace=0.04)
surf_views = [
    (0, 0, lh_mesh, lh_bsr_v, lh_sulc, "left",  "lateral", "L Lateral"),
    (0, 1, rh_mesh, rh_bsr_v, rh_sulc, "right", "lateral", "R Lateral"),
    (1, 0, lh_mesh, lh_bsr_v, lh_sulc, "left",  "medial",  "L Medial"),
    (1, 1, rh_mesh, rh_bsr_v, rh_sulc, "right", "medial",  "R Medial"),
]
cmap_bsr = plt.cm.RdBu_r
for r_i, c_i, msh, dat, slc, hm, vw, lbl in surf_views:
    ax_s = fig3.add_subplot(gs3B[r_i, c_i], projection="3d")
    plotting.plot_surf_stat_map(
        msh, stat_map=dat, hemi=hm, view=vw, bg_map=slc,
        bg_on_data=True, darkness=0.55, cmap=cmap_bsr,
        vmin=-4.6, vmax=4.6, threshold=1.5, colorbar=False, axes=ax_s,
    )
    ax_s.text2D(0.06, 0.88, lbl, transform=ax_s.transAxes, fontsize=7.0, fontweight="bold", color="#111827")
    if r_i == 0 and c_i == 0:
        ax_s.text2D(-0.02, 1.07, "B. Relative Regional SA (CLR) Bootstrap Ratios (T1w N = 72)",
                    transform=ax_s.transAxes, fontsize=10.2, fontweight="bold", color="#111827")
# Colorbar beside surface maps
cax_s = fig3.add_axes([0.922, 0.56, 0.011, 0.30])
sm = plt.cm.ScalarMappable(cmap=cmap_bsr, norm=mcolors.Normalize(vmin=-4.6, vmax=4.6))
sm.set_array([])
cb_s = fig3.colorbar(sm, cax=cax_s)
cb_s.set_label("Bootstrap Ratio (|BSR| ≥ 1.5 shown)", fontsize=6.6)
cb_s.ax.tick_params(labelsize=6.4)

# Panel C1 (bottom left): Top-10 regional SA CLR BSR lollipop
ax3C1 = fig3.add_subplot(gs3[1, 0])
top10 = clr_anat.reindex(clr_anat["BSR"].abs().sort_values(ascending=False).index).head(10).iloc[::-1]
y_lp = np.arange(len(top10))
bsr_vals = top10["BSR"].to_numpy(float)
cols_lp = [C_TC if v > 0 else C_NV for v in bsr_vals]
ax3C1.axvspan(-1.96, 1.96, color="#F1F5F9", zorder=0)
ax3C1.axvline(0, color="#374151", lw=0.8, zorder=1)
ax3C1.axvline(-1.96, color="#94A3B8", ls="--", lw=0.8, zorder=1)
ax3C1.axvline(1.96, color="#94A3B8", ls="--", lw=0.8, zorder=1)
for yi, bv, col in zip(y_lp, bsr_vals, cols_lp):
    ax3C1.plot([0, bv], [yi, yi], color=col, lw=2.0, zorder=2)
    ax3C1.scatter([bv], [yi], s=48, color=col, edgecolor="#111827", lw=0.6, zorder=3)
    ax3C1.text(bv + (0.16 if bv > 0 else -0.16), yi, f"{bv:+.2f}", va="center", ha="left" if bv > 0 else "right", fontsize=6.8, fontweight="bold")
ax3C1.set_yticks(y_lp)
ax3C1.set_yticklabels([nice_roi(r) for r in top10["ROI"]], fontsize=7.6)
ax3C1.set_xlim(-5.55, 5.55)
ax3C1.set_xlabel("Sign-Only Stratified Bootstrap Ratio (B = 1,000)")
ax3C1.set_title("C. Top Desikan–Killiany Relative SA Regions (CLR)", loc="left", pad=10)
ax3C1.grid(axis="x", color="#E5E7EB", lw=0.5, zorder=0)

# Panel C2 (bottom right): 14-scale clinical profile (V weights + r_All + r_BD)
ax3C2 = fig3.add_subplot(gs3[1, 1])
y_ord_3 = [
    ("chaphypo_total", "Chapman Hypomania"), ("bprs_mania", "BPRS Mania"),
    ("ymrs_score", "YMRS"), ("bipollarii_energy", "Bipolar II Energy"),
    ("bipollarii_mood", "Bipolar II Mood"), ("hamd_17", "HAM-D 17"),
    ("bprs_depanx", "BPRS Dep/Anx"), ("hopkins_globalseverity", "Hopkins GSI"),
    ("bis_2attimp", "BIS-11 Attentional"), ("bis_2motimp", "BIS-11 Motor"),
    ("bis_2npimp", "BIS-11 Non-planning"), ("asrs_score", "ASRS"),
    ("adult_attention", "ACDS Attention"), ("adult_hyperactivity", "ACDS Hyperactivity"),
]
cols_3 = [
    ("T1_N72_CellD",    "V_weight14", "V wt\nCT+SA"),
    ("T1_N72_SA_CLR_D", "V_weight14", "V wt\nSA CLR"),
    ("T1_N72_CellD",    "r_All_raw",  "r All\nCT+SA"),
    ("T1_N72_SA_CLR_D", "r_All_raw",  "r All\nSA CLR"),
    ("T1_N72_CellD",    "r_BD_raw",   "r BD\nCT+SA"),
    ("T1_N72_SA_CLR_D", "r_BD_raw",   "r BD\nSA CLR"),
]
mat3 = np.zeros((len(y_ord_3), len(cols_3)))
for i, (yv, _) in enumerate(y_ord_3):
    for j, (mod, cn, _) in enumerate(cols_3):
        mat3[i, j] = float(ld[(ld["Model"] == mod) & (ld["Y_Var"] == yv)][cn].iloc[0])
im3 = ax3C2.imshow(mat3, aspect="auto", cmap="RdBu_r", vmin=-0.56, vmax=0.56)
for i in range(len(y_ord_3)):
    for j in range(len(cols_3)):
        v = mat3[i, j]
        ax3C2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.1,
                   color="white" if abs(v) >= 0.34 else "#111827", fontweight="bold" if abs(v) >= 0.35 else "normal")
for dv in [1.5, 3.5]:
    ax3C2.axvline(dv, color="white", lw=1.8)
for dh in [3.5, 7.5, 10.5]:
    ax3C2.axhline(dh, color="white", lw=1.1)
ax3C2.set_yticks(range(len(y_ord_3)))
ax3C2.set_yticklabels([l for _, l in y_ord_3], fontsize=7.2)
ax3C2.set_xticks(range(len(cols_3)))
ax3C2.set_xticklabels([c[2] for c in cols_3], fontsize=6.8)
ax3C2.set_title("D. 14-Scale Clinical Profile: Affective–Impulsive Burden", loc="left", pad=10)
cb3 = fig3.colorbar(im3, ax=ax3C2, fraction=0.030, pad=0.02)
cb3.set_label("Weight / Correlation", fontsize=6.8)
cb3.ax.tick_params(labelsize=6.5)

fig3.savefig(OUT_DIR / "Figure3_v2.png", dpi=300, facecolor="white")
plt.close(fig3)

# =====================================================================
# FIGURE 4: BD vs ADHD Slopes, Withheld Projections, 2D Morphology Space
# =====================================================================
fig4 = plt.figure(figsize=(16.6, 10.2), facecolor="white")
gs4 = gridspec.GridSpec(2, 2, figure=fig4, hspace=0.35, wspace=0.25,
                        left=0.055, right=0.97, top=0.935, bottom=0.075)

# Panel A: BD-only vs ADHD-only slopes on CT+SA Cell D & SA CLR D
gs4A = gs4[0, 0].subgridspec(1, 2, wspace=0.22)
ax4A1 = fig4.add_subplot(gs4A[0, 0])
ax4A2 = fig4.add_subplot(gs4A[0, 1])
g72 = pz["g72"].astype(str)
yb72 = (g72 == "BP-only").astype(int)
f4b = f4_slp[f4_slp["Section"] == "4B_Subgroup_Slopes"].set_index("Model")

for ax, lx, ly, mk, ttl in [
    (ax4A1, pz["celld_lx"], pz["celld_ly"], "T1_N72_CellD",    "A1. Regional CT + SA (Dx-rm)"),
    (ax4A2, pz["clr_lx"],   pz["clr_ly"],   "T1_N72_SA_CLR_D", "A2. Relative SA CLR (Dx-rm)"),
]:
    xz = (lx - lx.mean()) / lx.std()
    yz = (ly - ly.mean()) / ly.std()
    for gv, col, lbl in [(0, C_AD, "ADHD-only (41)"), (1, C_BD, "BD-only (31)")]:
        m = yb72 == gv
        ax.scatter(yz[m], xz[m], s=26, color=col, alpha=0.72, edgecolor="white", lw=0.4, label=lbl, zorder=3)
        coef = np.polyfit(yz[m], xz[m], 1)
        xx = np.linspace(yz[m].min(), yz[m].max(), 30)
        ax.plot(xx, coef[0] * xx + coef[1], color=col, lw=2.0, zorder=4)
    row = f4b.loc[mk]
    ax.axhline(0, color="#9CA3AF", ls=":", lw=0.7); ax.axvline(0, color="#9CA3AF", ls=":", lw=0.7)
    ax.set_xlabel("Symptom OOF Score (z)")
    ax.set_ylabel("Brain OOF Score (z)" if ax is ax4A1 else "")
    ax.set_title(ttl, loc="left", fontsize=9.2, pad=9)
    ax.legend(loc="upper left", fontsize=6.3)
    ax.grid(color="#E5E7EB", lw=0.5, zorder=0)
    y_lo = min(-2.55, float(xz.min()) - 0.95)
    y_hi = max(2.65, float(xz.max()) + 0.45)
    ax.set_ylim(y_lo, y_hi)
    ax.text(0.98, 0.035,
            f"BD r = {row['r_BD']:+.2f}  |  ADHD r = {row['r_ADHD']:+.2f}\nVar(Y) BD/ADHD = {row['Var_Ratio_BD_over_AD']:.1f}×\n"
            f"Obs Δr = {row['r_diff']:+.2f} (Boot mean {row['boot_dr_mean']:+.2f}, p = {row['boot_dr_p']:.2f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF7ED", edgecolor="#FED7AA", lw=0.65, alpha=0.95))

# Panels B & C: Withheld group projections on Global LogContrast & Regional Cell B
gp193 = pz["g_pr193"].astype(str)
st193 = pz["status_pr193"].astype(str)
grp_ord = [
    ("CONTROL", "HC\n(n=125)\nproj.",     True,  C_HC),
    ("ADHD",    "ADHD\n(n=41)\nOOF",      False, C_AD),
    ("BP-only", "BD-only\n(n=31)\nOOF",   False, C_BD),
    ("BP+ADHD", "BD+ADHD\n(n=18)\nproj.", True,  C_CO),
    ("SCHZ",    "SCHZ\n(n=50)\nproj.",    True,  C_SZ),
]
rng_j = np.random.default_rng(77)

def norm_scores(lxo, lxp, sgn=1.0):
    av = np.concatenate([lxo, lxp])
    mu, sd = av.mean(), av.std()
    return sgn * (lxo - mu) / sd, sgn * (lxp - mu) / sd

g4_zo, g4_zp = norm_scores(pz["g4_oof"], pz["g4_pr"], sgn=-1.0)     # BD > ADHD
cb_zo, cb_zp = norm_scores(pz["cellb_oof"], pz["cellb_pr"], sgn=1.0) # higher = symptom severity

for ax, zo, zp, ttl, ann in [
    (fig4.add_subplot(gs4[0, 1]), g4_zo, g4_zp,
     "B. Global SA−CT Contrast (D₆₈) Across Groups (T1w N = 265)",
     "ADHD vs. HC: d = −0.78  |  BD vs. HC: d = +0.04\nBD+ADHD (n=18): 72.5% toward BD\n(fMRI-passing n=12: 40.6%)"),
    (fig4.add_subplot(gs4[1, 0]), cb_zo, cb_zp,
     "C. Global-Adjusted Regional Score (Dx Means Retained)",
     "Dx-retained projection (distinct from Dx-removed model)\nBD+ADHD (n=18): +0.16 vs. BD +0.04, ADHD −0.15\nSCHZ (n=50): +0.21"),
]:
    ax.axhline(0, color="#9CA3AF", ls="--", lw=0.85, zorder=0)
    m_ab = {}
    for gi, (gk, glbl, is_pr, col) in enumerate(grp_ord):
        vals = zp[gp193 == gk] if is_pr else zo[g72 == gk]
        jit = rng_j.uniform(-0.18, 0.18, size=len(vals))
        if gk == "BP+ADHD":
            st_sub = st193[gp193 == gk]
            mc, mp = (st_sub == "Current"), (st_sub == "Past")
            ax.scatter(gi + jit[mc], vals[mc], s=26, marker="D", color=col, alpha=0.88, edgecolor="white", lw=0.4, label="Current ADHD (n=11)", zorder=3)
            ax.scatter(gi + jit[mp], vals[mp], s=28, marker="D", facecolor="white", edgecolor=col, lw=1.1, label="Past ADHD (n=7)", zorder=3)
        else:
            ax.scatter(gi + jit, vals, s=16, color=col, alpha=0.33, edgecolor="none", zorder=2)
        mu, lo, hi = boot_ci(vals, B=2000, seed=42 + gi)
        ax.plot([gi - 0.24, gi + 0.24], [mu, mu], color="#111827", lw=2.0, zorder=5)
        ax.errorbar(gi, mu, yerr=[[mu - lo], [hi - mu]], fmt="o", markersize=5.2,
                    color=col, ecolor="#111827", elinewidth=1.3, capsize=3.2, markeredgecolor="#111827", markeredgewidth=0.7, zorder=6)
        if gk in ("ADHD", "BP-only"):
            m_ab[gk] = mu
    ax.plot([1, 2], [m_ab["ADHD"], m_ab["BP-only"]], color="#4B5563", ls=":", lw=1.0, zorder=1)
    ax.set_xticks(range(5))
    ax.set_xticklabels([g[1] for g in grp_ord], fontsize=7.6)
    ax.set_ylim(-2.65, 3.05)
    ax.set_ylabel("Standardized Brain Score (z, N = 265 ref.)")
    ax.set_title(ttl, loc="left", pad=10)
    ax.legend(loc="lower right", fontsize=6.4)
    ax.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)
    ax.text(0.03, 0.96, ann, transform=ax.transAxes, ha="left", va="top", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))

# Panel D: 2D Joint Morphological Space (Global LogContrast x Regional Cell B)
ax4D = fig4.add_subplot(gs4[1, 1])
ax4D.axhline(0, color="#9CA3AF", ls=":", lw=0.8, zorder=0)
ax4D.axvline(0, color="#9CA3AF", ls=":", lw=0.8, zorder=0)
for gk, col, lbl, mk, al, sz in [
    ("CONTROL", C_HC, "HC (n=125)",     "o", 0.22, 14),
    ("ADHD",    C_AD, "ADHD-only (41)", "o", 0.62, 24),
    ("BP-only", C_BD, "BD-only (31)",   "s", 0.62, 24),
    ("SCHZ",    C_SZ, "SCHZ (50)",      "^", 0.35, 18),
    ("BP+ADHD", C_CO, "BD+ADHD (18)",   "D", 0.90, 32),
]:
    if gk in ("ADHD", "BP-only"):
        xv, yv = g4_zo[g72 == gk], cb_zo[g72 == gk]
    else:
        xv, yv = g4_zp[gp193 == gk], cb_zp[gp193 == gk]
    ax4D.scatter(xv, yv, s=sz, marker=mk, color=col, alpha=al, edgecolor="none" if gk != "BP+ADHD" else "white", lw=0.4, zorder=2 if gk in ("CONTROL","SCHZ") else 3)
    if gk in ("ADHD", "BP-only"):
        draw_cov_ellipse(ax4D, xv, yv, col, lw=1.5, alpha=0.06, scale=1.0)
    ax4D.scatter([xv.mean()], [yv.mean()], s=82, marker=mk, color=col, edgecolor="#111827", lw=1.0, label=lbl, zorder=6)

all_x = np.concatenate([g4_zo, g4_zp]); all_y = np.concatenate([cb_zo, cb_zp])
r_2d = float(np.corrcoef(all_x, all_y)[0, 1])
ax4D.set_xlabel("Global SA−CT Contrast (D₆₈, z; higher = BD-like)")
ax4D.set_ylabel("Global-Adjusted Regional Score (z; higher = severe)")
ax4D.set_title("D. Joint Global × Regional Morphological Space", loc="left", pad=10)
ax4D.legend(loc="lower right", ncol=2, fontsize=6.4)
ax4D.grid(color="#E5E7EB", lw=0.5, zorder=0)
ax4D.text(0.03, 0.96, f"Across N = 265: r = {r_2d:+.2f}\n(partly reflects global residualization)\nLarge markers = group centroids",
          transform=ax4D.transAxes, ha="left", va="top", fontsize=6.4,
          bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))

fig4.savefig(OUT_DIR / "Figure4_v2.png", dpi=300, facecolor="white")
plt.close(fig4)
print("Generated Figure1_v2.png .. Figure4_v2.png successfully.")
for i in range(1, 5):
    fp = OUT_DIR / f"Figure{i}_v2.png"
    print(f"  {fp.name}: {fp.stat().st_size / 1024:.1f} KB")
