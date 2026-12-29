"""Generate 4-panel Final 6-Item Freeze Figure (300 DPI).

Reads v2_freeze1..6 CSVs + v2_freeze_plot_cache.npz from unified_v2/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE = Path(os.environ.get("DS000030_BASE_DIR", str(Path(__file__).resolve().parents[1]))) / "analysis" / "unified_v2"
OUT_PNG = BASE / "unified_v2_final_6_freeze.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D0D7DE",
    "legend.fontsize": 6.4,
})

ld = pd.read_csv(BASE / "v2_freeze1_clinical_loadings.csv")
f2 = pd.read_csv(BASE / "v2_freeze2_allometric_scaling.csv")
f4 = pd.read_csv(BASE / "v2_freeze4_bd_vs_adhd_slopes.csv")
f5 = pd.read_csv(BASE / "v2_freeze5_statistical_audit.csv")
f6 = pd.read_csv(BASE / "v2_freeze6_sa_clr_agreement.csv")
npz = np.load(BASE / "v2_freeze_plot_cache.npz", allow_pickle=True)

C_AD = "#2563EB"
C_BD = "#DC2626"
C_CO = "#7C2D12"
C_HC = "#6B7280"
C_NV = "#1F4E79"
C_TC = "#C85A32"
C_TL = "#0F766E"
C_GR = "#94A3B8"

fig = plt.figure(figsize=(17.8, 11.8), facecolor="white")
gs = gridspec.GridSpec(
    2, 2, figure=fig,
    height_ratios=[1.02, 1.08],
    width_ratios=[1.08, 1.06],
    hspace=0.38, wspace=0.25,
    left=0.055, right=0.968, top=0.895, bottom=0.075,
)

fig.suptitle(
    "Final 6-Item Analysis Freeze — Global CT–SA Contrast & Regional Affective–Impulsive Symptom Burden",
    fontsize=13.2, fontweight="bold", y=0.962, color="#111827",
)
fig.text(
    0.5, 0.931,
    "Primary structural cohort: T1 N = 72 (41 ADHD-only + 31 BD-only); native FreeSurfer CortexVol (265/265 parsed); strictly directional BD > ADHD AUCs; B = 5,000 matched permutations",
    ha="center", fontsize=8.5, color="#4B5563",
)

# =====================================================================
# PANEL A: eTIV vs Total SA scatter + Allometric Scaling Comparison
# =====================================================================
gsA = gs[0, 0].subgridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.28)
axA1 = fig.add_subplot(gsA[0, 0])
axA2 = fig.add_subplot(gsA[0, 1])

g265 = npz["g265"].astype(str)
etiv = npz["eTIV_265"]
tsa = npz["TotalSA_265"] / 1000.0  # in 10^3 mm^2

for gk, col, lbl, al, sz in [
    ("CONTROL", C_HC, "HC (n=125)",      0.28, 14),
    ("ADHD",    C_AD, "ADHD-only (41)",  0.78, 22),
    ("BP-only", C_BD, "BD-only (31)",    0.78, 22),
    ("BP+ADHD", C_CO, "BD+ADHD (18)",    0.75, 22),
]:
    m = g265 == gk
    mk = "D" if gk == "BP+ADHD" else "o"
    axA1.scatter(etiv[m], tsa[m], s=sz, marker=mk, color=col, alpha=al, edgecolor="none", label=lbl, zorder=2 if gk == "CONTROL" else 3)
    if gk in ("CONTROL", "ADHD", "BP-only"):
        coef = np.polyfit(etiv[m], tsa[m], 1)
        xx = np.linspace(etiv[m].min(), etiv[m].max(), 30)
        axA1.plot(xx, coef[0] * xx + coef[1], color=col, lw=1.7 if gk != "CONTROL" else 1.1, ls="--" if gk == "CONTROL" else "-", zorder=4)

axA1.set_xlabel("eTIV (L)")
axA1.set_ylabel("Total Surface Area (×10³ mm²)")
axA1.set_title("A1. eTIV–SA Scaling by Group", loc="left", fontsize=9.2, pad=9)
axA1.legend(loc="upper left", fontsize=5.9, handletextpad=0.35, borderpad=0.3)
axA1.grid(color="#E5E7EB", lw=0.5, zorder=0)
axA1.text(
    0.98, 0.04,
    "T1 N=72 log–log β = 0.69 ± 0.09\nGroup×log(eTIV) p = 0.172\nADHD: higher eTIV, lower SA",
    transform=axA1.transAxes, ha="right", va="bottom", fontsize=5.9,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65),
)

# A2: Allometric scaling schemes (T1 N=72)
schemes = [
    ("Linear_eTIV",   "Linear\neTIV"),
    ("LogLog_Allom",  "Log–Log\nAllom."),
    ("Isometric_2_3", "Iso.\nSA/V²ᐟ³"),
    ("No_eTIV",       "No\neTIV"),
]
xa = np.arange(len(schemes))
wa = 0.20
f_list = [
    ("neg_LogDiff_D68",  C_NV, "−LogDiff D68"),
    ("Total_SA",         C_TL, "+Total SA"),
    ("LogVol_S68_proxy", C_TC, "+LogVol S68"),
    ("log_CortexVol",    C_GR, "+log CortexVol"),
]
for fi, (fnm, col, lbl) in enumerate(f_list):
    off = (fi - 1.5) * wa
    vals = [float(f2[(f2["Cohort"] == "T1_N72") & (f2["Scaling"] == sc) & (f2["Feature"] == fnm)]["CV_r"].iloc[0]) for sc, _ in schemes]
    axA2.bar(xa + off, vals, width=wa * 0.90, color=col, label=lbl, zorder=3)

axA2.axhline(0, color="#374151", lw=0.8)
axA2.set_xticks(xa)
axA2.set_xticklabels([l for _, l in schemes], fontsize=6.6)
axA2.set_ylim(-0.08, 0.59)
axA2.set_ylabel("Binary Dx CV r (T1 N=72)")
axA2.set_title("A2. Scaling Sensitivity", loc="left", fontsize=9.2, pad=9)
axA2.legend(loc="upper right", fontsize=5.7, handlelength=0.95)
axA2.grid(axis="y", color="#E5E7EB", lw=0.5, zorder=0)

# =====================================================================
# PANEL B: 14-Var Clinical Correlation Heatmap (BD vs ADHD vs All)
# =====================================================================
axB = fig.add_subplot(gs[0, 1])
y_ord = [
    ("chaphypo_total",         "Chap. Hypomania"),
    ("bprs_mania",             "BPRS Mania"),
    ("ymrs_score",             "YMRS"),
    ("bipollarii_energy",      "Bip-II Energy"),
    ("bipollarii_mood",        "Bip-II Mood"),
    ("hamd_17",                "HAM-D 17"),
    ("bprs_depanx",            "BPRS Dep/Anx"),
    ("hopkins_globalseverity", "Hopkins GSI"),
    ("bis_2attimp",            "BIS Attentional"),
    ("bis_2motimp",            "BIS Motor"),
    ("bis_2npimp",             "BIS Non-planning"),
    ("asrs_score",             "ASRS"),
    ("adult_attention",        "ACDS Attention"),
    ("adult_hyperactivity",    "ACDS Hyperact."),
]
cols_B = [
    ("T1_N72_CellD",        "r_BD_raw",   "BD\nCell D"),
    ("T1_N72_SA_CLR_D",     "r_BD_raw",   "BD\nSA CLR"),
    ("N59_Full_CellD",      "r_BD_raw",   "BD\nFull172"),
    ("T1_N72_CellD",        "r_ADHD_raw", "ADHD\nCell D"),
    ("T1_N72_SA_CLR_D",     "r_ADHD_raw", "ADHD\nSA CLR"),
    ("N59_Full_CellD",      "r_ADHD_raw", "ADHD\nFull172"),
    ("T1_N72_CellD",        "r_All_raw",  "All\nCell D"),
    ("N59_RawZ_LV2",        "r_All_raw",  "All\nRaw LV2"),
]
matB = np.zeros((len(y_ord), len(cols_B)))
for i, (yv, _) in enumerate(y_ord):
    for j, (mod, cnm, _) in enumerate(cols_B):
        matB[i, j] = float(ld[(ld["Model"] == mod) & (ld["Y_Var"] == yv)][cnm].iloc[0])

imB = axB.imshow(matB, aspect="auto", cmap="RdBu_r", vmin=-0.58, vmax=0.58)
for i in range(len(y_ord)):
    for j in range(len(cols_B)):
        v = matB[i, j]
        axB.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=5.8,
                 color="white" if abs(v) >= 0.34 else "#111827",
                 fontweight="bold" if abs(v) >= 0.35 else "normal")

for dv in [2.5, 5.5]:
    axB.axvline(dv, color="white", lw=1.8)
for dh in [3.5, 7.5, 10.5]:
    axB.axhline(dh, color="white", lw=1.2)

axB.set_yticks(range(len(y_ord)))
axB.set_yticklabels([l for _, l in y_ord], fontsize=6.8)
axB.set_xticks(range(len(cols_B)))
axB.set_xticklabels([c[2] for c in cols_B], fontsize=6.5)
axB.set_title("B. 14-Scale Clinical Profile (Affective–Impulsive Burden in BD)", loc="left", pad=10)
cbarB = fig.colorbar(imB, ax=axB, fraction=0.028, pad=0.018)
cbarB.set_label("r (OOF Brain Score vs Raw Scale)", fontsize=6.8)
cbarB.ax.tick_params(labelsize=6.5)

# =====================================================================
# PANEL C: BD vs ADHD Scatter & Regression Slopes (Item 4)
# =====================================================================
gsC = gs[1, 0].subgridspec(1, 2, wspace=0.25)
axC1 = fig.add_subplot(gsC[0, 0])
axC2 = fig.add_subplot(gsC[0, 1])

yb72 = npz["yb72"]
f4b = f4[f4["Section"] == "4B_Subgroup_Slopes"].set_index("Model")
for ax, lx, ly, mk, ttl in [
    (axC1, npz["celld_lx"], npz["celld_ly"], "T1_N72_CellD",    "C1. T1 N=72 Cell D (CT+SA 136)"),
    (axC2, npz["clr_lx"],   npz["clr_ly"],   "T1_N72_SA_CLR_D", "C2. T1 N=72 SA CLR (68)"),
]:
    # Standardize both axes across N=72 for clean readable slope comparison
    xz = (lx - lx.mean()) / lx.std()
    yz = (ly - ly.mean()) / ly.std()
    for grp_v, col, lbl in [(0, C_AD, "ADHD-only (n=41)"), (1, C_BD, "BD-only (n=31)")]:
        m = yb72 == grp_v
        ax.scatter(yz[m], xz[m], s=26, color=col, alpha=0.72, edgecolor="white", lw=0.4, label=lbl, zorder=3)
        coef = np.polyfit(yz[m], xz[m], 1)
        xx = np.linspace(yz[m].min(), yz[m].max(), 30)
        ax.plot(xx, coef[0] * xx + coef[1], color=col, lw=2.0, zorder=4)
    row = f4b.loc[mk]
    ax.axhline(0, color="#9CA3AF", ls=":", lw=0.7); ax.axvline(0, color="#9CA3AF", ls=":", lw=0.7)
    ax.set_xlabel("Phenotype OOF Score (z)")
    ax.set_ylabel("Brain OOF Score (z)" if ax is axC1 else "")
    ax.set_title(ttl, loc="left", fontsize=9.0, pad=9)
    ax.legend(loc="upper left", fontsize=6.0)
    ax.grid(color="#E5E7EB", lw=0.5, zorder=0)
    ax.text(
        0.98, 0.04,
        f"BD r={row['r_BD']:+.2f} | ADHD r={row['r_ADHD']:+.2f}\n"
        f"Var(Y) BD/AD = {row['Var_Ratio_BD_over_AD']:.1f}×\n"
        f"FL int β(X|Y) p = {row['p_FL_int_XY']:.3f}\n"
        f"Boot Δr = {row['boot_dr_mean']:+.2f} [{row['boot_dr_lo']:+.2f},{row['boot_dr_hi']:+.2f}] p={row['boot_dr_p']:.2f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=5.7,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7ED", edgecolor="#FED7AA", lw=0.65),
    )

# =====================================================================
# PANEL D: Corrected Directional BD>ADHD AUC (T1 N=72) & Concordance
# =====================================================================
axD = fig.add_subplot(gs[1, 1])
f2_lin72 = f2[(f2["Cohort"] == "T1_N72") & (f2["Scaling"] == "Linear_eTIV")].set_index("Feature")
f5_reg72 = f5[(f5["Section"] == "5A_DirAUC") & (f5["Cohort"] == "T1_N72")].set_index("Model")
auc_items = [
    ("G7_Reg_NoGlob_136", "Regional NoGlob (136)"),
    ("log_TotalGrayVol",  "log TotalGrayVol (FS)"),
    ("log_CortexVol",     "log CortexVol (FS)"),
    ("LogVol_S68_proxy",  "LogVol S68 (proxy)"),
    ("neg_Global_CT",     "−Global CT (1)"),
    ("Total_SA",          "+Total SA (1)"),
    ("G6_Reg_CT+SA_136",  "Regional CT+SA (136)"),
    ("Global_CT+SA_2D",   "Global CT+SA (2)"),
    ("neg_Glob_LogDiff2", "−Global LogDiff (1)"),
    ("neg_LogDiff_D68",   "−LogDiff D68 (1)"),
]
yd = np.arange(len(auc_items))
aucs = [float(f5_reg72.loc[k, "AUC_OOF"]) if k in f5_reg72.index else float(f2_lin72.loc[k, "AUC_OOF"]) for k, _ in auc_items]
cols_d = [C_NV if "LogDiff" in k or "2D" in k else (C_TL if k in ("Total_SA", "neg_Global_CT", "G6_Reg_CT+SA_136") else (C_BD if a < 0.5 else C_GR)) for (k, _), a in zip(auc_items, aucs)]
bars_d = axD.barh(yd, aucs, height=0.66, color=cols_d, edgecolor="#111827", lw=0.45, zorder=3)
axD.axvline(0.50, color="#DC2626", ls="--", lw=1.0, zorder=4)
for b, a in zip(bars_d, aucs):
    axD.text(a + 0.008, b.get_y() + b.get_height() / 2, f"{a:.3f}", va="center", ha="left",
             fontsize=6.5, fontweight="bold" if a >= 0.72 else "normal", color="#111827")

axD.set_yticks(yd)
axD.set_yticklabels([l for _, l in auc_items], fontsize=7.0)
axD.set_xlim(0.28, 0.86)
axD.set_xlabel("Strictly Directional OOF AUC (BD-only > ADHD-only; NO post-hoc flip)")
axD.set_title("D. Corrected Directional AUCs & DeLong Tests (T1 N=72)", loc="left", pad=10)
axD.grid(axis="x", color="#E5E7EB", lw=0.55, zorder=0)

# Compact Item 3 & Item 6 callout box inside lower right open space
c_lp_clr = f6[(f6["Model_A"] == "T1_N72_SA_LogProp_D") & (f6["Model_B"] == "T1_N72_SA_CLR_D")].iloc[0]
c_cd_clr = f6[(f6["Model_A"] == "T1_N72_CellD") & (f6["Model_B"] == "T1_N72_SA_CLR_D")].iloc[0]
axD.text(
    0.985, 0.03,
    "DeLong vs −LogDiff D68:\n"
    "  vs log CortexVol: Δ=+.193, p=.010\n"
    "  vs LogVol S68:    Δ=+.172, p=.012\n"
    "  vs TotalGrayVol:  Δ=+.207, p=.009\n"
    "  vs CT/SA/Reg136:  p=.22–.29 (ns)\n"
    f"Item 6 Concordance:\n"
    f"  LogProp↔CLR: r={c_lp_clr['r_All_OOF']:.3f}, cosV={c_lp_clr['cos_V14']:.3f}\n"
    f"  CellD↔CLR: r_BD={c_cd_clr['r_BD']:.3f}, cosV={c_cd_clr['cos_V14']:.3f}",
    transform=axD.transAxes, ha="right", va="bottom", fontsize=5.8,
    linespacing=1.28,
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F9FF", edgecolor="#BAE6FD", lw=0.7),
)

fig.text(
    0.5, 0.016,
    "Top BD regional anatomy (sign-only BSR, B=1,000, Cell D / SA CLR D):  SA L pars orbitalis (+4.09 / +4.39)  •  CT L pars orbitalis (+3.96)  •  SA L rostral ACC (−3.71 / −4.16)  •  SA L pars triangularis (+3.50 / +3.62)  •  SA R caudal MFG (−3.55 / −3.47)\n"
    "BD-only (n=31) confounder check (all meds + active episode + MDD):  T1_N72_SA_CLR_D r = +0.532 → +0.358 (p = 0.048)   |   T1_N72_CellD r = +0.524 → +0.342 (p = 0.060)",
    ha="center", va="bottom", fontsize=6.6, color="#1F2937", linespacing=1.35,
    bbox=dict(boxstyle="round,pad=0.33", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75),
)

fig.savefig(OUT_PNG, dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
