"""Generate 5-panel Final Verification Summary Figure (300 DPI).

Reads v2_final1..5 CSVs + v2_final_plot_cache.npz from unified_v2/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE = Path(os.environ.get("DS000030_BASE_DIR", str(Path(__file__).resolve().parents[1]))) / "analysis" / "unified_v2"
OUT_PNG = BASE / "unified_v2_final_5_verifications.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D0D7DE",
    "legend.fontsize": 6.7,
})

f1 = pd.read_csv(BASE / "v2_final1_global_x_dx_2x2.csv")
f2 = pd.read_csv(BASE / "v2_final2_global_diag_models.csv")
f4 = pd.read_csv(BASE / "v2_final4_rank1_null_audit.csv")
f5 = pd.read_csv(BASE / "v2_final5_sa_decomp_and_fdr.csv")
npz = np.load(BASE / "v2_final_plot_cache.npz", allow_pickle=True)

C_59  = "#2563EB"
C_72  = "#1F4E79"
C_90  = "#0F766E"
C_RED = "#C85A32"
C_GRY = "#94A3B8"
C_PRP = "#6D28D9"
C_GLD = "#D97706"

def sig_star(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""

fig = plt.figure(figsize=(17.8, 11.4), facecolor="white")
gs = gridspec.GridSpec(
    2, 3, figure=fig,
    height_ratios=[1.0, 1.05],
    width_ratios=[1.12, 1.02, 1.02],
    hspace=0.39, wspace=0.28,
    left=0.05, right=0.975, top=0.895, bottom=0.085,
)

fig.suptitle(
    "Final 5-Part Verification Bundle — Global vs. Regional Cortical Morphology in Adult ADHD & Bipolar I Disorder",
    fontsize=13.2, fontweight="bold", y=0.962, color="#111827",
)
fig.text(
    0.5, 0.931,
    "40×5 leak-free CV (B = 5,000 matched permutations; Check 4B FL H₀: rank≤1 B = 2,000); separated multiplicity families; T1 N = 72/90 QC-selection sensitivity",
    ha="center", fontsize=8.6, color="#4B5563",
)

# =====================================================================
# PANEL A: G1..G7 Pure Binary Diagnosis |CV r| (N=59, T1 N=72, T1 N=90)
# =====================================================================
axA = fig.add_subplot(gs[0, 0])
g_order = [
    ("G1_Global_CT",      "G1\nGlobal CT\n(1)"),
    ("G2_Total_SA",       "G2\nTotal SA\n(1)"),
    ("G3_Global_CT+SA",   "G3\nCT+SA\n(2)"),
    ("G4_LogDiff_D68",    "G4\nLogDiff D\n(1)"),
    ("G5_LogVol_S68",     "G5\nLogVol S\n(1)"),
    ("G6_Reg_CT+SA_136",  "G6\nFull 136\n(PLSC)"),
    ("G7_Reg_NoGlob_136", "G7\nNoGlob\n136"),
]
xa = np.arange(len(g_order))
wa = 0.255
vals_n59 = []
for mk, _ in g_order:
    rv = float(f2[(f2["Cohort"] == "N59") & (f2["Model"] == mk)].iloc[0]["CV_r"])
    vals_n59.append(abs(rv) if mk in ("G1_Global_CT", "G4_LogDiff_D68") else rv)

for ci, (coh, col, off, lbl) in enumerate([
    ("N59",    C_59, -wa, "fMRI-QC N=59"),
    ("T1_N72", C_72, 0.0, "Full T1 N=72"),
    ("T1_N90", C_90, wa,  "Full T1 N=90 (incl. CO)"),
]):
    vals, pvs = [], []
    for mk, _ in g_order:
        row = f2[(f2["Cohort"] == coh) & (f2["Model"] == mk)].iloc[0]
        v = float(row["CV_r"])
        vals.append(abs(v) if mk in ("G1_Global_CT", "G4_LogDiff_D68") else v)
        pvs.append(float(row["p_cv"]))
    bars = axA.bar(xa + off, vals, width=wa * 0.92, color=col, label=lbl, zorder=3)
    for xi, (bar, v, p) in enumerate(zip(bars, vals, pvs)):
        if p < 0.05:
            bar.set_edgecolor("#111827"); bar.set_linewidth(0.85)
        if ci == 1:  # annotate T1_N72 cleanly above taller neighbor bar to prevent clipping
            y_base = vals_n59[xi] if vals_n59[xi] > v and v > 0 else v
            yt = y_base + 0.014 if v >= 0 else v - 0.016
            axA.text(bar.get_x() + bar.get_width() / 2, yt, f"{v:.2f}{sig_star(p)}",
                     ha="center", va="bottom" if v >= 0 else "top", fontsize=5.6,
                     fontweight="bold" if p < 0.05 else "normal", color="#111827")

axA.axhline(0, color="#374151", lw=0.85)
axA.axvline(4.5, color="#CBD5E1", ls="--", lw=0.9)
axA.set_xticks(xa)
axA.set_xticklabels([l for _, l in g_order], fontsize=6.7)
axA.set_ylim(-0.34, 0.65)
axA.set_ylabel("CV r (|r| shown for G1, G4)")
axA.set_title("A. Binary Diagnosis Models (G1–G7, Checks 2 & 3)", loc="left", pad=10)
axA.legend(loc="upper right", fontsize=6.3)
axA.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)
axA.text(0.02, 0.03, "Williams G4 vs G5: p=.006 (N59 & N72)\nG4 vs G1/G2: p=.13–.21 (ns); G1–G4 q_BH5≤.007",
         transform=axA.transAxes, fontsize=5.9, va="bottom", ha="left",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0F9FF", edgecolor="#BAE6FD", lw=0.65))

# =====================================================================
# PANEL B: Global Removal x Diagnosis Removal Exact 2x2 (Fixed Y14)
# =====================================================================
axB = fig.add_subplot(gs[0, 1])
cells_ord = [
    ("A_NoGlob_NoDx", "A\nNoGlob\nNoDx"),
    ("B_GlobRm_NoDx", "B\nGlobRm\nNoDx"),
    ("C_NoGlob_DxRm", "C\nNoGlob\nDxRm"),
    ("D_GlobRm_DxRm", "D\nGlobRm\nDxRm"),
]
xb = np.arange(len(cells_ord))
wb = 0.255
for mi, (mset, col, off, lbl) in enumerate([
    ("N59_CTSA_136",    C_59,  -wb, "N=59 CT+SA (136)"),
    ("N59_Full_172",    C_RED, 0.0, "N=59 Full (172)"),
    ("T1_N72_CTSA_136", C_72,  wb,  "T1 N=72 CT+SA (136)"),
]):
    vals, pvs, wds = [], [], []
    for ck, _ in cells_ord:
        row = f1[(f1["Model_Set"] == mset) & (f1["Cell"] == ck) & (f1["LV"] == "LV1")].iloc[0]
        vals.append(float(row["CV_r"])); pvs.append(float(row["p_cv"])); wds.append(float(row["r_Within_Demeaned"]))
    bars = axB.bar(xb + off, vals, width=wb * 0.92, color=col, label=lbl, zorder=3)
    for bar, v, p in zip(bars, vals, pvs):
        if p < 0.05:
            bar.set_edgecolor("#111827"); bar.set_linewidth(0.95)
        yt = v + 0.012 if v >= 0 else v - 0.015
        axB.text(bar.get_x() + bar.get_width() / 2, yt, f"{v:+.2f}{sig_star(p)}",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=5.5,
                 fontweight="bold" if p < 0.05 else "normal", color="#111827")

axB.axhline(0, color="#374151", lw=0.85)
axB.set_xticks(xb)
axB.set_xticklabels([l for _, l in cells_ord], fontsize=7.0)
axB.set_ylim(-0.10, 0.46)
axB.set_ylabel("LV1 CV r (fixed Y14)")
axB.set_title("B. Global × Diagnosis Removal 2×2 (Check 1)", loc="left", pad=10)
axB.legend(loc="upper left", fontsize=6.1)
axB.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)
axB.text(0.98, 0.03, "Cell D (T1 N=72): q_BH4=.020\nSubgroups: BD r=.52 vs ADHD r=.05",
         transform=axB.transAxes, fontsize=5.9, va="bottom", ha="right",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7ED", edgecolor="#FED7AA", lw=0.65))

# =====================================================================
# PANEL C: Check 4 Simulation Calibration & Real FL H0: rank<=1
# =====================================================================
gsC = gs[0, 2].subgridspec(2, 1, height_ratios=[1.12, 0.88], hspace=0.45)
axC1 = fig.add_subplot(gsC[0, 0])
axC2 = fig.add_subplot(gsC[1, 0])

tests_c = [
    ("LV2_unres",                "LV2\nunres"),
    ("dCov2_unres",              "dCov₂\nunres"),
    ("Defl_Rank1_fixed",         "Defl\nRank1"),
    ("FL_Rank1_FullRefit_LV2",   "FL R1\nLV2"),
    ("FL_Rank1_FullRefit_dCov2", "FL R1\ndCov₂"),
]
xc = np.arange(len(tests_c))
wc = 0.255
for scen, col, off, lbl in [
    ("Rank0_null", C_GRY, -wc, "Rank 0 (null)"),
    ("Rank1_true", C_RED, 0.0, "Rank 1 (Type-I)"),
    ("Rank2_true", C_72,  wc,  "Rank 2 (low-SNR sim)"),
]:
    rates = [float(f4[(f4["Section"] == "4A_Simulation") & (f4["Model"] == scen) & (f4["Test"] == tk)]["Rej_Rate_005"].iloc[0]) for tk, _ in tests_c]
    axC1.bar(xc + off, rates, width=wc * 0.92, color=col, label=lbl, zorder=3)

axC1.axhline(0.05, color="#DC2626", ls="--", lw=1.0, zorder=4, label="α = 0.05")
axC1.set_xticks(xc)
axC1.set_xticklabels([l for _, l in tests_c], fontsize=6.4)
axC1.set_ylim(0, 0.145)
axC1.set_ylabel("Rejection Rate")
axC1.set_title("C. Rank-1 Null Calibration & Real H₀: rank≤1 (Check 4)", loc="left", pad=10)
axC1.legend(loc="upper right", ncol=2, fontsize=5.7, handlelength=1.0)
axC1.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)

# C2: Real N=59 p-values (FL H0: rank<=1 vs unres)
rmods = [
    ("3Block_EqxTier_Eq", "3Blk×Tier"),
    ("3Block_EqxRaw_Z",   "3Blk×Raw"),
    ("2Mod_EqxRaw_Z",     "2Mod×Raw"),
    ("Raw_ZxRaw_Z",       "Raw×Raw"),
]
xr = np.arange(len(rmods))
wr = 0.255
for ti, (tk, col, off, lbl) in enumerate([
    ("LV2_unres",                C_GRY, -wr, "Unres LV2 p"),
    ("FL_Rank1_FullRefit_LV2",   C_RED, 0.0, "FL R1 LV2 p"),
    ("FL_Rank1_FullRefit_dCov2", C_72,  wr,  "FL R1 dCov₂ p"),
]):
    pvals = [float(f4[(f4["Section"] == "4B_RealData") & (f4["Model"] == mk) & (f4["Test"] == tk)]["Mean_p"].iloc[0]) for mk, _ in rmods]
    bars = axC2.bar(xr + off, pvals, width=wr * 0.92, color=col, label=lbl, zorder=3)
    for b, p in zip(bars, pvals):
        axC2.text(b.get_x() + b.get_width() / 2, p + 0.004, f"{p:.3f}", ha="center", va="bottom", fontsize=5.5,
                  fontweight="bold" if p < 0.05 else "normal", color="#111827")

axC2.axhline(0.05, color="#DC2626", ls="--", lw=1.0, zorder=4)
axC2.set_xticks(xr)
axC2.set_xticklabels([l for _, l in rmods], fontsize=6.9)
axC2.set_ylim(0, 0.22)
axC2.set_ylabel("Real p (B=2,000)")
axC2.legend(loc="upper right", ncol=3, fontsize=5.5, handlelength=0.9)
axC2.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)

# =====================================================================
# PANEL D: SA-only Size vs Scale-Free Allocation (log p_ij) (Check 5)
# =====================================================================
axD = fig.add_subplot(gs[1, 0])
sa_items = [
    ("SA_68_raw",     "Tier_Eq",   "LV1", "SA 68\nTier LV1\n(Diag)"),
    ("SA_68_raw",     "Tier_Eq",   "LV2", "SA 68\nTier LV2\n(Symp)"),
    ("log_SA_total_1","Binary_Dx", "LV1", "log SA_tot\nBin. Dx\n(Size)"),
    ("SA_LogProp_68", "Raw_Z_Y14", "LV1", "log p_ij\nRaw Y14\n(Alloc.)"),
    ("SA_NoGlob_68",  "Raw_Z_Y14", "LV1", "SA NoGlob\nRaw Y14\n(Resid.)"),
]
xd = np.arange(len(sa_items))
wd = 0.35
for coh, col, off, lbl in [("N59", C_59, -wd/2, "fMRI-QC N=59"), ("T1_N72", C_72, wd/2, "Full T1 N=72")]:
    vals, pvs = [], []
    for sm, yc, lv in [x[:3] for x in sa_items]:
        r = f5[(f5["Section"] == "5A_SA_Decomp") & (f5["Cohort"] == coh) & (f5["SA_Model"] == sm) & (f5["Y_Config"] == yc) & (f5["LV"] == lv)].iloc[0]
        vals.append(float(r["CV_r"])); pvs.append(float(r["p_cv"]))
    bars = axD.bar(xd + off, vals, width=wd * 0.92, color=col, label=lbl, zorder=3)
    for b, v, p in zip(bars, vals, pvs):
        if p < 0.05:
            b.set_edgecolor("#111827"); b.set_linewidth(0.95)
        axD.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:+.2f}{sig_star(p)}",
                 ha="center", va="bottom", fontsize=6.1, fontweight="bold" if p < 0.05 else "normal", color="#111827")

axD.axvline(2.5, color="#CBD5E1", ls="--", lw=0.9)
axD.set_xticks(xd)
axD.set_xticklabels([x[3] for x in sa_items], fontsize=6.8)
axD.set_ylim(0, 0.56)
axD.set_ylabel("Mean 40×5 CV Correlation (r)")
axD.set_title("D. Surface Area: Size vs. Allocation (Check 5)", loc="left", pad=10)
axD.legend(loc="upper right", fontsize=6.4)
axD.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)
axD.text(0.98, 0.77, "SA-only Tier_Eq q_BH48: LV1=.062, LV2=.122\nlog p_ij (Y14): BD r=.51–.53 vs ADHD r=−.14–−.02",
         transform=axD.transAxes, fontsize=5.9, va="top", ha="right",
         bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65))

# =====================================================================
# PANEL E: Full T1 N=72 Withheld Projections (LogDiff D & Cell B Regional)
# =====================================================================
gsE = gs[1, 1:].subgridspec(1, 2, wspace=0.23)
axE1 = fig.add_subplot(gsE[0, 0])
axE2 = fig.add_subplot(gsE[0, 1])

g72 = npz["g72"].astype(str)
gp193 = npz["g_pr193"].astype(str)
grp_ord = [
    ("CONTROL", "HC\n(n=125)\nproj.", True, "#6B7280"),
    ("ADHD",    "ADHD\n(n=41)\nOOF",  False, "#2563EB"),
    ("BP-only", "BD-only\n(n=31)\nOOF", False, "#DC2626"),
    ("BP+ADHD", "BD+ADHD\n(n=18)\nproj.", True, "#7C2D12"),
    ("SCHZ",    "SCHZ\n(n=50)\nproj.", True, "#7C3AED"),
]

def boot_ci(v, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, size=(B, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

rng_j = np.random.default_rng(99)
for ax, lxo, lxp, sgn, ttl, ann in [
    (axE1, npz["G4_N72_lx_oof"], npz["G4_N72_lx_pr"], -1.0,
     "E1. Global CT–SA Contrast (−D68, T1 N=72, p=.0002)",
     "BD vs ADHD: d=+0.96, AUC=0.77\nADHD vs HC: d=−0.78 | BD vs HC: d=+0.04\nBD+ADHD rel. pos: 72.5%"),
    (axE2, npz["N72_B_lx_oof"], npz["N72_B_lx_pr"], 1.0,
     "E2. Regional NoGlob Symp. LV1 (T1 N=72, p=.0054)",
     "Global CT & SA removed\nBD+ADHD (n=18): +0.16 (above both)\nSCHZ (n=50): +0.21"),
]:
    all_v = np.concatenate([lxo, lxp])
    mu_a, sd_a = all_v.mean(), all_v.std()
    ax.axhline(0, color="#9CA3AF", ls="--", lw=0.85, zorder=0)
    means_ad_bd = {}
    for gi, (gk, glbl, is_pr, col) in enumerate(grp_ord):
        vals = sgn * ((lxp[gp193 == gk] if is_pr else lxo[g72 == gk]) - mu_a) / sd_a
        jit = rng_j.uniform(-0.18, 0.18, size=len(vals))
        mk = "D" if gk == "BP+ADHD" else "o"
        ax.scatter(gi + jit, vals, s=16 if mk == "o" else 24, marker=mk, color=col,
                   alpha=0.35 if mk == "o" else 0.78, edgecolor="none" if mk == "o" else "white", lw=0.3, zorder=2)
        m, lo, hi = boot_ci(vals, seed=42 + gi)
        ax.plot([gi - 0.24, gi + 0.24], [m, m], color="#111827", lw=2.0, zorder=5)
        ax.errorbar(gi, m, yerr=[[m - lo], [hi - m]], fmt="o", markersize=5.0,
                    color=col, ecolor="#111827", elinewidth=1.25, capsize=3.0, markeredgecolor="#111827", markeredgewidth=0.7, zorder=6)
        if gk in ("ADHD", "BP-only"):
            means_ad_bd[gk] = m
    ax.plot([1, 2], [means_ad_bd["ADHD"], means_ad_bd["BP-only"]], color="#4B5563", ls=":", lw=1.0, zorder=1)
    ax.set_xticks(range(len(grp_ord)))
    ax.set_xticklabels([g[1] for g in grp_ord], fontsize=7.0)
    ax.set_ylim(-2.65, 2.95)
    ax.set_ylabel("Standardized Score (z, N=265 ref.)" if ax is axE1 else "")
    ax.set_title(ttl, loc="left", fontsize=8.9, pad=8)
    ax.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)
    ax.text(0.03, 0.96, ann, transform=ax.transAxes, ha="left", va="top", fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65))

fig.text(
    0.5, 0.015,
    "Separate multiplicity families — Fam. 1 Discovery (6×3 / 6×5): Raw×Tier LV1 q_BH18=.038 (maxT30=.024), 3Blk×Tier LV1 q_BH18=.038 (maxT30=.041), 3Blk×Raw LV2 q_BH18=.059 (maxT30=.125)\n"
    "Fam. 2 Binary G1–G5 (M=5): G1–G4 q_BH5≤.007 across N=59/72/90   •   Fam. 3 2×2 (M=4): T1 N=72 Cell B & D q_BH4=.020   •   Fam. 4 Ablation (M=48): SA-only LV1 q=.062, LV2 q=.122",
    ha="center", va="bottom", fontsize=6.6, color="#1F2937", linespacing=1.35,
    bbox=dict(boxstyle="round,pad=0.33", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75),
)

fig.savefig(OUT_PNG, dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
