"""Generate 6-panel Rank-2 & Latent-Space Diagnostic Figure (300 DPI).

Reads CSVs from d:/project/ds000030/analysis/unified_v2/ and saves
unified_v2_rank2_diagnostics.png.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

BASE = Path(os.environ.get("DS000030_BASE_DIR", str(Path(__file__).resolve().parents[1]))) / "analysis" / "unified_v2"
OUT_PNG = BASE / "unified_v2_rank2_diagnostics.png"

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
    "legend.fontsize": 6.8,
})

p1 = pd.read_csv(BASE / "v2_diag1_agreement_matrices.csv")
p2 = pd.read_csv(BASE / "v2_diag2_rank2_subspace.csv")
p3 = pd.read_csv(BASE / "v2_diag3_rank1_vs_rank2.csv")
p4 = pd.read_csv(BASE / "v2_diag4_dx_removal_steps.csv")
p5 = pd.read_csv(BASE / "v2_diag5_alpha_sweep.csv")
p6 = pd.read_csv(BASE / "v2_diag6_modality_ablation.csv")
p7 = pd.read_csv(BASE / "v2_diag7_global_vs_regional.csv")
p8 = pd.read_csv(BASE / "v2_diag8_multiple_testing.csv")

C_DIAG = "#1F4E79"   # navy
C_SYMP = "#C85A32"   # terracotta
C_SUB  = "#2F855A"   # forest teal
C_GRAY = "#94A3B8"   # slate gray
C_PURP = "#6D28D9"   # violet

def sig_star(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""

def get_p1_pair(ma, la, mb, lb, col):
    m1 = (p1["Model_A"] == ma) & (p1["LV_A"] == la) & (p1["Model_B"] == mb) & (p1["LV_B"] == lb)
    if m1.any():
        return float(p1.loc[m1, col].iloc[0])
    m2 = (p1["Model_A"] == mb) & (p1["LV_A"] == lb) & (p1["Model_B"] == ma) & (p1["LV_B"] == la)
    return float(p1.loc[m2, col].iloc[0])

fig = plt.figure(figsize=(18.0, 11.8), facecolor="white")
gs = gridspec.GridSpec(
    2, 3, figure=fig,
    hspace=0.38, wspace=0.29,
    left=0.05, right=0.975, top=0.895, bottom=0.085,
)

fig.suptitle(
    "Unified Multiblock PLSC (N = 59: ADHD-only 34 + BD-only 25) — 8-Priority Rank-2 & Latent-Space Diagnostics",
    fontsize=13.5, fontweight="bold", y=0.962, color="#111827",
)
fig.text(
    0.5, 0.931,
    "Exact 200-split leak-free CV (parity max |ΔCV r| = 9.7×10⁻¹⁷); synchronized B = 5,000 permutations; common z-scored coordinate comparisons; B = 1,000 stratified bootstraps",
    ha="center", fontsize=8.7, color="#4B5563",
)

# =====================================================================
# PANEL A: 4x4 Agreement Matrix (3Block_Eq: Tier LV1/2 vs Raw LV1/2)
# =====================================================================
axA = fig.add_subplot(gs[0, 0])
keysA = [
    ("3Block_EqxTier_Eq", "LV1", "Tier_Eq\nLV1"),
    ("3Block_EqxTier_Eq", "LV2", "Tier_Eq\nLV2"),
    ("3Block_EqxRaw_Z",   "LV1", "Raw_Z\nLV1"),
    ("3Block_EqxRaw_Z",   "LV2", "Raw_Z\nLV2"),
]
matA = np.eye(4)
for i in range(4):
    for j in range(4):
        if j > i:
            matA[i, j] = get_p1_pair(keysA[i][0], keysA[i][1], keysA[j][0], keysA[j][1], "r_Brain_OOF")
        elif j < i:
            matA[i, j] = get_p1_pair(keysA[i][0], keysA[i][1], keysA[j][0], keysA[j][1], "abs_cos_X_comm")

imA = axA.imshow(matA, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="equal")
for i in range(4):
    for j in range(4):
        val = matA[i, j]
        col_txt = "white" if val >= 0.62 else "#111827"
        tag = "1.00" if i == j else f"{val:.2f}"
        axA.text(j, i, tag, ha="center", va="center", fontsize=8.8, fontweight="bold" if i != j and val >= 0.8 else "normal", color=col_txt)

# Draw crisp diagonal divider lines
axA.plot([-0.5, 3.5], [-0.5, 3.5], color="#374151", lw=1.0, ls="--", alpha=0.6)
axA.set_xticks(range(4))
axA.set_xticklabels([k[2] for k in keysA], fontsize=7.6)
axA.set_yticks(range(4))
axA.set_yticklabels([k[2] for k in keysA], fontsize=7.6)
axA.set_title("A. Cross-Weighting Agreement (3Block_Eq)", loc="left", pad=19)
cbarA = fig.colorbar(imA, ax=axA, fraction=0.042, pad=0.03)
cbarA.ax.tick_params(labelsize=6.8)
axA.text(0.5, 1.02, "Upper: r(Brain OOF)   |   Lower: |cos_X| (common z)", transform=axA.transAxes,
         ha="center", va="bottom", fontsize=6.7, color="#4B5563")
row2a = p2[(p2["Section"] == "2A_BetweenSpec") & (p2["Model_A"] == "3Block_EqxTier_Eq") & (p2["Model_B"] == "3Block_EqxRaw_Z")].iloc[0]
axA.text(
    0.5, -0.17,
    f"Rank-2 subspace (Tier vs Raw): Sim_X = {row2a['Sim_X']:.3f} (θ = {row2a['theta1_X_deg']:.1f}° / {row2a['theta2_X_deg']:.1f}°)\n"
    f"Sim_T(OOF) = {row2a['Sim_OOF_T']:.3f}  |  Sim_Y = {row2a['Sim_Y']:.3f}",
    transform=axA.transAxes, ha="center", va="top", fontsize=6.7, color="#1F2937",
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F9FF", edgecolor="#BAE6FD", lw=0.7),
)

# =====================================================================
# PANEL B: Bootstrap Rank-2 Subspace Stability vs Null + Swap Rates
# =====================================================================
gsB = gs[0, 1].subgridspec(2, 1, height_ratios=[1.15, 0.85], hspace=0.42)
axB1 = fig.add_subplot(gsB[0, 0])
axB2 = fig.add_subplot(gsB[1, 0])

spec_order = [
    ("3Block_EqxTier_Eq", "3Blk×\nTier"),
    ("2Mod_EqxTier_Eq",   "2Mod×\nTier"),
    ("Raw_ZxTier_Eq",     "Raw×\nTier"),
    ("3Block_EqxRaw_Z",   "3Blk×\nRaw"),
    ("2Mod_EqxRaw_Z",     "2Mod×\nRaw"),
    ("Raw_ZxRaw_Z",       "Raw×\nRaw"),
]
p2b = p2[p2["Section"] == "2B_2C_Stability"].set_index("Model_A")
xb = np.arange(len(spec_order))
wb = 0.25

simx = [p2b.loc[k, "Sim_X_mean"] for k, _ in spec_order]
simxn = [p2b.loc[k, "Sim_X_null_mean"] for k, _ in spec_order]
foldx = [p2b.loc[k, "fold_Sim_X_mean"] for k, _ in spec_order]

axB1.bar(xb - wb, simx, width=wb * 0.92, color=C_DIAG, label="Boot Sim_X")
axB1.bar(xb,      foldx, width=wb * 0.92, color=C_SUB, label="CV-Fold Sim_X")
axB1.bar(xb + wb, simxn, width=wb * 0.92, color=C_GRAY, label="Perm Null Sim_X")
axB1.axvline(2.5, color="#CBD5E1", ls="--", lw=0.9)
axB1.set_xticks(xb)
axB1.set_xticklabels([""] * len(spec_order))
axB1.set_ylim(0, 1.04)
axB1.set_ylabel("Rank-2 Sim_X")
axB1.set_title("B. Rank-2 Brain Subspace Stability vs. Order Swaps", loc="left", pad=10)
axB1.legend(loc="upper center", ncol=3, fontsize=6.4, handlelength=1.0, columnspacing=0.8)
axB1.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)

sw1 = [p2b.loc[k, "swap_LV1_pct"] for k, _ in spec_order]
sw2 = [p2b.loc[k, "swap_LV2_pct"] for k, _ in spec_order]
s12 = [p2b.loc[k, "s1_s2"] for k, _ in spec_order]
axB2.bar(xb - 0.17, sw1, width=0.33, color="#1D4ED8", label="LV1 Swap %")
axB2.bar(xb + 0.17, sw2, width=0.33, color=C_SYMP, label="LV2 Swap %")
for i, sr in enumerate(s12):
    axB2.text(i, max(sw1[i], sw2[i]) + 2.2, f"{sr:.2f}", ha="center", va="bottom", fontsize=6.1, color="#374151")
axB2.axvline(2.5, color="#CBD5E1", ls="--", lw=0.9)
axB2.set_xticks(xb)
axB2.set_xticklabels([lbl for _, lbl in spec_order], fontsize=7.0)
axB2.set_ylim(0, 56)
axB2.set_ylabel("Swap %")
axB2.legend(loc="upper left", ncol=2, fontsize=6.4, handlelength=1.0)
axB2.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)
axB2.text(0.99, 0.90, "Labels = σ₁/σ₂", transform=axB2.transAxes, ha="right", va="top", fontsize=6.1, color="#4B5563")

# =====================================================================
# PANEL C: Continuous Diagnosis Weight Alpha Sweep (0 -> 1)
# =====================================================================
gsC = gs[0, 2].subgridspec(2, 1, height_ratios=[1.12, 0.88], hspace=0.30)
axC1 = fig.add_subplot(gsC[0, 0])
axC2 = fig.add_subplot(gsC[1, 0])

p5_l1 = p5[p5["LV"] == "LV1"].sort_values("alpha")
p5_l2 = p5[p5["LV"] == "LV2"].sort_values("alpha")
a1, r1, pv1 = p5_l1["alpha"].to_numpy(), p5_l1["CV_r"].to_numpy(), p5_l1["p_cv"].to_numpy()
a2, r2, pv2 = p5_l2["alpha"].to_numpy(), p5_l2["CV_r"].to_numpy(), p5_l2["p_cv"].to_numpy()

for ax in (axC1, axC2):
    ax.axvline(1.0 / 15.0, color=C_SYMP, ls=":", lw=1.0, alpha=0.8)
    ax.axvline(1.0 / 3.0, color=C_DIAG, ls=":", lw=1.0, alpha=0.8)

axC1.axhline(0, color="#9CA3AF", lw=0.8, ls="--")
axC1.plot(a1, r1, color=C_DIAG, lw=1.8, label="LV1 (Diag-anchored)")
axC1.plot(a2, r2, color=C_SYMP, lw=1.8, label="LV2 (Symp-anchored)")
for xv, yv, pv, col in [(x, y, p, C_DIAG) for x, y, p in zip(a1, r1, pv1)] + [(x, y, p, C_SYMP) for x, y, p in zip(a2, r2, pv2)]:
    fc = col if pv < 0.05 else "white"
    axC1.scatter([xv], [yv], s=26, facecolor=fc, edgecolor=col, lw=1.2, zorder=4)

axC1.text(1.0 / 15.0, 0.445, "1/15\nRaw", ha="center", va="bottom", fontsize=5.9, color=C_SYMP, fontweight="bold")
axC1.text(1.0 / 3.0, 0.445, "1/3\nTier", ha="center", va="bottom", fontsize=5.9, color=C_DIAG, fontweight="bold")
axC1.set_xlim(-0.03, 1.03)
axC1.set_ylim(-0.07, 0.50)
axC1.set_xticklabels([])
axC1.set_ylabel("CV r")
axC1.set_title("C. Continuous Diagnosis Weight Sweep (α: 0 → 1)", loc="left", pad=10)
axC1.legend(loc="lower right", fontsize=6.4)
axC1.grid(axis="y", color="#E5E7EB", lw=0.55)

axC2.plot(a1, p5_l1["abs_cosX_Diag_a1"], color=C_DIAG, lw=1.5, ls="-", label="|cosX| LV1 vs Diag(α=1)")
axC2.plot(a2, p5_l2["abs_cosX_Symp_a15_LV2"], color=C_SYMP, lw=1.5, ls="-", label="|cosX| LV2 vs Symp(1/15)")
axC2.plot(a2, p5_l2["Rank2_SimX_vs_a13"], color=C_SUB, lw=1.6, ls="--", label="Rank-2 SimX vs α=1/3")
axC2.set_xlim(-0.03, 1.03)
axC2.set_ylim(0.45, 1.04)
axC2.set_xlabel("Diagnosis Block Variance Weight (α)")
axC2.set_ylabel("Cosine / Sim_X")
axC2.legend(loc="lower right", fontsize=6.0, handlelength=1.4)
axC2.grid(axis="y", color="#E5E7EB", lw=0.55)

# =====================================================================
# PANEL D: Stepwise Diagnosis Removal (A -> B -> C -> C_alt -> D)
# =====================================================================
axD = fig.add_subplot(gs[1, 0])
d_order = [
    ("A1_Unified_RawZ_172x15",  "A1\nUnified\n(Raw_Z)"),
    ("B_SympOnly_RawZ_172x14",  "B\nSymp14\n(No DxY)"),
    ("C_SympWD_Y_RawZ_172x14",  "C\nResid Y\n(WD perm)"),
    ("C_alt_SympWD_X_RawZ",     "C_alt\nResid X\n(WD perm)"),
    ("D_FullWD_XY_RawZ_172x14", "D\nFull WD\n(X & Y)"),
]
xd = np.arange(len(d_order))
wd_bar = 0.34
r_l1, p_l1, r_l2, p_l2, c_best = [], [], [], [], []
for cond, _ in d_order:
    sub = p4[p4["Condition"] == cond].set_index("LV")
    r_l1.append(float(sub.loc["LV1", "CV_r"])); p_l1.append(float(sub.loc["LV1", "p_cv"]))
    r_l2.append(float(sub.loc["LV2", "CV_r"])); p_l2.append(float(sub.loc["LV2", "p_cv"]))
    # best match to RefSymp
    bi = "LV1" if sub.loc["LV1", "r_abs_RefSymp_OOF"] >= sub.loc["LV2", "r_abs_RefSymp_OOF"] else "LV2"
    c_best.append(f"{bi}: rS={sub.loc[bi,'r_abs_RefSymp_OOF']:.2f}")

axD.axhline(0, color="#374151", lw=0.85)
b1 = axD.bar(xd - wd_bar / 2, r_l1, width=wd_bar * 0.92, color=C_DIAG, label="LV1")
b2 = axD.bar(xd + wd_bar / 2, r_l2, width=wd_bar * 0.92, color=C_SYMP, label="LV2")
for bars, vals, pvs in [(b1, r_l1, p_l1), (b2, r_l2, p_l2)]:
    for bar, v, p in zip(bars, vals, pvs):
        if p < 0.05:
            bar.set_edgecolor("#111827"); bar.set_linewidth(1.0)
        yt = v + 0.015 if v >= 0 else v - 0.017
        va = "bottom" if v >= 0 else "top"
        axD.text(bar.get_x() + bar.get_width() / 2, yt, f"{v:+.2f}{sig_star(p)}", ha="center", va=va,
                 fontsize=6.3, fontweight="bold" if p < 0.05 else "normal", color="#111827")

for i, txt in enumerate(c_best):
    axD.text(i, 0.435, txt, ha="center", va="bottom", fontsize=5.8, color="#374151",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.5))

axD.set_xticks(xd)
axD.set_xticklabels([lbl for _, lbl in d_order], fontsize=7.0)
axD.set_ylim(-0.27, 0.50)
axD.set_ylabel("Mean 40×5 CV Correlation (r)")
axD.set_title("D. Stepwise Diagnosis Removal (3Block_Eq, Raw_Z)", loc="left", pad=10)
axD.legend(loc="lower left", ncol=2, fontsize=6.8)
axD.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)

# =====================================================================
# PANEL E: Modality Ablation (Best-Match Symp [Raw_Z] & Diag [Tier_Eq])
# =====================================================================
axE = fig.add_subplot(gs[1, 1])
abl_order = [
    ("CT_only",         "CT only (68)"),
    ("SA_only",         "SA only (68)"),
    ("rsFC_only",       "rsFC only (36)"),
    ("SA+rsFC_2Blk",    "SA + rsFC (104)"),
    ("CT+rsFC_2Blk",    "CT + rsFC (104)"),
    ("CT+SA_2Blk",      "CT + SA (136)"),
    ("Full_CT+SA+rsFC", "Full (172)"),
]
ye = np.arange(len(abl_order))
he = 0.36
sym_r, sym_p, dig_r, dig_p = [], [], [], []
for sub_k, _ in abl_order:
    rs = p6[(p6["Y_Scale"] == "Raw_Z") & (p6["Subset"] == sub_k) & (p6["Best_Symp_Match"] == 1)].iloc[0]
    rd = p6[(p6["Y_Scale"] == "Tier_Eq") & (p6["Subset"] == sub_k) & (p6["Best_Diag_Match"] == 1)].iloc[0]
    sym_r.append(float(rs["CV_r"])); sym_p.append(float(rs["p_cv"]))
    dig_r.append(float(rd["CV_r"])); dig_p.append(float(rd["p_cv"]))

axE.axvline(0, color="#374151", lw=0.85)
bd_e = axE.barh(ye + he / 2, dig_r, height=he * 0.9, color=C_DIAG, label="Diag Match (Tier_Eq)")
bs_e = axE.barh(ye - he / 2, sym_r, height=he * 0.9, color=C_SYMP, label="Symp Match (Raw_Z)")
for bars, vals, pvs in [(bd_e, dig_r, dig_p), (bs_e, sym_r, sym_p)]:
    for bar, v, p in zip(bars, vals, pvs):
        if p < 0.05:
            bar.set_edgecolor("#111827"); bar.set_linewidth(0.95)
        xt = v + 0.012 if v >= 0 else v - 0.012
        ha = "left" if v >= 0 else "right"
        axE.text(xt, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}{sig_star(p)}", va="center", ha=ha,
                 fontsize=6.2, fontweight="bold" if p < 0.05 else "normal", color="#111827")

axE.set_yticks(ye)
axE.set_yticklabels([lbl for _, lbl in abl_order], fontsize=7.2)
axE.set_xlim(-0.14, 0.56)
axE.set_xlabel("Mean 40×5 CV Correlation (r, best-matching LV)")
axE.set_title("E. Modality Ablation (Unconstrained LV Match)", loc="left", pad=10)
axE.legend(loc="lower right", fontsize=6.4)
axE.grid(axis="x", color="#E5E7EB", lw=0.55, zorder=0)
tw_row = p6[p6["Y_Scale"] == "Test_Full_vs_CTSA"].iloc[0]
axE.text(
    0.98, 0.36,
    f"Full vs CT+SA (Raw_Z Symp):\nΔCV = {tw_row['CV_r']:+.3f} (40rep p < .001)\nWilliams OOF p = {tw_row['p_OOF']:.3f}",
    transform=axE.transAxes, ha="right", va="center", fontsize=6.2,
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7ED", edgecolor="#FED7AA", lw=0.7),
)

# =====================================================================
# PANEL F: Global CT+SA vs Global-Residualized Regional Double Dissoc.
# =====================================================================
axF = fig.add_subplot(gs[1, 2])
f_models = [
    ("Global_CT_SA_Only_2",       "Global\nCT+SA\n(2)",        p7),
    ("Global_2_plus_rsFC_3Blk",   "Global2+\nrsFC\n(38)",      p7),
    ("Full_172_orig",             "Full\nCT+SA+FC\n(172)",     None),
    ("Regional_CT_SA_NoGlob_136", "Regional\nNoGlob\n(136)",   p7),
    ("Full_172_NoGlob_3Blk",      "Full\nNoGlob\n(172)",       p7),
]
xf = np.arange(len(f_models))
wf = 0.34
fd_r, fd_p, fs_r, fs_p = [], [], [], []
for mk, _, src in f_models:
    if mk == "Full_172_orig":
        rd = p8[(p8["X_Scale"] == "3Block_Eq") & (p8["Y_Scale"] == "Tier_Eq") & (p8["LV"] == "LV1")].iloc[0]
        rs = p8[(p8["X_Scale"] == "3Block_Eq") & (p8["Y_Scale"] == "Raw_Z") & (p8["LV"] == "LV2")].iloc[0]
    else:
        sub_d = src[(src["Y_Scale"] == "Tier_Eq") & (src["Model"] == mk)]
        rd = sub_d.loc[sub_d["abs_cosY_RefDiag"].idxmax()]
        sub_s = src[(src["Y_Scale"] == "Raw_Z") & (src["Model"] == mk)]
        rs = sub_s.loc[sub_s["abs_cosY_RefSymp"].idxmax()]
    fd_r.append(float(rd["CV_r"])); fd_p.append(float(rd["p_cv"]))
    fs_r.append(float(rs["CV_r"])); fs_p.append(float(rs["p_cv"]))

axF.axhline(0, color="#374151", lw=0.85)
axF.axvline(2.5, color="#CBD5E1", ls="--", lw=0.9)
bf1 = axF.bar(xf - wf / 2, fd_r, width=wf * 0.92, color=C_DIAG, label="Diag Axis (Tier_Eq)")
bf2 = axF.bar(xf + wf / 2, fs_r, width=wf * 0.92, color=C_SYMP, label="Symp Axis (Raw_Z)")
for bars, vals, pvs in [(bf1, fd_r, fd_p), (bf2, fs_r, fs_p)]:
    for bar, v, p in zip(bars, vals, pvs):
        if p < 0.05:
            bar.set_edgecolor("#111827"); bar.set_linewidth(1.0)
        yt = v + 0.015 if v >= 0 else v - 0.018
        va = "bottom" if v >= 0 else "top"
        axF.text(bar.get_x() + bar.get_width() / 2, yt, f"{v:+.2f}{sig_star(p)}", ha="center", va=va,
                 fontsize=6.2, fontweight="bold" if p < 0.05 else "normal", color="#111827")

axF.set_xticks(xf)
axF.set_xticklabels([lbl for _, lbl, _ in f_models], fontsize=6.9)
axF.set_ylim(-0.14, 0.59)
axF.set_ylabel("Mean 40×5 CV Correlation (r)")
axF.set_title("F. Global CT+SA vs. Global-Residualized Regional", loc="left", pad=10)
axF.legend(loc="upper right", fontsize=6.4)
axF.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)

# Compact bottom summary strip for Priority 3 (Deflation) & Priority 8 (WY FWER)
p3_r = p3.set_index("Model").loc["3Block_EqxRaw_Z"]
p3_t = p3.set_index("Model").loc["3Block_EqxTier_Eq"]
p8_t = p8[(p8["X_Scale"] == "3Block_Eq") & (p8["Y_Scale"] == "Tier_Eq") & (p8["LV"] == "LV1")].iloc[0]
p8_s = p8[(p8["X_Scale"] == "3Block_Eq") & (p8["Y_Scale"] == "Raw_Z") & (p8["LV"] == "LV2")].iloc[0]
p8_rt = p8[(p8["X_Scale"] == "Raw_Z") & (p8["Y_Scale"] == "Tier_Eq") & (p8["LV"] == "LV1")].iloc[0]

fig.text(
    0.5, 0.018,
    f"Priority 3 (In-Fold Deflated Rank-2):  3Blk×Raw_Z DeflR1 = {p3_r['Defl_Rank1_CV_r']:+.3f} (p={p3_r['Defl_Rank1_p_cv']:.4f}), dCov₂ p={p3_r['p_dcov2_te']:.4f}   |   "
    f"3Blk×Tier_Eq DeflDiag = {p3_t['Defl_Diag_CV_r']:+.3f} (p={p3_t['Defl_Diag_p_cv']:.4f})     •     "
    f"Priority 8 (6×5=30 / 6×3=18 Synced):  Raw×Tier LV1 q_BH18={p8_rt['q_BH18']:.3f}, maxT30={p8_rt['p_WY_maxT_30']:.3f}   |   "
    f"3Blk×Tier LV1 q_BH18={p8_t['q_BH18']:.3f}, maxT30={p8_t['p_WY_maxT_30']:.3f}   |   "
    f"3Blk×Raw LV2 q_BH18={p8_s['q_BH18']:.3f}, maxT30={p8_s['p_WY_maxT_30']:.3f}",
    ha="center", va="bottom", fontsize=7.2, color="#1F2937",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
)

fig.savefig(OUT_PNG, dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
