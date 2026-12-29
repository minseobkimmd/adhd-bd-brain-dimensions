"""Generate 4-panel empirical summary figure for Unified Multiblock PLSC v2."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

BASE = Path(os.environ.get("DS000030_BASE_DIR", str(Path(__file__).resolve().parents[1]))) / "analysis" / "unified_v2"
OUT_PNG = BASE / "unified_v2_discovery_summary.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D0D7DE",
    "legend.fontsize": 7.6,
})

# Load outputs
d1 = pd.read_csv(BASE / "v2_step1_discovery.csv")
d1h = pd.read_csv(BASE / "v2_step1_hc_inclusive.csv")
d2 = pd.read_csv(BASE / "v2_step2_decomposition.csv")
ld = pd.read_csv(BASE / "v2_step2_loadings.csv")
d3 = pd.read_csv(BASE / "v2_step3_validation.csv")
d5 = pd.read_csv(BASE / "v2_step5_comorbidity.csv")
npz = np.load(BASE / "v2_oof_and_proj_scores.npz", allow_pickle=True)

# Colorblind-friendly palette
C_LV1 = "#1F4E79"   # deep navy
C_LV2 = "#C85A32"   # muted terracotta
C_LV3 = "#8C96A0"   # cool gray

C_CT = "#2B6CB0"
C_SA = "#2F855A"
C_FC = "#D97706"

C_DIAG = "#1F2937"
C_CLIN = "#7C3AED"
C_SR = "#0891B2"

GRP_COLORS = {
    "CONTROL": "#6B7280",
    "ADHD": "#2563EB",
    "BP-only": "#DC2626",
    "BP+ADHD": "#7C2D12",
    "SCHZ": "#7C3AED",
}

def boot_ci(vals, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    boots = rng.choice(vals, size=(B, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return vals.mean(), lo, hi

def sig_star(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""

fig = plt.figure(figsize=(16.8, 11.4), facecolor="white")
gs = gridspec.GridSpec(
    2, 2, figure=fig,
    height_ratios=[1.02, 1.18],
    width_ratios=[1.04, 1.14],
    hspace=0.38, wspace=0.28,
    left=0.055, right=0.965, top=0.905, bottom=0.095,
)

fig.suptitle(
    "Unified Multiblock PLSC (X: 172 × Y: 15) — Blind Data-Driven Discovery & 5-Stage Validation",
    fontsize=13.5, fontweight="bold", y=0.968, color="#111827",
)
fig.text(
    0.5, 0.938,
    "Primary discovery sample: N = 59 (34 ADHD-only + 25 BD-only); 40×5 repeated stratified CV; B = 5,000 matched permutations; withheld projections: HC (n=101), BD+ADHD (n=12), SCHZ (n=27)",
    ha="center", fontsize=8.8, color="#4B5563",
)

# =====================================================================
# PANEL A: Discovery CV r across scaling specs (LV1-LV3)
# =====================================================================
axA = fig.add_subplot(gs[0, 0])
specs = [
    ("3Block_Eq", "Tier_Eq", "3Block ×\nTier_Eq\n(Primary)", d1),
    ("2Mod_Eq",   "Tier_Eq", "2Mod ×\nTier_Eq", d1),
    ("Raw_Z",     "Tier_Eq", "Raw_Z ×\nTier_Eq", d1),
    ("3Block_Eq", "Raw_Z",   "3Block ×\nRaw_Z", d1),
    ("2Mod_Eq",   "Raw_Z",   "2Mod ×\nRaw_Z", d1),
    ("Raw_Z",     "Raw_Z",   "Raw_Z ×\nRaw_Z", d1),
    ("3Block_Eq", "Tier_Eq", "HC-Incl.\n(N=160,\nY=10)", d1h),
]

x = np.arange(len(specs))
w = 0.255
lv_info = [("LV1", C_LV1, -w), ("LV2", C_LV2, 0.0), ("LV3", C_LV3, w)]

axA.axvline(2.5, color="#CBD5E1", ls="--", lw=0.9, zorder=0)
axA.axvline(5.5, color="#CBD5E1", ls="--", lw=0.9, zorder=0)
axA.axhline(0, color="#374151", lw=0.9, zorder=1)

for lv_name, color, offset in lv_info:
    vals, pvals = [], []
    for xs, ys, _, df_src in specs:
        row = df_src[(df_src["X_Scale"] == xs) & (df_src["Y_Scale"] == ys) & (df_src["LV"] == lv_name)].iloc[0]
        vals.append(float(row["CV_r"]))
        pvals.append(float(row["p_cv"]))
    bars = axA.bar(x + offset, vals, width=w * 0.92, color=color, edgecolor="none", zorder=3, label=lv_name)
    for bar, v, p in zip(bars, vals, pvals):
        if p < 0.05:
            bar.set_edgecolor("#111827")
            bar.set_linewidth(1.0)
            st = sig_star(p)
            ytxt = v + 0.015 if v >= 0 else v - 0.018
            va = "bottom" if v >= 0 else "top"
            axA.text(
                bar.get_x() + bar.get_width() / 2, ytxt,
                f"{st}\n{p:.3f}", ha="center", va=va,
                fontsize=6.4, fontweight="bold", color="#111827", linespacing=0.95,
            )

axA.text(1.0, 0.515, "Y = Tier_Eq (Diag = 1/3)", ha="center", fontsize=7.6, color="#1F4E79", fontweight="bold")
axA.text(4.0, 0.515, "Y = Raw_Z (14 symp. dominate)", ha="center", fontsize=7.6, color="#C85A32", fontweight="bold")
axA.text(6.0, 0.515, "Ref.", ha="center", fontsize=7.6, color="#4B5563", fontweight="bold")

axA.set_xticks(x)
axA.set_xticklabels([s[2] for s in specs], fontsize=7.6)
axA.set_ylabel("Mean 40×5 CV Correlation (r)")
axA.set_ylim(-0.31, 0.56)
axA.set_title("A. Discovery CV Generalization Across Scaling Rules", loc="left", pad=10)
axA.grid(axis="y", color="#E5E7EB", lw=0.6, zorder=0)
axA.legend(loc="lower left", ncol=3, handlelength=1.2, columnspacing=1.0)
axA.text(
    0.99, 0.025, "Outlined bars: p_cv < 0.05  (*p<.05, **p<.01)",
    transform=axA.transAxes, ha="right", va="bottom", fontsize=7.0, color="#4B5563",
)

# =====================================================================
# PANEL B: Stacked X/Y Shares + 15-variable Y loading heatmap
# =====================================================================
gsB = gs[0, 1].subgridspec(2, 1, height_ratios=[0.66, 1.44], hspace=0.46)
axB1 = fig.add_subplot(gsB[0, 0])
axB2 = fig.add_subplot(gsB[1, 0])

focal_B = [
    ("3Block_Eq", "Tier_Eq", "LV1",  1, "Tier_Eq LV1\n(p=.004)"),
    ("3Block_Eq", "Tier_Eq", "LV2", -1, "Tier_Eq LV2†\n(p=.127)"),
    ("3Block_Eq", "Raw_Z",   "LV2",  1, "Raw_Z LV2\n(p=.012)"),
]

# Build stacked horizontal bars: left half X shares, right half Y shares
y_pos = np.arange(len(focal_B))[::-1]
x_rows, y_rows = [], []
for xs, ys, lv_n, _, _ in focal_B:
    r = d2[(d2["X_Scale"] == xs) & (d2["Y_Scale"] == ys) & (d2["LV"] == lv_n)].iloc[0]
    x_rows.append([r["u_CT_pct"], r["u_SA_pct"], r["u_rsFC_pct"]])
    y_rows.append([r["v_Diag_pct"], r["v_Clin6_pct"], r["v_SR8_pct"]])
x_arr = np.array(x_rows)
y_arr = np.array(y_rows)

gap = 14.0  # gap between X (0..100) and Y (114..214)
left_x = np.zeros(len(focal_B))
for vals, col, lab in zip(x_arr.T, [C_CT, C_SA, C_FC], ["CT (68)", "SA (68)", "rsFC (36)"]):
    axB1.barh(y_pos, vals, left=left_x, height=0.62, color=col, edgecolor="white", lw=0.7, label=lab)
    for yp, lf, v in zip(y_pos, left_x, vals):
        if v >= 13:
            axB1.text(lf + v / 2, yp, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=6.9, fontweight="bold")
    left_x += vals

left_y = np.full(len(focal_B), 100.0 + gap)
for vals, col, lab in zip(y_arr.T, [C_DIAG, C_CLIN, C_SR], ["Diag (1)", "Clin (6)", "Self-Rep (8)"]):
    axB1.barh(y_pos, vals, left=left_y, height=0.62, color=col, edgecolor="white", lw=0.7, label=lab)
    for yp, lf, v in zip(y_pos, left_y, vals):
        if v >= 13:
            axB1.text(lf + v / 2, yp, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=6.9, fontweight="bold")
    left_y += vals

axB1.set_yticks(y_pos)
axB1.set_yticklabels([f[4].replace("\n", " ") for f in focal_B], fontsize=7.6)
axB1.set_xlim(0, 214)
axB1.set_xticks([50, 100 + gap + 50])
axB1.set_xticklabels(["X Squared-Weight Share (Brain)", "Y Squared-Weight Share (Phenotype)"], fontsize=7.9, fontweight="bold")
axB1.spines["left"].set_visible(False)
axB1.spines["bottom"].set_visible(False)
axB1.tick_params(length=0)
axB1.set_title("B. Modality / Tier Composition & Out-of-Fold Phenotype Correlations", loc="left", pad=16)
leg_handles = [
    Patch(color=C_CT, label="CT"), Patch(color=C_SA, label="SA"), Patch(color=C_FC, label="rsFC"),
    Patch(color=C_DIAG, label="Diag"), Patch(color=C_CLIN, label="Clin6"), Patch(color=C_SR, label="SR8"),
]
axB1.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 1.24), ncol=6, fontsize=6.9,
            handlelength=1.0, columnspacing=1.0, frameon=False)

# B2: 3 rows x 15 Y variables heatmap of r_Brain_OOF
y_order = [
    ("Diag_BD_vs_ADHD",      "Dx\n(BD>AD)"),
    ("adult_attention",      "ACDS\nAttn"),
    ("adult_hyperactivity",  "ACDS\nHyper"),
    ("asrs_score",           "ASRS"),
    ("ymrs_score",           "YMRS"),
    ("hamd_17",              "HAM-D\n17"),
    ("bprs_mania",           "BPRS\nMania"),
    ("bprs_depanx",          "BPRS\nDep/Anx"),
    ("bipollarii_mood",      "Bip-II\nMood"),
    ("bipollarii_energy",    "Bip-II\nEnergy"),
    ("chaphypo_total",       "Chap.\nHypo"),
    ("bis_2attimp",          "BIS\nAttn"),
    ("bis_2motimp",          "BIS\nMotor"),
    ("bis_2npimp",           "BIS\nNon-Pl"),
    ("hopkins_globalseverity", "Hopkins\nGSI"),
]

mat_r = np.zeros((len(focal_B), len(y_order)))
mat_p = np.ones((len(focal_B), len(y_order)))
for i, (xs, ys, lv_n, sgn, _) in enumerate(focal_B):
    sub = ld[(ld["X_Scale"] == xs) & (ld["Y_Scale"] == ys) & (ld["LV"] == lv_n)].set_index("Y_Var")
    for j, (yv, _) in enumerate(y_order):
        mat_r[i, j] = sgn * float(sub.loc[yv, "r_Brain_OOF"])
        mat_p[i, j] = float(sub.loc[yv, "p_Brain_OOF"])

imB = axB2.imshow(mat_r, aspect="auto", cmap="RdBu_r", vmin=-0.45, vmax=0.45)
for i in range(mat_r.shape[0]):
    for j in range(mat_r.shape[1]):
        val = mat_r[i, j]
        p = mat_p[i, j]
        txt_col = "white" if abs(val) >= 0.25 else "#111827"
        st = sig_star(p)
        axB2.text(j, i, f"{val:+.2f}{st}", ha="center", va="center", fontsize=5.8,
                  color=txt_col, fontweight="bold" if p < 0.05 else "normal")

# Dividers between Diag | ADHD | Affective/General | Impulsivity
for dv in [0.5, 3.5, 10.5]:
    axB2.axvline(dv, color="white", lw=1.4)

axB2.set_xticks(np.arange(len(y_order)))
axB2.set_xticklabels([y[1] for y in y_order], fontsize=6.4, rotation=0)
axB2.set_yticks(np.arange(len(focal_B)))
axB2.set_yticklabels(["Tier_Eq LV1", "Tier_Eq LV2†", "Raw_Z LV2"], fontsize=7.6)
cbarB = fig.colorbar(imB, ax=axB2, fraction=0.025, pad=0.015)
cbarB.set_label("r (OOF Brain)", fontsize=7.2)
cbarB.ax.tick_params(labelsize=6.8)
axB2.text(
    0.0, -0.34, "†Tier_Eq LV2 sign-flipped (×−1) so positive = greater symptom severity, matching Raw_Z LV2.",
    transform=axB2.transAxes, fontsize=6.6, color="#6B7280", style="italic",
)

# =====================================================================
# PANEL C: HC-referenced group scores (3Block_Eq x Tier_Eq LV1 & LV2†)
# =====================================================================
gsC = gs[1, 0].subgridspec(1, 2, wspace=0.22)
axC1 = fig.add_subplot(gsC[0, 0])
axC2 = fig.add_subplot(gsC[0, 1])

g5_59 = npz["g5_59"].astype(str)
g5_pr = npz["g5_pr140"].astype(str)
st_pr = npz["status_pr140"].astype(str)
lx_oof = npz["lx_oof"]
lx_pr = npz["lx_pr"]

grp_order = [
    ("CONTROL", "HC\n(n=101)\nproj.", True),
    ("ADHD",    "ADHD\n(n=34)\nOOF", False),
    ("BP-only", "BD-only\n(n=25)\nOOF", False),
    ("BP+ADHD", "BD+ADHD\n(n=12)\nproj.", True),
    ("SCHZ",    "SCHZ\n(n=27)\nproj.", True),
]

rng = np.random.default_rng(123)
for ax, lv_idx, sgn, title, ann in [
    (axC1, 0,  1.0, "C1. Primary LV1 (Diagnostic Diff., p=.004)", "ADHD vs HC: d=−0.62**\nBD vs HC: d=+0.18 ns\nBD+ADHD pos: 55.8%"),
    (axC2, 1, -1.0, "C2. Primary LV2† (Severity, p=.127)", "No sig. dx-group diff vs HC\nBD+ADHD: +0.33 (Cur +0.30)\nSCHZ: +0.37"),
]:
    all_raw = np.concatenate([lx_oof[:, lv_idx], lx_pr[:, lv_idx]])
    mu_all, sd_all = all_raw.mean(), all_raw.std()
    ax.axhline(0, color="#9CA3AF", ls="--", lw=0.85, zorder=0)
    for gi, (gk, glabel, is_proj) in enumerate(grp_order):
        if is_proj:
            m = g5_pr == gk
            vals = sgn * (lx_pr[m, lv_idx] - mu_all) / sd_all
            st_sub = st_pr[m]
        else:
            m = g5_59 == gk
            vals = sgn * (lx_oof[m, lv_idx] - mu_all) / sd_all
            st_sub = None
        col = GRP_COLORS[gk]
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        if gk == "BP+ADHD":
            m_cur = st_sub == "Current"
            m_pst = st_sub == "Past"
            ax.scatter(gi + jit[m_cur], vals[m_cur], s=26, marker="D", color=col, alpha=0.88, edgecolor="white", lw=0.4, zorder=3)
            ax.scatter(gi + jit[m_pst], vals[m_pst], s=28, marker="D", facecolor="white", edgecolor=col, lw=1.1, zorder=3)
        else:
            ax.scatter(gi + jit, vals, s=16, color=col, alpha=0.34, edgecolor="none", zorder=2)

        mu, lo, hi = boot_ci(vals, B=2000, seed=42 + gi + 10 * lv_idx)
        ax.plot([gi - 0.24, gi + 0.24], [mu, mu], color="#111827", lw=2.0, zorder=5)
        ax.errorbar(gi, mu, yerr=[[mu - lo], [hi - mu]], fmt="o", markersize=5.2,
                    color=col, ecolor="#111827", elinewidth=1.3, capsize=3.2, capthick=1.1,
                    markeredgecolor="#111827", markeredgewidth=0.7, zorder=6)

    # Dashed connector between ADHD-only and BD-only means
    mu_ad = (sgn * (lx_oof[g5_59 == "ADHD", lv_idx] - mu_all) / sd_all).mean()
    mu_bd = (sgn * (lx_oof[g5_59 == "BP-only", lv_idx] - mu_all) / sd_all).mean()
    ax.plot([1, 2], [mu_ad, mu_bd], color="#4B5563", ls=":", lw=1.0, zorder=1)

    ax.set_xticks(range(len(grp_order)))
    ax.set_xticklabels([g[1] for g in grp_order], fontsize=7.2)
    ax.set_ylim(-2.65, 2.95)
    ax.set_ylabel("Standardized Brain Score (z, N=199 ref.)" if lv_idx == 0 else "")
    ax.set_title(title, loc="left", fontsize=9.2, pad=8)
    ax.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)
    ax.text(
        0.03, 0.965, ann, transform=ax.transAxes, ha="left", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )

# Compact legend for Current/Past diamonds on C2
c_leg = [
    Line2D([0], [0], marker="D", color="w", markerfacecolor="#7C2D12", markersize=5.8, label="Cur. ADHD (n=9)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor="#7C2D12", markeredgewidth=1.1, markersize=5.8, label="Past ADHD (n=3)"),
]
axC2.legend(handles=c_leg, loc="lower right", fontsize=6.6, handletextpad=0.4, borderpad=0.35)
axC1.text(
    0.0, -0.21,
    "Note: 3Block×Raw_Z LV2 (p=.012) shows same pattern: HC +0.02, ADHD −0.31, BD −0.17, BD+ADHD +0.24, SCHZ +0.38. Dots show individual scores; bars = mean ± 95% boot CI.",
    transform=axC1.transAxes, fontsize=6.6, color="#4B5563", style="italic", ha="left",
)

# =====================================================================
# PANEL D: Validation Retraining & Biological Anchor Heatmap
# =====================================================================
gsD = gs[1, 1].subgridspec(2, 1, height_ratios=[1.48, 0.56], hspace=0.46)
axD1 = fig.add_subplot(gsD[0, 0])
axD2 = fig.add_subplot(gsD[1, 0])

bio_specs = [
    ("3Block_Eq_x_Tier_Eq", "LV1",  1, "Tier_Eq LV1\n(p=.004)"),
    ("3Block_Eq_x_Tier_Eq", "LV2", -1, "Tier_Eq LV2†\n(p=.127)"),
    ("Raw_Z_x_Raw_Z",       "LV2",  1, "Raw_Z×Raw_Z\nLV2 (p=.020)"),
    ("3Block_Eq_x_Tier_Eq", "LV3",  1, "Tier_Eq LV3\n(p=.683)"),
]
anchor_order = [
    ("Global_CT",         "Global\nCT",        True),
    ("Global_SA",         "Global\nSA",        True),
    ("Vertex_LCGO",       "Vertex\nCT+SA",     True),
    ("DK_LogDiff_D",      "DK Log\nDiff (D)",  True),
    ("DK_LogVol_S",       "DK Log\nVol (S)",   True),
    ("MIND_LCGO",         "MIND\nDeg.",        True),
    ("rsFC_Act_LCGO",     "Act-Rel\nrsFC",     True),
    ("cos_DiagOnly",      "cos\n(DiagOnly)",   False),
    ("cos_WithinDx_LV1",  "cos\n(WD LV1)",     False),
    ("MDD_SUD_partial_r", "MDD/SUD\npart. r",  False),
    ("Unmed_n38_r",       "Unmed\n(n=38) r",   False),
]

mat_d = np.zeros((len(bio_specs), len(anchor_order)))
for i, (mod_s, lv_n, sgn, _) in enumerate(bio_specs):
    sub = d3[(d3["Block"] == "Bio_Link") & (d3["Model"] == mod_s) & (d3["LV"] == lv_n)].set_index("Note")
    for j, (ak, _, flippable) in enumerate(anchor_order):
        val = float(sub.loc[ak, "CV_r"])
        # Joint sign-flip invariants (MDD_SUD_partial_r, Unmed_n38_r) keep sign; cosines are >=0
        mat_d[i, j] = (sgn * val) if flippable else val

imD = axD1.imshow(mat_d, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
for i in range(mat_d.shape[0]):
    for j in range(mat_d.shape[1]):
        val = mat_d[i, j]
        txt_col = "white" if abs(val) >= 0.56 else "#111827"
        is_cos = anchor_order[j][0].startswith("cos_")
        axD1.text(j, i, f"{val:.2f}" if is_cos else f"{val:+.2f}",
                  ha="center", va="center", fontsize=6.4, color=txt_col,
                  fontweight="bold" if abs(val) >= 0.45 else "normal")

for dv in [6.5, 8.5]:
    axD1.axvline(dv, color="white", lw=1.6)

axD1.set_xticks(np.arange(len(anchor_order)))
axD1.set_xticklabels([a[1] for a in anchor_order], fontsize=6.9)
axD1.set_yticks(np.arange(len(bio_specs)))
axD1.set_yticklabels([b[3] for b in bio_specs], fontsize=7.4)
axD1.set_title("D. Biological Anchors, Weight Alignment & Stage 3 Retraining Validation", loc="left", pad=10)
cbarD = fig.colorbar(imD, ax=axD1, fraction=0.025, pad=0.015)
cbarD.set_label("r / |cosine|", fontsize=7.2)
cbarD.ax.tick_params(labelsize=6.8)

# Bottom strip: Stage 3 Retrain & Sensitivity CV r bars
retrain_items = [
    ("Val_DiagOnly_3Block",    "LV1", "Diag-Only\n(172×1)"),
    ("Val_StructOnly_136x15",  "LV1", "Struct-Only\n(136×15)"),
    ("Sens_RowCentNoGSR_3Blk", "LV1", "No-GSR\nRow-Cent."),
    ("Sens_OLS_3Blk",          "LV1", "OLS\nScanner"),
    ("Val_WithinDx_Sym14_3Block", "LV1", "Within-Dx\nSym14 LV1"),
    ("Val_FuncOnly_36x15",     "LV1", "rsFC-Only\n(36×15)"),
]
rx = np.arange(len(retrain_items))
rvals, rpvals = [], []
for mod_name, lv_n, _ in retrain_items:
    row = d3[(d3["Model"] == mod_name) & (d3["LV"] == lv_n)].iloc[0]
    rvals.append(float(row["CV_r"]))
    rpvals.append(float(row["p_cv"]))

rcols = [C_LV1 if p < 0.05 else C_LV3 for p in rpvals]
rbars = axD2.bar(rx, rvals, width=0.58, color=rcols, edgecolor="#111827", linewidth=0.5, zorder=3)
axD2.axhline(0, color="#374151", lw=0.85, zorder=1)
for b, v, p in zip(rbars, rvals, rpvals):
    st = sig_star(p)
    yt = v + 0.025 if v >= 0 else v - 0.028
    va = "bottom" if v >= 0 else "top"
    axD2.text(b.get_x() + b.get_width() / 2, yt, f"{v:+.2f}{st}", ha="center", va=va,
              fontsize=6.9, fontweight="bold" if p < 0.05 else "normal", color="#111827")

axD2.set_xticks(rx)
axD2.set_xticklabels([r[2] for r in retrain_items], fontsize=7.0)
axD2.set_ylim(-0.38, 0.59)
axD2.set_ylabel("CV r")
axD2.set_title("Stage 3 Retraining & Sensitivity Checks (LV1, N=59)", loc="left", fontsize=8.4, fontweight="bold", pad=5)
axD2.grid(axis="y", color="#E5E7EB", lw=0.55, zorder=0)

fig.savefig(OUT_PNG, dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
