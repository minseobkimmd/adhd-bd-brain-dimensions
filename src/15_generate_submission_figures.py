"""Step 17 (Final BP:CNNI Submission Figure Suite — 4 Clean Figures):
Generates 4 publication-grade 300-DPI PNGs under:
  <DS000030_BASE_DIR>/analysis/submission/figures/
Zero internal code identifiers (no T1_AB2_AB, T2_Clin8, LCGO_A1, Morph_150, ymrs2, etc.).
  - Figure1_cohort_and_clinical.png
  - Figure2_structural_differentiation.png
  - Figure3_functional_activation_and_within_dx.png
  - Figure4_comorbid_2d_space_and_profile.png
"""
from __future__ import annotations

import os
import pickle
import warnings
import sys as _sys
if os.path.dirname(os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import nibabel as nib
from nilearn import plotting

u11 = load_src_module("u11", "08_brain_surface_utils.py")

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
FS5_SURF_DIR = os.path.join(BASE_DIR, "freesurfer", "fsaverage5", "surf")
VX_DIR = os.path.join(BASE_DIR, "analysis", "vertex_sbm")
U_DATA = os.path.join(BASE_DIR, "analysis", "unified", "data")
U_TABLES = os.path.join(BASE_DIR, "analysis", "unified", "tables")
REV_DIR = os.path.join(BASE_DIR, "analysis", "revised")
FIG_DIR = os.path.join(BASE_DIR, "analysis", "submission", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

GROUP5_ORDER = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]
GROUP5_DISP = {"CONTROL": "HC", "ADHD": "ADHD", "BP-only": "BD-only", "BP+ADHD": "BD+ADHD", "SCHZ": "SCHZ"}
GROUP5_COLORS = {
    "CONTROL": "#8C969E",
    "ADHD": "#0072B2",
    "BP-only": "#E69F00",
    "BP+ADHD": "#D55E00",
    "SCHZ": "#7B4EA3",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})


DK_NAMES = {
    "bankssts": "banks STS",
    "caudalanteriorcingulate": "caudal anterior cingulate",
    "caudalmiddlefrontal": "caudal middle frontal",
    "cuneus": "cuneus",
    "entorhinal": "entorhinal",
    "frontalpole": "frontal pole",
    "fusiform": "fusiform",
    "inferiorparietal": "inferior parietal",
    "inferiortemporal": "inferior temporal",
    "insula": "insula",
    "isthmuscingulate": "isthmus cingulate",
    "lateraloccipital": "lateral occipital",
    "lateralorbitofrontal": "lateral orbitofrontal",
    "lingual": "lingual",
    "medialorbitofrontal": "medial orbitofrontal",
    "middletemporal": "middle temporal",
    "paracentral": "paracentral",
    "parahippocampal": "parahippocampal",
    "parsopercularis": "pars opercularis",
    "parsorbitalis": "pars orbitalis",
    "parstriangularis": "pars triangularis",
    "pericalcarine": "pericalcarine",
    "postcentral": "postcentral",
    "posteriorcingulate": "posterior cingulate",
    "precentral": "precentral",
    "precuneus": "precuneus",
    "rostralanteriorcingulate": "rostral anterior cingulate",
    "rostralmiddlefrontal": "rostral middle frontal",
    "superiorfrontal": "superior frontal",
    "superiorparietal": "superior parietal",
    "superiortemporal": "superior temporal",
    "supramarginal": "supramarginal",
    "temporalpole": "temporal pole",
    "transversetemporal": "transverse temporal",
}


def format_dk_roi(roi_str: str) -> str:
    prefix = ""
    s = str(roi_str)
    if s.startswith("CT_"):
        prefix = "CT: "
        s = s[3:]
    elif s.startswith("SA_"):
        prefix = "SA: "
        s = s[3:]
    elif s.startswith("VOL_"):
        s = s[4:].replace("Left-", "L ").replace("Right-", "R ").replace("-Proper", "").replace("-area", "").replace("-", " ")
        return f"Vol: {s}"
    if s.startswith("L_"):
        hemi, name = "L ", s[2:]
    elif s.startswith("R_"):
        hemi, name = "R ", s[2:]
    elif s.startswith("lh_"):
        hemi, name = "L ", s[3:]
    elif s.startswith("rh_"):
        hemi, name = "R ", s[3:]
    else:
        return f"{prefix}{s.replace('_', ' ')}"
    return f"{prefix}{hemi}{DK_NAMES.get(name, name)}"


def make_figure1():
    audit_df = pd.read_csv(os.path.join(REV_DIR, "p0_scid_mdd_audit.csv"))
    sc = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))

    fig = plt.figure(figsize=(16.8, 5.8), facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.08, 1.48], wspace=0.34,
                           left=0.055, right=0.92, top=0.91, bottom=0.16)

    # Panel A: Recorded lifetime ADHD inside recruitment groups
    axA = fig.add_subplot(gs[0, 0])
    dxs = ["CONTROL", "ADHD", "BIPOLAR", "SCHZ"]
    xl = ["HC", "ADHD", "BD", "SCHZ"]
    x = np.arange(len(dxs))
    w = 0.36
    t1_pct = [float(audit_df[(audit_df["cohort"] == "Structural_N265") & (audit_df["recruitment_dx"] == g)]["SCID_ADHD_pct"].iloc[0]) for g in dxs]
    fc_pct = [float(audit_df[(audit_df["cohort"] == "rsfMRI_N199") & (audit_df["recruitment_dx"] == g)]["SCID_ADHD_pct"].iloc[0]) for g in dxs]
    t1_lbl = [f"{int(audit_df[(audit_df['cohort']=='Structural_N265')&(audit_df['recruitment_dx']==g)]['SCID_ADHD_n'].iloc[0])}/"
              f"{int(audit_df[(audit_df['cohort']=='Structural_N265')&(audit_df['recruitment_dx']==g)]['N'].iloc[0])}" for g in dxs]
    fc_lbl = [f"{int(audit_df[(audit_df['cohort']=='rsfMRI_N199')&(audit_df['recruitment_dx']==g)]['SCID_ADHD_n'].iloc[0])}/"
              f"{int(audit_df[(audit_df['cohort']=='rsfMRI_N199')&(audit_df['recruitment_dx']==g)]['N'].iloc[0])}" for g in dxs]
    b1 = axA.bar(x - w/2, t1_pct, w, color="#1F77B4", label="T1w MRI (N=265)")
    b2 = axA.bar(x + w/2, fc_pct, w, color="#D55E00", label="rs-fMRI QC (N=199)")
    for rect, lb in zip(b1, t1_lbl):
        axA.text(rect.get_x() + rect.get_width()/2 - 0.02, rect.get_height() + 2.0, lb, ha="center", va="bottom", fontsize=6.4)
    for rect, lb in zip(b2, fc_lbl):
        axA.text(rect.get_x() + rect.get_width()/2 + 0.02, rect.get_height() + 2.0, lb, ha="center", va="bottom", fontsize=6.4)
    axA.set_xticks(x); axA.set_xticklabels(xl)
    axA.set_ylim(0, 118)
    axA.set_ylabel("Recorded Lifetime ADHD (%)")
    axA.set_title("A. Recorded Lifetime ADHD by Group")
    axA.legend(loc="upper right", fontsize=7.6)

    # Panel B: Clinical concordance (ACDS Attention, ACDS Hyperactivity, ASRS across ADHD/BD status)
    axB = fig.add_subplot(gs[0, 1])
    sub_b = sc[sc["scid_group5"].isin(["ADHD", "BP+ADHD", "BP-only"])].copy()
    sub_b["g4"] = sub_b.apply(lambda r: (
        "ADHD-only" if r["scid_group5"] == "ADHD" else
        "BD+ADHD\nCurrent" if (r["scid_group5"] == "BP+ADHD" and r["scid_adhd_status"] == "Current") else
        "BD+ADHD\nPast" if (r["scid_group5"] == "BP+ADHD" and r["scid_adhd_status"] == "Past") else
        "BD-only"
    ), axis=1)
    g4_order = ["ADHD-only", "BD+ADHD\nCurrent", "BD+ADHD\nPast", "BD-only"]
    g4_ns = [int((sub_b["g4"] == g).sum()) for g in g4_order]
    metrics = [("adult_attention", "ACDS Attention", "#0072B2"),
               ("adult_hyperactivity", "ACDS Hyperactivity", "#56B4E9"),
               ("asrs_score", "ASRS Self-Report", "#E69F00")]
    xg = np.arange(len(g4_order))
    wb = 0.25
    for mi, (col, lbl, colr) in enumerate(metrics):
        mus = [sub_b.loc[sub_b["g4"] == g, col].mean() for g in g4_order]
        ses = [sub_b.loc[sub_b["g4"] == g, col].std(ddof=1) / np.sqrt(max(1, sub_b.loc[sub_b["g4"] == g, col].notna().sum())) for g in g4_order]
        axB.bar(xg + (mi - 1) * wb, mus, wb, yerr=ses, color=colr, alpha=0.9, capsize=2.5, label=lbl, edgecolor="white")
    axB.set_xticks(xg)
    axB.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(g4_order, g4_ns)], fontsize=7.5)
    axB.set_ylim(0, 31)
    axB.set_ylabel("Mean Score (± 1 SE)")
    axB.set_title("B. ADHD Symptom Concordance")
    axB.legend(loc="upper right", fontsize=7.0)

    # Panel C: Standardized clinical & self-report heatmap across 5 groups (T1w N=265)
    axC = fig.add_subplot(gs[0, 2])
    sym_cols = [
        ("adult_attention", "ACDS Att.*"),
        ("adult_hyperactivity", "ACDS Hyp.*"),
        ("ymrs_score", "YMRS*"),
        ("hamd_17", "HAM-D 17*"),
        ("bprs_mania", "BPRS Mania*"),
        ("bprs_depanx", "BPRS Dep/Anx*"),
        ("bprs_positive", "BPRS Pos.*"),
        ("bprs_negative", "BPRS Neg.*"),
        ("asrs_score", "ASRS (SR)"),
        ("bipollarii_mood", "BP-II Mood (SR)"),
        ("bis_total", "BIS-11 (SR)"),
        ("hopkins_globalseverity", "Hopkins GSI (SR)"),
    ]
    zmat = np.full((len(GROUP5_ORDER), len(sym_cols)), np.nan)
    for j, (col, _) in enumerate(sym_cols):
        vals = sc[col].to_numpy(dtype=float)
        valid = np.isfinite(vals)
        mu, sd = vals[valid].mean(), vals[valid].std(ddof=0)
        for i, g in enumerate(GROUP5_ORDER):
            gv = sc.loc[sc["scid_group5"] == g, col].dropna().to_numpy(dtype=float)
            if len(gv) > 0:
                zmat[i, j] = (gv.mean() - mu) / (sd + 1e-12)
    im = axC.imshow(zmat, cmap="RdBu_r", vmin=-1.3, vmax=1.5, aspect="auto")
    axC.set_xticks(range(len(sym_cols)))
    axC.set_xticklabels([l for _, l in sym_cols], rotation=35, ha="right", fontsize=7.4)
    axC.set_yticks(range(len(GROUP5_ORDER)))
    axC.set_yticklabels([f"{GROUP5_DISP[g]}\n(n={int((sc['scid_group5']==g).sum())})" for g in GROUP5_ORDER], fontsize=7.9)
    for i in range(zmat.shape[0]):
        for j in range(zmat.shape[1]):
            v = zmat[i, j]
            if np.isfinite(v):
                axC.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.2,
                         color="white" if abs(v) > 0.78 else "#111111", fontweight="bold" if v >= 0.85 else "normal")
    cb = plt.colorbar(im, ax=axC, fraction=0.032, pad=0.025)
    cb.set_label("Group Mean (z-score)")
    axC.set_title("C. Clinical & Self-Report Profiles (T1w N=265)")

    out = os.path.join(FIG_DIR, "Figure1_cohort_and_clinical.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_figure2():
    """Figure 2: Global CT-SA Opposition, Vertex BSR Stability, Volume Cancellation & MIND."""
    vx_npz = np.load(os.path.join(VX_DIR, "fsaverage5_ct_sa_fwhm10.npz"), allow_pickle=True)
    vx_bsr = np.load(os.path.join(VX_DIR, "vertex_sbm_diag_bsr.npz"))
    adv_df = pd.read_csv(os.path.join(VX_DIR, "advisor_major_revision_results.csv"))
    dk_df = pd.read_csv(os.path.join(VX_DIR, "advisor_dk68_cancellation.csv"))
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    roi68 = list(md_npz["roi_68_labels"])
    bsr_r5 = np.load(os.path.join(REV_DIR, "r5_signonly_bsr.npz"))
    md_vec = np.array(bsr_r5["MIND_Deg68_bsr_X"][:68])

    lh_ctx, rh_ctx = vx_npz["lh_ctx_idx"], vx_npz["rh_ctx_idx"]
    lh_n = len(lh_ctx)
    bsr_ct, bsr_sa = vx_bsr["bsr_ct"], vx_bsr["bsr_sa"]

    fs5_meshes, fs5_sulcs = {}, {}
    for h in ("lh", "rh"):
        c, f = nib.freesurfer.read_geometry(os.path.join(FS5_SURF_DIR, f"{h}.inflated"))
        fs5_meshes[h] = (c, f)
        fs5_sulcs[h] = nib.freesurfer.read_morph_data(os.path.join(FS5_SURF_DIR, f"{h}.sulc"))

    def expand_fs5(vec, h):
        out = np.zeros(len(fs5_sulcs[h]), dtype=np.float32)
        if h == "lh":
            out[lh_ctx] = vec[:lh_n]
        else:
            out[rh_ctx] = vec[lh_n:]
        return out

    def get_adv(blk, mdl, spc):
        return float(adv_df[(adv_df["Block"] == blk) & (adv_df["Model"] == mdl) & (adv_df["Spec"] == spc)]["cv_r"].iloc[0])

    fig = plt.figure(figsize=(18.2, 10.6), facecolor="white")
    gs = gridspec.GridSpec(3, 5, width_ratios=[1, 1, 1, 1, 1.85], height_ratios=[1.0, 1.0, 1.24],
                           hspace=0.46, wspace=0.06, left=0.036, right=0.975, top=0.935, bottom=0.075)

    # Rows 0-1, cols 0-3: Continuous fsaverage5 CT & SA BSR maps (widespread gradient stability)
    views = [("lh", "lateral", "L Lateral"), ("lh", "medial", "L Medial"),
             ("rh", "medial", "R Medial"), ("rh", "lateral", "R Lateral")]
    for ri, (rtitle, bvec) in enumerate([
        ("Vertex CT\n(Global Gradient BSR)", bsr_ct),
        ("Vertex SA\n(Global Gradient BSR)", bsr_sa),
    ]):
        for ci, (hemi, view, vlab) in enumerate(views):
            ax = fig.add_subplot(gs[ri, ci], projection="3d")
            plotting.plot_surf_stat_map(
                fs5_meshes[hemi], expand_fs5(bvec, hemi),
                hemi="left" if hemi == "lh" else "right",
                view=view, bg_map=fs5_sulcs[hemi], bg_on_data=True, darkness=0.45,
                cmap="RdBu_r", vmin=-5.0, vmax=5.0, threshold=1.96, colorbar=False, axes=ax,
            )
            if ri == 0:
                ax.set_title(vlab, fontsize=9.2, pad=-2)
            if ci == 0:
                ax.text2D(-0.08, 0.5, rtitle, transform=ax.transAxes, rotation=90,
                          ha="center", va="center", fontsize=8.3, fontweight="bold")
    # Colorbar placed cleanly between Row 1 and Row 2 (beneath cols 0-3)
    cax = fig.add_axes([0.11, 0.398, 0.42, 0.015])
    sm_obj = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-5.0, vmax=5.0))
    sm_obj.set_array([])
    cb = fig.colorbar(sm_obj, cax=cax, orientation="horizontal")
    cb.set_label("Bootstrap Ratio (|BSR| ≥ 1.96 stability threshold; Blue = thinner in BD, Red = smaller SA in ADHD)", fontsize=7.6)

    # Panel B (Rows 0-1, col 4): Global vs. Regional Architecture (M0, M1, M2)
    axB = fig.add_subplot(gs[0:2, 4])
    m_labels = ["M0: Global\nCT + SA\n(p=2)", "M1: Full\nVertex\n(p=37,430)", "M2: Global-Adj.\nVertex\n(per-metric)", "M2b: Global-Adj.\nVertex\n(both globals)"]
    m_keys = ["M0_Global2_OLS", "M1_Vertex_Full", "M2_Vertex_GlobalAdj_PerMetric", "M2_Vertex_GlobalAdj_Both"]
    d90 = [get_adv("Global_vs_Regional", "Diag_AB_N90", k) for k in m_keys]
    d72 = [get_adv("Global_vs_Regional", "LCGO_AB_N72", k) for k in m_keys]
    xm = np.arange(len(m_keys))
    wm = 0.35
    b1 = axB.bar(xm - wm/2, d90, wm, color="#1F77B4", alpha=0.9, label="ADHD+BD (N=90)")
    b2 = axB.bar(xm + wm/2, d72, wm, color="#D55E00", alpha=0.9, label="LCGO (N=72)")
    for rect, v in list(zip(b1, d90)) + list(zip(b2, d72)):
        axB.text(rect.get_x() + rect.get_width()/2, max(v, 0) + 0.012, f"{v:+.2f}",
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold" if v > 0.35 else "normal")
    axB.axhline(0, color="black", lw=0.8)
    axB.set_xticks(xm); axB.set_xticklabels(m_labels, fontsize=7.7)
    axB.set_ylim(-0.04, 0.56)
    axB.set_ylabel("Cross-Validated r (40×5)")
    axB.set_title("B. Global vs. Regional Architecture\n(M0 vs. M1 OOF r = +0.964; M2 p ≥ 0.12)", fontsize=9.0, pad=8)
    axB.legend(loc="upper right", fontsize=7.4)
    posB = axB.get_position()
    axB.set_position([posB.x0 + 0.055, posB.y0 + 0.03, posB.width - 0.055, posB.height - 0.04])

    # Panel C (Row 2, cols 0-1): Same-Resolution Log-Volume Cancellation (DK-68 & Vertex)
    axC = fig.add_subplot(gs[2, 0:2])
    c_labels = ["DK-68\nLogVol (S)", "DK-68\nLogContrast (D)", "DK-68\n[CT, SA]", "Vertex\nLogVol (S)", "Vertex\nLogContrast (D)"]
    c_d90 = [
        get_adv("DK68_Cancellation", "Diag_AB_N90", "DK68_S_LogVol"),
        get_adv("DK68_Cancellation", "Diag_AB_N90", "DK68_D_LogContrast"),
        get_adv("DK68_Cancellation", "Diag_AB_N90", "DK68_CT_SA_Lin"),
        get_adv("Vertex_Cancellation", "Diag_AB_N90", "Vertex_S_LogVol"),
        get_adv("Vertex_Cancellation", "Diag_AB_N90", "Vertex_D_LogContrast"),
    ]
    c_d72 = [
        get_adv("DK68_Cancellation", "LCGO_AB_N72", "DK68_S_LogVol"),
        get_adv("DK68_Cancellation", "LCGO_AB_N72", "DK68_D_LogContrast"),
        get_adv("DK68_Cancellation", "LCGO_AB_N72", "DK68_CT_SA_Lin"),
        get_adv("Vertex_Cancellation", "LCGO_AB_N72", "Vertex_S_LogVol"),
        get_adv("Vertex_Cancellation", "LCGO_AB_N72", "Vertex_D_LogContrast"),
    ]
    xc = np.arange(len(c_labels))
    wc = 0.36
    c1 = axC.bar(xc - wc/2, c_d90, wc, color="#1F77B4", alpha=0.9, label="ADHD+BD (N=90)")
    c2 = axC.bar(xc + wc/2, c_d72, wc, color="#D55E00", alpha=0.9, label="LCGO (N=72)")
    for rect, v in list(zip(c1, c_d90)) + list(zip(c2, c_d72)):
        axC.text(rect.get_x() + rect.get_width()/2, max(v, 0) + 0.012, f"{v:+.2f}",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold" if v > 0.35 else "normal")
    axC.axhline(0, color="black", lw=0.8)
    axC.set_xticks(xc); axC.set_xticklabels(c_labels, fontsize=7.6)
    axC.set_ylim(-0.02, 0.58)
    axC.set_ylabel("Cross-Validated r (40×5)")
    axC.set_title("C. Same-Resolution Log-Volume Cancellation\n(D − S: Δr = +0.262 to +0.306)", fontsize=9.0, pad=6)
    axC.legend(loc="upper left", fontsize=7.2)
    posC = axC.get_position()
    axC.set_position([posC.x0 + 0.028, posC.y0, posC.width - 0.042, posC.height - 0.02])

    # Panel D (Row 2, cols 2-3): Regional beta_logCT vs beta_logSA (68 DK cortical regions)
    axD = fig.add_subplot(gs[2, 2:4])
    b_ct = dk_df["beta_logCT_BD_minus_ADHD"].to_numpy()
    b_sa = dk_df["beta_logSA_BD_minus_ADHD"].to_numpy()
    opp = (b_ct * b_sa) < 0
    axD.fill_between([0.0, 0.115], -0.060, 0.0, color="#FDEBD0", alpha=0.40, zorder=0)
    axD.scatter(b_sa[opp], b_ct[opp], c="#C0392B", s=34, alpha=0.82, edgecolors="white", lw=0.4,
                label=f"Opposite sign ({opp.sum()}/68, {100*opp.mean():.1f}%)")
    axD.scatter(b_sa[~opp], b_ct[~opp], c="#7F8C8D", s=30, alpha=0.75, edgecolors="white", lw=0.4,
                label=f"Same sign ({(~opp).sum()}/68)")
    axD.axhline(0, color="#333333", lw=0.8, ls="--")
    axD.axvline(0, color="#333333", lw=0.8, ls="--")
    # Diagonal cancellation line beta_CT = -beta_SA
    xs = np.linspace(-0.02, 0.10, 100)
    axD.plot(xs, -xs, color="#2E86AB", lw=1.0, ls=":", label="Exact cancellation (β_V = 0)")
    axD.set_xlim(-0.022, 0.108)
    axD.set_ylim(-0.060, 0.022)
    axD.set_xlabel("Regional β_logSA (BD − ADHD; +: smaller SA in ADHD)")
    axD.set_ylabel("Regional β_logCT (BD − ADHD; −: thinner in BD)")
    axD.set_title("D. Regional Opposing Effects (DK-68)\n(55.0% mean log-volume attenuation)", fontsize=9.0, pad=6)
    axD.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")
    posD = axD.get_position()
    axD.set_position([posD.x0 + 0.042, posD.y0, posD.width - 0.048, posD.height - 0.02])

    # Panel E (Row 2, col 4): Top MIND Nodal Degree Hubs (Replication)
    axE = fig.add_subplot(gs[2, 4])
    ord_d = np.argsort(np.abs(md_vec))[::-1][:8][::-1]
    lbls_d = [format_dk_roi(roi68[i]) for i in ord_d]
    vals_d = md_vec[ord_d]
    yp_d = np.arange(len(vals_d))
    axE.barh(yp_d, vals_d, color=["#C0392B" if v > 0 else "#2471A3" for v in vals_d], alpha=0.9, height=0.70)
    axE.axvline(0, color="black", lw=0.8)
    axE.axvline(1.96, color="#666666", lw=0.8, ls="--")
    axE.set_yticks(yp_d); axE.set_yticklabels(lbls_d, fontsize=7.9)
    axE.set_xlabel("BSR (+: lower MIND degree in ADHD)")
    axE.set_title("E. MIND Degree Replication\n(r=+0.281, p=0.0084; conv. r=+0.704)", fontsize=9.0, pad=6)
    posE = axE.get_position()
    axE.set_position([posE.x0 + 0.088, posE.y0, posE.width - 0.088, posE.height - 0.02])

    out = os.path.join(FIG_DIR, "Figure2_structural_differentiation.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_figure3():
    """Figure 3: Functional Activation Network, Within-Diagnosis Retraining, LODO Transfer & Clinical Profile."""
    net_short = ["Vis", "SomMot", "DorsAttn", "SalVA", "Limbic", "Cont", "Default", "Subcort"]
    wb_df = pd.read_csv(os.path.join(REV_DIR, "r2_func_within_between.csv"))
    lodo_df = pd.read_csv(os.path.join(VX_DIR, "advisor_lodo_transfer.csv"))
    it_df = pd.read_csv(os.path.join(REV_DIR, "p2_item_level_loadings.csv"))
    dom_df = pd.read_csv(os.path.join(REV_DIR, "p2_item_domain_summary.csv"))

    bsr_r5 = np.load(os.path.join(REV_DIR, "r5_signonly_bsr.npz"))
    bsr_fc = bsr_r5["rsFC_Net36_bsr_X"]
    wd_r5 = pd.read_csv(os.path.join(REV_DIR, "r5_within_dx_no_etiv.csv")).iloc[0]
    mat8 = np.zeros((8, 8))
    iu, ju = np.triu_indices(8, k=0)
    for idx_e, (i, j) in enumerate(zip(iu, ju)):
        mat8[i, j] = bsr_fc[idx_e]
        mat8[j, i] = bsr_fc[idx_e]

    fig = plt.figure(figsize=(17.2, 10.4), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.08, 1.12], width_ratios=[1.02, 1.24],
                           hspace=0.40, wspace=0.42, left=0.068, right=0.962, top=0.925, bottom=0.088)

    # Panel A: 8x8 network BSR matrix
    axA = fig.add_subplot(gs[0, 0])
    im = axA.imshow(mat8, cmap="RdBu_r", vmin=-3.5, vmax=3.5)
    axA.set_xticks(range(8)); axA.set_xticklabels(net_short, rotation=35, ha="right", fontsize=8.0)
    axA.set_yticks(range(8)); axA.set_yticklabels(net_short, fontsize=8.0)
    for i in range(8):
        for j in range(8):
            v = mat8[i, j]
            if abs(v) >= 1.96:
                axA.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.4,
                         fontweight="bold", color="white" if abs(v) > 2.3 else "#111111")
    cb = plt.colorbar(im, ax=axA, fraction=0.044, pad=0.025)
    cb.set_label("Network BSR (LV1 sign-only)")
    axA.set_title("A. 8×8 Network Connectivity BSR\n(N=98; r=+0.340, p_cv=0.0032, q_135=0.048)", fontsize=8.9, pad=6)

    # Panel B: Top = Within-Dx Retraining & Group r | Bottom = LODO Cross-Diagnosis Transfer
    gsB = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.08, 0.90], hspace=0.58)
    axB1 = fig.add_subplot(gsB[0, 0])
    t2_wb = wb_df[wb_df["analysis"] == "T2_Clin8_OOF"].set_index("subset")
    wd_cv = float(wd_r5["cv_r_200"])
    bars_spec = [
        ("Within-dx retrained CV", wd_cv, "#1B9E77", f"p={wd_r5['p_cv_matched200']:.3f}"),
        ("4-grp demeaned (N=98)", float(t2_wb.loc["Pooled_within_4grp_demeaned", "r"]), "#2E86AB", "p=0.004"),
        ("SCHZ (n=27; 57.7% cov.)", float(t2_wb.loc["Within_SCHZ", "r"]), GROUP5_COLORS["SCHZ"], "p=0.005"),
        ("BD+ADHD (n=12; 11.0%)", float(t2_wb.loc["Within_BP+ADHD", "r"]), GROUP5_COLORS["BP+ADHD"], "p=0.134"),
        ("ADHD-only (n=34; 19.1%)", float(t2_wb.loc["Within_ADHD", "r"]), GROUP5_COLORS["ADHD"], "p=0.157"),
        ("BD-only (n=25; 12.2%)", float(t2_wb.loc["Within_BP-only", "r"]), GROUP5_COLORS["BP-only"], "p=0.579"),
    ][::-1]
    yb = np.arange(len(bars_spec))
    axB1.barh(yb, [x[1] for x in bars_spec], color=[x[2] for x in bars_spec], alpha=0.88, height=0.66)
    for yi, (_, rv, _, pt) in enumerate(bars_spec):
        axB1.text(max(rv, 0) + 0.012, yi, f"{rv:+.3f} ({pt})", va="center", ha="left", fontsize=6.9)
    axB1.axvline(0, color="black", lw=0.8)
    axB1.set_yticks(yb); axB1.set_yticklabels([x[0] for x in bars_spec], fontsize=7.6)
    axB1.set_xlim(-0.02, 0.74)
    axB1.set_xlabel("Brain–Clinical Correlation (r)")
    axB1.set_title(f"B1. Within-Diagnosis Preservation (|cos u|={wd_r5['cos_u']:.3f}, |cos v|={wd_r5['cos_v']:.3f})", fontsize=8.8)

    axB2 = fig.add_subplot(gsB[1, 0])
    lodo_map = {r["Transfer"]: r for _, r in lodo_df.iterrows()}
    lodo_items = [
        ("ADHD+BD (59) → SCHZ (27)", "Primary: ADHD+BD-only(59) -> SCHZ(27)", "#1B9E77"),
        ("SCHZ (27) → ADHD+BD (59)", "Primary: SCHZ(27) -> ADHD+BD-only(59)", "#4E79A7"),
        ("ADHD+SCHZ (61) → BD (25)", "Primary: ADHD-only+SCHZ(61) -> BD-only(25)", "#E69F00"),
        ("BD+SCHZ (52) → ADHD (34)", "Primary: BD-only+SCHZ(52) -> ADHD-only(34)", "#0072B2"),
    ][::-1]
    yl = np.arange(len(lodo_items))
    l_rs = [float(lodo_map[k]["r_obs"]) for _, k, _ in lodo_items]
    l_ps = [float(lodo_map[k]["p_refit_1s"]) for _, k, _ in lodo_items]
    axB2.barh(yl, l_rs, color=[c for _, _, c in lodo_items], alpha=0.88, height=0.64)
    for yi, (rv, pv) in enumerate(zip(l_rs, l_ps)):
        axB2.text(max(rv, 0) + 0.010, yi, f"{rv:+.3f} (p_refit={pv:.3f})", va="center", ha="left", fontsize=7.0,
                  fontweight="bold" if pv < 0.05 else "normal")
    axB2.axvline(0, color="black", lw=0.8)
    axB2.set_yticks(yl); axB2.set_yticklabels([lb for lb, _, _ in lodo_items], fontsize=7.6)
    axB2.set_xlim(-0.02, 0.56)
    axB2.set_xlabel("Held-Out Demeaned Transfer Correlation (r)")
    axB2.set_title("B2. Leave-One-Diagnosis-Out (LODO) Transfer (BD+ADHD Excluded)", fontsize=8.8)

    # Panel C: Item-level profile with clean human labels
    axC = fig.add_subplot(gs[1, 0])
    it_s = it_df.sort_values("r_T2_OOF", ascending=False)
    sel_it = pd.concat([it_s.head(12), it_s.tail(5)], axis=0).iloc[::-1]
    yp_i = np.arange(len(sel_it))
    def clean_item(row):
        sc_n = row.scale.replace("HAM-D 17", "HAM-D")
        it_s_str = str(row.item)
        num = it_s_str.replace("ymrs", "").replace("hamilton", "").replace("bprs", "").upper()
        desc = str(row.description).split(".", 1)[-1].strip()
        desc = (desc.replace("Gential Symtoms", "Genital Symptoms")
                    .replace("Language - Thought Disorder", "Language/Thought Dis.")
                    .replace("Disruptive - Aggressive Behavior", "Disruptive/Aggressive")
                    .replace("Increased Motor Activity-Energy", "Motor Activity–Energy"))
        return f"{sc_n} {num}: {desc}"
    short_lbl = [clean_item(r) for r in sel_it.itertuples()]
    axC.barh(yp_i, sel_it["r_T2_OOF"], color=["#D55E00" if v > 0 else "#0072B2" for v in sel_it["r_T2_OOF"]],
             alpha=0.84, height=0.68, label="OOF score (N=98)")
    axC.scatter(sel_it["r_LCGO_B1"], yp_i, color="#111111", marker="D", s=24, zorder=5, label="LCGO (BD+ADHD withheld)")
    axC.axvline(0, color="black", lw=0.8)
    axC.set_yticks(yp_i); axC.set_yticklabels(short_lbl, fontsize=7.0)
    axC.set_xlabel("Pearson r with Activation-Related Connectivity")
    axC.set_xlim(-0.30, 0.34)
    axC.set_title("C. Item-Level Clinical Profile (Descriptive; FDR p≥0.12)")
    axC.legend(loc="lower right", fontsize=7.0)
    pos_c = axC.get_position()
    axC.set_position([pos_c.x0 + 0.088, pos_c.y0, pos_c.width - 0.088, pos_c.height])

    # Panel D: Domain summary + post hoc comparison
    axD = fig.add_subplot(gs[1, 1])
    dm = dom_df.sort_values("mean_r_T2_OOF", ascending=True)
    yp_dm = np.arange(len(dm))
    axD.barh(yp_dm, dm["mean_r_T2_OOF"], color=["#D55E00" if v > 0 else "#0072B2" for v in dm["mean_r_T2_OOF"]],
             alpha=0.86, height=0.64, label="Mean r (OOF N=98)")
    axD.scatter(dm["mean_r_LCGO_B1"], yp_dm, color="#111111", marker="D", s=34, zorder=5, label="Mean r (LCGO)")
    axD.axvline(0, color="black", lw=0.8)
    axD.set_yticks(yp_dm); axD.set_yticklabels([f"{r.domain} (k={r.n_items})" for r in dm.itertuples()], fontsize=8.0)
    axD.set_xlim(-0.17, 0.29)
    axD.set_xlabel("Mean Item-Level Correlation r")
    axD.set_title("D. Clinical Domains & Post Hoc Comparison")
    axD.legend(loc="upper left", fontsize=7.1)
    note_d = (
        "Post hoc clinical models (OOF N=98):\n"
        "• Activation–Retardation: r=+0.396 (p=0.0001)\n"
        "• Manic–Depressive contrast: r=+0.284 (Δp=0.104)\n"
        "• Overall Symptom Burden: r=+0.239 (Δp=0.021)\n"
        "YMRS-adj. BPRS 16+18: r=−0.217 (p=0.032)"
    )
    axD.text(0.98, 0.04, note_d, transform=axD.transAxes, ha="right", va="bottom",
             fontsize=7.9, bbox=dict(boxstyle="round,pad=0.38", fc="#F8F9FA", ec="#CCCCCC", alpha=0.95))

    out = os.path.join(FIG_DIR, "Figure3_functional_activation_and_within_dx.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_figure4():
    """SIGNATURE FIGURE 4: Shared N=71 (+101 HC) 2D Space (Vertex CT+SA x rsFC) w/ 95% Boot Ellipses."""
    from matplotlib.patches import Ellipse
    coords = pd.read_csv(os.path.join(REV_DIR, "p1_lcgo_2d_coords_n172.csv"))
    vl = pd.read_csv(os.path.join(VX_DIR, "vertex_sbm_lcgo_scores_n265.csv"))
    sc = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))

    coords = coords.merge(vl[["participant_id", "Vertex_LCGO_Diff_z"]], on="participant_id", how="left")
    m172 = coords.dropna(subset=["Vertex_LCGO_Diff_z", "LCGO_rsFC_Clin8_Act_z"]).copy()

    fig = plt.figure(figsize=(17.6, 6.0), facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.24, 1.06, 1.24], wspace=0.31,
                           left=0.055, right=0.97, top=0.91, bottom=0.13)

    # --- Panel A: Shared N=71 (+101 HC) 2D Scatter with 95% Bootstrap Confidence Ellipses ---
    axA = fig.add_subplot(gs[0, 0])
    hc = m172[m172["scid_group5"] == "CONTROL"]
    axA.scatter(hc["Vertex_LCGO_Diff_z"], hc["LCGO_rsFC_Clin8_Act_z"], c="#C7CCD1", s=20, alpha=0.45,
                edgecolors="none", label="HC (n=101, projected)", zorder=1)
    rng_el = np.random.default_rng(42)
    chi2_95 = 5.9914645
    for g in ["ADHD", "BP-only", "BP+ADHD"]:
        sub = m172[m172["scid_group5"] == g]
        xv, yv = sub["Vertex_LCGO_Diff_z"].to_numpy(), sub["LCGO_rsFC_Clin8_Act_z"].to_numpy()
        if g != "BP+ADHD":
            axA.scatter(xv, yv, c=GROUP5_COLORS[g], s=42, marker="o", alpha=0.78,
                        edgecolors="white", lw=0.6, label=f"{GROUP5_DISP[g]} (n={len(sub)})", zorder=3)
        else:
            sc_cur = sub[sub["scid_adhd_status"] == "Current"]
            sc_pst = sub[sub["scid_adhd_status"] == "Past"]
            axA.scatter(sc_cur["Vertex_LCGO_Diff_z"], sc_cur["LCGO_rsFC_Clin8_Act_z"],
                        c=GROUP5_COLORS[g], s=68, marker="D", alpha=0.90,
                        edgecolors="white", lw=0.7, label=f"BD+ADHD Current (n={len(sc_cur)})", zorder=4)
            axA.scatter(sc_pst["Vertex_LCGO_Diff_z"], sc_pst["LCGO_rsFC_Clin8_Act_z"],
                        facecolors="white", edgecolors=GROUP5_COLORS[g], s=66, marker="D", lw=1.7,
                        label=f"BD+ADHD Past (n={len(sc_pst)})", zorder=4)
        n_g = len(xv)
        bm = np.empty((2000, 2))
        for b in range(2000):
            ii = rng_el.integers(0, n_g, size=n_g)
            bm[b, 0] = xv[ii].mean()
            bm[b, 1] = yv[ii].mean()
        cov = np.cov(bm.T)
        evals, evecs = np.linalg.eigh(cov)
        order = evals.argsort()[::-1]
        evals, evecs = evals[order], evecs[:, order]
        ang = np.degrees(np.arctan2(*evecs[:, 0][::-1]))
        w_el, h_el = 2.0 * np.sqrt(chi2_95 * evals)
        mx, my = xv.mean(), yv.mean()
        ell = Ellipse((mx, my), width=w_el, height=h_el, angle=ang,
                      facecolor=GROUP5_COLORS[g], edgecolor=GROUP5_COLORS[g],
                      alpha=0.14, lw=1.3, ls="-", zorder=2)
        axA.add_patch(ell)
        axA.scatter([mx], [my], s=115, marker="o" if g != "BP+ADHD" else "D",
                    color=GROUP5_COLORS[g], edgecolors="black", linewidths=1.5, zorder=6)

    pts = {g: (m172.loc[m172["scid_group5"] == g, "Vertex_LCGO_Diff_z"].mean(),
               m172.loc[m172["scid_group5"] == g, "LCGO_rsFC_Clin8_Act_z"].mean()) for g in ["ADHD", "BP-only", "BP+ADHD"]}
    axA.plot([pts["ADHD"][0], pts["BP-only"][0]], [pts["ADHD"][1], pts["BP-only"][1]], color="#333333", ls="--", lw=1.0, zorder=2)
    axA.plot([pts["ADHD"][0], pts["BP+ADHD"][0]], [pts["ADHD"][1], pts["BP+ADHD"][1]], color="#D55E00", ls=":", lw=1.1, zorder=2)
    axA.plot([pts["BP-only"][0], pts["BP+ADHD"][0]], [pts["BP-only"][1], pts["BP+ADHD"][1]], color="#D55E00", ls=":", lw=1.1, zorder=2)
    axA.axhline(0, color="#AAAAAA", lw=0.7); axA.axvline(0, color="#AAAAAA", lw=0.7)
    ov71 = m172[m172["scid_group5"].isin(["ADHD", "BP-only", "BP+ADHD"])]
    r71, p71 = stats.pearsonr(ov71["Vertex_LCGO_Diff_z"], ov71["LCGO_rsFC_Clin8_Act_z"])
    z_r = np.arctanh(r71); se_z = 1.0 / np.sqrt(len(ov71) - 3)
    ci_lo, ci_hi = float(np.tanh(z_r - 1.959964 * se_z)), float(np.tanh(z_r + 1.959964 * se_z))
    axA.text(0.03, 0.96, f"ADHD+BD (N=71):\nr = {r71:+.3f}, p = {p71:.3f}\n95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}]",
             transform=axA.transAxes, ha="left", va="top", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.92))
    axA.set_xlabel("X: Vertex CT+SA Differentiation (LCGO z)\n← ADHD pole          BD-only pole →")
    axA.set_ylabel("Y: Activation-Related Connectivity (LCGO z)\n← Lower / Retarded      Higher / Activated →")
    axA.set_title("A. Shared N=71 (+101 HC) Space & 95% Boot Ellipses")
    axA.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # --- Panel B: Shared N=71 Vertex CT+SA & Full N=199 Functional Activation LCGO Means ---
    gsB = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.50)
    rng_ci = np.random.default_rng(42)
    def boot_ci(vals):
        bs = [rng_ci.choice(vals, len(vals), replace=True).mean() for _ in range(2000)]
        return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    axB1 = fig.add_subplot(gsB[0, 0])
    gord1 = ["ADHD", "BP+ADHD", "BP-only", "CONTROL"]
    mus1, los1, his1, ns1 = [], [], [], []
    for g in gord1:
        v = m172.loc[m172["scid_group5"] == g, "Vertex_LCGO_Diff_z"].to_numpy()
        mu, lo, hi = boot_ci(v)
        mus1.append(mu); los1.append(mu - lo); his1.append(hi - mu); ns1.append(len(v))
    x1 = np.arange(len(gord1))
    axB1.bar(x1, mus1, color=[GROUP5_COLORS[g] for g in gord1], alpha=0.85, width=0.58, edgecolor="white")
    axB1.errorbar(x1, mus1, yerr=[los1, his1], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=3)
    c_m = m172.loc[(m172["scid_group5"] == "BP+ADHD") & (m172["scid_adhd_status"] == "Current"), "Vertex_LCGO_Diff_z"].mean()
    p_m = m172.loc[(m172["scid_group5"] == "BP+ADHD") & (m172["scid_adhd_status"] == "Past"), "Vertex_LCGO_Diff_z"].mean()
    full_t1_vals = vl.loc[vl["scid_group5"] == "BP+ADHD", "Vertex_LCGO_Diff_z"].dropna()
    full_t1_n = int(len(full_t1_vals))
    full_t1_mean = float(full_t1_vals.mean())
    axB1.scatter(1 - 0.13, c_m, color="black", marker="^", s=34, zorder=6, label="Current (n=9)")
    axB1.scatter(1 + 0.13, p_m, color="white", edgecolors="black", marker="s", s=32, zorder=6, label="Past (n=3)")
    axB1.plot([1 - 0.24, 1 + 0.24], [full_t1_mean, full_t1_mean], color="#900C3F", ls="--", lw=1.1, zorder=6)
    axB1.scatter([1], [full_t1_mean], facecolors="none", edgecolors="#900C3F", marker="o", s=58, linewidths=1.7,
                 zorder=7, label=f"Full T1w (n={full_t1_n}: {full_t1_mean:+.3f})")
    axB1.axhline(0, color="black", lw=0.7)
    axB1.set_xticks(x1); axB1.set_xticklabels([f"{GROUP5_DISP[g]}\n({n})" for g, n in zip(gord1, ns1)], fontsize=7.5)
    axB1.set_ylim(-1.02, 0.94); axB1.set_ylabel("LCGO z-score")
    axB1.set_title("B1. Vertex CT+SA Morph. (Shared N=71; p_cv=0.0008)", fontsize=8.4)
    axB1.legend(loc="lower right", fontsize=6.1, ncol=1, handletextpad=0.4, borderaxespad=0.3,
                frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    axB2 = fig.add_subplot(gsB[1, 0])
    gord2 = ["SCHZ", "ADHD", "BP-only", "CONTROL", "BP+ADHD"]
    mus2, los2, his2, ns2 = [], [], [], []
    for g in gord2:
        v = coords.loc[coords["scid_group5"] == g, "LCGO_rsFC_Clin8_Act_z"].dropna().to_numpy()
        mu, lo, hi = boot_ci(v)
        mus2.append(mu); los2.append(mu - lo); his2.append(hi - mu); ns2.append(len(v))
    x2 = np.arange(len(gord2))
    axB2.bar(x2, mus2, color=[GROUP5_COLORS[g] for g in gord2], alpha=0.85, width=0.58, edgecolor="white")
    axB2.errorbar(x2, mus2, yerr=[los2, his2], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=3)
    c_f = m172.loc[(m172["scid_group5"] == "BP+ADHD") & (m172["scid_adhd_status"] == "Current"), "LCGO_rsFC_Clin8_Act_z"].mean()
    p_f = m172.loc[(m172["scid_group5"] == "BP+ADHD") & (m172["scid_adhd_status"] == "Past"), "LCGO_rsFC_Clin8_Act_z"].mean()
    axB2.scatter(4 - 0.13, c_f, color="black", marker="^", s=34, zorder=6)
    axB2.scatter(4 + 0.13, p_f, color="white", edgecolors="black", marker="s", s=32, zorder=6)
    axB2.axhline(0, color="black", lw=0.7)
    axB2.set_xticks(x2); axB2.set_xticklabels([f"{GROUP5_DISP[g]}\n({n})" for g, n in zip(gord2, ns2)], fontsize=7.5)
    axB2.set_ylim(-0.90, 1.00); axB2.set_ylabel("LCGO z-score")
    axB2.set_title("B2. Activation-Rel. rsFC (N=199; p_cv=0.025)", fontsize=8.6)

    # --- Panel C: Multi-Level Profile Synthesis on Identical Shared Cohort (N=71) ---
    axC = fig.add_subplot(gs[0, 2])
    sc3 = sc[sc["participant_id"].isin(ov71["participant_id"])].copy()
    adhd_cols = ["adult_attention", "adult_hyperactivity", "asrs_score"]
    aff_cols = ["ymrs_score", "hamd_17", "bprs_mania", "bis_total"]
    for cols_u, cname in [(adhd_cols, "comp_adhd"), (aff_cols, "comp_aff")]:
        zs = []
        for c in cols_u:
            v = sc3[c].to_numpy(dtype=float)
            zs.append((v - np.nanmean(v)) / (np.nanstd(v) + 1e-12))
        sc3[cname] = np.nanmean(np.column_stack(zs), axis=1)

    levels = ["ADHD\nSymptoms", "Affective &\nImpulsive", "Vertex\nMorph.", "Act.-Rel.\nrsFC"]
    xl = np.arange(len(levels))
    offsets = {"ADHD": -0.18, "BP-only": 0.0, "BP+ADHD": +0.18}
    markers = {"ADHD": "o", "BP-only": "s", "BP+ADHD": "D"}
    for g in ["ADHD", "BP-only", "BP+ADHD"]:
        vals_l = [
            sc3.loc[sc3["scid_group5"] == g, "comp_adhd"].dropna().to_numpy(),
            sc3.loc[sc3["scid_group5"] == g, "comp_aff"].dropna().to_numpy(),
            ov71.loc[ov71["scid_group5"] == g, "Vertex_LCGO_Diff_z"].to_numpy(),
            ov71.loc[ov71["scid_group5"] == g, "LCGO_rsFC_Clin8_Act_z"].to_numpy(),
        ]
        mus = [v.mean() for v in vals_l]
        ses = [v.std(ddof=1) / np.sqrt(len(v)) for v in vals_l]
        axC.plot(xl + offsets[g], mus, color=GROUP5_COLORS[g], lw=1.6, alpha=0.65, ls="-", zorder=2)
        axC.errorbar(xl + offsets[g], mus, yerr=ses, fmt=markers[g], color=GROUP5_COLORS[g],
                     markersize=8.2 if g != "BP+ADHD" else 9.0, markeredgecolor="black", markeredgewidth=0.9,
                     ecolor=GROUP5_COLORS[g], elinewidth=1.8, capsize=3.2, label=GROUP5_DISP[g], zorder=4)
    axC.axhline(0, color="#888888", lw=0.8, ls="--")
    axC.set_xticks(xl); axC.set_xticklabels(levels, fontsize=8.0)
    axC.set_ylim(-0.92, 0.92)
    axC.set_ylabel("Standardized Group Mean (± 1 SE)")
    axC.set_title("C. Multi-Level Profile Across ADHD and BD (N=71)")
    axC.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    out = os.path.join(FIG_DIR, "Figure4_comorbid_2d_space_and_profile.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    print("ALL 4 CLEAN SUBMISSION FIGURES GENERATED.")
