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
    """Figure 2: Primary Vertex-Wise fsaverage5 CT+SA BSR Maps + MIND Degree Replication."""
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    roi68 = list(md_npz["roi_68_labels"])
    assets, _ = u11.load_sub10159_surf_assets(roi68)

    vx_npz = np.load(os.path.join(VX_DIR, "fsaverage5_ct_sa_fwhm10.npz"), allow_pickle=True)
    vx_bsr = np.load(os.path.join(VX_DIR, "vertex_sbm_diag_bsr.npz"))
    pk_df = pd.read_csv(os.path.join(VX_DIR, "vertex_sbm_aparc_bsr_summary.csv"))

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

    bsr_r5 = np.load(os.path.join(REV_DIR, "r5_signonly_bsr.npz"))
    md_vec = np.array(bsr_r5["MIND_Deg68_bsr_X"][:68])

    fig = plt.figure(figsize=(17.8, 10.2), facecolor="white")
    gs = gridspec.GridSpec(3, 5, width_ratios=[1, 1, 1, 1, 1.78], hspace=0.28, wspace=0.06,
                           left=0.032, right=0.975, top=0.935, bottom=0.08)

    views = [("lh", "lateral", "L Lateral"), ("lh", "medial", "L Medial"),
             ("rh", "medial", "R Medial"), ("rh", "lateral", "R Lateral")]
    vx_rows = [
        ("Cortical Thickness\n(Vertex CT+SA LV1)", bsr_ct, 5.0),
        ("Surface Area\n(Vertex CT+SA LV1)", bsr_sa, 5.0),
    ]
    for ri, (rtitle, bvec, vmax) in enumerate(vx_rows):
        for ci, (hemi, view, vlab) in enumerate(views):
            ax = fig.add_subplot(gs[ri, ci], projection="3d")
            plotting.plot_surf_stat_map(
                fs5_meshes[hemi], expand_fs5(bvec, hemi),
                hemi="left" if hemi == "lh" else "right",
                view=view, bg_map=fs5_sulcs[hemi], bg_on_data=True, darkness=0.45,
                cmap="RdBu_r", vmin=-vmax, vmax=vmax, threshold=1.96, colorbar=False, axes=ax,
            )
            if ri == 0:
                ax.set_title(vlab, fontsize=9.2, pad=-4)
            if ci == 0:
                ax.text2D(-0.08, 0.5, rtitle, transform=ax.transAxes, rotation=90,
                          ha="center", va="center", fontsize=8.4, fontweight="bold")

    # Row 2: MIND Nodal Degree parcel replication (DK-68)
    for ci, (hemi, view, _) in enumerate(views):
        ax = fig.add_subplot(gs[2, ci], projection="3d")
        stat_v = u11.roi_vec_to_vertex_map(md_vec, roi68, assets[hemi])
        plotting.plot_surf_stat_map(
            assets[hemi]["mesh"], stat_v, hemi="left" if hemi == "lh" else "right",
            view=view, bg_map=assets[hemi]["sulc"], bg_on_data=True, darkness=0.45,
            cmap="RdBu_r", vmin=-4.3, vmax=4.3, threshold=1.96, colorbar=False, axes=ax,
        )
        if ci == 0:
            ax.text2D(-0.08, 0.5, "MIND Nodal Degree\n(r=+0.281, p=0.0084,\nq_45=0.054, q_125=0.105)",
                      transform=ax.transAxes, rotation=90,
                      ha="center", va="center", fontsize=8.2, fontweight="bold")

    ax_bar = fig.add_subplot(gs[0:2, 4])
    top_ct = pk_df[pk_df["Metric"] == "CT"].copy()
    top_ct["abs_pk"] = top_ct["Peak_BSR"].abs()
    top_ct = top_ct.sort_values("abs_pk", ascending=False).head(7)
    top_sa = pk_df[pk_df["Metric"] == "SA"].copy()
    top_sa["abs_pk"] = top_sa["Peak_BSR"].abs()
    top_sa = top_sa.sort_values("abs_pk", ascending=False).head(7)
    top14 = pd.concat([top_ct, top_sa], ignore_index=True).sort_values("Peak_BSR", ascending=True)
    lbls_m = [f"{r.Metric}: {r.Hemi} {DK_NAMES.get(r.Region, r.Region)}" for r in top14.itertuples()]
    vals_m = top14["Peak_BSR"].to_numpy(float)
    yp = np.arange(len(vals_m))
    ax_bar.barh(yp, vals_m, color=["#C0392B" if v > 0 else "#2471A3" for v in vals_m], alpha=0.9, height=0.72)
    ax_bar.axvline(0, color="black", lw=0.8)
    ax_bar.axvline(1.96, color="#666666", lw=0.8, ls="--")
    ax_bar.axvline(-1.96, color="#666666", lw=0.8, ls="--")
    ax_bar.set_yticks(yp); ax_bar.set_yticklabels(lbls_m, fontsize=8.4)
    ax_bar.set_xlim(-7.1, 7.6)
    ax_bar.set_xlabel("Peak Vertex BSR (dashed: ±1.96)\n(Blue: thinner in BD | Red: smaller SA in ADHD)")
    ax_bar.set_title("Top Vertex CT & SA Peaks (aparc)\n(r=+0.413, p_Holm=0.0004)", fontsize=8.5, pad=6)
    pos_b = ax_bar.get_position()
    ax_bar.set_position([pos_b.x0 + 0.088, pos_b.y0 + 0.02, pos_b.width - 0.088, pos_b.height - 0.035])

    ax_md = fig.add_subplot(gs[2, 4])
    ord_d = np.argsort(np.abs(md_vec))[::-1][:8][::-1]
    lbls_d = [format_dk_roi(roi68[i]) for i in ord_d]
    vals_d = md_vec[ord_d]
    yp_d = np.arange(len(vals_d))
    ax_md.barh(yp_d, vals_d, color=["#C0392B" if v > 0 else "#2471A3" for v in vals_d], alpha=0.9, height=0.70)
    ax_md.axvline(0, color="black", lw=0.8)
    ax_md.axvline(1.96, color="#666666", lw=0.8, ls="--")
    ax_md.set_yticks(yp_d); ax_md.set_yticklabels(lbls_d, fontsize=8.4)
    ax_md.set_xlabel("BSR (+: lower MIND degree in ADHD; dashed: +1.96)")
    ax_md.set_title("Top MIND Nodal Degree Hubs\n(r=+0.281, p=0.0084, q_45=0.054, q_125=0.105)", fontsize=8.3, pad=5)
    pos_d = ax_md.get_position()
    ax_md.set_position([pos_d.x0 + 0.088, pos_d.y0, pos_d.width - 0.088, pos_d.height - 0.022])

    cax = fig.add_axes([0.14, 0.044, 0.44, 0.018])
    sm_obj = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-5.0, vmax=5.0))
    sm_obj.set_array([])
    cb = fig.colorbar(sm_obj, cax=cax, orientation="horizontal")
    cb.set_label("Bootstrap Ratio (threshold |BSR| ≥ 1.96; Blue = BD pole thinner/lower, Red = ADHD pole smaller/lower)", fontsize=7.9)

    out = os.path.join(FIG_DIR, "Figure2_structural_differentiation.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_figure3():
    """Figure 3: Functional Activation Network + Block 1 Within-Diagnosis Preservation + Block 4 Items & Hypotheses."""
    net_short = ["Vis", "SomMot", "DorsAttn", "SalVA", "Limbic", "Cont", "Default", "Subcort"]
    wb_df = pd.read_csv(os.path.join(REV_DIR, "r2_func_within_between.csv"))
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

    fig = plt.figure(figsize=(17.0, 10.2), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.15], width_ratios=[1.02, 1.22],
                           hspace=0.40, wspace=0.40, left=0.07, right=0.96, top=0.925, bottom=0.09)

    # Panel A: 8x8 network BSR matrix (exact LV1 sign-only stratified bootstrap)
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
    axA.set_title("A. 8×8 Network Connectivity BSR\n(N=98; r=+0.340, p_Holm=0.0032, q_45=0.036, q_125=0.067)", fontsize=8.8, pad=6)

    # Panel B: BLOCK 1 Within-Diagnosis Covariance & OOF Correlations!
    gsB = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.30, 1.0], hspace=0.52)
    axB_top = fig.add_subplot(gsB[0, 0])
    w_pct = float(wb_df[(wb_df["analysis"] == "Exact_SXY_decomp_full") & (wb_df["subset"] == "Within_4grp")]["cov_pct"].iloc[0])
    b_pct = float(wb_df[(wb_df["analysis"] == "Exact_SXY_decomp_full") & (wb_df["subset"] == "Between_4grp")]["cov_pct"].iloc[0])
    axB_top.barh([0], [w_pct], color="#2E86AB", height=0.58, label=f"Within-diagnosis ({w_pct:.1f}%)")
    axB_top.barh([0], [b_pct], left=[w_pct], color="#E07A5F", height=0.58, label=f"Between-diagnosis ({b_pct:.1f}%)")
    axB_top.text(w_pct/2, 0, f"Within: {w_pct:.1f}% (df=94)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
    axB_top.text(w_pct + b_pct/2, 0, f"{b_pct:.1f}% (df=3)", ha="center", va="center", color="white", fontsize=7.4, fontweight="bold")
    axB_top.set_xlim(0, 100); axB_top.set_yticks([])
    axB_top.set_xlabel("Share of Total Cross-Covariance (%)")
    axB_top.set_title(f"B. Within- vs. Between-Diagnosis Preservation (|cos u|={wd_r5['cos_u']:.3f}, |cos v|={wd_r5['cos_v']:.3f})")
    axB_top.spines["left"].set_visible(False)

    axB = fig.add_subplot(gsB[1, 0])
    t2_wb = wb_df[wb_df["analysis"] == "T2_Clin8_OOF"].set_index("subset")
    wd_cv = float(wd_r5["cv_r_200"])
    bars_spec = [
        ("Full clinical (N=98)", float(t2_wb.loc["Full_clinical_N98", "r"]), "#1F77B4", "p=0.0005"),
        ("4-group demeaned (N=98)", float(t2_wb.loc["Pooled_within_4grp_demeaned", "r"]), "#2E86AB", "p=0.0036"),
        ("Within-dx retrained CV", wd_cv, "#1B9E77", f"p={wd_r5['p_cv_matched200']:.3f}"),
        ("ADHD+BD demeaned (N=71)", float(t2_wb.loc["ADHD_BD_N71_demeaned", "r"]), "#6C8EBF", "p=0.114"),
        ("SCHZ (n=27)", float(t2_wb.loc["Within_SCHZ", "r"]), GROUP5_COLORS["SCHZ"], "p=0.0047"),
        ("BD+ADHD (n=12)", float(t2_wb.loc["Within_BP+ADHD", "r"]), GROUP5_COLORS["BP+ADHD"], "p=0.134"),
        ("ADHD-only (n=34)", float(t2_wb.loc["Within_ADHD", "r"]), GROUP5_COLORS["ADHD"], "p=0.157"),
        ("BD-only (n=25)", float(t2_wb.loc["Within_BP-only", "r"]), GROUP5_COLORS["BP-only"], "p=0.579"),
    ][::-1]
    yb = np.arange(len(bars_spec))
    axB.barh(yb, [x[1] for x in bars_spec], color=[x[2] for x in bars_spec], alpha=0.88, height=0.66)
    for yi, (_, rv, _, pt) in enumerate(bars_spec):
        axB.text(max(rv, 0) + 0.012, yi, f"{rv:+.3f} ({pt})", va="center", ha="left", fontsize=6.9)
    axB.axvline(0, color="black", lw=0.8)
    axB.set_yticks(yb); axB.set_yticklabels([x[0] for x in bars_spec], fontsize=7.8)
    axB.set_xlim(-0.02, 0.72)
    axB.set_xlabel("Brain–Clinical Correlation (r)")

    # Panel C: Item-level profile with clean human labels
    axC = fig.add_subplot(gs[1, 0])
    it_s = it_df.sort_values("r_T2_OOF", ascending=False)
    sel_it = pd.concat([it_s.head(12), it_s.tail(5)], axis=0).iloc[::-1]
    yp_i = np.arange(len(sel_it))
    def clean_item(row):
        sc_n = row.scale.replace("HAM-D 17", "HAM-D")
        it_s = str(row.item)
        num = it_s.replace("ymrs", "").replace("hamilton", "").replace("bprs", "").upper()
        desc = str(row.description).split(".", 1)[-1].strip()
        desc = (desc.replace("Gential Symtoms", "Genital Symptoms")
                    .replace("Language - Thought Disorder", "Language/Thought Dis.")
                    .replace("Disruptive - Aggressive Behavior", "Disruptive/Aggressive")
                    .replace("Increased Motor Activity-Energy", "Motor Activity–Energy"))
        return f"{sc_n} {num}: {desc}"
    short_lbl = [clean_item(r) for r in sel_it.itertuples()]
    axC.barh(yp_i, sel_it["r_T2_OOF"], color=["#D55E00" if v > 0 else "#0072B2" for v in sel_it["r_T2_OOF"]],
             alpha=0.84, height=0.68, label="OOF score (N=98)")
    axC.scatter(sel_it["r_LCGO_B1"], yp_i, color="#111111", marker="D", s=24, zorder=5, label="LCGO (BD+ADHD unseen)")
    axC.axvline(0, color="black", lw=0.8)
    axC.set_yticks(yp_i); axC.set_yticklabels(short_lbl, fontsize=7.0)
    axC.set_xlabel("Pearson r with Functional Activation Score")
    axC.set_xlim(-0.30, 0.34)
    axC.set_title("C. Item-Level Clinical Profile (Descriptive; FDR p≥0.12)")
    axC.legend(loc="lower right", fontsize=7.1)
    pos_c = axC.get_position()
    axC.set_position([pos_c.x0 + 0.088, pos_c.y0, pos_c.width - 0.088, pos_c.height])

    # Panel D: Domain summary + Block 4 post hoc hypothesis comparison inset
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
    axD.set_title("D. Clinical Domains & Post Hoc Model Comparison")
    axD.legend(loc="upper left", fontsize=7.1)
    note_d = (
        "Post hoc clinical models (OOF N=98):\n"
        "• Activation–Retardation composite: r=+0.396 (p=0.0001)\n"
        "• Manic–Depressive contrast: r=+0.284 (Δp=0.104)\n"
        "• Overall Symptom Burden: r=+0.239 (Δp=0.021)\n"
        "YMRS-adj. BPRS 16+18: r=−0.217 (p=0.032)"
    )
    axD.text(0.98, 0.04, note_d, transform=axD.transAxes, ha="right", va="bottom",
             fontsize=8.0, bbox=dict(boxstyle="round,pad=0.38", fc="#F8F9FA", ec="#CCCCCC", alpha=0.95))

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
