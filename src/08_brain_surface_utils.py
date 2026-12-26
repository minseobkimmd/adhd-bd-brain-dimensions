"""Step 11 (Unified Framework): Generate 4 publication-grade 300-DPI figures including:
  - figU1_master_3tier_heatmap.png      : 3-Tier x 5-Modality CV r master grid (LV1 & LV2)
  - figU2_psychopathology_and_groups.png: Loadings & 5-group SCID violin plots for top GOLD LVs
  - figU3_cortical_surface_maps.png     : True 3D inflated cortical surface BSR maps (CT, SA, MIND Degree)
  - figU4_connectome_glass_brains.png   : 3D glass-brain connectomes (rs-fMRI FC & MIND Edges)
"""
from __future__ import annotations

import sys as _sys
import os as _os
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from nilearn import plotting

warnings.filterwarnings("ignore")

# BASE_DIR imported from paths.py
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
U_DIR = os.path.join(BASE_DIR, "analysis", "unified")
U_DATA = os.path.join(U_DIR, "data")
U_FIGS = os.path.join(U_DIR, "figures")
SUB_SURF = os.path.join(BASE_DIR, "freesurfer", "sub-10159")

MOD_ORDER = ["rsFC_Net36", "rsFC_Par6216", "Morph_150", "MIND_Deg68", "MIND_Edge2278"]
MOD_LABELS = ["rs-fMRI\nNet (36)", "rs-fMRI\nParcel (6216)", "Morphometry\nCT+SA+Sub (150)", "MIND\nDegree (68)", "MIND\nEdges (2278)"]
CFG_ORDER = [
    "T1_Core4_All", "T1_Core4_Clin", "T1_AB2_HAB", "T1_AB2_AB", "T1_Ext7_All",
    "T2_Clin8", "T2_AB6",
    "T3_Clin16", "T3_AB14",
]
CFG_LABELS = [
    "T1: Core 4 Dx (All, HC=0)",
    "T1: Core 4 Dx (Clinical)",
    "T1: [ADHD, BP] (HC+AB, HC=0)",
    "T1: [ADHD, BP] (AB only)",
    "T1: Ext. 7 Dx (All, HC=0)",
    "T2: Clinician 8 (Clinical)",
    "T2: Clinician 6 (ADHD+BP)",
    "T3: Clin 8 + Self-Rep 8 (Clin)",
    "T3: Clin 6 + Self-Rep 8 (AB)",
]

GROUP5_ORDER = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]
GROUP5_SHORT = ["HC", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]
GROUP5_COLORS = {
    "CONTROL": "#7F8C8D",
    "ADHD": "#0072B2",
    "BP-only": "#E69F00",
    "BP+ADHD": "#D55E00",
    "SCHZ": "#7B4EA3",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})


def load_sub10159_surf_assets(roi_68_labels: list[str]):
    # Load talairach.xfm
    lines = open(os.path.join(SUB_SURF, "mri", "transforms", "talairach.xfm")).read().splitlines()
    idx = [i for i, l in enumerate(lines) if "Linear_Transform" in l][0]
    xfm = np.vstack([[list(map(float, lines[idx + 1 + k].rstrip(";").split())) for k in range(3)], [0, 0, 0, 1]])

    assets = {}
    centroids = np.zeros((68, 3), dtype=float)
    roi_to_idx = {lab: i for i, lab in enumerate(roi_68_labels)}

    for hemi, pref in [("lh", "L"), ("rh", "R")]:
        infl_c, infl_f = nib.freesurfer.read_geometry(os.path.join(SUB_SURF, "surf", f"{hemi}.inflated"))
        pial_c, _ = nib.freesurfer.read_geometry(os.path.join(SUB_SURF, "surf", f"{hemi}.pial"))
        sulc = nib.freesurfer.read_morph_data(os.path.join(SUB_SURF, "surf", f"{hemi}.sulc"))
        lab, _, names = nib.freesurfer.read_annot(os.path.join(SUB_SURF, "label", f"{hemi}.aparc.annot"))
        name_strs = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names]

        # Transform pial coords to MNI approx via talairach.xfm
        pial_mni = (np.hstack([pial_c, np.ones((len(pial_c), 1))]) @ xfm.T)[:, :3]
        for li, nm in enumerate(name_strs):
            key = f"{pref}_{nm}"
            if key in roi_to_idx:
                vmask = lab == li
                centroids[roi_to_idx[key]] = pial_mni[vmask].mean(axis=0)

        assets[hemi] = {
            "mesh": (infl_c, infl_f),
            "sulc": sulc,
            "lab": lab,
            "names": name_strs,
            "pref": pref,
        }
    return assets, centroids


def roi_vec_to_vertex_map(vec68: np.ndarray, roi_68_labels: list[str], h_asset: dict) -> np.ndarray:
    roi_to_val = {lab: float(vec68[i]) for i, lab in enumerate(roi_68_labels)}
    out = np.zeros(len(h_asset["lab"]), dtype=float)
    pref = h_asset["pref"]
    for li, nm in enumerate(h_asset["names"]):
        key = f"{pref}_{nm}"
        if key in roi_to_val:
            out[h_asset["lab"] == li] = roi_to_val[key]
    return out


def add_sig_bracket(ax, x1, x2, y, h, text, fontsize=6.6):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.85, c="#222222")
    ax.text((x1 + x2) / 2, y + h * 1.12, text, ha="center", va="bottom", fontsize=fontsize, color="#222222")


def make_figU1(bench_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.8), sharey=True)
    plt.subplots_adjust(left=0.22, right=0.92, top=0.83, bottom=0.14, wspace=0.12)

    for ax, lv in zip(axes, ["LV1", "LV2"]):
        mat = np.full((len(CFG_ORDER), len(MOD_ORDER)), np.nan)
        pp_mat = np.full_like(mat, np.nan)
        cp_mat = np.full_like(mat, np.nan)
        for ri, cfg in enumerate(CFG_ORDER):
            for ci, mod in enumerate(MOD_ORDER):
                sub = bench_df[(bench_df["config"] == cfg) & (bench_df["modality"] == mod) & (bench_df["LV"] == lv)]
                if len(sub) > 0:
                    mat[ri, ci] = sub["cv_mean_r"].iloc[0]
                    pp_mat[ri, ci] = sub["p_perm"].iloc[0]
                    cp_mat[ri, ci] = sub["cv_p_perm"].iloc[0]

        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.35, vmax=0.40, aspect="auto")
        for ri in range(len(CFG_ORDER)):
            for ci in range(len(MOD_ORDER)):
                v = mat[ri, ci]
                if not np.isfinite(v):
                    continue
                pp, cp = pp_mat[ri, ci], cp_mat[ri, ci]
                star = "**" if (pp < 0.05 and cp < 0.05) else ("*" if pp < 0.05 else "")
                txt = f"{v:+.2f}{star}\n({cp:.2f})" if star else f"{v:+.2f}"
                tcol = "white" if abs(v) > 0.24 else "#111111"
                ax.text(ci, ri, txt, ha="center", va="center", fontsize=7.6,
                        color=tcol, fontweight="bold" if star == "**" else "normal")

        # Horizontal tier dividers
        ax.axhline(4.5, color="#111111", lw=1.8)
        ax.axhline(6.5, color="#111111", lw=1.8)
        ax.set_xticks(range(len(MOD_ORDER)))
        ax.set_xticklabels(MOD_LABELS, fontsize=8.3)
        ax.set_title(f"{lv} — Out-of-Sample 40×5 CV Correlation (r)", pad=10, fontsize=11.0)
        if lv == "LV1":
            ax.set_yticks(range(len(CFG_ORDER)))
            ax.set_yticklabels(CFG_LABELS, fontsize=8.5)

    cax = fig.add_axes([0.935, 0.20, 0.016, 0.56])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Out-of-sample CV r (ComBat inside folds)", fontsize=8.8)

    fig.text(0.54, 0.035, "** GOLD: p_perm < 0.05 AND CV p_perm < 0.05 (value in parentheses = CV p)    |    * p_perm < 0.05 only    |    ComBat + bio/QC OLS strictly inside train folds",
             ha="center", fontsize=8.3, color="#333333")
    fig.suptitle("Figure U1. Unified 3-Tier × 5-Modality Transdiagnostic PLSC Benchmark (ComBat Harmonized)",
                 fontsize=13.0, fontweight="bold", y=0.94)
    out = os.path.join(U_FIGS, "figU1_master_3tier_heatmap.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved:", out)


def make_figU2(res_all: dict):
    bench_df = res_all["bench_df"]
    stored = res_all["stored"]
    pair_df = res_all["pair_df"]
    sc_df = pd.read_csv(os.path.join(DATA_DIR, "structural_cohort.csv"))
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    st_npz = np.load(os.path.join(DATA_DIR, "structural_features.npz"), allow_pickle=True)
    df_st = sc_df.set_index("participant_id").loc[list(st_npz["participant_ids"])].reset_index()
    df_fc = sc_df.set_index("participant_id").loc[list(fc_npz["participant_ids"])].reset_index()

    # Curate 4 diverse spotlight GOLD LVs spanning Tier 1, Tier 2, Tier 3 (or best available!)
    def pick(sub_filter, fallback_key, fallback_k):
        cand = bench_df[sub_filter & (bench_df["p_perm"] < 0.05)].sort_values(["cv_p_perm", "p_perm"])
        if len(cand) > 0:
            r = cand.iloc[0]
            return f"{r['config']}__{r['modality']}", int(r["LV"].replace("LV", "")) - 1
        return fallback_key, fallback_k

    picks = [
        pick((bench_df["tier"] == "Tier1_SCID") & (bench_df["config"] == "T1_AB2_AB"), "T1_AB2_AB__Morph_150", 0),
        pick((bench_df["tier"] == "Tier2_Clinician") & (bench_df["config"] == "T2_Clin8") & (bench_df["modality"] == "rsFC_Net36"), "T2_Clin8__rsFC_Net36", 0),
        pick((bench_df["tier"] == "Tier2_Clinician") & (bench_df["config"] == "T2_AB6") & (bench_df["modality"] == "MIND_Edge2278"), "T2_AB6__MIND_Edge2278", 1),
        pick((bench_df["tier"] == "Tier3_Clin+SR"), "T3_Clin16__rsFC_Net36", 0),
    ]
    # Deduplicate cleanly if needed
    seen = set()
    final_picks = []
    for k_pair in picks:
        if k_pair not in seen and k_pair[0] in stored:
            final_picks.append(k_pair)
            seen.add(k_pair)
    if len(final_picks) < 4:
        golds = bench_df[(bench_df["p_perm"] < 0.05) & (bench_df["cv_p_perm"] < 0.05)].sort_values(["cv_p_perm", "p_perm"])
        for _, r in golds.iterrows():
            kp = (f"{r['config']}__{r['modality']}", int(r["LV"].replace("LV", "")) - 1)
            if kp not in seen:
                final_picks.append(kp)
                seen.add(kp)
            if len(final_picks) == 4:
                break

    fig = plt.figure(figsize=(14.4, 13.4))
    gs = gridspec.GridSpec(4, 2, width_ratios=[1.12, 1.0], hspace=0.52, wspace=0.28,
                           left=0.145, right=0.97, top=0.915, bottom=0.055)

    for row_i, (key, k) in enumerate(final_picks):
        d = stored[key]
        cfg, mod, lv_str = d["config"], d["modality"], f"LV{k+1}"
        # Left: Y loadings
        ax_l = fig.add_subplot(gs[row_i, 0])
        yls = d["y_labels"]
        vals = d["load_y_lx"][:, k]
        lo = d["ci_lo"][:, k]
        hi = d["ci_hi"][:, k]
        oi = np.argsort(vals)
        yy = np.arange(len(yls))
        sig = (lo[oi] > 0) | (hi[oi] < 0)
        bcols = ["#D55E00" if (v > 0 and s) else ("#0072B2" if (v < 0 and s) else "#B0BEC5") for v, s in zip(vals[oi], sig)]
        ax_l.barh(yy, vals[oi], color=bcols, height=0.66, edgecolor="white")
        ax_l.errorbar(vals[oi], yy, xerr=[np.maximum(0, vals[oi] - lo[oi]), np.maximum(0, hi[oi] - vals[oi])],
                      fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0)
        ax_l.axvline(0, color="#444444", lw=0.8)
        ax_l.set_yticks(yy)
        ax_l.set_yticklabels([yls[i] for i in oi], fontsize=6.9 if len(yls) > 10 else 8.0)
        ax_l.set_xlabel(f"corr(Y, Brain {lv_str})", fontsize=8.4)
        ax_l.set_title(f"{chr(65 + 2*row_i)}. {cfg} | {mod} {lv_str} (p={d['p_perm'][k]:.3f}, CV r={d['cv_mean_r'][k]:+.2f}, p_cv={d['cv_p_perm'][k]:.3f})",
                       loc="left", pad=6, fontsize=9.4)

        # Right: 5-group SCID violin/strip
        ax_r = fig.add_subplot(gs[row_i, 1])
        df_base = df_fc if mod.startswith("rsFC") else df_st
        if d["Lx_hc"] is not None:
            cdf = pd.concat([df_base.iloc[d["idx"]], df_base.iloc[d["idx_hc"]]], ignore_index=True)
            lx_v = np.concatenate([d["Lx"][:, k], d["Lx_hc"][:, k]])
        else:
            cdf = df_base.iloc[d["idx"]].reset_index(drop=True)
            lx_v = d["Lx"][:, k].copy()
        cdf["lx_z"] = lx_v / (np.std(d["Lx"][:, k], ddof=1) + 1e-12)

        present = [g for g in GROUP5_ORDER if (cdf["scid_group5"] == g).sum() >= 3]
        gdata = [cdf.loc[cdf["scid_group5"] == g, "lx_z"].to_numpy() for g in present]
        pos = np.arange(len(present))
        vp = ax_r.violinplot(gdata, positions=pos, widths=0.60, showmeans=False, showmedians=False, showextrema=False)
        for body, g in zip(vp["bodies"], present):
            body.set_facecolor(GROUP5_COLORS[g])
            body.set_alpha(0.32)
            body.set_edgecolor(GROUP5_COLORS[g])
        rng = np.random.default_rng(42 + row_i)
        for i, (vals_g, g) in enumerate(zip(gdata, present)):
            ax_r.scatter(np.full_like(vals_g, i, dtype=float) + rng.uniform(-0.13, 0.13, len(vals_g)),
                         vals_g, s=13, alpha=0.65, color=GROUP5_COLORS[g], edgecolors="white", linewidth=0.2)
            ax_r.errorbar(i, vals_g.mean(), yerr=stats.sem(vals_g), fmt="D", color="#111111", markersize=4.8, capsize=2.8, zorder=4)
        ax_r.axhline(0, color="#888888", ls=":", lw=0.8)
        ax_r.set_xticks(pos)
        ax_r.set_xticklabels([f"{g}\n(n={len(v)})" for g, v in zip(present, gdata)], fontsize=7.6)
        ax_r.set_ylabel(f"Brain {lv_str} (SD)", fontsize=8.4)
        # FDR brackets (up to 3 top significant pairs)
        sub_p = pair_df[(pair_df["config"] == cfg) & (pair_df["modality"] == mod) & (pair_df["LV"] == lv_str) & (pair_df["p_fdr"] < 0.05)]
        ymax = max(v.max() for v in gdata)
        ymin = min(v.min() for v in gdata)
        step = (ymax - ymin) * 0.11
        ycur = ymax + step * 0.3
        if len(sub_p) > 0:
            gm = {g: i for i, g in enumerate(present)}
            sub_p = sub_p[sub_p["group1"].isin(gm) & sub_p["group2"].isin(gm)].sort_values("p_fdr").head(3)
            for _, rp in sub_p.iterrows():
                st_s = "***" if rp["p_fdr"] < 0.001 else ("**" if rp["p_fdr"] < 0.01 else "*")
                add_sig_bracket(ax_r, gm[rp["group1"]], gm[rp["group2"]], ycur, step * 0.25, f"{st_s} d={rp['cohens_d']:+.2f}", fontsize=6.4)
                ycur += step * 0.85
        ax_r.set_ylim(ymin - step * 0.45, ycur + step * 0.35)
        ax_r.set_title(f"{chr(66 + 2*row_i)}. SCID Group Stratification ({mod} {lv_str})", loc="left", pad=6, fontsize=9.4)

    fig.suptitle("Figure U2. Top Validated Latent Dimensions Across Tiers 1–3: Psychopathology & SCID Groups",
                 fontsize=13.0, fontweight="bold", y=0.962)
    out = os.path.join(U_FIGS, "figU2_psychopathology_and_groups.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved:", out)


def make_figU3_surfaces(res_all: dict, surf_assets: dict, roi_68_labels: list[str]):
    bench_df = res_all["bench_df"]
    stored = res_all["stored"]

    def best_key(mod_name: str, fallback_key: str, fallback_k: int):
        cand = bench_df[(bench_df["modality"] == mod_name) & (bench_df["p_perm"] < 0.05)].sort_values(["cv_p_perm", "p_perm"])
        if len(cand) > 0:
            r = cand.iloc[0]
            return f"{r['config']}__{r['modality']}", int(r["LV"].replace("LV", "")) - 1
        return fallback_key, fallback_k

    m_key, m_k = best_key("Morph_150", "T1_AB2_AB__Morph_150", 0)
    d_key, d_k = best_key("MIND_Deg68", "T1_AB2_AB__MIND_Deg68", 0)

    m_bsr = stored[m_key]["bsr_X"][:, m_k]
    ct_bsr = m_bsr[:68]
    sa_bsr = m_bsr[68:136]
    mind_bsr = stored[d_key]["bsr_X"][:, d_k]

    rows_spec = [
        (ct_bsr, f"Cortical Thickness (CT) — {stored[m_key]['config']} LV{m_k+1} (CV r={stored[m_key]['cv_mean_r'][m_k]:+.2f}, p_cv={stored[m_key]['cv_p_perm'][m_k]:.3f})", 5.2),
        (sa_bsr, f"Surface Area (SA) — {stored[m_key]['config']} LV{m_k+1} (CV r={stored[m_key]['cv_mean_r'][m_k]:+.2f}, p_cv={stored[m_key]['cv_p_perm'][m_k]:.3f})", 5.2),
        (mind_bsr, f"MIND Nodal Degree — {stored[d_key]['config']} LV{d_k+1} (CV r={stored[d_key]['cv_mean_r'][d_k]:+.2f}, p_cv={stored[d_key]['cv_p_perm'][d_k]:.3f})", 4.5),
    ]

    fig = plt.figure(figsize=(14.6, 10.0))
    gs = gridspec.GridSpec(3, 4, hspace=0.28, wspace=0.02, left=0.02, right=0.90, top=0.86, bottom=0.03)

    views = [("lh", "left", "lateral", "L Lateral"), ("lh", "left", "medial", "L Medial"),
             ("rh", "right", "lateral", "R Lateral"), ("rh", "right", "medial", "R Medial")]

    for ri, (vec68, rtitle, vmax) in enumerate(rows_spec):
        fig.text(0.035, 0.868 - ri * 0.292, rtitle, fontsize=10.3, fontweight="bold", color="#111111", va="bottom")
        for ci, (h, hemi_name, view, vlab) in enumerate(views):
            ax = fig.add_subplot(gs[ri, ci], projection="3d")
            ha = surf_assets[h]
            vmap = roi_vec_to_vertex_map(vec68, roi_68_labels, ha)
            plotting.plot_surf_stat_map(
                ha["mesh"], vmap,
                hemi=hemi_name, view=view,
                bg_map=ha["sulc"], bg_on_data=True, darkness=0.55,
                cmap="RdBu_r", threshold=2.0, vmax=vmax,
                colorbar=False, axes=ax, figure=fig,
            )
            if ri == 0:
                fig.text(0.13 + ci * 0.22, 0.905, vlab, ha="center", fontsize=9.8, fontweight="bold", color="#444444")
        # Row colorbar
        cax = fig.add_axes([0.915, 0.635 - ri * 0.292, 0.015, 0.19])
        norm = matplotlib.colors.Normalize(vmin=-vmax, vmax=vmax)
        sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=norm)
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label("BSR (|BSR|≥2.0)", fontsize=7.8)
        cb.ax.tick_params(labelsize=7.3)

    fig.suptitle("Figure U3. 3D Inflated Cortical Surface Maps of Reliable Structural PLSC Regions (ComBat Harmonized)",
                 fontsize=12.6, fontweight="bold", y=0.962)
    out = os.path.join(U_FIGS, "figU3_cortical_surface_maps.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved:", out)


def make_figU4_connectomes(res_all: dict, centroids68: np.ndarray, roi_68_labels: list[str]):
    bench_df = res_all["bench_df"]
    stored = res_all["stored"]
    fc_npz = np.load(os.path.join(DATA_DIR, "fc_matrices.npz"), allow_pickle=True)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    roi_fc = pd.read_csv(os.path.join(DATA_DIR, "roi_metadata.csv"))
    coords_fc = roi_fc[["x", "y", "z"]].to_numpy(dtype=float)

    def best_key(mod_name: str, fallback_key: str, fallback_k: int):
        cand = bench_df[(bench_df["modality"] == mod_name) & (bench_df["p_perm"] < 0.05)].sort_values(["cv_p_perm", "p_perm"])
        if len(cand) > 0:
            r = cand.iloc[0]
            return f"{r['config']}__{r['modality']}", int(r["LV"].replace("LV", "")) - 1
        return fallback_key, fallback_k

    fn_key, fn_k = best_key("rsFC_Net36", "T2_Clin8__rsFC_Net36", 0)
    fp_key, fp_k = best_key("rsFC_Par6216", "T2_Clin8__rsFC_Par6216", 0)
    me_key, me_k = best_key("MIND_Edge2278", "T2_AB6__MIND_Edge2278", 1)

    fig = plt.figure(figsize=(15.6, 8.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.38], hspace=0.44, wspace=0.20,
                           left=0.145, right=0.96, top=0.875, bottom=0.085)

    # Panel A: rs-fMRI 8x8 Network BSR heatmap
    ax_a = fig.add_subplot(gs[0, 0])
    short_net = ["Vis", "SomMot", "DorsAttn", "SalVA", "Limbic", "Cont", "Default", "Subcort"]
    niu = np.triu_indices(8, k=0)
    mat = np.zeros((8, 8))
    b_net = stored[fn_key]["bsr_X"][:, fn_k]
    for v, (a, b) in zip(b_net, zip(niu[0], niu[1])):
        mat[a, b] = v
        mat[b, a] = v
    im = ax_a.imshow(mat, cmap="RdBu_r", vmin=-4.2, vmax=4.2, aspect="equal")
    for a in range(8):
        for b in range(8):
            v = mat[a, b]
            if abs(v) >= 2.0:
                st = "*" if abs(v) >= 2.5 else ""
                ax_a.text(b, a, f"{v:+.1f}{st}", ha="center", va="center", fontsize=6.4,
                          color="white" if abs(v) > 2.5 else "#111111", fontweight="bold" if abs(v) >= 2.5 else "normal")
    ax_a.set_xticks(range(8)); ax_a.set_xticklabels(short_net, rotation=40, ha="right", fontsize=7.9)
    ax_a.set_yticks(range(8)); ax_a.set_yticklabels(short_net, fontsize=7.9)
    ax_a.set_title(f"A. {stored[fn_key]['config']} — rs-fMRI Net LV{fn_k+1}\n(CV r={stored[fn_key]['cv_mean_r'][fn_k]:+.2f}, p_cv={stored[fn_key]['cv_p_perm'][fn_k]:.3f})",
                   loc="left", pad=8, fontsize=9.8)
    cb_a = fig.colorbar(im, ax=ax_a, fraction=0.044, pad=0.03)
    cb_a.set_label("BSR", fontsize=7.8)

    # Panel B: rs-fMRI Parcel top 35 edges glass brain
    ax_b = fig.add_subplot(gs[0, 1])
    iu_fc = np.triu_indices(112, k=1)
    b_fp = stored[fp_key]["bsr_X"][:, fp_k]
    top_fp = np.argsort(np.abs(b_fp))[::-1][:35]
    adj_fc = np.zeros((112, 112)); deg_fc = np.zeros(112)
    for ei in top_fp:
        a, b = int(iu_fc[0][ei]), int(iu_fc[1][ei])
        adj_fc[a, b] = b_fp[ei]; adj_fc[b, a] = b_fp[ei]
        deg_fc[a] += 1; deg_fc[b] += 1
    net_pal = ["#9B59B6", "#3498DB", "#2ECC71", "#E74C3C", "#F1C40F", "#E67E22", "#E91E63", "#1ABC9C"]
    plotting.plot_connectome(
        adj_fc, coords_fc,
        node_color=[net_pal[int(i)] for i in roi_fc["network_idx"]],
        node_size=10 + deg_fc * 14,
        edge_cmap="RdBu_r", edge_vmin=-5.8, edge_vmax=5.8,
        edge_kwargs={"linewidth": 1.3, "alpha": 0.85},
        colorbar=True, display_mode="lyrz", axes=ax_b, title=None,
    )
    ax_b.set_title(f"B. {stored[fp_key]['config']} — rs-fMRI Parcel LV{fp_k+1} Top 35 Edges (CV r={stored[fp_key]['cv_mean_r'][fp_k]:+.2f})",
                   loc="left", pad=8, fontsize=9.8, fontweight="bold")

    # Panel C: Top 12 MIND structural similarity edges bar chart
    ax_c = fig.add_subplot(gs[1, 0])
    b_me = stored[me_key]["bsr_X"][:, me_k]
    ti = np.argsort(np.abs(b_me))[::-1][:12]
    ti = ti[np.argsort(b_me[ti])]
    ei_arr, ej_arr = md_npz["edge_i"], md_npz["edge_j"]
    ry = np.arange(len(ti))
    ax_c.barh(ry, b_me[ti], color=["#D55E00" if v >= 0 else "#0072B2" for v in b_me[ti]], height=0.62, edgecolor="white")
    ax_c.axvline(0, color="#444444", lw=0.8)
    def _short_dk(nm: str) -> str:
        return (nm.replace("caudalanteriorcingulate", "cACC")
                  .replace("rostralanteriorcingulate", "rACC")
                  .replace("posteriorcingulate", "PCC")
                  .replace("superiorfrontal", "SFG")
                  .replace("caudalmiddlefrontal", "cMFG")
                  .replace("rostralmiddlefrontal", "rMFG")
                  .replace("middletemporal", "MTG")
                  .replace("superiortemporal", "STG")
                  .replace("inferiortemporal", "ITG")
                  .replace("inferiorparietal", "IPL")
                  .replace("superiorparietal", "SPL")
                  .replace("supramarginal", "SMG")
                  .replace("temporalpole", "TP"))
    ax_c.set_yticks(ry)
    ax_c.set_yticklabels([f"{_short_dk(roi_68_labels[ei_arr[i]])} – {_short_dk(roi_68_labels[ej_arr[i]])}" for i in ti], fontsize=7.6)
    ax_c.set_xlabel("Bootstrap Ratio (BSR)")
    ax_c.set_title(f"C. {stored[me_key]['config']} — MIND Top 12 Edges LV{me_k+1}\n(CV r={stored[me_key]['cv_mean_r'][me_k]:+.2f}, p_cv={stored[me_key]['cv_p_perm'][me_k]:.3f})",
                   loc="left", pad=8, fontsize=9.6)

    # Panel D: MIND top 35 edges glass brain on 68 DK MNI centroids
    ax_d = fig.add_subplot(gs[1, 1])
    top_me = np.argsort(np.abs(b_me))[::-1][:35]
    adj_m = np.zeros((68, 68)); deg_m = np.zeros(68)
    for ei in top_me:
        a, b = int(ei_arr[ei]), int(ej_arr[ei])
        adj_m[a, b] = b_me[ei]; adj_m[b, a] = b_me[ei]
        deg_m[a] += 1; deg_m[b] += 1
    hemi_cols = ["#0072B2" if i < 34 else "#D55E00" for i in range(68)]
    plotting.plot_connectome(
        adj_m, centroids68,
        node_color=hemi_cols,
        node_size=12 + deg_m * 16,
        edge_cmap="RdBu_r", edge_vmin=-6.0, edge_vmax=6.0,
        edge_kwargs={"linewidth": 1.35, "alpha": 0.85},
        colorbar=True, display_mode="lyrz", axes=ax_d, title=None,
    )
    ax_d.set_title(f"D. {stored[me_key]['config']} — MIND Edges LV{me_k+1} Top 35 Structural Connections",
                   loc="left", pad=8, fontsize=9.8, fontweight="bold")

    fig.suptitle("Figure U4. Multimodal 3D Connectome Signatures: Functional (rs-fMRI) vs Structural Similarity (MIND)",
                 fontsize=12.6, fontweight="bold", y=0.96)
    out = os.path.join(U_FIGS, "figU4_connectome_glass_brains.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved:", out)


def main():
    with open(os.path.join(U_DATA, "unified_3tier_results.pkl"), "rb") as f:
        res_all = pickle.load(f)
    md_npz = np.load(os.path.join(DATA_DIR, "mind_features.npz"), allow_pickle=True)
    roi_68_labels = list(md_npz["roi_68_labels"])

    surf_assets, centroids68 = load_sub10159_surf_assets(roi_68_labels)
    make_figU1(res_all["bench_df"])
    make_figU2(res_all)
    make_figU3_surfaces(res_all, surf_assets, roi_68_labels)
    make_figU4_connectomes(res_all, centroids68, roi_68_labels)
    print("ALL 4 UNIFIED FIGURES GENERATED CLEANLY.")


if __name__ == "__main__":
    main()
