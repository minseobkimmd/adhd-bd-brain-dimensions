"""Step 6: Parse FreeSurfer stats files for all 265 ds000030 subjects and build:
  - Regional morphometry: ct_68, sa_68, subcort_14, morph_150
  - Individual Morphometric Similarity Network (MSN, Seidlitz et al. 2018 Neuron):
      msn_edges (68x68 upper triangle = 2,278 Fisher-z edges across 7 standardized cortical features)
      msn_strength (68 regional nodal MSN strengths)
  - Specific med_lithium flag for Bipolar structural MRI sensitivity.
"""
from __future__ import annotations

import sys as _sys
import os as _os
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import os
import re
import numpy as np
import pandas as pd

# BASE_DIR imported from paths.py
FS_DIR = os.path.join(BASE_DIR, "freesurfer")
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")
TABLE_DIR = os.path.join(BASE_DIR, "analysis", "tables")

SUBCORT_NAMES = [
    "Left-Thalamus-Proper", "Right-Thalamus-Proper",
    "Left-Caudate", "Right-Caudate",
    "Left-Putamen", "Right-Putamen",
    "Left-Pallidum", "Right-Pallidum",
    "Left-Hippocampus", "Right-Hippocampus",
    "Left-Amygdala", "Right-Amygdala",
    "Left-Accumbens-area", "Right-Accumbens-area",
]

APARC_FEATS = ["SurfArea", "GrayVol", "ThickAvg", "MeanCurv", "GausCurv", "FoldInd"]


def parse_aparc(path: str) -> pd.DataFrame:
    headers = None
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# ColHeaders"):
                headers = line.replace("# ColHeaders", "").strip().split()
            elif line.startswith("#") or not line.strip():
                continue
            else:
                parts = line.strip().split()
                rows.append(parts)
    df = pd.DataFrame(rows, columns=headers)
    for c in headers[1:]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    df = df[~df["StructName"].isin(["unknown", "corpuscallosum"])].reset_index(drop=True)
    return df


def parse_wg(path: str) -> pd.DataFrame:
    headers = None
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# ColHeaders"):
                headers = line.replace("# ColHeaders", "").strip().split()
            elif line.startswith("#") or not line.strip():
                continue
            else:
                rows.append(line.strip().split())
    df = pd.DataFrame(rows, columns=headers)
    df["Mean"] = pd.to_numeric(df["Mean"], errors="raise")
    df = df[~df["StructName"].isin(["unknown", "corpuscallosum"])].reset_index(drop=True)
    return df[["StructName", "Mean"]].rename(columns={"Mean": "WG_Pct"})


def parse_aseg(path: str) -> tuple[dict, float, float]:
    etiv = np.nan
    holes = np.nan
    headers = None
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# Measure EstimatedTotalIntraCranialVol"):
                etiv = float(line.split(",")[3].strip())
            elif line.startswith("# Measure SurfaceHoles"):
                holes = float(line.split(",")[3].strip())
            elif line.startswith("# ColHeaders"):
                headers = line.replace("# ColHeaders", "").strip().split()
            elif line.startswith("#") or not line.strip():
                continue
            else:
                rows.append(line.strip().split())
    df = pd.DataFrame(rows, columns=headers)
    vol_map = dict(zip(df["StructName"], pd.to_numeric(df["Volume_mm3"], errors="raise")))
    return vol_map, etiv, holes


def main():
    cohort = pd.read_csv(os.path.join(DATA_DIR, "cohort_master.csv"))
    # Add specific lithium flag
    cohort["med_lithium"] = cohort["med_active_list"].fillna("").str.contains(
        r"lithium|eskalith|lithonate|lithobid", case=False, regex=True
    ).astype(int)

    need = ["lh.aparc.stats", "rh.aparc.stats", "aseg.stats", "lh.w-g.pct.stats", "rh.w-g.pct.stats"]
    valid_rows = []
    ref_lh_names = None
    ref_rh_names = None

    ct_list, sa_list, sub_list, feat7_list = [], [], [], []
    etiv_list, holes_list, mean_ct_list, tot_sa_list = [], [], [], []
    use_wg = True

    for _, row in cohort.iterrows():
        pid = row["participant_id"]
        sdir = os.path.join(FS_DIR, pid, "stats")
        if not all(os.path.exists(os.path.join(sdir, fn)) for fn in need):
            continue

        lh_ap = parse_aparc(os.path.join(sdir, "lh.aparc.stats"))
        rh_ap = parse_aparc(os.path.join(sdir, "rh.aparc.stats"))
        if ref_lh_names is None:
            ref_lh_names = sorted(lh_ap["StructName"].tolist())
            ref_rh_names = sorted(rh_ap["StructName"].tolist())
            assert len(ref_lh_names) == 34 and len(ref_rh_names) == 34

        lh_ap = lh_ap.set_index("StructName").loc[ref_lh_names].reset_index()
        rh_ap = rh_ap.set_index("StructName").loc[ref_rh_names].reset_index()

        # Merge w-g.pct
        lh_wg = parse_wg(os.path.join(sdir, "lh.w-g.pct.stats")).set_index("StructName").loc[ref_lh_names].reset_index()
        rh_wg = parse_wg(os.path.join(sdir, "rh.w-g.pct.stats")).set_index("StructName").loc[ref_rh_names].reset_index()
        if lh_wg["WG_Pct"].isna().any() or rh_wg["WG_Pct"].isna().any():
            use_wg = False

        lh_ap["WG_Pct"] = lh_wg["WG_Pct"].values
        rh_ap["WG_Pct"] = rh_wg["WG_Pct"].values

        vol_map, etiv, holes = parse_aseg(os.path.join(sdir, "aseg.stats"))
        sub_vols = np.array([vol_map[nm] for nm in SUBCORT_NAMES], dtype=np.float64)

        cort_df = pd.concat([lh_ap, rh_ap], ignore_index=True)  # (68, ...)
        ct_vec = cort_df["ThickAvg"].to_numpy(dtype=np.float64)
        sa_vec = cort_df["SurfArea"].to_numpy(dtype=np.float64)
        f7_cols = APARC_FEATS + (["WG_Pct"] if use_wg else [])
        f7_mat = cort_df[f7_cols].to_numpy(dtype=np.float64)  # (68, 7)

        ct_list.append(ct_vec)
        sa_list.append(sa_vec)
        sub_list.append(sub_vols)
        feat7_list.append(f7_mat)
        etiv_list.append(etiv)
        holes_list.append(holes)
        mean_ct_list.append(float(ct_vec.mean()))
        tot_sa_list.append(float(sa_vec.sum()))
        valid_rows.append(row.to_dict())

    sc = pd.DataFrame(valid_rows).reset_index(drop=True)
    sc["eTIV"] = etiv_list
    sc["eTIV_L"] = sc["eTIV"] / 1e6  # liters for cleaner scaling
    sc["surface_holes"] = holes_list
    sc["global_mean_ct"] = mean_ct_list
    sc["global_tot_sa"] = tot_sa_list

    ct_68 = np.vstack(ct_list)
    sa_68 = np.vstack(sa_list)
    subcort_14 = np.vstack(sub_list)
    feat7_all = np.stack(feat7_list, axis=0)  # (N, 68, 7)

    # Check QC outliers (eTIV <= 0 or |z| > 5 on global CT / SA)
    z_ct = np.abs((sc["global_mean_ct"] - sc["global_mean_ct"].mean()) / sc["global_mean_ct"].std(ddof=1))
    z_sa = np.abs((sc["global_tot_sa"] - sc["global_tot_sa"].mean()) / sc["global_tot_sa"].std(ddof=1))
    out_mask = (sc["eTIV"] <= 0) | (~np.isfinite(sc["eTIV"])) | (z_ct > 5) | (z_sa > 5)
    print(f"Parsed {len(sc)} subjects (w-g.pct included: {use_wg}); extreme global outliers (|z|>5 or bad eTIV): {int(out_mask.sum())}")
    if out_mask.sum() > 0:
        print(sc.loc[out_mask, ["participant_id", "diagnosis", "eTIV", "global_mean_ct", "global_tot_sa"]])
        keep = ~out_mask.to_numpy()
        sc = sc.loc[keep].reset_index(drop=True)
        ct_68, sa_68, subcort_14, feat7_all = ct_68[keep], sa_68[keep], subcort_14[keep], feat7_all[keep]

    # Build individual Morphometric Similarity Network (MSN): z-score each feature across 68 ROIs per subject
    n_subj = len(sc)
    iu = np.triu_indices(68, k=1)
    msn_edges = np.empty((n_subj, len(iu[0])), dtype=np.float32)
    msn_strength = np.empty((n_subj, 68), dtype=np.float32)
    for i in range(n_subj):
        fm = feat7_all[i].copy()  # (68, 7)
        mu = fm.mean(axis=0, keepdims=True)
        sd = fm.std(axis=0, ddof=1, keepdims=True)
        fmz = (fm - mu) / np.where(sd < 1e-10, 1.0, sd)
        corr = np.corrcoef(fmz)  # (68, 68)
        corr = np.clip(corr, -0.999999, 0.999999)
        fz = np.arctanh(corr)
        np.fill_diagonal(fz, 0.0)
        msn_edges[i] = fz[iu].astype(np.float32)
        msn_strength[i] = (fz.sum(axis=1) / 67.0).astype(np.float32)

    morph_150 = np.hstack([ct_68, sa_68, subcort_14]).astype(np.float32)

    # Labels
    roi_68_labels = [f"L_{n}" for n in ref_lh_names] + [f"R_{n}" for n in ref_rh_names]
    morph_150_labels = (
        [f"CT_{r}" for r in roi_68_labels] +
        [f"SA_{r}" for r in roi_68_labels] +
        [f"VOL_{s}" for s in SUBCORT_NAMES]
    )

    for nm, arr in [
        ("ct_68", ct_68), ("sa_68", sa_68), ("subcort_14", subcort_14),
        ("morph_150", morph_150), ("msn_edges", msn_edges), ("msn_strength", msn_strength),
    ]:
        assert np.isfinite(arr).all(), f"Non-finite values in {nm}!"

    # Save
    sc.to_csv(os.path.join(DATA_DIR, "structural_cohort.csv"), index=False)
    np.savez_compressed(
        os.path.join(DATA_DIR, "structural_features.npz"),
        participant_ids=sc["participant_id"].to_numpy(),
        ct_68=ct_68.astype(np.float32),
        sa_68=sa_68.astype(np.float32),
        subcort_14=subcort_14.astype(np.float32),
        morph_150=morph_150,
        msn_edges=msn_edges,
        msn_strength=msn_strength,
        roi_68_labels=np.array(roi_68_labels),
        subcort_14_labels=np.array(SUBCORT_NAMES),
        morph_150_labels=np.array(morph_150_labels),
        msn_edge_i=iu[0].astype(np.int16),
        msn_edge_j=iu[1].astype(np.int16),
        msn_n_feats=np.array(feat7_all.shape[2]),
    )

    print("\n=== STRUCTURAL COHORT COUNTS ===")
    print(sc["scid_group5"].value_counts().reindex(["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]).to_string())
    print("BP+ADHD detail:", sc[sc["scid_group5"] == "BP+ADHD"]["bp_adhd_detail"].value_counts().to_dict())
    print("Clinical total:", int(sc["is_clinical"].sum()), "| Lithium users:", int(sc["med_lithium"].sum()))
    print("Overlapping with fMRI QC-passing (199):", int(sc["qc_pass"].sum()))
    print("Saved shapes: morph_150", morph_150.shape, "| msn_edges", msn_edges.shape, "| msn_strength", msn_strength.shape)
    print(f"MSN mean edge Fisher-z={msn_edges.mean():.4f} (SD={msn_edges.std():.4f}), MSN strength range=[{msn_strength.min():.3f}, {msn_strength.max():.3f}]")


if __name__ == "__main__":
    main()
