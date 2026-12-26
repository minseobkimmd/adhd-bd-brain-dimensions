"""Step 2: Extract denoised resting-state functional connectivity (Fisher-z) across 112 ROIs
(Schaefer 2018 100 cortical parcels [7 Yeo networks] + 12 bilateral AAL subcortical nuclei)
for all QC-passing subjects under both no-GSR (primary) and +GSR (sensitivity) strategies.
"""
from __future__ import annotations

import sys as _sys
import os as _os
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import BASE_DIR, load_src_module

import os
import time
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
from joblib import Parallel, delayed
from nilearn import datasets, image, signal, plotting
from scipy import stats

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# BASE_DIR imported from paths.py
FMRIPREP_DIR = os.path.join(BASE_DIR, "fmriprep")
DATA_DIR = os.path.join(BASE_DIR, "analysis", "data")

NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortical"]
AAL_SUBCORTICAL = [
    (4101, "Hippocampus_L"),
    (4102, "Hippocampus_R"),
    (4201, "Amygdala_L"),
    (4202, "Amygdala_R"),
    (7001, "Caudate_L"),
    (7002, "Caudate_R"),
    (7011, "Putamen_L"),
    (7012, "Putamen_R"),
    (7021, "Pallidum_L"),
    (7022, "Pallidum_R"),
    (7101, "Thalamus_L"),
    (7102, "Thalamus_R"),
]
T_R = 2.0


def build_atlases(ref_img: nib.Nifti1Image):
    s100 = datasets.fetch_atlas_schaefer_2018(n_rois=100, yeo_networks=7, resolution_mm=2, verbose=0)
    s100_img = nib.load(s100.maps)
    s100_labels = [l.decode("utf-8") if isinstance(l, bytes) else str(l) for l in s100.labels[1:]]
    assert len(s100_labels) == 100

    aal = datasets.fetch_atlas_aal(verbose=0)
    aal_img = nib.load(aal.maps)
    aal_data = np.rint(aal_img.get_fdata()).astype(np.int32)
    sub_data = np.zeros_like(aal_data, dtype=np.int16)
    sub_labels = []
    for new_idx, (aal_code, name) in enumerate(AAL_SUBCORTICAL, start=1):
        mask = aal_data == aal_code
        assert mask.sum() > 0, f"AAL ROI {aal_code} ({name}) empty!"
        sub_data[mask] = new_idx
        sub_labels.append(name)
    sub_img = nib.Nifti1Image(sub_data, aal_img.affine, aal_img.header)

    # MNI centroids in native atlas space (accurate mm coords)
    s100_coords = plotting.find_parcellation_cut_coords(labels_img=s100_img)
    sub_coords = plotting.find_parcellation_cut_coords(labels_img=sub_img)
    assert s100_coords.shape == (100, 3) and sub_coords.shape == (12, 3)

    # Resample both atlases to BOLD reference grid (nearest neighbor)
    ref_3d = image.index_img(ref_img, 0)
    s100_res = image.resample_to_img(s100_img, ref_3d, interpolation="nearest", force_resample=True, copy_header=True)
    sub_res = image.resample_to_img(sub_img, ref_3d, interpolation="nearest", force_resample=True, copy_header=True)

    s100_arr = np.rint(s100_res.get_fdata()).astype(np.int16)
    sub_arr = np.rint(sub_res.get_fdata()).astype(np.int16)

    # Verify all 100 cortical and 12 subcortical ROIs survive resampling
    s100_vox = [np.flatnonzero(s100_arr.ravel() == i) for i in range(1, 101)]
    sub_vox = [np.flatnonzero(sub_arr.ravel() == i) for i in range(1, 13)]
    assert all(len(v) > 0 for v in s100_vox), f"Empty Schaefer ROI after resample: {[i+1 for i,v in enumerate(s100_vox) if len(v)==0]}"
    assert all(len(v) > 0 for v in sub_vox), f"Empty subcortical ROI after resample: {[sub_labels[i] for i,v in enumerate(sub_vox) if len(v)==0]}"

    print(f"Schaefer 100 resampled voxel counts: min={min(len(v) for v in s100_vox)}, median={int(np.median([len(v) for v in s100_vox]))}, max={max(len(v) for v in s100_vox)}")
    print(f"AAL 12 subcortical resampled voxel counts: min={min(len(v) for v in sub_vox)}, median={int(np.median([len(v) for v in sub_vox]))}, max={max(len(v) for v in sub_vox)}")

    # Build ROI metadata
    meta_rows = []
    for i, lab in enumerate(s100_labels):
        parts = lab.split("_")
        # format: 7Networks_LH_Vis_1
        hemi = parts[1]
        net = parts[2]
        assert net in NETWORK_ORDER, f"Unknown network {net} in {lab}"
        meta_rows.append({
            "roi_idx": i,
            "roi_name": lab.replace("7Networks_", ""),
            "hemi": hemi,
            "network8": net,
            "network_idx": NETWORK_ORDER.index(net),
            "x": float(s100_coords[i, 0]),
            "y": float(s100_coords[i, 1]),
            "z": float(s100_coords[i, 2]),
        })
    for j, lab in enumerate(sub_labels):
        hemi = "LH" if lab.endswith("_L") else "RH"
        meta_rows.append({
            "roi_idx": 100 + j,
            "roi_name": lab,
            "hemi": hemi,
            "network8": "Subcortical",
            "network_idx": NETWORK_ORDER.index("Subcortical"),
            "x": float(sub_coords[j, 0]),
            "y": float(sub_coords[j, 1]),
            "z": float(sub_coords[j, 2]),
        })
    roi_meta = pd.DataFrame(meta_rows)
    return s100_vox, sub_vox, roi_meta


def extract_one_subject(pid: str, s100_vox, sub_vox, ref_shape, ref_affine):
    bold_path = os.path.join(FMRIPREP_DIR, pid, "func", f"{pid}_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii.gz")
    img = nib.load(bold_path)
    if img.shape != ref_shape or not np.allclose(img.affine, ref_affine, atol=1e-3):
        raise RuntimeError(f"Grid mismatch for {pid}: shape={img.shape}, affine_diff={np.max(np.abs(img.affine - ref_affine))}")
    data = img.get_fdata(dtype=np.float32)  # (X, Y, Z, T)
    n_t = data.shape[3]
    flat = data.reshape(-1, n_t)  # (V, T)
    ts = np.empty((n_t, 112), dtype=np.float32)
    for i, vox in enumerate(s100_vox):
        ts[:, i] = flat[vox].mean(axis=0)
    for j, vox in enumerate(sub_vox):
        ts[:, 100 + j] = flat[vox].mean(axis=0)
    return pid, ts


def build_confounds(pid: str, add_gsr: bool = False):
    cf_path = os.path.join(FMRIPREP_DIR, pid, "func", f"{pid}_task-rest_bold_confounds.tsv")
    cf = pd.read_csv(cf_path, sep="\t")
    motion_cols = ["X", "Y", "Z", "RotX", "RotY", "RotZ"]
    mot = cf[motion_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    dmot = np.vstack([np.zeros((1, 6)), np.diff(mot, axis=0)])
    mot24 = np.hstack([mot, dmot, mot ** 2, dmot ** 2])

    acomp_cols = [f"aCompCor0{i}" for i in range(5)]
    acomp = cf[acomp_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    wm = pd.to_numeric(cf["WhiteMatter"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[:, None]

    parts = [mot24, acomp, wm]
    if add_gsr:
        gs = pd.to_numeric(cf["GlobalSignal"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[:, None]
        parts.append(gs)
    conf_mat = np.hstack(parts)

    # z-score confounds for numerical conditioning
    std = conf_mat.std(axis=0)
    keep = std > 1e-10
    conf_mat = (conf_mat[:, keep] - conf_mat[:, keep].mean(axis=0)) / std[keep]

    fd = pd.to_numeric(cf["FramewiseDisplacement"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    sample_mask = np.flatnonzero(fd <= 0.5)
    return conf_mat, sample_mask, fd


def compute_fc_pair(ts_raw: np.ndarray, pid: str, net_idx: np.ndarray, add_gsr: bool = False):
    conf_mat, sample_mask, fd = build_confounds(pid, add_gsr=add_gsr)
    clean_ts = signal.clean(
        ts_raw.astype(np.float64),
        detrend=True,
        standardize="zscore_sample",
        confounds=conf_mat,
        sample_mask=sample_mask,
        low_pass=0.10,
        high_pass=0.01,
        t_r=T_R,
    )
    corr = np.corrcoef(clean_ts, rowvar=False)
    corr = np.clip(corr, -0.999999, 0.999999)
    fz = np.arctanh(corr)
    np.fill_diagonal(fz, 0.0)

    # Parcel upper triangle (112*111/2 = 6216)
    iu = np.triu_indices(112, k=1)
    edges = fz[iu].astype(np.float32)

    # 8x8 network block mean FC (upper triangle including diagonal = 36)
    net_mat = np.zeros((8, 8), dtype=np.float64)
    for a in range(8):
        ia = np.flatnonzero(net_idx == a)
        for b in range(a, 8):
            ib = np.flatnonzero(net_idx == b)
            if a == b:
                block = fz[np.ix_(ia, ib)]
                sub_iu = np.triu_indices(len(ia), k=1)
                val = block[sub_iu].mean()
            else:
                val = fz[np.ix_(ia, ib)].mean()
            net_mat[a, b] = val
            net_mat[b, a] = val
    niu = np.triu_indices(8, k=0)
    net_vec = net_mat[niu].astype(np.float32)
    return edges, net_vec, len(sample_mask)


def qc_fc_check(fc_edges: np.ndarray, mean_fd: np.ndarray, label: str):
    # correlate each edge with mean_fd across subjects
    x = fc_edges.astype(np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    yc = mean_fd - mean_fd.mean()
    denom = np.sqrt(np.sum(xc ** 2, axis=0) * np.sum(yc ** 2))
    r = np.divide(yc @ xc, denom, out=np.zeros(x.shape[1]), where=denom > 0)
    # Fisher z approx or t-test threshold p<0.05 uncorrected
    n = len(mean_fd)
    t = r * np.sqrt((n - 2) / np.maximum(1 - r ** 2, 1e-12))
    p = 2 * stats.t.sf(np.abs(t), df=n - 2)
    print(f"  QC-FC [{label}]: mean FC={x.mean():.4f} (SD={x.std():.4f}), mean(r)={r.mean():.4f}, median|r|={np.median(np.abs(r)):.4f}, %sig(p<0.05)={100*(p<0.05).mean():.2f}%")


def main():
    t0 = time.time()
    cohort = pd.read_csv(os.path.join(DATA_DIR, "cohort_master.csv"))
    qc = cohort[cohort["qc_pass"]].reset_index(drop=True)
    pids = qc["participant_id"].tolist()
    print(f"Processing {len(pids)} QC-passing subjects...")

    # Check reference grid from first subject
    ref_path = os.path.join(FMRIPREP_DIR, pids[0], "func", f"{pids[0]}_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii.gz")
    ref_img = nib.load(ref_path)
    ref_shape = ref_img.shape
    ref_affine = ref_img.affine
    print(f"Reference BOLD shape={ref_shape}, zooms={ref_img.header.get_zooms()}")

    s100_vox, sub_vox, roi_meta = build_atlases(ref_img)
    net_idx = roi_meta["network_idx"].to_numpy()
    roi_meta.to_csv(os.path.join(DATA_DIR, "roi_metadata.csv"), index=False)

    # Smoke test on 1 subject
    _, ts0 = extract_one_subject(pids[0], s100_vox, sub_vox, ref_shape, ref_affine)
    assert ts0.shape == (152, 112) and np.isfinite(ts0).all()
    assert (ts0.std(axis=0) > 1e-6).all(), f"Zero-variance ROI in {pids[0]}!"
    e0, n0, nkeep0 = compute_fc_pair(ts0, pids[0], net_idx, add_gsr=False)
    assert np.isfinite(e0).all() and np.isfinite(n0).all()
    print(f"Smoke test PASSED on {pids[0]}: kept {nkeep0}/152 TRs, parcel FC range=[{e0.min():.3f}, {e0.max():.3f}], net FC range=[{n0.min():.3f}, {n0.max():.3f}]")

    # Parallel extraction across all QC-passing subjects
    t1 = time.time()
    results = Parallel(n_jobs=6, verbose=5)(
        delayed(extract_one_subject)(pid, s100_vox, sub_vox, ref_shape, ref_affine)
        for pid in pids
    )
    ts_dict = dict(results)
    ts_all = np.stack([ts_dict[p] for p in pids], axis=0)  # (N, 152, 112)
    print(f"Raw timeseries extracted: shape={ts_all.shape} in {time.time()-t1:.1f}s")

    # Check for any zero-variance or NaN ROI across ALL subjects
    bad_nan = np.isnan(ts_all).sum()
    roi_stds = ts_all.std(axis=1)  # (N, 112)
    bad_const = np.argwhere(roi_stds < 1e-6)
    print(f"NaNs in raw timeseries: {bad_nan}; constant (std<1e-6) (subj, roi) pairs: {len(bad_const)}")
    if len(bad_const) > 0:
        for s_i, r_i in bad_const[:20]:
            print(f"  WARN: {pids[s_i]} ROI {r_i} ({roi_meta.loc[r_i, 'roi_name']}) std={roi_stds[s_i, r_i]}")

    np.savez_compressed(
        os.path.join(DATA_DIR, "roi_timeseries_raw.npz"),
        participant_ids=np.array(pids),
        timeseries=ts_all,
    )

    # Compute FC matrices (no-GSR primary & +GSR sensitivity)
    n_subj = len(pids)
    fc_parcel_nogsr = np.empty((n_subj, 6216), dtype=np.float32)
    fc_net_nogsr = np.empty((n_subj, 36), dtype=np.float32)
    fc_parcel_gsr = np.empty((n_subj, 6216), dtype=np.float32)
    fc_net_gsr = np.empty((n_subj, 36), dtype=np.float32)
    n_kept = np.empty(n_subj, dtype=np.int32)

    for i, pid in enumerate(pids):
        e1, n1, nk = compute_fc_pair(ts_all[i], pid, net_idx, add_gsr=False)
        e2, n2, _ = compute_fc_pair(ts_all[i], pid, net_idx, add_gsr=True)
        fc_parcel_nogsr[i] = e1
        fc_net_nogsr[i] = n1
        fc_parcel_gsr[i] = e2
        fc_net_gsr[i] = n2
        n_kept[i] = nk

    # Save network pair labels & parcel edge indices
    niu = np.triu_indices(8, k=0)
    net_pair_labels = [
        f"{NETWORK_ORDER[a]}–{NETWORK_ORDER[b]}" if a != b else f"{NETWORK_ORDER[a]} (within)"
        for a, b in zip(niu[0], niu[1])
    ]

    for name, arr in [
        ("fc_parcel_nogsr", fc_parcel_nogsr),
        ("fc_net_nogsr", fc_net_nogsr),
        ("fc_parcel_gsr", fc_parcel_gsr),
        ("fc_net_gsr", fc_net_gsr),
    ]:
        assert np.isfinite(arr).all(), f"Non-finite values in {name}!"

    np.savez_compressed(
        os.path.join(DATA_DIR, "fc_matrices.npz"),
        participant_ids=np.array(pids),
        fc_parcel_nogsr=fc_parcel_nogsr,
        fc_net_nogsr=fc_net_nogsr,
        fc_parcel_gsr=fc_parcel_gsr,
        fc_net_gsr=fc_net_gsr,
        net_pair_labels=np.array(net_pair_labels),
        network_order=np.array(NETWORK_ORDER),
        n_kept_trs=n_kept,
    )

    mean_fd = qc["mean_fd"].to_numpy(dtype=np.float64)
    print(f"Kept TRs after FD<=0.5 censoring: min={n_kept.min()}, median={int(np.median(n_kept))}, mean={n_kept.mean():.1f}")
    qc_fc_check(fc_parcel_nogsr, mean_fd, "Parcel no-GSR")
    qc_fc_check(fc_parcel_gsr, mean_fd, "Parcel +GSR")
    qc_fc_check(fc_net_nogsr, mean_fd, "Network no-GSR")
    qc_fc_check(fc_net_gsr, mean_fd, "Network +GSR")
    print(f"All FC matrices saved cleanly in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
