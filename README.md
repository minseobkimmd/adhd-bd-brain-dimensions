# Cortical Dimensions of Diagnostic Differentiation and Symptom Burden in Adult ADHD and Bipolar I Disorder

**Author:** Min Seob Kim, MD, PhD  
**Affiliation:** City Hall Station Saint Mary's Psychiatric Clinic, Seoul, Republic of Korea  
**Dataset:** UCLA Consortium for Neuropsychiatric Phenomics LA5c Study (OpenNeuro [`ds000030`](https://openneuro.org/datasets/ds000030), CC0)  
**Target Journal:** *Biological Psychiatry: Cognitive Neuroscience and Neuroimaging* (Archival Report)

> **Status:** Private repository during peer review. Available to editors and reviewers upon request; will be made publicly accessible upon publication.

---

## Overview

This repository provides the reproducible analysis code and complete 125-component parcel/network cross-validation permutation catalog accompanying the manuscript *"Cortical Dimensions of Diagnostic Differentiation and Symptom Burden in Adult ADHD and Bipolar I Disorder."*

### Summary of Main Findings

1. **Global Cortical Thickness–Area Contrast & Volume Cancellation:** Integrated PLSC (*N* = 72: 41 ADHD-only, 31 BD-only) recovered a diagnostic dimension (CV *r* = +0.433, *p* = 0.0006, *q* = 0.0036) aligned with global thickness–area contrast (*r* = +0.898). A single intracranial volume–adjusted logarithmic contrast (`D₆₈ = mean(log SA − log CT)`) differentiated disorders more strongly than native FreeSurfer `CortexVol` (AUC = 0.766 vs. 0.573; DeLong *p* = 0.010), primarily reflecting ADHD-only deviation from healthy controls (*d* = −0.78 vs. BD-only +0.04) and attenuating without eTIV adjustment (AUC = 0.594). Across 68 Desikan–Killiany parcels (89.7%) and 18,704 `fsaverage5` vertices (70.6%), opposing CT and SA shifts attenuated mean log-volume effects by 55.0% and 44.4%, respectively.
2. **Global-Adjusted Regional Morphology & Relative Surface Area:** After removing global cortical metrics and diagnostic means, regional morphology covaried with 14 affective–impulsive symptom scales (CV *r* = +0.342, *p* = 0.010, *q* = 0.020), closely tracked by centered log-ratio relative surface area (`SA CLR`: CV *r* = +0.334; brain-score *r* = 0.809 overall, 0.942 in BD-I). Within-group associations were descriptively concentrated in BD-I (*r* = +0.524–+0.532 vs. +0.006–+0.051 in ADHD-only), amid sixfold greater symptom variance in BD-I.
3. **Same-Sample Structure vs. Function Boundary & Comorbid Positioning:** In matched 40×5 cross-validated comparisons (`v2/12_run_struct_vs_func_head2head.py`), resting-state functional connectivity (rsFC) did not generalize inside ADHD and BD alone (*N* = 71/59) and captured an orthogonal activation–retardation axis only when schizophrenia-spectrum adults were included (*N* = 98 clinician 8-scale set, within-diagnosis *r* = +0.285; individual-level brain-score concordance *r* = −0.158 to +0.026). Withheld comorbid BD+ADHD adults (*n* = 18; contextualized via Zvinyatskovskiy, 2015) showed mean diagnostic scores between single-disorder groups with wide confidence intervals (`D₆₈` 72.5% [17.4%, 128.7%]; fMRI-passing *n* = 12: 37.1%–40.6%).

---

## Repository Structure

```text
adhd-bd-brain-dimensions/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── results/
│   ├── Table_S_All125_Discovery_CV_Permutations.csv
│   └── v2/                                   # Final v2 aggregate summary CSVs (Tables S2-S3, S7-S8, S10)
│       ├── v2_diag5_alpha_sweep.csv
│       ├── v2_h2h_clinical_weights.csv
│       ├── v2_h2h_crossmodal_transfer.csv
│       ├── v2_h2h_n59_rank1_infold_fixed.csv
│       ├── v2_h2h_n71_n98_summary.csv
│       ├── v2_slope_hc3_and_comorbid_cis.csv
│       ├── v2_t1_n72_plsc_table2.csv
│       ├── v2_t1_n72_rank1_infold_fixed.csv
│       └── v2_t1_n72_sa_family_fdr.csv
├── v2/                                       # Primary v2 cortical morphology & head-to-head pipeline
│   ├── 01_run_unified_v2_pipeline.py         # Unified multimodal PLSC discovery (N = 59)
│   ├── 02_plot_unified_v2_summary.py         # Summary diagnostics plot
│   ├── 03_run_unified_v2_rank2_diagnostics.py# Rank-2 subspace, alpha sweep & ablation diagnostics
│   ├── 04_plot_rank2_diagnostics.py          # Rank-2 diagnostics figure
│   ├── 05_run_final_5_verifications.py       # 2x2 global x Dx removal, global models & simulations
│   ├── 06_plot_final_5_verifications.py      # 5-part verification figure
│   ├── 07_run_final_6_freeze.py              # CortexVol, allometry, SA CLR & BD-only confounder checks
│   ├── 08_plot_final_6_freeze.py             # Freeze verification figure
│   ├── 09_fix_pcorr_and_infold_dir.py        # Rank-adjusted partial correlations & directional AUCs
│   ├── 10_run_t1_n72_plsc_discovery_table.py # Primary T1w N = 72 integrated PLSC discovery table
│   ├── 11_fix_rank1_clr_and_cis.py           # Leak-free N = 72 rank-1, HC3 slopes & comorbid 95% CIs
│   ├── 12_run_struct_vs_func_head2head.py    # Same-sample Structure vs. Function PLSC & N = 59 rank-1
│   └── generate_v2_figures.py                # Reproduces final v2 Figures 1-4 (300 DPI)
└── src/                                      # Stage 1 historical lineage (45 models, 125 LVs)
    ├── paths.py                              # Portable path configuration (DS000030_BASE_DIR)
    ├── 01_build_cohort_and_phenotypes.py     # Cohort QC, SCID audit, clinical/self-report tables
    ├── 02_extract_fc.py                      # Resting-state fMRI denoising & Schaefer-100/AAL-12 FC
    ├── 03_plsc_core.py                       # Core PLSC, deconfounding, permutation & bootstrap routines
    ├── 04_scid_coding.py                     # Recorded DSM-IV SCID multi-diagnosis coding utilities
    ├── 05_build_freesurfer_features.py       # Desikan-Killiany CT, SA, and subcortical volumes (150)
    ├── 06_build_mind_networks.py             # MIND cortical similarity networks (68 degree, 2,278 edges)
    ├── 07_discovery_3tier_plsc.py            # ComBat + 3-tier x 5-block discovery PLSC (45 models, 125 LVs)
    ├── 08_brain_surface_utils.py             # Cortical surface plotting utilities (nilearn/FreeSurfer)
    ├── 09_multiblock_plsc.py                 # Balanced 2x2 multiblock PLSC sensitivity analysis
    ├── 10_lcgo_and_sensitivity.py            # LCGO projection, 2x2 interaction & medication/scanner checks
    ├── 11_within_dx_and_clinical_models.py   # Covariance decomposition & 52-item clinical domain analyses
    ├── 12_specificity_refit_audit.py         # Matched-sample 2x2 specificity full-pipeline refit audit
    ├── 13_matched_cv_permutations.py         # Gram-kernel matched 200-split (40x5) CV permutation engine
    ├── 14_final_all125_and_signonly_bsr.py   # All-125 matched CV permutations, no-eTIV within-dx & LV1 BSRs
    ├── 15_generate_submission_figures.py     # Reproduces submission Figures 1-4 (300 DPI)
    ├── 16_editor_triage_sensitivities.py     # OLS scanner, MDD/SUD, no-GSR & SAGER sex-stratified checks
    ├── 17_vertex_sbm_pipeline.py             # fsaverage5 vertex-wise CT+SA resampling, PLSC & audit helpers
    └── 18_advisor_major_revision_analyses.py # Global vs. regional, log-volume cancellation, LODO & FL perms
```

No raw OpenNeuro participant data, NIfTI volumes, FreeSurfer surfaces, or intermediate binary caches are included in this repository.

---

## Data Requirements

Download the publicly available **UCLA Consortium for Neuropsychiatric Phenomics LA5c** dataset (`ds000030`) and its preprocessed derivatives from OpenNeuro (`https://openneuro.org/datasets/ds000030`, CC0 license).

Expected directory layout under `$DS000030_BASE_DIR`:

```text
<DS000030_BASE_DIR>/
├── participants.tsv
├── phenotype/
│   ├── scid.tsv
│   ├── acds_adult.tsv
│   ├── ymrs.tsv
│   ├── hamilton.tsv
│   ├── bprs.tsv
│   └── ... (self-report phenotypic TSV files)
└── derivatives/
    ├── fmriprep/        # Preprocessed resting-state fMRI + confounds TSVs
    └── freesurfer/      # FreeSurfer recon-all outputs (aparc/aseg stats, sphere.reg & fsaverage5 template)
```

---

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/minseobkimmd/adhd-bd-brain-dimensions.git
cd adhd-bd-brain-dimensions
pip install -r requirements.txt
```

---

## Reproducing the Analysis

Set `DS000030_BASE_DIR` to the root folder containing your downloaded `ds000030` dataset, then execute the pipeline in order:

```bash
# Linux / macOS
export DS000030_BASE_DIR="/path/to/ds000030"

# Windows PowerShell
$env:DS000030_BASE_DIR = "D:\path\to\ds000030"
```

```bash
# 1. Feature extraction & cohort construction (required for both Stage 1 and v2)
python src/01_build_cohort_and_phenotypes.py
python src/02_extract_fc.py
python src/05_build_freesurfer_features.py
python src/06_build_mind_networks.py

# 2. Primary v2 cortical morphology, head-to-head comparisons & Figures 1-4
python v2/01_run_unified_v2_pipeline.py
python v2/03_run_unified_v2_rank2_diagnostics.py
python v2/05_run_final_5_verifications.py
python v2/07_run_final_6_freeze.py
python v2/09_fix_pcorr_and_infold_dir.py
python v2/10_run_t1_n72_plsc_discovery_table.py
python v2/11_fix_rank1_clr_and_cis.py
python v2/12_run_struct_vs_func_head2head.py
python v2/generate_v2_figures.py

# 3. Optional Stage 1 historical lineage (45 models, 125 LVs & vertex-wise checks)
python src/07_discovery_3tier_plsc.py
python src/09_multiblock_plsc.py
python src/10_lcgo_and_sensitivity.py
python src/11_within_dx_and_clinical_models.py
python src/12_specificity_refit_audit.py
python src/14_final_all125_and_signonly_bsr.py
python src/15_generate_submission_figures.py
python src/16_editor_triage_sensitivities.py
python src/17_vertex_sbm_pipeline.py
python src/18_advisor_major_revision_analyses.py
```

### Included Summary Results

- `results/Table_S_All125_Discovery_CV_Permutations.csv` contains complete machine-readable statistics for all 125 single-block discovery latent variables across 45 configuration × modality models, including explained covariance, full-sample permutation *p*, 40×5 cross-validated mean *r*, fold-level SD, repeat-level SD, positive-fold fraction, matched permutation count (*B* = 1,000 or 5,000), exceedances, matched *p*_cv, and Benjamini–Hochberg *q*_cv.
- `results/v2/` contains all nine aggregate (non-subject-level) v2 summary CSVs cited in Supplementary Tables S2, S3, S7, S8, and S10:
  - `v2_t1_n72_plsc_table2.csv`, `v2_t1_n72_rank1_infold_fixed.csv`, and `v2_t1_n72_sa_family_fdr.csv` (primary T1w *N* = 72 PLSC discovery, leak-free rank-1 audit, and SA family FDR);
  - `v2_diag5_alpha_sweep.csv` (continuous diagnosis-weighting *α* sweep, *N* = 59);
  - `v2_slope_hc3_and_comorbid_cis.csv` (HC3/Freedman–Lane slope tests and withheld BD+ADHD 95% CIs);
  - `v2_h2h_n71_n98_summary.csv`, `v2_h2h_crossmodal_transfer.csv`, `v2_h2h_clinical_weights.csv`, and `v2_h2h_n59_rank1_infold_fixed.csv` (same-sample structure vs. function head-to-head PLSC and leak-free *N* = 59 rank-1 audit).

---

## License and Funding

Released under the [MIT License](LICENSE). This work received no external grant funding.

## Citation

If you use this code, please cite the accompanying manuscript (details to be added upon publication) and the original UCLA CNP LA5c dataset paper:

> Poldrack RA, Congdon E, Triplett W, Gorgolewski KJ, Karlsgodt KH, Mumford JA, et al. (2016). A phenome-wide examination of neural and cognitive function. *Scientific Data*, 3, 160110.
