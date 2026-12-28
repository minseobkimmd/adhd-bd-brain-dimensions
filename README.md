# Cortical Thickness, Surface Area, and Activation-Related Connectivity in Adult ADHD and Bipolar I Disorder: The Position of Comorbid ADHD

**Author:** Min Seob Kim  
**Affiliation:** City Hall Station Saint Mary's Psychiatric Clinic  
**Dataset:** UCLA Consortium for Neuropsychiatric Phenomics LA5c Study (OpenNeuro [`ds000030`](https://openneuro.org/datasets/ds000030), CC0)  
**Target Journal:** *Biological Psychiatry: Cognitive Neuroscience and Neuroimaging* (Archival Report)

---

## Overview

This repository provides the reproducible analysis code and complete 125-component parcel/network cross-validation permutation summary table accompanying the manuscript *"Cortical Thickness, Surface Area, and Activation-Related Connectivity in Adult ADHD and Bipolar I Disorder: The Position of Comorbid ADHD."*

### Summary of Main Findings

1. **Global Cortical-Architecture Opposition & Log-Volume Cancellation:** Two global metrics alone (mean thickness + eTIV-adjusted total surface area) matched full `fsaverage5` vertex-wise differentiation between ADHD and BD (*r* = 0.407 vs. 0.413; score *r* = 0.964), while global-adjusted vertices were non-significant (*r* = 0.161, *p* = 0.120). Across 68 Desikan–Killiany regions, 89.7% (61/68) showed opposing signs (BD thinner, ADHD smaller SA), attenuating log-volume effects by 55.0% (*r* = 0.167 vs. log-contrast *r* = 0.429).
2. **Within-Diagnosis Activation-Related Connectivity & LODO Transfer:** Somatomotor–limbic/default connectivity tracked behavioral activation opposing motor retardation (*r* = 0.340, *p* = 0.0032, *q*_135 = 0.048), persisted after removing diagnosis differences (*r* = 0.288, *p* = 0.011; SCHZ 57.7% covariance share), and transferred significantly from ADHD+BD to SCHZ (*r* = 0.342, *p* = 0.039; reverse *r* = 0.193, *p* = 0.075).
3. **Comorbid Positioning:** Withheld BD+ADHD adults—contextualized via a contemporaneous LA5C recruitment protocol permitting ADHD in BD-I (Zvinyatskovskiy, 2015)—showed intermediate mean morphology sensitive to fMRI eligibility and numerically higher connectivity (*n* = 12, non-significant).

---

## Repository Structure

```text
adhd-bd-brain-dimensions/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── results/
│   └── Table_S_All125_Discovery_CV_Permutations.csv
└── src/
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
# 1. Feature extraction & cohort construction
python src/01_build_cohort_and_phenotypes.py
python src/02_extract_fc.py
python src/05_build_freesurfer_features.py
python src/06_build_mind_networks.py

# 2. Discovery PLSC & multiblock sensitivity
python src/07_discovery_3tier_plsc.py
python src/09_multiblock_plsc.py

# 3. LCGO projection, within-diagnosis decomposition & clinical modeling
python src/10_lcgo_and_sensitivity.py
python src/11_within_dx_and_clinical_models.py
python src/12_specificity_refit_audit.py

# 4. Matched 200-split (40x5) CV permutations (all 125 discovery LVs) & LV1 sign-only BSRs
python src/14_final_all125_and_signonly_bsr.py

# 5. Additional sensitivity checks (OLS scanner, MDD/SUD, no-GSR, SAGER sex-stratified)
python src/16_editor_triage_sensitivities.py

# 6. Publication figures (Figures 1-4, 300 DPI)
python src/15_generate_submission_figures.py
```

### Included Summary Results

`results/Table_S_All125_Discovery_CV_Permutations.csv` contains complete machine-readable statistics for all 125 single-block discovery latent variables across 45 configuration × modality models, including explained covariance, full-sample permutation *p*, 40×5 cross-validated mean *r*, fold-level SD, repeat-level SD, positive-fold fraction, matched permutation count (*B* = 1,000 or 5,000), exceedances, matched *p*_cv, and Benjamini–Hochberg *q*_cv.

---

## License and Funding

Released under the [MIT License](LICENSE). This work received no external grant funding.

## Citation

If you use this code, please cite the accompanying manuscript (details to be added upon publication) and the original UCLA CNP LA5c dataset paper:

> Poldrack RA, Congdon E, Triplett W, Gorgolewski KJ, Karlsgodt KH, Mumford JA, et al. (2016). A phenome-wide examination of neural and cognitive function. *Scientific Data*, 3, 160110.
