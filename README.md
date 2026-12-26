# Brain Morphology and Transdiagnostic Activation-Related Connectivity in Adult ADHD, Bipolar I Disorder, and Their Comorbidity

**Author:** Min Seob Kim  
**Affiliation:** City Hall Station Saint Mary's Psychiatric Clinic  
**Dataset:** UCLA Consortium for Neuropsychiatric Phenomics LA5c Study (OpenNeuro [`ds000030`](https://openneuro.org/datasets/ds000030), CC0)  
**Target Journal:** *Biological Psychiatry: Cognitive Neuroscience and Neuroimaging* (Archival Report)

---

## Overview

This repository provides the reproducible analysis code and complete 125-component cross-validation permutation summary table accompanying the manuscript *"Brain Morphology and Transdiagnostic Activation-Related Connectivity in Adult ADHD, Bipolar I Disorder, and Their Comorbidity."*

### Summary of Main Findings

1. **Structural Differentiation of Adult ADHD and Bipolar I Disorder:** Across 90 adults with ADHD or bipolar I disorder (BD), atlas-free vertex-wise `fsaverage5` cortical thickness and surface area (37,430 features, 10 mm FWHM cortical-only geodesic smoothing) distinguished recorded diagnostic groups (cross-validated *r* = 0.413, matched repeated-CV permutation *p* = 0.0002, *p*_Holm = 0.0004; LCGO *r* = 0.430, *p* = 0.0008), converging strongly with Desikan–Killiany parcellation (*r* = 0.938; *q*_45 = 0.009, *q*_125 = 0.025) and Morphometric INverse Divergence (MIND; *r* = 0.704). Regional cortical volume (thickness × area) cancelled these opposing effects (*r* = 0.144, *p* = 0.155).
2. **Within-Diagnosis Activation-Related Functional Connectivity:** Across 98 participants with ADHD, BD, or schizophrenia-spectrum disorders, somatomotor–limbic and somatomotor–default connectivity covaried with motor energy, excitement, elevated mood, irritability, and tension opposing motor retardation and blunted affect (*r* = 0.340, *p* = 0.0032, *q* = 0.067). This dimension persisted after removing diagnostic group differences from both imaging and clinical measures inside every cross-validation fold (*r* = 0.288, matched within-diagnosis permutation *p* = 0.011; weight cosines > 0.95).
3. **Multi-Level Profile of Comorbid ADHD:** Twelve comorbid BD+ADHD participants withheld during model estimation matched ADHD-only on core attentional and hyperactive symptoms while displaying higher affective/impulsive burden, BD-leaning-to-intermediate vertex-wise morphology (*n* = 18 full T1w: −0.011 [70.4%]; *n* = 12 fMRI: −0.188 [39.4%]), and numerically higher activation-related connectivity (+0.431) than either single-disorder group.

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
    └── 17_vertex_sbm_pipeline.py             # fsaverage5 vertex-wise CT+SA resampling, PLSC & audit helpers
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
