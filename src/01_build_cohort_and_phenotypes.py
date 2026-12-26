"""Step 1: Build master cohort table, motion QC, SCID 5-group labels, clinical/self-report phenotypes,
medication flags, CONSORT exclusion breakdown, and publication Table 1.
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
from scipy import stats

# BASE_DIR imported from paths.py
PHENO_DIR = os.path.join(BASE_DIR, "phenotype")
FMRIPREP_DIR = os.path.join(BASE_DIR, "fmriprep")
OUT_DIR = os.path.join(BASE_DIR, "analysis")
DATA_DIR = os.path.join(OUT_DIR, "data")
TABLE_DIR = os.path.join(OUT_DIR, "tables")
FIG_DIR = os.path.join(OUT_DIR, "figures")

for d in (OUT_DIR, DATA_DIR, TABLE_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)

PRIMARY_CLINICAL_COLS = [
    "adult_attention",
    "adult_hyperactivity",
    "ymrs_score",
    "hamd_17",
    "bprs_positive",
    "bprs_negative",
    "bprs_mania",
    "bprs_depanx",
]

SECONDARY_SELFREPORT_COLS = [
    "asrs_score",
    "bipollarii_mood",
    "bipollarii_energy",
    "chaphypo_total",
    "bis_2attimp",
    "bis_2motimp",
    "bis_2npimp",
    "bis_total",
    "hopkins_depression",
    "hopkins_anxiety",
    "hopkins_globalseverity",
]

MED_KEYWORDS = {
    "med_antipsychotic": [
        "aripiprazole", "abilify", "quetiapine", "seroquel", "olanzapine", "zyprexa",
        "risperidone", "risperdal", "ziprasidone", "geodon", "paliperidone", "invega",
        "clozapine", "clozaril", "fluphenazine", "prolixin", "haloperidol", "haldol",
        "lurasidone", "latuda", "perphenazine", "trilafon", "chlorpromazine", "thorazine",
        "thiothixene", "navane", "loxapine", "asenapine", "saphris", "iloperidone",
    ],
    "med_mood_stabilizer": [
        "lithium", "eskalith", "lithonate", "lithobid", "divalproex", "depakote",
        "valpro", "lamotrigine", "lamictal", "topiramate", "topamax", "oxcarbazepine",
        "trileptal", "carbamazepine", "tegretol",
    ],
    "med_antidepressant": [
        "escitalopram", "lexapro", "citalopram", "celexa", "fluoxetine", "prozac",
        "sertraline", "zoloft", "paroxetine", "paxil", "bupropion", "wellbutrin",
        "venlafaxine", "effexor", "duloxetine", "cymbalta", "mirtazapine", "remeron",
        "trazodone", "desyrel", "desvenlafaxine", "pristiq", "amitriptyline",
        "nortriptyline", "selegiline", "atapryl", "eldepryl", "fluvoxamine", "luvox",
    ],
    "med_stimulant": [
        "adderall", "amphetamine", "dextroamphetamine", "methylphenidate", "ritalin",
        "concerta", "metadate", "vyvanse", "lisdexamfetamine", "dexedrine", "focalin",
        "strattera", "atomoxetine", "dexmethylphenidate",
    ],
}

SENTINEL_CODES = {-9999, -999, 999, 9999, -99, 99999}


def clean_numeric(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    vals = vals.mask(vals.isin(SENTINEL_CODES), np.nan)
    return vals


def compute_motion_qc(pid: str) -> dict:
    cf_path = os.path.join(FMRIPREP_DIR, pid, "func", f"{pid}_task-rest_bold_confounds.tsv")
    if not os.path.exists(cf_path):
        return {
            "n_trs": np.nan,
            "mean_fd": np.nan,
            "max_fd": np.nan,
            "n_fd_gt05": np.nan,
            "pct_fd_gt05": np.nan,
        }
    cf = pd.read_csv(cf_path, sep="\t")
    fd = pd.to_numeric(cf["FramewiseDisplacement"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    n_trs = len(fd)
    n_gt05 = int(np.sum(fd > 0.5))
    return {
        "n_trs": n_trs,
        "mean_fd": float(np.mean(fd)),
        "max_fd": float(np.max(fd)),
        "n_fd_gt05": n_gt05,
        "pct_fd_gt05": float(100.0 * n_gt05 / n_trs),
    }


def parse_scid(row: pd.Series) -> dict:
    dx = row["diagnosis"]
    has_adhd = 0
    adhd_status = "None"
    mdd_life = 0
    sud_life = 0
    bp_active = 0
    bp_dx_str = ""

    for i in range(1, 9):
        raw = row.get(f"scid_dx{i}")
        if pd.isna(raw):
            continue
        s = str(raw).strip()
        if not s or s.lower() == "n/a":
            continue
        alc = row.get(f"scid_alc{i}")

        if s.startswith("314.") or "Attention-Deficit" in s:
            has_adhd = 1
            if pd.notna(alc) and float(alc) == 1.0:
                adhd_status = "Current"
            elif adhd_status != "Current":
                adhd_status = "Past"

        if any(s.startswith(p) for p in ("296.2", "296.3", "311", "300.4")) or \
           any(k in s for k in ("Major Depressive", "Depressive Disorder", "Dysthymic")):
            mdd_life = 1

        if any(s.startswith(p) for p in ("303.", "304.", "305.")):
            sud_life = 1

        if any(s.startswith(p) for p in ("296.0", "296.4", "296.5", "296.6", "296.7")) or "Bipolar I" in s:
            bp_dx_str = s
            sl = s.lower()
            if ("full remission" not in sl) and ("partial remission" not in sl) and ("unspecified" not in sl):
                bp_active = 1

    if dx == "BIPOLAR":
        scid_group5 = "BP+ADHD" if has_adhd else "BP-only"
        bp_adhd_detail = f"BP+ADHD_{'cur' if adhd_status == 'Current' else 'past'}" if has_adhd else "BP-only"
    else:
        scid_group5 = dx
        bp_adhd_detail = dx

    return {
        "scid_group5": scid_group5,
        "bp_adhd_detail": bp_adhd_detail,
        "scid_adhd_lifetime": has_adhd,
        "scid_adhd_status": adhd_status,
        "scid_mdd_lifetime": mdd_life,
        "scid_sud_lifetime": sud_life,
        "bp_active_episode": bp_active if dx == "BIPOLAR" else np.nan,
        "bp_primary_dx": bp_dx_str if dx == "BIPOLAR" else "",
    }


def parse_medications(med_df: pd.DataFrame) -> pd.DataFrame:
    out_rows = []
    for _, row in med_df.iterrows():
        active_names = []
        for i in range(1, 21):
            nc, uc = f"med_name{i}", f"med_use{i}"
            if nc in med_df.columns and uc in med_df.columns:
                use_val = pd.to_numeric(row.get(uc), errors="coerce")
                name_val = row.get(nc)
                if use_val == 1 and pd.notna(name_val):
                    txt = str(name_val).strip().lower()
                    if txt and txt != "n/a":
                        active_names.append(txt)
        joined = " | ".join(active_names)
        flags = {"participant_id": row["participant_id"], "n_current_meds": len(active_names)}
        any_psych = 0
        for cls_name, kws in MED_KEYWORDS.items():
            hit = int(any(re.search(re.escape(kw), joined) for kw in kws))
            flags[cls_name] = hit
            if hit:
                any_psych = 1
        flags["med_any_psychotropic"] = any_psych
        flags["med_active_list"] = joined
        out_rows.append(flags)
    return pd.DataFrame(out_rows)


def main():
    part = pd.read_csv(os.path.join(BASE_DIR, "participants.tsv"), sep="\t")
    man = pd.read_csv(os.path.join(BASE_DIR, "subject_manifest.csv"))
    df = part.merge(
        man[["participant_id", "n_fmriprep_rest_files"]],
        on="participant_id",
        how="left",
    )
    df["n_fmriprep_rest_files"] = df["n_fmriprep_rest_files"].fillna(0).astype(int)
    df["gender_M"] = (df["gender"] == "M").astype(int)
    df["scanner_35426"] = (pd.to_numeric(df["ScannerSerialNumber"], errors="coerce") == 35426.0).astype(int)

    # Motion QC for subjects with fmriprep rest files
    qc_records = []
    for _, row in df.iterrows():
        rec = {"participant_id": row["participant_id"]}
        if row["n_fmriprep_rest_files"] == 3:
            rec.update(compute_motion_qc(row["participant_id"]))
        else:
            rec.update({
                "n_trs": np.nan, "mean_fd": np.nan, "max_fd": np.nan,
                "n_fd_gt05": np.nan, "pct_fd_gt05": np.nan,
            })
        qc_records.append(rec)
    df = df.merge(pd.DataFrame(qc_records), on="participant_id", how="left")

    # Sequential QC flags for CONSORT
    df["qc_has_fmriprep"] = df["n_fmriprep_rest_files"] == 3
    df["qc_no_ghost"] = df["qc_has_fmriprep"] & (df["ghost_NoGhost"] == "No_ghost")
    df["qc_full_trs"] = df["qc_no_ghost"] & (df["n_trs"] == 152)
    df["qc_pass"] = df["qc_full_trs"] & (df["mean_fd"] <= 0.5) & (df["pct_fd_gt05"] <= 20.0)
    df["is_clinical"] = df["diagnosis"].isin(["ADHD", "BIPOLAR", "SCHZ"]).astype(int)

    # CONSORT summary
    groups = ["CONTROL", "ADHD", "BIPOLAR", "SCHZ"]
    consort_steps = [
        ("Enrolled (participants.tsv)", pd.Series(True, index=df.index)),
        ("With fMRIPrep resting-state outputs (3 files)", df["qc_has_fmriprep"]),
        ("Pass ghosting QC (No_ghost)", df["qc_no_ghost"]),
        ("Complete resting-state length (152 TRs)", df["qc_full_trs"]),
        ("Pass motion QC (mean FD<=0.5 & <=20% FD>0.5)", df["qc_pass"]),
    ]
    consort_rows = []
    for label, mask in consort_steps:
        r = {"step": label}
        for g in groups:
            r[g] = int((mask & (df["diagnosis"] == g)).sum())
        r["Clinical_Total"] = r["ADHD"] + r["BIPOLAR"] + r["SCHZ"]
        r["All_Total"] = int(mask.sum())
        consort_rows.append(r)
    consort_df = pd.DataFrame(consort_rows)
    consort_df.to_csv(os.path.join(TABLE_DIR, "consort_qc.csv"), index=False)
    print("=== CONSORT QC ===")
    print(consort_df.to_string(index=False))

    # Merge SCID
    scid = pd.read_csv(os.path.join(PHENO_DIR, "scid.tsv"), sep="\t")
    tmp = df[["participant_id", "diagnosis"]].merge(scid, on="participant_id", how="left")
    scid_parsed = pd.DataFrame([parse_scid(row) for _, row in tmp.iterrows()])
    scid_parsed["participant_id"] = tmp["participant_id"].values
    df = df.merge(scid_parsed, on="participant_id", how="left")

    # Merge primary clinician-rated symptom scales
    clin_sources = [
        ("acds_adult.tsv", ["adult_attention", "adult_hyperactivity"]),
        ("ymrs.tsv", ["ymrs_score"]),
        ("hamilton.tsv", ["hamd_17"]),
        ("bprs.tsv", ["bprs_positive", "bprs_negative", "bprs_mania", "bprs_depanx"]),
    ]
    for fname, cols in clin_sources:
        t = pd.read_csv(os.path.join(PHENO_DIR, fname), sep="\t")[["participant_id"] + cols].copy()
        for c in cols:
            t[c] = clean_numeric(t[c])
        df = df.merge(t, on="participant_id", how="left")

    # Merge secondary all-subject self-report scales
    sec_sources = [
        ("asrs.tsv", ["asrs_score"]),
        ("bipolar_ii.tsv", ["bipollarii_mood", "bipollarii_energy"]),
        ("chaphyp.tsv", ["chaphypo_total"]),
        ("barratt.tsv", ["bis_2attimp", "bis_2motimp", "bis_2npimp"]),
        ("hopkins.tsv", ["hopkins_depression", "hopkins_anxiety", "hopkins_globalseverity"]),
    ]
    for fname, cols in sec_sources:
        t = pd.read_csv(os.path.join(PHENO_DIR, fname), sep="\t")[["participant_id"] + cols].copy()
        for c in cols:
            t[c] = clean_numeric(t[c])
        df = df.merge(t, on="participant_id", how="left")
    df["bis_total"] = df[["bis_2attimp", "bis_2motimp", "bis_2npimp"]].sum(axis=1, min_count=3)

    # Merge medication flags (missing row => 0 for all subjects since CONTROL has no file rows)
    med = pd.read_csv(os.path.join(PHENO_DIR, "medication.tsv"), sep="\t")
    med_parsed = parse_medications(med)
    df = df.merge(med_parsed, on="participant_id", how="left")
    for c in ["n_current_meds", "med_antipsychotic", "med_mood_stabilizer",
              "med_antidepressant", "med_stimulant", "med_any_psychotropic"]:
        df[c] = df[c].fillna(0).astype(int)
    df["med_active_list"] = df["med_active_list"].fillna("")

    # Also merge demographics education if useful
    demo = pd.read_csv(os.path.join(PHENO_DIR, "demographics.tsv"), sep="\t")
    if "school_yrs" in demo.columns:
        df = df.merge(demo[["participant_id", "school_yrs"]].assign(
            school_yrs=lambda x: clean_numeric(x["school_yrs"])
        ), on="participant_id", how="left")

    # Sanity checks on QC-passing cohort
    qc_df = df[df["qc_pass"]].copy()
    clin_qc = qc_df[qc_df["is_clinical"] == 1].copy()
    print(f"\nQC-passing total: {len(qc_df)} (Clinical={len(clin_qc)}, CONTROL={(qc_df['diagnosis']=='CONTROL').sum()})")
    print("SCID 5-group counts (QC-passing):")
    print(qc_df["scid_group5"].value_counts().reindex(["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]).to_string())
    print("BP+ADHD detail (QC-passing):")
    print(qc_df[qc_df["scid_group5"] == "BP+ADHD"]["bp_adhd_detail"].value_counts().to_string())

    # Verify zero NaNs in primary clinical columns
    n_miss_clin = clin_qc[PRIMARY_CLINICAL_COLS].isna().sum().to_dict()
    print("\nMissing values in PRIMARY_CLINICAL_COLS (clinical QC):", n_miss_clin)
    assert all(v == 0 for v in n_miss_clin.values()), f"Unexpected NaNs in clinical Y: {n_miss_clin}"

    # Verify secondary self-report missingness
    n_miss_sec = qc_df[SECONDARY_SELFREPORT_COLS].isna().sum().to_dict()
    print("Missing values in SECONDARY_SELFREPORT_COLS (all QC):", n_miss_sec)

    # Save master table (all 272 subjects with flags)
    df.to_csv(os.path.join(DATA_DIR, "cohort_master.csv"), index=False)

    # Build Table 1 (QC-passing subjects, 5 SCID groups)
    order5 = ["CONTROL", "ADHD", "BP-only", "BP+ADHD", "SCHZ"]
    t1_rows = []

    def add_cont_row(var_name: str, label: str, clinical_only: bool = False):
        row = {"Variable": label}
        sample_vals = []
        for g in order5:
            sub = qc_df[qc_df["scid_group5"] == g][var_name].dropna()
            if len(sub) == 0:
                row[g] = "—"
            else:
                row[g] = f"{sub.mean():.2f} ± {sub.std(ddof=1):.2f}"
                if (not clinical_only) or (g != "CONTROL"):
                    sample_vals.append(sub.to_numpy())
        if len(sample_vals) >= 2:
            f_stat, p_val = stats.f_oneway(*sample_vals)
            row["Test_stat"] = f"F={f_stat:.2f}"
            row["p_value"] = f"{p_val:.4g}"
        else:
            row["Test_stat"] = ""
            row["p_value"] = ""
        t1_rows.append(row)

    def add_bin_row(var_name: str, label: str, clinical_only: bool = False):
        row = {"Variable": label}
        table = []
        for g in order5:
            sub = qc_df[qc_df["scid_group5"] == g][var_name].dropna()
            if len(sub) == 0:
                row[g] = "—"
            else:
                k = int((sub == 1).sum())
                n = len(sub)
                row[g] = f"{k} ({100*k/n:.1f}%)"
                if (not clinical_only) or (g != "CONTROL"):
                    table.append([k, n - k])
        if len(table) >= 2 and np.sum(table) > 0:
            arr = np.array(table)
            if (arr.sum(axis=0) > 0).all():
                chi2, p_val, _, _ = stats.chi2_contingency(arr)
                row["Test_stat"] = f"χ²={chi2:.2f}"
                row["p_value"] = f"{p_val:.4g}"
            else:
                row["Test_stat"] = ""
                row["p_value"] = ""
        else:
            row["Test_stat"] = ""
            row["p_value"] = ""
        t1_rows.append(row)

    # N row
    n_row = {"Variable": "N"}
    for g in order5:
        n_row[g] = str(int((qc_df["scid_group5"] == g).sum()))
    n_row["Test_stat"] = ""
    n_row["p_value"] = ""
    t1_rows.append(n_row)

    add_cont_row("age", "Age (years)")
    add_bin_row("gender_M", "Sex, Male n (%)")
    if "school_yrs" in qc_df.columns:
        add_cont_row("school_yrs", "Education (years)")
    add_bin_row("scanner_35426", "Scanner 35426 n (%)")
    add_cont_row("mean_fd", "Mean FD (mm)")
    add_cont_row("pct_fd_gt05", "Frames with FD > 0.5 mm (%)")
    add_bin_row("scid_mdd_lifetime", "SCID Lifetime MDD/Depressive n (%)")
    add_bin_row("scid_sud_lifetime", "SCID Lifetime SUD (Past) n (%)")
    for c in ["med_any_psychotropic", "med_antipsychotic", "med_mood_stabilizer",
              "med_antidepressant", "med_stimulant"]:
        add_bin_row(c, f"Current {c.replace('med_', '').replace('_', ' ').title()} n (%)", clinical_only=True)
    for c in PRIMARY_CLINICAL_COLS:
        add_cont_row(c, f"Clinician: {c}", clinical_only=True)
    for c in ["asrs_score", "bipollarii_mood", "bipollarii_energy", "chaphypo_total", "bis_total", "hopkins_globalseverity"]:
        add_cont_row(c, f"Self-report: {c}", clinical_only=False)

    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(os.path.join(TABLE_DIR, "table1_demographics_clinical.csv"), index=False)
    print("\n=== TABLE 1 ===")
    print(t1_df.to_string(index=False))

    # Print medication counts inside clinical QC cohort
    print("\n=== CURRENT MEDICATION IN CLINICAL QC COHORT ===")
    med_cols = ["med_any_psychotropic", "med_antipsychotic", "med_mood_stabilizer", "med_antidepressant", "med_stimulant"]
    print(clin_qc.groupby("scid_group5")[med_cols].sum().reindex(["ADHD", "BP-only", "BP+ADHD", "SCHZ"]).to_string())


if __name__ == "__main__":
    main()
