"""Portable path configuration and dynamic module loader for adhd-bd-brain-dimensions.

Set the DS000030_BASE_DIR environment variable to point to your local OpenNeuro
ds000030 root directory (containing phenotype/, participants.tsv, derivatives/).
If unset, defaults to the repository root directory.
"""
from __future__ import annotations

import os
from importlib.machinery import SourceFileLoader

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
BASE_DIR = os.path.abspath(os.environ.get("DS000030_BASE_DIR", REPO_ROOT))

PHENO_DIR = os.path.join(BASE_DIR, "phenotype")
ANALYSIS_DIR = os.path.join(BASE_DIR, "analysis")
DATA_DIR = os.path.join(ANALYSIS_DIR, "data")
U_DIR = os.path.join(ANALYSIS_DIR, "unified")
U_DATA = os.path.join(U_DIR, "data")
U_TABLES = os.path.join(U_DIR, "tables")
U_FIGS = os.path.join(U_DIR, "figures")
OMNI_DIR = os.path.join(U_DIR, "omnibus")
REV_DIR = os.path.join(ANALYSIS_DIR, "revised")
SUB_DIR = os.path.join(ANALYSIS_DIR, "submission")
FIG_DIR = os.path.join(SUB_DIR, "figures")


def load_src_module(alias: str, filename: str):
    """Load a sibling analysis script from src/ by filename."""
    path = os.path.join(SRC_DIR, filename)
    return SourceFileLoader(alias, path).load_module()
