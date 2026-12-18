"""Central project settings for DocuMind AI.

This file holds paths and default values in one place. Other modules import
from here, so a setting is changed in one location only.
"""

from pathlib import Path

# Project root folder = the folder that contains this "documind" package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folder paths used across the project.
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_docs"
EVAL_DIR = DATA_DIR / "eval"

# File types the ingestion pipeline accepts.
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
