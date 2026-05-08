"""Корневые пути проекта (единая точка для артефактов и данных)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
