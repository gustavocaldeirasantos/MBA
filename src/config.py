"""Configuração central do projeto: caminhos, parâmetros e constantes."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Caminhos
# --------------------------------------------------------------------------- #
ROOT_DIR: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

RAW_FILE: Path = RAW_DATA_DIR / "MBA.csv"
PROCESSED_FILE: Path = PROCESSED_DATA_DIR / "admissoes_limpo.parquet"

# --------------------------------------------------------------------------- #
# Parâmetros de análise
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42

IQR_MULTIPLIER: float = 1.5
ZSCORE_THRESHOLD: float = 3.0

ALPHA: float = 0.05

# Modelagem
TEST_SIZE: float = 0.25
KMEANS_N_CLUSTERS: int = 4

# Variáveis numéricas (preditores acadêmicos/profissionais)
NUMERIC_COLS: list[str] = ["gpa", "gmat", "work_exp"]

# Preditores categóricos usados na modelagem (one-hot)
CATEGORICAL_COLS: list[str] = ["gender", "major", "international"]


def ensure_directories() -> None:
    """Garante que os diretórios de saída existam."""
    for directory in (PROCESSED_DATA_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
