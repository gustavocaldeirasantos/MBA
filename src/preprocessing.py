"""Etapa 2 — Limpeza, tratamento de nulos e engenharia de atributos.

Duas decisões de interpretação são críticas neste dataset:

1. **A coluna ``admission`` "ausente" não é um dado faltante** — representa
   candidatos **negados** (Deny). Os ~5,2 mil nulos viram a categoria majoritária
   do alvo. Tratar isso errado (descartando os nulos) distorceria toda a análise.

2. **``race`` é nula exatamente para candidatos internacionais** (a etnia só é
   coletada de domésticos). Não é ruído: é estrutural. Marcamos como categoria
   própria em vez de imputar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def _tratar_alvo(df: pd.DataFrame) -> pd.DataFrame:
    """Decodifica o status de admissão e cria o alvo binário.

    - ``status``: Admit / Waitlist / Deny (categórico, legível).
    - ``admitted``: 1 se Admit, 0 caso contrário (alvo da classificação).
    """
    df = df.copy()
    df["status"] = df["admission"].fillna("Deny").str.strip()
    df["admitted"] = (df["status"] == "Admit").astype(int)
    return df


def _tratar_race(df: pd.DataFrame) -> pd.DataFrame:
    """Marca a etnia ausente (candidatos internacionais) como categoria própria."""
    df = df.copy()
    df["race"] = df["race"].fillna("International (N/A)")
    return df


def _criar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria variáveis derivadas com valor analítico."""
    df = df.copy()

    # Score acadêmico combinado: GPA e GMAT padronizados (z-score) e somados.
    for col in ("gpa", "gmat"):
        df[f"{col}_z"] = (df[col] - df[col].mean()) / df[col].std()
    df["score_academico"] = df["gpa_z"] + df["gmat_z"]

    # Faixa de experiência profissional.
    df["faixa_exp"] = pd.cut(
        df["work_exp"],
        bins=[0, 3, 5, 7, 20],
        labels=["≤3 anos", "4-5 anos", "6-7 anos", "8+ anos"],
    )
    return df


def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Pipeline completo de limpeza e engenharia de atributos."""
    df = _tratar_alvo(df_raw)
    df = _tratar_race(df)
    df = _criar_features(df)

    df = df.drop_duplicates(subset="application_id").reset_index(drop=True)

    taxa = df["admitted"].mean()
    print(
        f"[preprocessing] {len(df):,} candidaturas | "
        f"taxa de admissão = {taxa:.1%} "
        f"(Admit={int(df['admitted'].sum()):,}, demais={int((1 - df['admitted']).sum()):,})."
    )
    print(f"[preprocessing] Distribuição do status: {df['status'].value_counts().to_dict()}")
    return df


def save_processed(df: pd.DataFrame) -> None:
    """Persiste a base limpa em Parquet (com fallback para CSV)."""
    config.ensure_directories()
    try:
        df.to_parquet(config.PROCESSED_FILE, index=False)
        print(f"[preprocessing] Base salva em {config.PROCESSED_FILE}")
    except Exception as exc:  # pragma: no cover
        fallback = config.PROCESSED_FILE.with_suffix(".csv")
        df.to_csv(fallback, index=False)
        print(f"[preprocessing] Parquet indisponível ({exc}); base salva em {fallback}")


if __name__ == "__main__":
    from src.data_loader import load_raw_data

    df_limpo = clean_data(load_raw_data())
    save_processed(df_limpo)
    print(df_limpo.head())
