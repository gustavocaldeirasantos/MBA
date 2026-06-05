"""Etapa 4 — Análise Exploratória Avançada (EDA).

* Detecção de outliers (IQR e Z-score).
* Correlação entre as métricas acadêmicas.
* Taxa de admissão por categoria (a leitura bivariada central deste projeto).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def detectar_outliers_iqr(df: pd.DataFrame, coluna: str, multiplicador: float = config.IQR_MULTIPLIER) -> pd.Series:
    """Outliers pelo método do Intervalo Interquartil (Tukey)."""
    serie = df[coluna]
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (serie < q1 - multiplicador * iqr) | (serie > q3 + multiplicador * iqr)


def detectar_outliers_zscore(df: pd.DataFrame, coluna: str, limite: float = config.ZSCORE_THRESHOLD) -> pd.Series:
    """Outliers pelo Z-score (|z| > limite)."""
    z = np.abs(stats.zscore(df[coluna], nan_policy="omit"))
    return pd.Series(z > limite, index=df.index)


def resumo_outliers(df: pd.DataFrame, colunas: list[str] | None = None) -> pd.DataFrame:
    """Compara a contagem de outliers por IQR e por Z-score."""
    colunas = colunas or config.NUMERIC_COLS
    registros: list[dict[str, object]] = []
    for col in colunas:
        iqr_mask = detectar_outliers_iqr(df, col)
        z_mask = detectar_outliers_zscore(df, col)
        registros.append(
            {
                "variavel": col,
                "outliers_iqr": int(iqr_mask.sum()),
                "outliers_iqr_%": round(iqr_mask.mean() * 100, 2),
                "outliers_zscore": int(z_mask.sum()),
                "outliers_zscore_%": round(z_mask.mean() * 100, 2),
            }
        )
    return pd.DataFrame(registros).set_index("variavel")


def matriz_correlacao(df: pd.DataFrame, metodo: str = "pearson", colunas: list[str] | None = None) -> pd.DataFrame:
    """Matriz de correlação entre as métricas numéricas."""
    colunas = colunas or config.NUMERIC_COLS
    return df[colunas].corr(method=metodo)


def taxa_admissao_por(df: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Taxa de admissão por categoria de ``coluna``.

    Núcleo da análise bivariada: mostra quais grupos têm maior/menor chance
    de admissão, com o tamanho de cada grupo (para contextualizar a taxa).
    """
    resumo = (
        df.groupby(coluna)
        .agg(n_candidatos=("admitted", "size"), n_admitidos=("admitted", "sum"),
             taxa_admissao=("admitted", "mean"))
        .sort_values("taxa_admissao", ascending=False)
    )
    resumo["taxa_admissao_%"] = (resumo["taxa_admissao"] * 100).round(2)
    return resumo.drop(columns="taxa_admissao")


def comparativo_admitidos(df: pd.DataFrame, colunas: list[str] | None = None) -> pd.DataFrame:
    """Média das métricas numéricas entre admitidos e não admitidos."""
    colunas = colunas or config.NUMERIC_COLS
    return df.groupby("admitted")[colunas].mean().round(3)


if __name__ == "__main__":
    from src.data_loader import load_raw_data
    from src.preprocessing import clean_data

    df = clean_data(load_raw_data())
    pd.set_option("display.width", 180)
    print("\n=== OUTLIERS ===")
    print(resumo_outliers(df))
    print("\n=== CORRELAÇÃO (PEARSON) ===")
    print(matriz_correlacao(df).round(3))
    print("\n=== TAXA DE ADMISSÃO POR MAJOR ===")
    print(taxa_admissao_por(df, "major"))
    print("\n=== ADMITIDOS vs NÃO ADMITIDOS ===")
    print(comparativo_admitidos(df))
