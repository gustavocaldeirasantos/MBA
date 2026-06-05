"""Módulo de visualização — funções de plotagem reutilizáveis."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config

sns.set_theme(style="whitegrid", palette="rocket")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titleweight"] = "bold"


def _salvar(fig: plt.Figure, nome: str | None) -> None:
    if nome:
        config.ensure_directories()
        caminho = config.FIGURES_DIR / nome
        fig.savefig(caminho, bbox_inches="tight")
        print(f"[visualization] Figura salva em {caminho}")


def plot_distribuicoes(df: pd.DataFrame, salvar_como: str | None = None) -> plt.Figure:
    """Histogramas das métricas numéricas (GPA, GMAT, experiência)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col in zip(axes, config.NUMERIC_COLS):
        sns.histplot(df[col], kde=True, ax=ax, color="#b5179e")
        ax.set_title(col)
    fig.suptitle("Distribuição das métricas dos candidatos", fontweight="bold", y=1.03)
    fig.tight_layout()
    _salvar(fig, salvar_como)
    return fig


def plot_notas_por_admissao(df: pd.DataFrame, coluna: str = "gmat", salvar_como: str | None = None) -> plt.Figure:
    """Distribuição de uma métrica entre admitidos e não admitidos."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(data=df, x="admitted", y=coluna, ax=ax, inner="quartile")
    ax.set_xticklabels(["Não admitido", "Admitido"])
    ax.set_title(f"{coluna.upper()} por resultado de admissão")
    ax.set_xlabel("")
    fig.tight_layout()
    _salvar(fig, salvar_como)
    return fig


def plot_taxa_admissao(resumo: pd.DataFrame, titulo: str, salvar_como: str | None = None) -> plt.Figure:
    """Barras da taxa de admissão por categoria (saída de ``taxa_admissao_por``)."""
    dados = resumo.sort_values("taxa_admissao_%")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=dados["taxa_admissao_%"], y=dados.index.astype(str), ax=ax, palette="rocket")
    ax.set_title(titulo)
    ax.set_xlabel("Taxa de admissão (%)")
    ax.set_ylabel("")
    fig.tight_layout()
    _salvar(fig, salvar_como)
    return fig


def plot_matriz_correlacao(matriz: pd.DataFrame, titulo: str, salvar_como: str | None = None) -> plt.Figure:
    """Heatmap de uma matriz de correlação."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matriz, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title(titulo)
    fig.tight_layout()
    _salvar(fig, salvar_como)
    return fig


def plot_odds_ratios(coefs: pd.DataFrame, salvar_como: str | None = None) -> plt.Figure:
    """Gráfico de odds ratios da regressão logística (exclui a constante)."""
    dados = coefs.drop(index="const", errors="ignore").sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(9, 6))
    cores = ["#2a9d8f" if v >= 1 else "#e76f51" for v in dados["odds_ratio"]]
    ax.barh(dados.index.astype(str), dados["odds_ratio"], color=cores)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Odds ratios — efeito de cada fator na chance de admissão")
    ax.set_xlabel("Odds ratio (>1 favorece, <1 reduz)")
    fig.tight_layout()
    _salvar(fig, salvar_como)
    return fig


def plot_matriz_confusao(matriz: np.ndarray, salvar_como: str | None = None) -> plt.Figure:
    """Heatmap da matriz de confusão do classificador."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matriz, annot=True, fmt="d", cmap="Purples",
                xticklabels=["Não adm.", "Admitido"], yticklabels=["Não adm.", "Admitido"], ax=ax)
    ax.set_title("Matriz de confusão — previsão de admissão")
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    fig.tight_layout()
    _salvar(fig, salvar_como)
    return fig


if __name__ == "__main__":
    from src.data_loader import load_raw_data
    from src.eda_advanced import matriz_correlacao
    from src.preprocessing import clean_data

    df = clean_data(load_raw_data())
    plot_distribuicoes(df, salvar_como="dist.png")
    plot_matriz_correlacao(matriz_correlacao(df), "Correlação", salvar_como="corr.png")
    print("Figuras de exemplo geradas.")
