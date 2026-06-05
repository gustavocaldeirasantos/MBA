"""Etapa 5 — Estatística inferencial.

* Teste t de Welch — admitidos vs não admitidos (GPA, GMAT, experiência).
* ANOVA — GMAT entre as áreas de formação (major).
* Qui-quadrado — associação entre categóricas e admissão (gênero, nacionalidade).
* Intervalos de confiança — paramétrico (t) e bootstrap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src import config


@dataclass
class ResultadoTeste:
    nome: str
    estatistica: float
    p_valor: float
    significativo: bool
    interpretacao: str

    def __str__(self) -> str:
        return (
            f"[{self.nome}] estatística={self.estatistica:.4f}, "
            f"p-valor={self.p_valor:.4g} -> {self.interpretacao}"
        )


def teste_t_admissao(df: pd.DataFrame, coluna: str = "gmat") -> ResultadoTeste:
    """Teste t de Welch: admitidos e não admitidos diferem em ``coluna``?

    Welch (``equal_var=False``) é a escolha segura para grupos de tamanhos muito
    distintos (≈900 admitidos vs ≈5,3 mil demais).

    H0: as médias dos dois grupos são iguais.
    """
    admitidos = df.loc[df["admitted"] == 1, coluna].dropna()
    demais = df.loc[df["admitted"] == 0, coluna].dropna()
    stat, p = stats.ttest_ind(admitidos, demais, equal_var=False)
    significativo = bool(p < config.ALPHA)
    interp = (
        f"Diferença significativa (admitidos={admitidos.mean():.2f} vs "
        f"demais={demais.mean():.2f})."
        if significativo
        else f"Sem diferença significativa (admitidos={admitidos.mean():.2f} vs "
        f"demais={demais.mean():.2f})."
    )
    return ResultadoTeste(f"Teste t admissão ({coluna})", float(stat), float(p), significativo, interp)


def anova_major(df: pd.DataFrame, coluna: str = "gmat") -> ResultadoTeste:
    """ANOVA de uma via: ``coluna`` difere entre as áreas de formação?

    H0: todas as áreas (major) têm a mesma média populacional de ``coluna``.
    """
    grupos = [g[coluna].dropna().values for _, g in df.groupby("major")]
    stat, p = stats.f_oneway(*grupos)
    significativo = bool(p < config.ALPHA)
    interp = (
        f"Ao menos uma área difere em '{coluna}'."
        if significativo
        else f"Não há diferença de '{coluna}' entre as áreas."
    )
    return ResultadoTeste(f"ANOVA major ({coluna})", float(stat), float(p), significativo, interp)


def qui_quadrado(df: pd.DataFrame, coluna: str = "gender") -> ResultadoTeste:
    """Qui-quadrado de independência entre ``coluna`` e a admissão.

    H0: a variável categórica é independente do resultado (admissão).
    """
    tabela = pd.crosstab(df[coluna], df["admitted"])
    stat, p, _, _ = stats.chi2_contingency(tabela)
    significativo = bool(p < config.ALPHA)
    interp = (
        f"'{coluna}' está associado à admissão (dependência)."
        if significativo
        else f"'{coluna}' é independente da admissão."
    )
    return ResultadoTeste(f"Qui-quadrado ({coluna} x admissão)", float(stat), float(p), significativo, interp)


def intervalo_confianca_t(serie: pd.Series, confianca: float = 1 - config.ALPHA) -> tuple[float, float]:
    """Intervalo de confiança paramétrico para a média (t de Student)."""
    dados = serie.dropna()
    margem = stats.sem(dados) * stats.t.ppf((1 + confianca) / 2, df=len(dados) - 1)
    return float(dados.mean() - margem), float(dados.mean() + margem)


def intervalo_confianca_bootstrap(
    serie: pd.Series, confianca: float = 1 - config.ALPHA, n_reamostragens: int = 5_000
) -> tuple[float, float]:
    """Intervalo de confiança via bootstrap (percentil)."""
    dados = serie.dropna().to_numpy()
    rng = np.random.default_rng(config.RANDOM_STATE)
    medias = rng.choice(dados, size=(n_reamostragens, len(dados)), replace=True).mean(axis=1)
    alpha = 1 - confianca
    low, high = np.percentile(medias, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def tabela_intervalos_confianca(df: pd.DataFrame, colunas: list[str] | None = None) -> pd.DataFrame:
    """Compara IC paramétrico (t) e bootstrap para a média de cada variável."""
    colunas = colunas or config.NUMERIC_COLS
    registros: list[dict[str, object]] = []
    for col in colunas:
        t_low, t_high = intervalo_confianca_t(df[col])
        b_low, b_high = intervalo_confianca_bootstrap(df[col])
        registros.append(
            {
                "variavel": col,
                "media": float(df[col].mean()),
                "ic95_t_inferior": t_low,
                "ic95_t_superior": t_high,
                "ic95_boot_inferior": b_low,
                "ic95_boot_superior": b_high,
            }
        )
    return pd.DataFrame(registros).set_index("variavel")


if __name__ == "__main__":
    from src.data_loader import load_raw_data
    from src.preprocessing import clean_data

    df = clean_data(load_raw_data())
    for col in ("gmat", "gpa", "work_exp"):
        print(teste_t_admissao(df, col))
    print(anova_major(df))
    for col in ("gender", "international", "major"):
        print(qui_quadrado(df, col))
    print("\n=== IC (95%) ===")
    pd.set_option("display.width", 180)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    print(tabela_intervalos_confianca(df))
