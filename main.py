"""Pipeline completo — orquestra todas as etapas da análise.

Uso:
    python main.py
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.data_loader import load_raw_data
from src.descriptive_stats import resumo_categorico, tabela_descritiva, teste_normalidade
from src.eda_advanced import (
    comparativo_admitidos,
    matriz_correlacao,
    resumo_outliers,
    taxa_admissao_por,
)
from src.inferential_stats import (
    anova_major,
    qui_quadrado,
    tabela_intervalos_confianca,
    teste_t_admissao,
)
from src.modeling import (
    regressao_logistica_explicativa,
    segmentar_kmeans,
    treinar_classificador,
)
from src.preprocessing import clean_data, save_processed
from src import visualization as viz


def _cabecalho(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {titulo}")
    print("=" * 72)


def executar_pipeline() -> pd.DataFrame:
    pd.set_option("display.width", 180)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    config.ensure_directories()

    _cabecalho("ETAPA 1-2 | CARREGAMENTO E LIMPEZA")
    df = clean_data(load_raw_data())
    save_processed(df)

    _cabecalho("ETAPA 3 | ESTATÍSTICA DESCRITIVA")
    print(tabela_descritiva(df))
    print("\n-- Normalidade --")
    print(teste_normalidade(df))
    print("\n-- Indústria de origem --")
    print(resumo_categorico(df, "work_industry"))

    _cabecalho("ETAPA 4 | EDA AVANÇADA")
    print(resumo_outliers(df))
    print("\n-- Correlação entre métricas --")
    print(matriz_correlacao(df).round(3))
    print("\n-- Admitidos vs não admitidos --")
    print(comparativo_admitidos(df))
    print("\n-- Taxa de admissão por área (major) --")
    print(taxa_admissao_por(df, "major"))
    print("\n-- Taxa de admissão por nacionalidade --")
    print(taxa_admissao_por(df, "international"))

    _cabecalho("ETAPA 5 | ESTATÍSTICA INFERENCIAL")
    for col in ("gmat", "gpa", "work_exp"):
        print(teste_t_admissao(df, col))
    print(anova_major(df))
    for col in ("gender", "international", "major"):
        print(qui_quadrado(df, col))
    print("\n-- Intervalos de confiança (95%) --")
    print(tabela_intervalos_confianca(df))

    _cabecalho("ETAPA 6 | MODELAGEM")
    logit = regressao_logistica_explicativa(df)
    print(f"Logística explicativa | Pseudo R²={logit.pseudo_r2:.3f}")
    print(logit.coeficientes.round(4))
    clf = treinar_classificador(df)
    print(f"\nClassificação balanceada | ROC-AUC={clf.roc_auc:.3f} | acurácia={clf.acuracia:.3f}")
    print(clf.relatorio)
    clu = segmentar_kmeans(df)
    print(f"K-Means | silhouette={clu.silhouette:.3f}")
    print(clu.perfil_clusters)

    _cabecalho("GERAÇÃO DE FIGURAS")
    viz.plot_distribuicoes(df, salvar_como="01_distribuicoes.png")
    viz.plot_notas_por_admissao(df, "gmat", salvar_como="02_gmat_por_admissao.png")
    viz.plot_taxa_admissao(taxa_admissao_por(df, "work_industry"),
                           "Taxa de admissão por indústria", salvar_como="03_taxa_por_industria.png")
    viz.plot_matriz_correlacao(matriz_correlacao(df), "Correlação entre métricas", salvar_como="04_correlacao.png")
    viz.plot_odds_ratios(logit.coeficientes, salvar_como="05_odds_ratios.png")
    viz.plot_matriz_confusao(clf.matriz_confusao, salvar_como="06_matriz_confusao.png")

    _cabecalho("PIPELINE CONCLUÍDO")
    print(f"Figuras em: {config.FIGURES_DIR}")
    return df


if __name__ == "__main__":
    executar_pipeline()
