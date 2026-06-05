"""Etapa 6 — Modelagem estatística e de machine learning.

* Regressão Logística (statsmodels) — *explicativa*: odds ratios e p-valores que
  quantificam o efeito de cada fator na chance de admissão.
* Regressão Logística (scikit-learn, balanceada) — *preditiva*: ROC-AUC,
  precision/recall e matriz de confusão, tratando o desbalanceamento de classes.
* K-Means — *não supervisionada*: segmenta os perfis de candidatos.

Nota sobre o desbalanceamento: apenas ~14,5% dos candidatos são admitidos. Por
isso usamos ``class_weight='balanced'`` e avaliamos por ROC-AUC e recall — não
por acurácia, que seria enganosa (prever "negado" para todos daria ~85%).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import config


def _montar_matriz(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Monta X (numéricas padronizadas + categóricas one-hot) e y (admitted).

    As numéricas são padronizadas (z-score) para que os odds ratios sejam
    interpretáveis "por desvio-padrão" e comparáveis entre si.
    """
    num = df[config.NUMERIC_COLS].apply(lambda s: (s - s.mean()) / s.std())
    cat = pd.get_dummies(
        df[config.CATEGORICAL_COLS].astype(str), drop_first=True, dtype=float
    )
    X = pd.concat([num, cat], axis=1)
    y = df["admitted"].astype(int)
    return X, y


# --------------------------------------------------------------------------- #
# 1. Logística explicativa (statsmodels) — odds ratios
# --------------------------------------------------------------------------- #
@dataclass
class ResultadoLogitExplicativo:
    pseudo_r2: float
    coeficientes: pd.DataFrame
    sumario: str = field(repr=False)


def regressao_logistica_explicativa(df: pd.DataFrame) -> ResultadoLogitExplicativo:
    """Ajusta uma Regressão Logística (statsmodels) com odds ratios.

    Odds ratio = exp(coeficiente). Valores >1 aumentam a chance de admissão;
    <1 a reduzem. Como as numéricas estão padronizadas, o efeito é "por +1 DP".
    """
    X, y = _montar_matriz(df)
    X_const = sm.add_constant(X)
    modelo = sm.Logit(y, X_const).fit(disp=False, maxiter=200)

    coefs = pd.DataFrame(
        {
            "coeficiente": modelo.params,
            "odds_ratio": np.exp(modelo.params),
            "p_valor": modelo.pvalues,
        }
    ).sort_values("odds_ratio", ascending=False)
    return ResultadoLogitExplicativo(
        pseudo_r2=float(modelo.prsquared),
        coeficientes=coefs,
        sumario=modelo.summary().as_text(),
    )


# --------------------------------------------------------------------------- #
# 2. Logística preditiva (scikit-learn) — métricas com classes desbalanceadas
# --------------------------------------------------------------------------- #
@dataclass
class ResultadoClassificacao:
    roc_auc: float
    acuracia: float
    relatorio: str = field(repr=False)
    matriz_confusao: np.ndarray = field(repr=False)
    importancias: pd.Series = field(repr=False)


def treinar_classificador(df: pd.DataFrame) -> ResultadoClassificacao:
    """Treina uma Regressão Logística balanceada e avalia em teste segregado."""
    X, y = _montar_matriz(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    modelo = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=config.RANDOM_STATE
    )
    modelo.fit(scaler.transform(X_train), y_train)

    proba = modelo.predict_proba(scaler.transform(X_test))[:, 1]
    pred = modelo.predict(scaler.transform(X_test))

    importancias = pd.Series(modelo.coef_[0], index=X.columns).sort_values(
        key=np.abs, ascending=False
    )
    return ResultadoClassificacao(
        roc_auc=float(roc_auc_score(y_test, proba)),
        acuracia=float((pred == y_test).mean()),
        relatorio=classification_report(y_test, pred, target_names=["Não admitido", "Admitido"], zero_division=0),
        matriz_confusao=confusion_matrix(y_test, pred),
        importancias=importancias.round(3),
    )


# --------------------------------------------------------------------------- #
# 3. Clusterização (não supervisionada)
# --------------------------------------------------------------------------- #
@dataclass
class ResultadoClusterizacao:
    df_clusterizado: pd.DataFrame
    perfil_clusters: pd.DataFrame
    silhouette: float


def segmentar_kmeans(df: pd.DataFrame, n_clusters: int = config.KMEANS_N_CLUSTERS) -> ResultadoClusterizacao:
    """Segmenta candidatos por perfil acadêmico/profissional (GPA, GMAT, exp.)."""
    dados = df[config.NUMERIC_COLS + ["admitted"]].dropna().copy()
    X_scaled = StandardScaler().fit_transform(dados[config.NUMERIC_COLS])

    kmeans = KMeans(n_clusters=n_clusters, random_state=config.RANDOM_STATE, n_init=10)
    dados["cluster"] = kmeans.fit_predict(X_scaled)

    perfil = (
        dados.groupby("cluster")
        .agg(
            n_candidatos=("admitted", "size"),
            gpa_medio=("gpa", "mean"),
            gmat_medio=("gmat", "mean"),
            exp_media=("work_exp", "mean"),
            taxa_admissao=("admitted", "mean"),
        )
        .round(3)
    )
    return ResultadoClusterizacao(
        df_clusterizado=dados,
        perfil_clusters=perfil,
        silhouette=float(silhouette_score(X_scaled, dados["cluster"])),
    )


if __name__ == "__main__":
    from src.data_loader import load_raw_data
    from src.preprocessing import clean_data

    df = clean_data(load_raw_data())

    print("\n=== LOGÍSTICA EXPLICATIVA (odds ratios) ===")
    logit = regressao_logistica_explicativa(df)
    print(f"Pseudo R²={logit.pseudo_r2:.3f}")
    print(logit.coeficientes.round(4))

    print("\n=== CLASSIFICAÇÃO (balanceada) ===")
    clf = treinar_classificador(df)
    print(f"ROC-AUC={clf.roc_auc:.3f} | acurácia={clf.acuracia:.3f}")
    print(clf.relatorio)

    print("\n=== K-MEANS ===")
    clu = segmentar_kmeans(df)
    print(f"Silhouette={clu.silhouette:.3f}")
    print(clu.perfil_clusters)
