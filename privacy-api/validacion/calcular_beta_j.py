"""Cálculo OFFLINE de β_j: reparto del presupuesto ε_in por importancia de feature.

No forma parte del wrapper. Mide la importancia por permutación del modelo de fraude
(scaler + regresión logística, sobre features SIN escalar) en el conjunto congelado
config.CONJUNTO_IMPORTANCIA_FRAUDE, y escribe β_j en config.BETA_J_FRAUDE.

Uso (desde privacy-api/):  python -m validacion.calcular_beta_j
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline

from .mecanismo import PRIVACY_API_DIR  # noqa: F401  (deja privacy-api/ en sys.path)

import config  # noqa: E402
from input_privacy_layer import FEATURE_BOUNDS  # noqa: E402

MODELOS_DIR = config.REPO_ROOT / "modelo-python" / "models"


def repartir_beta(importancias: Dict[str, float], piso: float) -> Dict[str, float]:
    """β_j = piso + (1 - N·piso)·p_j, con p_j la importancia normalizada (negativas → 0).

    Suma exactamente 1 (en aritmética real) y β_j >= piso para todo j. Si todas las
    importancias son <= 0, p_j es uniforme.
    """
    n = len(importancias)
    if n * piso > 1:
        raise ValueError(f"N·piso={n * piso} > 1: el piso no es alcanzable")
    positivas = {f: max(v, 0.0) for f, v in importancias.items()}
    total = sum(positivas.values())
    if total > 0:
        p = {f: v / total for f, v in positivas.items()}
    else:
        p = {f: 1.0 / n for f in importancias}
    return {f: piso + (1.0 - n * piso) * p[f] for f in importancias}


def calcular() -> dict:
    modelo = joblib.load(MODELOS_DIR / "fraud_model.pkl")
    scaler = joblib.load(MODELOS_DIR / "scaler.pkl")
    features = joblib.load(MODELOS_DIR / "features.pkl")
    # Mismo preprocesamiento que en entrenamiento; la permutación actúa sobre features originales.
    pipe = Pipeline([("scaler", scaler), ("modelo", modelo)])

    perturbadas = list(FEATURE_BOUNDS)
    if not set(perturbadas) <= set(features):
        raise ValueError(f"FEATURE_BOUNDS tiene features que el modelo no usa: {perturbadas}")
    if len(perturbadas) != config.IMPORTANCIA_N_FEATURES:
        raise ValueError(
            f"IMPORTANCIA_N_FEATURES={config.IMPORTANCIA_N_FEATURES} != {len(perturbadas)} "
            "features de FEATURE_BOUNDS"
        )

    ruta = config.CONJUNTO_IMPORTANCIA_FRAUDE
    df = pd.read_csv(ruta)
    X = df[list(features)]
    y = df["Class"]

    metrica = config.IMPORTANCIA_METRICA["fraude"]
    base_principal = float(get_scorer(metrica)(pipe, X, y))
    if base_principal <= config.IMPORTANCIA_UMBRAL_DISCRIMINA:
        metrica = config.IMPORTANCIA_METRICA_FALLBACK["fraude"]
    base_efectiva = float(get_scorer(metrica)(pipe, X, y))

    perm = permutation_importance(
        pipe, X, y,
        scoring=metrica,
        n_repeats=config.IMPORTANCIA_N_REPETICIONES,
        random_state=config.IMPORTANCIA_SEED,
    )
    imp_todas = dict(zip(features, perm.importances_mean))
    importancias = {f: float(imp_todas[f]) for f in perturbadas}
    beta = repartir_beta(importancias, config.IMPORTANCIA_PISO_BETA)

    return {
        "modelo": "fraude",
        "metrica_principal": config.IMPORTANCIA_METRICA["fraude"],
        "score_base_principal": base_principal,
        "metrica_efectiva": metrica,
        "score_base_efectiva": base_efectiva,
        "umbral_discrimina": config.IMPORTANCIA_UMBRAL_DISCRIMINA,
        "n_repeticiones": config.IMPORTANCIA_N_REPETICIONES,
        "semilla": config.IMPORTANCIA_SEED,
        "piso_beta": config.IMPORTANCIA_PISO_BETA,
        "conjunto": {
            "ruta": ruta.relative_to(config.REPO_ROOT).as_posix(),
            "sha256": hashlib.sha256(ruta.read_bytes()).hexdigest(),
        },
        "importancia_permutacion": importancias,
        "beta_j": beta,
        "suma_beta": sum(beta.values()),
    }


if __name__ == "__main__":
    resultado = calcular()
    config.BETA_J_FRAUDE.write_text(
        json.dumps(resultado, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Escrito: {config.BETA_J_FRAUDE}")
    print(f"métrica efectiva: {resultado['metrica_efectiva']} (base={resultado['score_base_efectiva']:.4f})")
    print(f"suma β_j = {resultado['suma_beta']!r}")
