"""Genera el conjunto etiquetado congelado para el cálculo offline de β_j.

Dataset fuente: modelo-python/dataset/creditcard.csv.
Método: reproduce el muestreo y el split de test de modelo-python/train_model.py
(mismas semillas y tamaños) y guarda las filas de X_test con todas las columnas
originales (incluida Class). Se añade fila_origen (índice en creditcard.csv) para
poder auditar que no se solapa con X_train (filas de model.fit).
Destino: config.CONJUNTO_IMPORTANCIA_FRAUDE (versionado en git).

Uso (desde privacy-api/):  python -m validacion.generar_conjunto_importancia
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .mecanismo import PRIVACY_API_DIR  # noqa: F401  (deja privacy-api/ en sys.path)

import config  # noqa: E402

# Deben coincidir con modelo-python/train_model.py: si cambian, el split reproducido
# diverge del que se usó para entrenar y el conjunto deja de ser disjunto del fit.
SEED = 42
TEST_SIZE = 0.2
N_FRAUDE_MUESTRA = 500   # train_model.py: min(500, nº de fraudes)
N_NORMAL_MUESTRA = 5000
# Tope real: el dataset tiene 492 fraudes; con TEST_SIZE=0.2, X_test tiene ~98.
# No pedir más fraudes de los que existen.

DATASET_FUENTE = config.REPO_ROOT / "modelo-python" / "dataset" / "creditcard.csv"
FEATURE_COLS = ['Time'] + [f'V{i}' for i in range(1, 15)] + ['Amount']


def particiones(df: pd.DataFrame) -> Tuple[pd.Index, pd.Index]:
    """Índices de df de X_train y X_test, idénticos a los de train_model.py."""
    fraud = df[df['Class'] == 1].sample(min(N_FRAUDE_MUESTRA, df['Class'].sum()), random_state=SEED)
    normal = df[df['Class'] == 0].sample(N_NORMAL_MUESTRA, random_state=SEED)
    df_sample = pd.concat([fraud, normal]).sample(frac=1, random_state=SEED)
    X = df_sample[FEATURE_COLS]
    y = df_sample['Class']
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    return X_train.index, X_test.index


def generar(destino: Path = config.CONJUNTO_IMPORTANCIA_FRAUDE,
            fuente: Path = DATASET_FUENTE) -> Path:
    """Escribe el CSV del conjunto de importancia. Determinista: misma entrada, mismos bytes."""
    df = pd.read_csv(fuente)
    _, idx_test = particiones(df)
    conjunto = df.loc[idx_test].sort_index()
    conjunto.insert(0, 'fila_origen', conjunto.index)
    destino.parent.mkdir(parents=True, exist_ok=True)
    conjunto.to_csv(destino, index=False)
    return destino


if __name__ == "__main__":
    print(f"Escrito: {generar()}")
