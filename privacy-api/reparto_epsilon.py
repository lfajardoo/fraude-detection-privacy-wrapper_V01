"""Carga de los β_j congelados para repartir ε_in por importancia (input shield).

app.py llama a `cargar_pesos_beta_j()` UNA vez al importarse (arranque) y solo si
config.REPARTO_EPSILON_IN == "beta_j". Si el archivo falta o es incoherente, lanza
ValueError y el servicio no arranca. Nunca se llama por petición.
"""

import json
from pathlib import Path
from typing import Dict

import config
from input_privacy_layer import FEATURE_BOUNDS

TOLERANCIA_SUMA = 1e-9
FEATURE_AUDITADA_UNIFORME = "V4"


def cargar_pesos_beta_j(
    ruta: Path = config.BETA_J_FRAUDE,
    piso: float = config.IMPORTANCIA_PISO_BETA,
) -> Dict[str, float]:
    """Devuelve {feature: β_j} para las features de FEATURE_BOUNDS. Lanza ValueError si incoherente."""
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ValueError(
            f"REPARTO_EPSILON_IN='beta_j' pero no existe {ruta}. "
            "Ejecute `python -m validacion.calcular_beta_j` para generarlo."
        ) from e
    except (OSError, ValueError) as e:
        raise ValueError(f"REPARTO_EPSILON_IN='beta_j': no se puede leer/parsear {ruta}: {e}") from e

    if not isinstance(datos, dict):
        raise ValueError(f"REPARTO_EPSILON_IN='beta_j': {ruta} no contiene un objeto JSON")

    piso_archivo = datos.get("piso_beta")
    if piso_archivo != piso:
        raise ValueError(
            f"El piso de la configuración (config.IMPORTANCIA_PISO_BETA={piso}) NO coincide "
            f"con el piso con el que se congelaron los β_j ({ruta.name}, campo 'piso_beta'="
            f"{piso_archivo}). Vuelva a ejecutar `python -m validacion.calcular_beta_j` para "
            "re-congelar los β_j con el piso nuevo."
        )

    beta = datos.get("beta_j")
    if not isinstance(beta, dict):
        raise ValueError(f"REPARTO_EPSILON_IN='beta_j': {ruta} no tiene el campo 'beta_j'")

    esperadas = set(FEATURE_BOUNDS)
    if set(beta) != esperadas:
        raise ValueError(
            "REPARTO_EPSILON_IN='beta_j': 'beta_j' debe contener exactamente las features "
            f"perturbadas. Faltan: {sorted(esperadas - set(beta))}; "
            f"sobran: {sorted(set(beta) - esperadas)}"
        )

    try:
        pesos = {f: float(beta[f]) for f in FEATURE_BOUNDS}
    except (TypeError, ValueError) as e:
        raise ValueError(f"REPARTO_EPSILON_IN='beta_j': valores de β_j no numéricos: {e}") from e

    suma = sum(pesos.values())
    if abs(suma - 1.0) > TOLERANCIA_SUMA:
        raise ValueError(f"REPARTO_EPSILON_IN='beta_j': la suma de β_j es {suma!r}, debe ser 1")

    minimo = min(pesos.values())
    if minimo < piso:
        raise ValueError(
            f"REPARTO_EPSILON_IN='beta_j': algún β_j ({minimo}) está por debajo del piso "
            f"{piso}"
        )
    return pesos
